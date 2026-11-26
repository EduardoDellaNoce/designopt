# Native solution space optimization

`designopt-sso` approximates acceptable design regions without a Python runtime.
The first workflow grows and trims an axis-aligned box.
One design occupies one matrix row. Coordinates and deficits use double precision.

`RequirementSpace`, `TrimmingPasses`, `TrimmingOrderMode`, `LeannessPolicy`, and `GrowthAdaptation`
own their exact workflow names through `as_str` and `from_name`. Unknown names return `None`.
Trimming orders use `score-ascending`, `score-descending`, `score-ascending-then-descending`, and `random` only.
Component trimming defaults to `Reduced`, and box trimming defaults to `Full`, as in DesignOptPy.
Budgets count logical designs. No option caps model rows, and each evaluator reports its row counts as metadata.
The [component guide](COMPONENTS.md) explains guarded replay, pooled shape sampling, and incomplete convergence evidence.
The [evaluation guide](evaluation.md) explains optional verified compensation records and native work counts.
Composite evaluators keep the metadata of their members: a multi-fidelity result carries a
`MultiFidelityEvaluationMetadata` record, and a compensation result carries the `CompensationDiagnostics` of its call.
The language adapters use these native rules. Search defaults and archive serialization stay unchanged.

## Run the box workflow

```rust
use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, array};

fn main() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        let deficits = samples.mapv(|x| x.abs() - 0.5);
        DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
    };
    let result = optimize_box_seeded(
        &mut evaluator, &initial, &domain, &BoxSsoOptions::default(), 7,
    )?;
    println!("{:?}: {:?}", result.termination_reason, result.candidate_box);
    Ok(())
}
```

`optimize_box` accepts a caller-owned `rand::Rng` instead of a seed.
`optimize_box_with` also accepts `BoxSsoCallbacks` for a custom measure and live progress.
Native sampler, trimmer, and growth-multiplier hooks expose the defining strategy choices.
Custom samplers receive the run generator. Their output must match the requested finite in-box rows.
Custom trimmers must preserve containment and respect the supplied pass cap.
The workflow recalculates residual exclusions from the returned geometry.
The performance scoring policy accepts positive scalar or per-requirement weights.
Ranking policies do not change deficit-derived satisfaction labels.
`BoxSsoCallbacks.scorers` (a `PerformanceScorers`) also accepts mutable good and bad scoring functions for the performance deficits.
The core prepares inactive entries and violations before invoking these functions.
Explicit rejection bypasses custom scoring. Finite custom scores can have either sign.
`label_evaluation_with_callbacks` exposes the same behavior outside a run.
Physical rows get only labels: a row is physically feasible when every physical deficit is nonpositive
(`designopt_core::label_deficits`). No output holds a physical score, so labeling computes none.
Box and component runs therefore take no physical scoring policy, no physical weights, and no physical scorers.
Compensation scoring ranks physical rows, so `CompensationScoring` and `LabelScorers` keep them.
An optional `ordering` callback returns complete local permutations of selected exclusions.
The workflow checks each permutation before trimming.
The option `leanness_order` (`BoxSsoOptions::leanness_order`, `ComponentTrimmingOptions::leanness_order`) selects the
leanness order: `ScoreAscending` (default), `ScoreDescending`, or `Random`, which draws from the run generator. Leanness
takes one order, so `ScoreAscendingThenDescending` is an input error. An independent `leanness_ordering` callback
returns one permutation for leanness and takes precedence over the option.
Progress receives every completed iteration, including when `retain_history` is false.
A progress callback returns true to request a normal `Stopped` result.
The seeded entry point records the ChaCha8 algorithm and initial seed.
Every run also records `initial_rng_state`: a copy of its `ChaCha8Rng` after the input checks and before the first draw.
It holds values, so later draws do not change it, and it also records a generator that the caller advanced before the run.
Passing a clone of it as the generator, with the same inputs, options, callbacks, and a deterministic evaluator, repeats
the run. A generator of another type gives `None`, because the run cannot copy an unknown state. The entry points
therefore take a generator type that owns its state (`'static`). One generator drives every draw of a run, so no
callback has its own stream. The component measure estimates never draw from it: component `i` (zero-based) estimates
with the seed `trimming.measure.seed + i` (wrapping addition), which `MeasureEstimate::seed` records, so the components
draw independent estimates and their product is not biased by correlated draws, as in DesignOptPy.
Equal native seeds do not reproduce NumPy samples.

### Progress records

The box and component workflows also write progress records through the `log` crate facade.
A record is one call of a `log` macro. It has a level and a target, which names the source module.
The crate installs no logger. Without a backend that the application installs, a run writes nothing and formats no message.
An application installs a backend, for example the run logger of the `designopt-examples` lessons.
It selects the records with the process threshold, for example `log::set_max_level(log::LevelFilter::Warn)`,
or with a target filter of its backend.

Box runs write these records with the target `designopt_sso::workflow`.
`PHASE` is `exploration` or `consolidation` (`OptimizationPhase::as_str`), and `N` is the one-based iteration of the phase.

| Level | Text | When |
| --- | --- | --- |
| `Debug` | `box SSO PHASE iteration N counts: samples=S good=G physically_feasible=F acceptable=A useful=U joint=J` | After the batch is labeled. |
| `Warn` | `box SSO PHASE iteration N kept the prior box because the sample was unsuitable for trimming` | The batch rolls back. When the growth policy reduced the rate, the text ends with `; the growth rate is reduced to RATE`. |
| `Info` | `box SSO PHASE iteration N: purity=P measure=M` | After the iteration record is complete. `M` is the measure that the run keeps after the iteration. |
| `Warn` | `box SSO found no acceptable sampled design in any iteration; check that the initial design satisfies the requirements` | Once at the end, when the run stops with `NoValidSample` and no iteration had an acceptable row. |

Component runs write the matching records with the target `designopt_sso::components` (see `COMPONENTS.md`).
Floating-point values have six significant digits in the general format of `designopt_core::format_general`, the `%.6g` of DesignOptPy.
So both implementations write the same text. The records change no search decision, count, result, or seeded draw.
They do not depend on `retain_history`.
DesignOptPy selects the same records with the option `BoxSsoOptions.logging_level`.
DesignOptRs has no per-run logging option: the backend of the application selects the records.
A `logging_level` column of a batch table is therefore an input error (see `batch.md`).

## Algorithm and evidence

1. During exploration, move each face outward by the growth rate times its domain side length.
2. Sample the resulting box uniformly and evaluate all requested rows.
3. Score deficits and construct acceptance and usefulness labels.
4. Retain prior geometry when the sample cannot support a valid trim.
5. Trim rejected rows while protecting jointly acceptable and useful evidence when possible.
6. Adapt exploration growth only when purity and measured geometric increase support the calculation.
7. During consolidation, repeat sampling and trimming without growth.

Trimming examines each configured rejection order. Full mode also protects each initially viable anchor.
The search greedily chooses one face cut at a time. It does not enumerate every possible cut sequence.
The default measure is volume multiplied by the viable fraction of contained rows.
The explicit weighted volume and minimum-length functions accept positive scalar or per-axis weights.
Volume uses per-axis exponents. Minimum length uses per-axis divisors and ignores the useful fraction entirely.
See [BOX_MEASURES.md](BOX_MEASURES.md) for formulas, callback use, and checked numerical limits.
Equal measures prefer fewer residual exclusions, then more viable rows, then the first candidate.
This rule remains useful when fixed coordinates make ambient-dimensional volume zero.
Inclusive boundaries can retain a rejected row that coincides with protected evidence.
`residual_exclusions` reports this fact. Search completeness does not imply zero residual exclusions.
`trim_box`, its variants, and `make_box_lean` take an explicit start box. DesignOptPy starts without one from the sample
bounding box. `trimming_bounding_box(samples)` returns that start for trimming: the strict box of all rows.
`leanness_bounding_box(samples, keep)` returns it for leanness: the relaxed box of the kept rows, whose faces reach to
the nearest rows that are not kept. It needs at least one kept row.

Sampled purity is the acceptable fraction of evaluated rows.
It does not prove that every unsampled design inside the returned box satisfies its requirements.
An iteration or evaluation limit does not imply convergence.
Incomplete trimming takes precedence over a general limit through the `WorkLimit` result.
A consolidation sample without valid evidence retains prior geometry and reports `NoValidSample`.
`termination_reasons` retains all applicable stopping facts; `termination_reason` selects the primary fact.
A preflight work refusal with no evaluated rows reports `NotRun` before `WorkLimit`.
`ExplorationConverged`, `ConsolidationComplete`, and iteration/evaluation/work limits remain distinct.
`has_useful_retained_evidence` describes retained evidence independently of the stopping reason.
The removed generic `Converged` and `InvalidConsolidationSample` variants have no aliases.

## Options and numerical domain

Default settings use 40 total iterations, 100 rows per iteration, adaptive growth, full trimming,
and leanness after successful trimming and at the end.
Leanness removes unsupported faces while preserving the selected retained sample set.
Exploration and consolidation each receive half the default iteration allocation.
Both phases use fixed iteration schedules unless their fixed flags are disabled.

Phase sample schedules repeat their final count. Empty schedules use `number_samples`.
Explicit phase iteration limits take precedence over automatic allocation.
Evaluation budgets admit whole sample batches. A rejected batch invokes no evaluator rows.
Pass caps report incomplete trimming. Reducing search work can change selected geometry and solution quality.

Bounds and design samples must be finite. Fixed coordinates are valid.
Deficits must not contain NaN. Signed infinities retain the core requirement meanings.
Computed measures must remain finite and nonnegative. Ordinary engineering magnitudes are the intended domain.
Overflow in volume or a custom measure returns a numerical error.
The evaluator must return one response row for each input row.

The two volume growth policies raise their volume ratio to the power `1 / e`, with the effective exponent
`e = n - (n - m) * f`. Here `n` is the design dimension, `f` in `[0, 1]` is the acceptable fraction of the added volume,
and `m` is `minimum_growth_exponent` (default 1, finite and positive, normally at most `n`). Little acceptable added volume
uses the dimensional exponent; mostly acceptable added volume uses an exponent close to `m`. `m = n` fixes the exponent at `n`.
The linear policy and a custom growth callback ignore `m`. Box and component options hold the field, and batch tables set
it through the `growth_adaptation_options` cell, as in DesignOptPy.
Growth records distinguish rollback reduction, adaptation, and skipped updates.
Full purity, unavailable measure, and absent measured increase each have their own skip reason.
The stored rate describes the rate after any rollback.
`save_geometry_change=false` avoids optional geometry-change retention by default.
Custom geometry-change callbacks receive prior and current geometry and must return finite nonnegative changes.

History keeps scalar metrics by default. Flags select copied samples, evaluation data, labels, and box snapshots.
`BoxIterationRecord::trimming` describes the result of the trimming function: its box, its measure, its passes, and the
requested exclusions inside its box. Iteration leanness changes the accepted box but not this evidence, so a residual
exclusion that leanness removes still counts there, as in DesignOptPy. `measure_after`, `interval_size_after_trim`, and
`candidate_box_after_trim` describe the accepted box: the lean box when iteration leanness ran, else the trimmed box.
`TrimResult::residual_exclusion_indices` and `ComponentTrimResult::residual_exclusion_indices` name those requested
exclusions as zero-based, ascending rows of the trimming input; `all_requested_exclusions_removed()` is true when none
remains. Component records copy the rows in `residual_exclusion_indices` (`None` without a trim).
`save_evaluation_metadata` (also `save_evaluation`) keeps the `EvaluationMetadata` that the evaluator attached to each
batch in `evaluation_metadata`. The value is shared with the evaluation, not copied, and not serialized.
Disabling history preserves counts, stopping behavior, geometry, and live progress.
`elapsed_seconds` and per-iteration timings use seconds.
Box and component records share one `IterationTimings` with the DesignOptPy stage names:
`adapt_growth_rate`, `grow`, `generate`, `evaluate`, `label`, `count`, `shape`, `prepare`, `trimming_order`, `trim`,
`leanness`, `measure`, `convergence`, and `total`. The stages do not overlap.
`grow` times the growth of the accepted geometry; a component run also measures the grown regions there.
`generate` includes padding rows and the sampler checks, and `evaluate` includes the check of the evaluator rows.
`label` turns deficits into labels and scores, and `count` counts the label populations.
`shape` builds the boundary-shape rows and `prepare` assembles the component trimming rows; a box run leaves both `None`.
`trimming_order` measures ordinary removal-order generation.
`trim` measures the trimmer, its input/order checks, and its result checks.
`leanness` measures iteration leanness, including its own removal order.
`measure` combines the pre-trim measurement outside growth and the measures of trimmed and lean geometry,
including the lean-box membership calculation.
Measurements inside the trimmer remain in `trim`. `convergence` times the geometry comparison and the purity test.
A stage that did not run is `None`, and a recorded `Some(0.0)` is a measured duration; `total` is always measured.
For example, a rolled-back or invalid batch has no `trimming_order`, `trim`, `leanness`, or `convergence`, a consolidation
batch has no `grow` or `adapt_growth_rate`, and a consolidation batch that meets its purity has no trim stages.
The rustdoc of `IterationTimings` lists every rule; they are those of DesignOptPy.
Stage sums can be less than `total` because other iteration work is not timed separately.
Progress receives the summary even with history disabled. `total` still stops before progress and history retention.
Final processing after the phase loops has its own times, `finalization_timings` (`FinalizationTimings`): `total` covers
the final leanness, the witness check, the stop classification, and the final measures, and `leanness` covers the final
leanness with its order (component runs also the measure of the lean regions). `leanness` is `None` when final leanness
did not run. Iteration records never contain this work, and `elapsed_seconds` contains both.
The result records the final candidate, termination, evaluated rows, batches, and optional history.
`options` holds the requested options, and `effective_options` holds what ran (`effective_options()` of the request):
the allocated phase limits and their sum, the executed phase sample schedules, and the clipped initial growth rate.
The effective options are a record, not a template: their explicit phase limits ignore a later edit of
`maximum_iterations`. `evaluator_snapshot` holds the value of `DesignEvaluator::snapshot`, which the run calls once before
the first batch; the default and every closure give `None`.
`operation_summary` (`SsoOperationSummary`, also without history) holds the evaluated rows and batches of the run and of
each phase, and independent facts: each row cap reached or refusing a batch, each effective phase limit reached (a zero
limit counts), the consolidation purity of the last consolidation batch, convergence of each phase, a last batch without
an acceptable and useful row, and a trimming search that stopped at a work limit. A component search counts when the
pass cap refused a further requested pass (`ComponentTrimResult::stopped_at_pass_cap`) or a geometry work limit occurred;
unavailable geometry alone does not count. The flags do not depend on the status priority, so `termination_reasons`
can omit a fact that the summary keeps. Box and component runs test the total cap and the phase cap independently, so a
batch that both caps refuse sets both flags, and `termination_reasons` include `EvaluationLimit`.
Both workflows record convergence before the progress callback. A progress-callback stop in the iteration that met a
convergence criterion keeps that convergence flag true, and the status stays `Stopped`.

### Exact trimming reuse and internal timing

Box trimming reuses each unanchored prefix until its selected cut first removes the viable anchor.
The anchored pass resumes from the box before that removal.
First-exit positions reconstruct membership without storing a mask at every order position.
An anchor retained to the end still reuses the whole unanchored pass.
Every resumed or skipped pass counts toward pass limits and completion diagnostics.
First ties, reduced coverage, and residual counts keep their meanings.
A custom measure must return the same result for the same box and viable fraction.
Reuse gives it an ordered subsequence of its previous calls.
Its outputs and errors must not depend on call count. Errors from invoked calls still propagate.
Replay storage is allocated only when anchored passes can run under the configured cap.

Anchored passes also revisit trimming states: anchors that leave at the same step start from the same box, inside rows,
and target, and they stay on equal states while they select the same faces. In Full mode about half of the states repeat
(49 to 64 percent measured in 2 to 6 coordinates). When anchored passes can run, trimming therefore keeps the face moves
of each state and the statistics of each examined face, keyed by the inside flags, the bit patterns of the box bounds,
and the target. A repeated state needs no pass over its inside rows, and a face is measured at most once per state.
A face that a pass examines for the first time is measured then, so the measure calls stay an ordered subsequence of
the calls without this store. The store keeps states up to an estimated 32 MiB, as DesignOptPy does, and then computes
new states without keeping them. Results are bit-identical. Measured: box SSO with 300 samples, 2.3 s to 1.1 s in six
coordinates and 1.3 s to 0.7 s in four coordinates (Full mode, three seeds), and about 11 percent less in Reduced mode.

### Parallel anchored passes

`TrimOptions::workers` (default `WorkerCount::ONE`) runs the anchored passes of `TrimmingPasses::Full` on scoped
threads, one pass per work item. The unanchored passes run first on the calling thread, because they record the
replay data. Each anchored pass then reads only the rows, the initial membership, and the finished unanchored pass of
its order, so the anchored passes are independent. Their results are folded in the serial pass order with the same tie
rule, and a pass cap truncates the ordered pass list before the threads start. The selected box, its measure,
`passes_completed`, `search_complete`, `residual_exclusions`, and the first error are therefore the same for every
worker count. The passes share the state store behind a lock, so the number of measure calls can differ.
Single and Reduced modes stay serial: Reduced mode decides which anchors to skip from earlier anchor groups.
A search below `PARALLEL_BOX_WORK` (anchored passes times rows times coordinates) also stays on the calling thread.

More than one worker needs a measure that threads can share. `trim_box` and the workflow with its built-in measure
qualify, and `trim_box_with_sync_measure` takes a custom `Fn + Sync` measure. `trim_box_with_measure` and a custom
`BoxSsoCallbacks.measure` run on the calling thread, so they return an input error for more than one worker.
`trim_box_until` runs the search of `trim_box` and calls a `Fn() -> bool + Sync` stop predicate at the start of every
logical pass. It returns `None` when the predicate returns true, so a cancelled or expired trim ends at its next pass
and returns no box. A predicate that never returns true gives the result of `trim_box`.
Measured (release build, 3 coordinates, Full mode, two orders, a loaded 12-thread computer, medians of 7 runs):
1000 rows, 42 ms with one worker, 16 ms with four, and 12 ms with eight; 300 rows, 2.8 to 4.5 ms with one worker
and 2.5 ms with four. With 100 rows the search stays below the threshold.

`ComponentTrimResult.timings` retains `TrimmingTimings` with `propose`, `rank`, and `apply` seconds.
`ComponentIterationRecord.trimming_timings` retains this summary independently of detailed trimming history.
Progress receives it even when iteration history is also disabled.
`None` means no trimming or unavailable internal timing from a whole-trimmer callback.
Zero is a measured stage value. Ordering, initial refresh, complete-pass comparisons, final measurement,
and iteration leanness stay outside these three internal stages.

Concrete boxes can rank exact refitted membership without constructing a complete trial region.
Their planar proposal masks remain inexact. Actual box membership determines ranking.
Every selected box cut receives a complete update with merged prior evidence before publication.
Custom whole-trimmer outputs receive the supplied rows as evidence.
Configured directions, order modes, anchors, and ranking policies remain unchanged.
Dynamic providers retain authoritative callbacks. Geometry is never inferred from a provider's envelope.
Membership-only comparisons consume membership rows, without fabricated scored-classification calls.

The native [component workflow](COMPONENTS.md), [family search](family.md),
[batch studies](batch.md), and [composite evaluators](evaluation.md) extend this workflow.
Compensation selection first prefers satisfaction, then physical feasibility.
`CompensationOptions.selection_policy` defaults to `CompensationSelectionPolicy::PerformanceScore` for the remaining ranking.
`PhysicalViolationThenPerformance` instead prioritizes lower physical violation when both examined candidates are infeasible.
This explicit alternative can retain better physical progress while selecting worse performance.
It changes initial-start ranking and actual candidate selection. It does not certify feasible compensation.
Compensation diagnostics record the effective policy independently of optional retained arrays.
Solver evidence retains `status`, `solver_status`, `feasible: Option<bool>`, and `elapsed_seconds`.
Completed physical infeasibility corrects nominal convergence in both status fields; budget denial preserves the nominal stop.
Compensation now defaults to native sequential quadratic programming with explicit original physical constraints.
A custom solver goes through `with_optimizer`.
Supplied or pooled strict positive-definite statistical distances, mutable metrics and score callbacks,
and full-component projection into fixed A-space coordinates are documented in [composite evaluators](evaluation.md).
The separate `designopt-xray` crate provides native projections, sessions, exports, and an optional desktop interface.
The component [trimming strategy guide](COMPONENT_STRATEGIES.md) describes independent whole-trimmer and ranking callbacks.
Lazy measures retain per-trial observations. Mandatory postvalidation checks actual geometry and original labels.
Component leanness applies one region update per accepted exclusion by default, as DesignOptPy does.
`ComponentTrimmingOptions::defer_leanness_updates = true` combines the cuts of planar and zero-tolerance corner
components into one update after the last exclusion. It saves leanness time and gives the same regions while every
per-exclusion update is available; the update counts differ.
Unavailable component leanness measures leave `measure=None` and an incomplete geometry result.
They do not become zero measures or escape the geometry-unavailable result path.
Strategy results keep counted native work separate from optional external work and unknown search completion.
These hooks do not change the ordinary component entry points when no strategy is configured.

## Composite prediction and compensation

`PredictionRangeTrustedBox` uses explicit lower and upper arrays.
Outward infinities are valid; reversed intervals admit no designs. NaN is invalid.
Each prediction group checks its own range and queries admitted rows only.
Skipped values become positive infinity. Optional validity masks distinguish absent groups from tested groups.
Missing measures remain `None`; proposal-box volume does not replace unavailable region measure.
Compensation normalizes witness dimensions by default and leaves retained-design count unlimited unless configured.
Its pooled Mahalanobis metric uses the shared strict covariance preparation without a degenerate-policy fallback.

## Independent validation and family decisions

`estimate_solution_space_purity` draws uniform designs inside the region and evaluates every draw.
A box draws directly. A component product draws inside each component region with `sample_region`.
It returns draw and accepted counts, retained designs/labels, empirical purity, and a 95% Wilson interval.
Zero requested draws return `None` after configuration checks.
A component region that the sampler cannot fill gives zero draws and leaves purity and its interval unavailable.
The estimate is a volume fraction of valid designs and assumes independent draws with fixed labels.
It does not certify every design in the region.
`box_measure_volume_with_reference` expresses a usefulness-weighted volume in reference-box coordinates.

Family verification uses one physical feasibility tolerance, default `1e-6`.
Exact bound and membership decisions remain separate from that residual tolerance.
Common-design and high-level family refinement default to native sequential quadratic programming.
Explicit differential evolution remains available for global exploration; standalone generic search retains that default.
Whole-family residual callbacks receive the packed design and assignment together.
Returned checks retain raw evidence and its source; solver success alone does not qualify a family.
Hard linear rows `A x <= b` and `E x = e` (`CommonDesignOptions::linear_inequalities` and `linear_equalities` for the
common-design search; `PreparedFamilyAssignment::linear_inequalities` and `linear_equalities` per assignment for the
family cost searches) reach the solver and every check, after the bounds and before membership, with the same
tolerance; the checks report `nonfinite-linear-residual`, `linear-inequality`, or `linear-equality` with the residuals.
The common-design linear program holds the common-design rows; family searches reject common-design rows.
Declared product domains bound each solve. Starts and final proposals receive independent qualification.
Intermediate query observations do not implicitly replace the final selected design.
Restricted enumeration shares its state budget; results retain requested/processed entry counts and incomplete coverage.
`enumerate_assignment_schemes` gives the unrestricted enumeration the same state budget, with `complete`, `stop_reason`, and `visited_states`.
The assignment utilities follow DesignOptPy: relabeling with companion column blocks, multi-input value packing, the Bell number with its Stirling table, and both commonality-pattern orders.
A caller outer search (`FamilyAssignmentSearch::Custom` with `FamilyExecution::metaheuristic`) can replace the genetic heuristic; the nested common-design and cost solves stay.
Genetic and custom searches report `final_status`; on zero component regions they return an `empty-family` result without model work.
Variant-score weights, rules, and callbacks (`variant_score_policy`, `variant_score_weights`, `VariantScorers`) rank witnesses and coverage columns; each group uses the weights of its members, and membership alone decides feasibility.
Call-local conclusive memo answers retain insertion-order summaries. Search misses remain unresolved.
Random grouping filters actual physical coverage and exposes its chosen search policy.
The removed family solve-cache and score-grouping interfaces have no compatibility aliases.

Batch `BatchCaseLimits` resolves and validates every case before model work.
One common sample scale preserves relative schedules before flooring counts to at least one.
Iteration caps apply independently to both phases; evaluation caps do not redistribute phase iterations.
Results retain executed options, changed case IDs, and cases whose executed options became equal.
These controls can change sampled geometry and solution quality.

Each component document states its current numerical limits and remaining differences.
Source integration remains subject to root-coordinated qualification.
