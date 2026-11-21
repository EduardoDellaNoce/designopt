# Native component solution-space optimization

## Current search policies and evidence

Trimming order names are `score-ascending`, `score-descending`, `score-ascending-then-descending`, and `random`.
The default examines both stable score orders. Exact ties retain their prior order.
Component trimming defaults to `Reduced`, as in DesignOptPy: an anchor group runs only for a viable row that no best pass retained.
`Full` runs one group per initial viable row. The search is greedy, so `Full` costs more passes and can select other regions, without a certificate of a better one.
Seeded trajectories differ from DesignOptPy, because the random generators differ.

Each trim first updates every region with the supplied rows and no cut, so earlier extrema and anchors become evidence.
The update keeps earlier extrema and every anchor. A refresh that is unavailable or changes the observed membership keeps the region.
Planar regions and corner regions with zero detachment rank from their proposal masks, without a trial region.
Their accepted cuts wait, and those of the selected pass apply once with `trial=false`. One trim therefore adds one to the redundancy counter,
and the detailed proof runs at the cadence boundary. Applied membership must equal the mask membership, otherwise the call returns a numerical error.
Boxes and hulls rank from a membership helper when it applies. Other regions build one trial region per proposal.
A hull offers its helper only with `HullRegionOptions::fast_trial_membership`, which is false by default.
Its guarded and single-fit shortcuts skip fits whose failures are then not recorded.
`ComponentTrimResult::shortcut_trials`, `ComponentLeannessResult::shortcut_trials`, and the iteration counts
`trimming_shortcut_trials` and `leanness_shortcut_trials` count those trials.
A complete search with a positive count therefore relies on the shortcuts.

A hull trial whose inside rows cannot span a full-dimensional hull is a rank-deficient trial: its fits see at most
`dimension` inside rows, or rows that fail the rank test of a hull fit. Its geometry is a point, a segment, or another
set of zero measure. A hull region cannot represent it, and it can never be the best proposal.
Trimming and leanness reject such a trial and count it in `rank_deficient_trials` of `ComponentTrimResult` and
`ComponentLeannessResult`, and in `trimming_rank_deficient_trials` and `leanness_rank_deficient_trials` of each iteration record.
It is not an unavailable trial, so it keeps the search complete and gives no geometry-unavailable status.
Only a `Degenerate` trial failure is tested, because the rank test of a hull fit gives that status.
A degenerate failure on full-rank rows, such as a construction tolerance, stays unavailable.
The rule applies to trials that rank a proposal. Proposal generation, evidence refresh, and the update of a selected proposal keep their failures.
The counts count executed trial attempts. Trimming skips a repeated retained mask before its trial, so the repeat adds to no count; a custom cut ranker turns that skip off. Leanness skips a repeated box or hull removal mask of the same target and component before its trial in the same way, so the repeat adds to no count and no applied cut. `shortcut_trials` follows the same rule.
On the `component_hull_4d` benchmark case, every unavailable trial was rank-deficient: it kept 1 or 2 of about
100 inside rows of a 2-variable component. Seed 1 ended with the geometry-unavailable status before this rule.

By default, leanness applies the update of every accepted exclusion at once, one update per exclusion and component,
as DesignOptPy does with `defer_leanness_updates=False`. `ComponentTrimmingOptions::defer_leanness_updates = true`
(batch column `defer_leanness_updates`) gives planar regions, and corner regions with zero detach tolerance, one combined update.
Their proposal masks give each exclusion's membership exactly, so during the exclusions such a component takes its
membership from the masks and stores the accepted cuts. After the last exclusion, one update applies all of its cuts
to the starting region. A check requires that the update is available and that the starting members inside the
updated region are exactly the rows that the masks keep. If a check fails, leanness repeats the exclusions with one
update per exclusion and returns that result. Boxes and hulls always use one update per exclusion, and retained cut
diagnostics select one update per exclusion, because they need the measure after each exclusion.
The region of a cut set is the envelope intersected with the side that each cut keeps, so the combined update gives the
region of the last per-exclusion update. `ComponentLeannessResult` counts `combined_updates`, `per_removal_updates`, and
`combined_update_fallbacks` (0 or 1). Each iteration record holds `leanness_combined_updates`,
`leanness_per_removal_updates`, and `leanness_combined_update_fallbacks`, and the run result holds their totals.
They are `None` when leanness did not run. `candidates_evaluated` counts one construction per combined update.
An update counts when it runs, whatever its outcome. `combined_updates` counts one update per planar or corner component
with accepted cuts, in component order, also a failed one; the first failed check stops them. `per_removal_updates`
counts one update per exclusion and component whose safe proposals were combined; applying the first safe proposal after
a failed combination adds nothing. After a fallback, both counts and `candidates_evaluated` hold the discarded and the
repeated pass, while the regions, the trial counts, the applied cuts, and the completion come from the repeated pass.
DesignOptPy counts the same way.
Tradeoff: the combined update saves most of the leanness time when many rows are not useful. Both modes give the same
regions while every per-exclusion update is available; they differ in the update counts, `candidates_evaluated`, and time.
With retained cut diagnostics, DesignOptRs keeps per-removal updates also with the option, because each diagnostic needs
the measure after its exclusion. DesignOptPy defers then too and builds diagnostic copies.

Default anchored passes reuse the earlier unanchored prefix while that prefix retains their anchor.
The first cut that excludes the anchor ends the reusable prefix. The anchored search resumes before that cut.
Custom rankers and dynamic providers retain every call.
Exact planar/corner proposals are reused for equal component, target, membership, and viable-row masks.
For one target, box and hull proposals often retain the same rows through different cuts.
A box or hull trial depends only on the retained rows, so such a repeat has the same membership and built-in rank.
An exact tie keeps the earlier proposal, so the search skips a repeated retained mask without a trial.
A custom cut ranker receives the cut itself, so it still ranks every proposal.
Logical pass counts include replayed passes. Construction counts describe actual attempts rather than replayed work.
`candidates_evaluated` counts trial and selected-region construction attempts only.
Box membership uses coordinate comparisons, so its scored-classification count is zero.
Opaque whole-trimmer private work remains unobserved. These fields cover coordinator calls only.
These caches exist only during one trimming call. They never reuse model observations across runs.

Advanced shape sampling pools independent native complement draws when no custom sampler or proposal/batch cap applies.
Dynamic providers retain the original per-component schedule. Every shape owner's coordinates remain unchanged.
Only components needed by another owner's rows receive complement draws.
Pooling changes random-number consumption and can change later search geometry.

The optional hull membership helper (`fast_trial_membership`) admits its fitted-construction and classification work before execution.
Its returned labels rank a trial only. A selected trial receives its complete final update before publication.
The component-local exclusion count credits only rejected rows that were inside before the proposed cut.

An unavailable last attempted nonfixed exploration convergence comparison adds `geometry-incomplete`.
It follows stronger termination reasons. It precedes a sole `iteration-limit`.
A comparison retained only for fixed-iteration diagnostics does not set this reason.

`designopt_sso::components` grows and trims a Cartesian product of native candidate regions.
A Cartesian product combines one local design from each component into a full design.
The implementation evaluates real full-design rows through core `DesignEvaluator`.
It does not call Python or other external numerical methods.

## Inputs and outputs

`ComponentLayout::new(indices, dimension)` validates a complete disjoint coordinate partition.
Indices are zero-based. Their order defines each component's local coordinate order.
Each design variable must appear exactly once.
`ComponentLayout::new_partial(indices, dimension)` accepts a disjoint partition that leaves columns uncovered.
Its single use is `sample_individual_feasible_with` with `require_complete_component_partition = false`, which
leaves the uncovered columns NaN. Every other component function refuses such a layout with
`InvalidInput("component layout must cover every design variable")`; `sample_all_feasible` names its own reason.
`initialize_component_regions` projects the domain and seed box into those local coordinates.
The caller selects `BoundingBox`, `ConvexHull`, `Planar`, or `CornerRemoval` for each component.
Hull seeds must span their full local dimension.
Other region types permit fixed-coordinate seeds.

Use this native run signature:

```rust,ignore
let result = optimize_components_seeded(
    &mut evaluator,
    &initial_regions,
    &design_space,
    &layout,
    &options,
    17,
)?;
```

`optimize_components` accepts a caller-owned random generator.
`optimize_components_with` also accepts a progress callback.
A true callback result requests an ordinary stop after the completed iteration.
The seeded entry point records its ChaCha8 algorithm and seed.
Native reproducibility does not imply NumPy sample-sequence equality.

The result returns final `candidate_regions`, final measure estimates, stop reason, and actual work counts.
`evaluated_rows` counts full-design rows passed to the evaluator.
It does not count nested model calls performed inside a user evaluator.
`sampler_proposals` counts component membership rows and uniform padding filler rows.
It includes interrupted sampling and advanced shape-completion sampling.
Minimum-padding supplements count full-design rows, as in the source workflow.
The per-component measure records identify exact values and estimated values.
Their defined product is `final_measure=Some(value)`. Estimated zero measure does not prove an empty region.
Pending native geometry retains `MeasureEstimate.value=None` and optional uncertainty fields.
Optimizer proposal sizing alone can use its sampling-box measure. This fallback does not certify measured geometry.
If initial measurement cannot complete, `final_measure=None` and `final_component_measures` is empty.
The result retains unchanged initial regions and the exact unavailable geometry status.
An initial measurement cap adds `WorkLimit`. Other unavailable initial geometry adds `GeometryUnavailable`.
Before any evaluated batch, the primary status is `NotRun`. All applicable facts remain in `termination_reasons`.
Both paths return zero model, iteration, sampler, and leanness counts. They start no model batch.
Invalid measurement configuration still returns an input error.

### Product samplers

Two samplers draw designs from the product of the component regions. Both report their limits in `termination`
(`BatchLimit` or `ProposalLimit`) with the attempted work and no partial sample.

- `sample_individual_feasible` fills each component separately by rejection sampling and combines the local rows
  into designs. Component SSO uses it by default. `sample_individual_feasible_with` adds `IndividualSamplingOptions`:
  `sample_design_space` (propose in the component domains instead of the sampling boxes),
  `maximum_evaluations_per_component` (a cap on the membership rows of one component, in addition to the total cap),
  and `require_complete_component_partition` (false accepts a partial layout). Its `base_sampler` argument replaces
  the uniform proposals of each component; the sampler output must lie in the proposal box.
- `sample_all_feasible` draws complete designs in the assembled proposal box and keeps a design only when every
  component region accepts it. One proposed design costs one membership test per component. The accepted designs are
  joint uniform draws in the product, so the sampler serves as an independent validation sampler. Its acceptance rate
  is the product of the component rates, so it needs more proposals than the independent sampler.
  It refuses a dynamic component region without the `rejection_sampling` capability, because it uses uniform proposals.
  `RegionSamplingOptions::maximum_refill_batch_size` caps each refill. `sample_all_feasible_with` adds `JointSamplingOptions`
  (`sample_design_space`) and a `base_sampler`. A closure around it can replace the component SSO sampler through
  `ComponentSsoCallbacks::sampler`.

## Defining workflow

The main loop remains explicit in `src/components.rs`:

1. Check whether the complete next evaluator batch fits its row budget.
2. Grow each region during exploration. Consolidation uses the accepted regions directly.
3. Measure the pre-trim regions under the explicit geometry and measure policies.
4. Independently rejection-sample feasible local component rows.
5. Combine local rows into complete design vectors using the layout.
6. Evaluate the complete designs and validate one deficit row per design.
7. Derive performance, physical-feasibility, acceptable, and useful labels.
8. Roll back unsuitable samples that contain no jointly acceptable/useful evidence.
9. Combine evaluated evidence with configured reused, shape, and padding rows.
10. Trim rejected rows with concrete component-local geometry.
11. Apply configured leanness, record diagnostics, and invoke the progress callback.
12. Apply configured final leanness using the latest available evidence.

The requirement-space policy reuses the box workflow's `RequirementSpace` definitions.
Nonpositive deficits satisfy requirements. Signed infinity keeps the core evaluation contract.
Scores order trimming. They do not override Boolean requirement labels.

## Component trimming

`trim_components` uses finite full-design samples, aligned acceptable/useful labels, and performance scores.
Each rejected full-design row can be excluded by changing any one component.
The source phase policy skips this operation when consolidation already meets its configured sampled purity.
The algorithm tries the configured cut directions for every component.
Each trial uses all current members of that component as fit evidence.
Rows excluded by another component still constrain their own component's geometry.

The default ranking preserves full-product viable rows first.
It next prefers global exclusion removal, then component-local removal and retention counts.
It matches the source Python component ranking.
`ComponentCutRanking::ViableThenMeasure` instead ranks measure after viable retention.
This explicit alternative costs more geometry work and can select different cuts.
It does not reduce the number of configured directions or passes.

Every trial checks actual post-fit membership.
This matters because box and hull refits can retain points removed by the original proposal mask.
Selected planar/corner cuts retain their concrete half-space/strict-orthant definitions.

Default `Full` passes examine both score orders without a protected anchor.
They also examine both orders with every initially viable row preferred as an anchor.
A preserving offer outranks an offer that loses that anchor. If none preserves it, a viable offer can still win.
Explicit protected rows supplied to strategy interfaces remain mandatory.
This remains a greedy search within each pass. It is not global optimization over every possible cut sequence.
Complete passes rank by viable retention, then residual exclusions, then nonexcluded retention.
Exact ties retain the earlier proposal, component, or pass.

`Single` omits protected-anchor passes.
`Reduced` skips anchors covered by the best order result for the current anchor.
Those explicit choices cost less work and can return different geometry.
The default remains the complete configured anchor search.
Corner orientation and plane-reference restrictions remain separate explicit choices.

`residual_exclusions` counts rejected sampled designs still inside the selected product.
Inclusive boundaries and unavailable separating directions can leave residual exclusions.
`search_complete` describes the configured search. It does not claim that all exclusions were removed.
A dropped proposal makes it false, because a skipped proposal gives no completion certificate.

### Worker threads

Two opt-in controls run native work of one target on scoped threads. Both default to `WorkerCount::ONE`, the
serial loop. Regions, memberships, counts, statuses, and records are the same for every worker count; only elapsed
times change. The threads never run a callback, a dynamic provider, or a ranker.

- `trimming.planar.workers` builds the planar proposals of one target, one normal per work item. It serves boxes,
  hulls, and planar regions in trimming and in leanness. A target below `PARALLEL_PLANAR_WORK` stays serial.
- `trimming.workers` runs the hull trials of one target: the refit of each distinct proposal mask and the
  membership of the current rows. It applies to convex hulls without a custom cut ranker and without
  `fast_trial_membership`. The serial loop then counts, ranks, and selects the trials in proposal order. A trial
  that the loop does not reach, because it stops at an earlier error, adds no count. Leanness runs its hull
  updates of one target the same way.

Measured (release build, a shared 12-thread computer, medians of 3 runs, two runs each): two three-dimensional hull
components, one Single trim of 100 rows, 1.4 to 1.8 s with one worker and 0.45 s with four; of 300 rows, 36 to 44 s
and 7.4 to 10 s. Five three-dimensional planar components with 300 evaluated and 1000 padding rows (Single passes),
one trim, 2.1 s with one planar worker, 1.0 s with four, and 0.9 s with eight; with 3000 padding rows, 8.5 s, 2.8 s,
and 2.4 s. The proposals took 84 to 92 percent of these trims with one worker.

## Padding, shape evidence, and reuse

Padding supports geometric construction without model calls. `use_padding` defaults to true.
The component sampler keeps rejected local rows and fills missing component coordinates uniformly.
Each combined rejection-padding row has at least one rejected local component.
Local filler rows count against the sampler's proposal cap.
`maximum_padding` defaults to `None`, which retains every available rejection row within that cap.
`minimum_padding` defaults to zero. A positive minimum adds uniform full-design rows when needed.
These supplements can lie inside the region product. Their fixed labels remain construction preferences.
Optional `minimum_padding_schedule` and `maximum_padding_schedule` override the fixed counts.
`ComponentCountSchedule::Values` repeats its last entry. `Fixed` uses one value throughout.
Schedule indices restart at zero for each phase. Validation checks every distinct scheduled padding pair.

Shape rows extend retained local boundary evidence into full designs.
`sample_component_shapes` provides two explicit policies:

- `Simple` combines local shape rows and uniformly fills missing component coordinates.
- `Advanced` samples feasible full-design complements for each component's local shape block.

The policies process geometrically inside and outside shape evidence separately.
Only retained shape rows inside the current sampling boxes participate.
`Simple` can place fillers outside another component's geometry.
`Advanced` can require more rejection work, but preserves feasible complement coordinates.
Its per-call work limits return incomplete output when complements cannot be filled.
Exploration defaults to `Advanced`. Consolidation defaults to `Simple`.
Set the phase's shape option to `None` to disable it explicitly.

The source workflow assigns auxiliary rows fixed labels. The native workflow uses these same labels:

| Row source | Acceptable | Useful | Score |
| --- | --- | --- | --- |
| Shape | true | phase option, default false | 0 |
| Padding | true | false | -1 |

These labels describe geometric preferences. They do not claim evaluated model feasibility.
Both row types have `ComponentTrimData::is_auxiliary = true`.
Optional useful shape rows can guide intermediate trimming anchors. They never protect leanness cuts.

`reuse_previous_samples` defaults to false.
When enabled, consolidation accumulates earlier evaluated rows, labels, and scores for later trimming.
It does not reuse exploration rows, shape rows, or padding rows.
It does not call the evaluator again for reused rows.
The caller must keep the evaluator's meaning unchanged throughout the run.
Without a cap, the reused rows grow by one batch per consolidation iteration, and so does the cost of each trim.
`maximum_reused_samples = Some(k)` keeps only the newest `k` reused rows before each append. The default `None` keeps all.
A cap gives each cut less evidence, so regions, record counts, and the final status can differ from an uncapped run.

## Leanness

Leanness removes sampled non-useful designs without losing protected evaluated evidence.
`make_components_lean` accepts regions, a layout, aligned `ComponentTrimData`, and trimming controls.
It returns concrete regions, final membership, work counts, completion status, and optional cut diagnostics.
Its measure is `None` when the requested measure cannot be obtained.

Protected rows are evaluated, acceptable, useful, and initially inside the complete region product.
Removal targets are evaluated non-useful rows. Auxiliary rows are neither protected nor targeted.
The algorithm visits targets by stable increasing score order.
For each component, it tests every configured cut against all protected rows.
It tries the union of safe cuts, then checks actual post-fit geometry.
An unavailable or unsafe union falls back to the first safe individual cut.
Boxes and hulls refit from retained labels. Planar and corner regions retain the defining cuts.
Boundary equality can prevent a target's removal. Residual targets remain explicit in the result.

`apply_leanness` reuses `LeannessPolicy` and defaults to `Always`.
`Always` applies it after accepted batches with available geometry and at the end.
It also applies after a pure consolidation batch that skips ordinary trimming.
`EndOnly` applies it only at the end. `Never` disables it.
Final leanness uses the latest available evidence after any stop reason.
A pure consolidation sample supplies final evidence even when intermediate trimming is unnecessary.
Unavailable iteration leanness retains the last accepted product, records incomplete search, and permits later iterations.
Unavailable final leanness retains that product and adds its work or geometry stopping fact.
The protected-row guarantee concerns finite evaluated evidence. It does not certify unsampled designs.

## Growth and stopping

Exploration uses region-specific native growth.
The initial rate defaults to 0.1 domain widths.
The initial adaptive rate is clipped to the configured rate bounds before the first growth.
Each exploration outcome updates the next rate from its current purity and measured growth.
A rollback reduces the rate first by `min(0.5, minimum_growth_factor)`.
A zero minimum factor uses 0.5 for this rollback reduction.
This reduction precedes the full-purity bypass and applies even at purity one.
Without rollback, full purity keeps the rate when `do_not_adapt_on_full_purity` is true.
Unavailable growth size or no positive measured increase skips adaptation and never calls the custom policy.
Otherwise purity, the selected factor, and the next rate are clipped in that order.
Default purity bounds are [0.001, 0.999]. Default factor bounds are [0.2, 1.5].
Default adaptive rate bounds are [0, 0.2].
The default target purity is 0.7. Adaptive exploration resets below purity 0.15.
Iteration diagnostics identify the update through `GrowthRateUpdate` and the optional rollback rate.

`growth_adaptation` reuses the tested `GrowthAdaptation` choices: `Volume`, `VolumeConservative`, and `Linear`.
The default is `Volume`. It estimates acceptable added volume by treating prior geometry as acceptable.
For grown measure G, prior measure P, and clipped purity p, the added acceptable fraction is
`max(G*p - P, 0) / (G - P)`.
No measured increase skips the policy and retains the current rate.
This volume response is a sampled heuristic, not a continuous-feasibility guarantee.

Exploration and consolidation default to 20 iterations each.
`number_samples` defaults to 100. Optional `sample_schedule` overrides that count.
In a batch table, a `number_samples` vector such as `[2 4]` sets `sample_schedule`, and a scalar clears it (see `batch.md`).
`exploration_samples` and `consolidation_samples` override the common schedule within their phases.
All sample schedules are nonempty and positive. They repeat their final entry.
Phase iteration limits are optional. `phase_iterations()` resolves them before the run.
Two explicit counts take precedence over `maximum_iterations`.
Otherwise `maximum_iterations`, default 40, allocates the missing counts.
With neither count explicit, split that total into exploration and consolidation.
With one count explicit, subtract it from the total with saturation to zero.
Evaluation budgets never allocate phase counts or change their schedules.
Two explicit zero counts return `NotRun`. An unfunded first batch also reports `NotRun` before its cap fact.

Independent phase row caps supplement the whole-run evaluator-row cap.
Only newly evaluated rows consume these caps. A complete batch must fit before it starts.
An unfundable phase batch ends that phase. A later phase can still run a smaller scheduled batch.

Both `fixed_exploration_iterations` and `fixed_consolidation_iterations` default to true.
These flags disable sampled early stopping. They do not disable budgets or unavailable-geometry stops.
A suitable consolidation sample at `consolidation_purity` skips ordinary trimming, shapes, and padding.
Its evaluated rows still participate in reuse, iteration leanness, final leanness, and the final witness check.
This skip applies even in fixed-iteration mode. Its default threshold is 1.
Final leanness still uses that sample's evaluated evidence.
With `fixed_consolidation_iterations=false`, the same purity check ends consolidation early.

With `fixed_exploration_iterations=false`, exploration requires a complete trim, purity at least 0.95,
and complete per-component change at most `exploration_geometry_tolerance`, default 0.01.
Exploration convergence advances into consolidation. It does not skip that phase.
`component_geometry_change` compares boxes by exact maximum normalized endpoint displacement.
It reuses core `box_relative_change` to preserve nonzero displacement or report unavailable arithmetic.
Normalization underflow cannot turn distinct boxes into complete zero-change evidence.
Convex hull and planar comparisons use symmetric L-infinity Hausdorff distance of nominal bounded geometry.
L-infinity distance is the largest absolute coordinate difference.
Hausdorff distance is the largest nearest-set distance in either direction.
Each source vertex requires a native linear program against the target's complete half-space system.
The program minimizes a distance bound with one target coordinate per dimension and one distance variable.
Complete solver optimality is required under the feasibility/optimality tolerance `geometry_work.linear_program_tolerance` (default `1e-9`).
Planar comparisons preserve exact rational defining equations through boundary reconstruction.
If binary64 coefficient conversion changes a plane, a complete finite-vertex certificate checks its geometric effect.
Every paired coordinate must stay within `1e-9 / 16`; failed pairing or changed emptiness leaves comparison unavailable.
This prevents nearly opposing planes from amplifying a lost offset into false complete zero-change evidence.
The per-region cell cap includes both nominal and projected-model reconstruction when needed.
The method checks this total before reconstruction and retains every completed intersection count.
An insufficient cap returns `WorkLimit`. Unreliable model conversion returns `ArithmeticUnavailable`.
Both statuses keep `change=None` and cannot satisfy the convergence gate.
The model allowance cannot certify exact equality. Zero distance also requires exact nominal containment in both directions.
Exact source vertices survive binary64 projection for this proof. A lost positive separation remains unavailable, however small.
Thus zero-tolerance convergence requires actual nominal equality, not merely identical projected solver models.
Solver `numerical_tolerance` reports feasibility and optimality settings. It is not an exact-equality or containment certificate.
`geometry_is_subset` now requires exact nominal containment for true results.
Tolerant solver containment without that proof returns `ArithmeticUnavailable`; clearly separated proposals remain false.
Proposal-box sizing does not establish observed region measure or geometry equality. Equal volume does not establish equal geometry.
Empty convex sets use the source convention: zero for two empty sets and one when only one is empty.
`metric` identifies this finite empty-set convention separately from Hausdorff distance.

Corner regions compare canonical exposed coordinate faces after twelve-decimal normalized rounding.
The reconstruction includes isolated faces, edges, and points, even when every open cell is removed.
Symbolic interval endpoint tests avoid incorrect membership from rounded or unavailable midpoints.
The face comparison matches the source representation surrogate. It does not explicitly compare face connectivity.
`metric` distinguishes this surrogate from convex Hausdorff distance.

`component_geometry_change_with_policy` accepts the scoped `GeometryWorkPolicy` directly.
The run uses `trimming.geometry_work` for reconstruction, solve-count, and simplex-pivot limits.
Incomplete or unreliable comparisons retain `change=None` and their exact availability status.
`MembershipTolerance` reports positive membership tolerance that cannot be certified from nominal boundary geometry.
They cannot certify convergence. An optional comparison limit does not discard otherwise accepted iteration geometry.
The complete comparison paths use no random sampling or volume-equality proxy.

Every sampled stop remains finite evidence. It does not prove feasibility over the continuous product.
Work limits and unavailable geometry retain accepted geometry. Incomplete trimming can retain safe partial progress and continue.
A trimmed or leaner region without an available measure keeps the last accepted regions, and the run continues with an incomplete trim.
With `Always`, the built-in trimmer, and `retain_trimming = false`, leanness replaces the trimmed regions, so the run
measures the lean regions first. It measures the trimmed regions only when the lean regions have no available measure.
This saves the largest estimate of the iteration, because the trim evidence holds the shape and padding rows.
The accepted regions, measures, and statuses stay those of measuring first, except in one case: when only the trimmed
regions exceed a measure cap or lack a measure, the measurable lean regions are now accepted. A retained trim record
keeps its measure, so `retain_trimming = true` measures the trimmed regions first, as before.
In consolidation, exact native measures of the accepted regions also serve as `measures_before`, because a new exact
estimate of the same regions is equal. Monte Carlo and dynamic measures are requested again.
Component `i` (zero-based) estimates its Monte Carlo measure with the seed `trimming.measure.seed + i` (wrapping
addition), also inside the trimming search, and restarts that generator for every estimate. So different components
use independent draws, and all estimates of one component use the same draws (common random numbers). The product of
independent unbiased component estimates is unbiased; one shared seed would correlate the estimates and bias the
product. `MeasureEstimate::seed` records the seed, so `estimate_measure` with it reproduces an estimate. Two runs whose
measure seeds differ by less than the number of components share some component seeds. DesignOptPy uses the same rule.
Native seeds do not reproduce NumPy samples.
An interrupted model batch is never started when it exceeds the whole-batch row budget.

The default sampler limit is 1000 batches per component and no proposal cap, as in DesignOptPy.
Each component counts its own batches. One batch holds the requested row count, so the limit does not depend on the size of the region inside its box.
An exhausted limit stops the run with `work-limit`, charges the attempted work, keeps the last accepted regions, and runs final leanness, as Python does. This is the expected end for an empty region.
An explicit `maximum_evaluations` also applies. Each advanced shape-completion call uses the same limits and disables padding.
Configured minimum-padding supplements add their finite full-design row count separately.
The measure policy and exact geometry policy carry their own explicit limits.
The workflow never substitutes a cheaper search when a limit is reached.
Invalid inputs return errors. Ordinary work limits return a typed termination reason.

## Optional retained diagnostics

- `retain_iterations` keeps iteration metrics and stage durations.
- `retain_samples` keeps evaluated full-design arrays.
- `retain_evaluations` keeps deficits, labels, and scores.
- `save_evaluation_metadata` (also `retain_evaluations`) keeps the evaluator metadata of each batch in `evaluation_metadata`.
- `retain_regions` keeps independent pre-trim and accepted post-trim geometry copies.
- `retain_trimming` keeps complete trimming outcomes in iteration records.
- `trimming.retain_diagnostics` keeps selected-cut histories.
- `retain_padding_samples` keeps generated full-design padding arrays.
- `retain_shape_samples` keeps constructed full-design shape arrays.
- `retain_trimming_samples` keeps evaluated and auxiliary trimming arrays with aligned labels.

Disabled optional data uses `None`.
Summary trim status, completion, residual count, pass count, and candidate count remain in retained metrics.
Work counters remain valid when history retention is disabled.
Retained metrics include generated/used padding counts, shape counts, reused counts, and leanness work.
`phase_converged` records the active phase decision. `geometry_evidence` keeps each requested comparison and its availability.
Stage times use the `IterationTimings` of box records, with the DesignOptPy stage names. The stages do not overlap.
`grow` includes the measurement of the grown regions. In consolidation, the pre-trim measure counts in `measure`.
`shape` builds the boundary-shape rows, and `prepare` assembles the reused, shape, and padding rows of the trim.
`trimming_order` builds the removal orders, and `trim` runs the search.
`measure` holds the measures of the trimmed and the lean regions outside the search. A trim measures its selected
regions inside `trim` when `retain_trimming` keeps the trim, when leanness does not follow every trim, or with a custom trimmer.
`leanness` excludes the measure of the lean regions. `convergence` times the geometry comparison and the purity test.
A stage that did not run is `None`: a rolled-back exploration batch has no `measure`, because `grow` holds its measure,
and no trimming, leanness, or convergence stage; `shape` is `None` when the phase has no shape policy.
Comparison records retain actual linear-program calls, simplex pivots, and reconstruction work.
Result-level `geometry_linear_programs`, `geometry_linear_program_iterations`, and `geometry_cells` remain available without stored iteration history.
Complete leanness results follow `retain_trimming`; final completion remains in `final_leanness_status`.
Optional diagnostic-measure failures produce unavailable diagnostic values rather than false zero values.

## Mutable strategy hooks

`optimize_components_with_callbacks` accepts `ComponentSsoCallbacks`.
The ordinary and seeded entry points retain their built-in behavior.
Callbacks borrow mutable caller-owned state. They do not require universal thread safety.

- `sampler` supplies full-design candidate rows and explicit proposal/batch counts.
- `padding_sampler` supplies requested fresh rows from the combined proposal box.
- `shape_sampler` supplies unevaluated boundary rows inside that proposal box, without padding.
- `growth_adaptation` supplies a source-style multiplier after purity clipping.
- `scorers` supply independent good/bad ranking functions for performance and physical deficits.
- `ordering` supplies complete local exclusion permutations for trimming.
- `leanness_ordering` supplies one local permutation for leanness. The default is ascending scores.
- `geometry_change` replaces the exploration comparison with one finite nonnegative value for the whole product.
- `trimming` supplies an independent whole trimmer and cut, component, or pass rankings.
- `progress` observes completed iterations independently of retained history.

The run also writes progress records through the `log` facade, with the target `designopt_sso::components`.
The crate installs no logger, so the application selects the records with its backend (see "Progress records" in `README.md`).
`PHASE` is `exploration` or `consolidation`, and `N` is the one-based iteration of the phase:

- `Debug`, after the batch is labeled: `component SSO PHASE iteration N counts: samples=S padding=D good=G physically_feasible=F acceptable=A useful=U joint=J`.
  `D` counts the padding rows of the iteration after the minimum-padding supplement and the maximum cap.
- `Warn`, when a candidate sampler or the shape completion stops at its proposal or batch cap during the iteration:
  `component SSO PHASE iteration N stopped at a sampling limit: candidate-region sampling limit reached before filling the sample`.
  A cap check that stops the run before it draws a batch or a padding supplement writes no record.
- `Warn`, when the batch rolls back (exploration) or is invalid (consolidation):
  `component SSO PHASE iteration N kept the prior regions because the sample was unsuitable for trimming`.
  When the growth policy reduced the rate, the text ends with `; the growth rate is reduced to RATE`.
- `Info`, after the iteration record is complete: `component SSO PHASE iteration N: purity=P measure=M`.
  `M` is the product of the component measures that the run keeps after the iteration (`measures_after`).
  It is `unavailable` when a kept component measure is unavailable or the product cannot be represented.
- `Warn`, once at the end, when the run stops with `NoValidSample` and no iteration had an acceptable row:
  `component SSO found no acceptable sampled design in any iteration; check that the initial design satisfies the requirements`.

A stop because a component geometry is unavailable during growth or measurement writes no record.
The run reports it through its termination reason and geometry status. Floating-point values use `%.6g` (`designopt_core::format_general`).
The records change no search decision, count, result, or seeded draw, and they do not depend on `retain_iterations`.

The candidate sampler receives every applicable proposal, batch, and padding cap.
The coordinator first checks the minimum requested local membership work.
This precheck applies to custom samplers and shape-complement wrappers.
Returned arrays must be finite and row-aligned. Complete results must contain the exact requested count.
The coordinator checks actual component membership before invoking the evaluator.
Padding must lie inside the combined proposal box. Invalid output returns an input error.
Work-limited partial sampling stops with counted work and preserves the accepted region product.

`ComponentShapeControls::sample_complements` exposes the selected checked candidate sampler to custom shape strategies.
The built-in Advanced strategy also uses that sampler.
Its proposal cap applies across all component blocks. Its batch cap applies per component in each block.
Advanced boundary evidence uses unique local rows across inside and outside labels.
Simple keeps separate inside/outside groups, as the source does.
Fresh padding fills share the current proposal cap. An insufficient cap prevents the fill before generation.

`performance_scoring` and its optional positive weights select the built-in scoring rule.
Mutable performance scoring callbacks can replace that rule. Original deficit signs still determine every satisfaction label.
Physical rows get only labels from their deficit signs and no score.
The options therefore hold no physical scoring policy and no physical weights, and `ComponentSsoCallbacks.scorers` is a `PerformanceScorers`.
Custom growth multipliers must be finite and nonnegative. Configured multiplier and rate bounds still apply.
The full-purity bypass remains explicit and does not call the custom multiplier.

`trim_components_with_ordering`, `make_components_lean_with_ordering`,
`sample_component_shapes_with_sampler`, and `adapt_component_growth_with` expose the same checks separately.
Leanness uses the first complete returned order. Empty custom orders request no removal.

### Component trimming and ranking choices

`ComponentSsoCallbacks.trimming` accepts `component_strategies::ComponentTrimmingStrategies`.
The separate `trim_components_with_strategies` entry point accepts prepared rows without evaluating a design model.
The ordinary dispatcher keeps its existing path when no trimming strategy or strategy cap is configured.
See [COMPONENT_STRATEGIES.md](COMPONENT_STRATEGIES.md) for callback types, lazy measures, and examples.

Cut, component, and complete-pass rankers make separate choices inside the native greedy search.
Each ranker returns a nonempty finite vector. Larger vectors win lexicographically; exact ties keep the earlier choice.
Changing ranking can select different geometry. It does not make the greedy search globally optimal.
The default count rankings request no trial measures.
Diagnostic measure access builds and measures the concrete trial on first use, then reuses that observation.
The cache belongs to one proposal or pass. It never crosses changed geometry or callback invocations.
Without custom rankers and dynamic regions, the built-in `ViableThenMeasure` ranking shares the pass geometry and the
peer-component measures among the proposals of one target step, because the pass state does not change within the step.
Selection applies an actual final update and validates it. An available trial cannot replace an unavailable final update.
Pass rankers can inspect read-only `ComponentPassDiagnostic.regions` and `cuts`.
Each `ComponentPassCut` retains the actual selected `RegionCut`, component, target row, and optional anchor.
These fields remain available with detailed diagnostics disabled. Reading them performs no eager geometry or measure query.

A whole trimmer receives the original prepared evidence, checked controls, and the run generator.
`ComponentTrimmingControls.options()` borrows the immutable original configuration.
The backing field is private. Changing a local clone cannot change the built-in search.
Its output supplies geometry and separate optional external work. It cannot replace authoritative labels or membership counts.
The coordinator checks declared domains, nominal whole-set containment, protected rows, and retained viable evidence.
It reclassifies the original rows without calling the design model.
Unknown external work remains `None`; it is not zero observed work.
A configured pass cap requires the matching work report.

`CompletionUnavailable` marks validated geometry without a complete external-search certificate.
The workflow can retain that validated progress. It cannot use the result as a complete trimming search for convergence.
External `search_complete=None` remains unknown; `Some(false)` remains explicitly incomplete.
Unavailable mandatory geometry preserves the previously accepted region product.
Callback failures keep their original shared error variant and message.

The result retains every `trimming_strategy_work` record independently of iteration history.
Each completed iteration also retains its optional strategy record.
Native observed work and optional opaque/provider work remain separate. These counts are metadata and stop nothing.
Qualified component measures are reused only for the unchanged returned geometry.

## Dynamic region workflows

`initialize_component_regions_with_factories` accepts one shared factory or one factory per component.
Each factory receives the local declared bounds and returns its configured region.
The initializer calls that region's own `initialize_from_box` method. It does not replace custom geometry by an envelope.
Built-in initialization preserves configuration and clears old cuts and evidence.

Dynamic providers must advertise initialization, growth, trimming, comparison, containment, and total-measure support.
They also need a default sampling capability or a supplied candidate sampler.
The coordinator checks these requirements before evaluator work.
Query-only analytical regions therefore fail component preflight explicitly.

Custom proposals keep their opaque provider descriptions and source snapshot identities.
Ranking executes separate `trial=true` operations. Selection executes a fresh `trial=false` operation.
The updated provider must certify containment in the source region. Finite sample agreement cannot supply that proof.
Unavailable final geometry cannot reuse an available trial as its accepted result.
Other component choices remain eligible, with incomplete search evidence preserved.
Leanness has no `trial=true` step. It applies each proposal with `trial=false`, because its safety decision needs final membership, and it reuses that update for the first safe proposal.
It also applies combined final descriptions and validates actual protected-row membership.

Provider comparisons retain their declared metric names and optional numerical tolerances.
They never claim a native convex Hausdorff metric without that calculation.
`native_work_applicable=false` marks native counters as inapplicable to the provider's opaque work.
Result-level `provider_geometry_work` keeps every custom comparison's reported work, including unknown observations.
This evidence remains available when iteration history is disabled.
Callback and detached-clone failures propagate as evaluator errors. They do not become ordinary geometric convergence.

See the region crate's `DYNAMIC_REGIONS.md` for frozen snapshots, score providers, and explicit registry restoration.

## Scope and limits

Finite sample evidence does not certify every continuous design or every unsampled component combination.
Anchor searches can be expensive. A pass cap is available and reports an incomplete search honestly.
An unavailable proposal is dropped, and the search continues. The regions stay valid, so iteration leanness still runs.
A dropped proposal or a geometry work limit makes the search incomplete, blocks convergence, and appears in the run status.
A rejected rank-deficient hull trial is not a dropped proposal. It keeps the search complete.
General-dimensional hull and planar arithmetic can be unavailable for nearly degenerate evidence.
Planar and corner regions use explicit membership envelopes.
Custom whole-trimmer and independent cut/component/pass rankings use the checked strategy dispatcher.
Convex distance uses nominal inequalities and numerical solver certificates. Nearly singular reconstruction remains explicitly unavailable.
It does not claim full Python component-workflow parity.

Focused integration tests include `component_phase_planning`, `component_geometry_convergence`,
`component_callbacks`, `component_dynamic_workflow`, `component_strategy_choices`,
and the existing component workflow and result-signal fixtures.

## Result decisions and validation

`termination_reasons` lists every applicable fact in priority order. Its first entry is `termination_reason`.
The order is not-run, no-valid-sample, consolidation-complete, exploration-converged, work or geometry facts, then row caps.
Total caps precede consolidation caps. Exploration caps apply to exploration-only result decisions.
Iteration-limit is the fallback when no other fact applies.
The native progress callback adds the explicit `Stopped` decision when it requests termination.
Sampled pure consolidation reports consolidation-complete even when fixed iterations continue.
After final leanness, the final product must contain an acceptable, useful, non-auxiliary evaluated witness.
`has_useful_retained_evidence` records that check independently of retained history.
Missing witnesses add no-valid-sample. These decisions do not certify continuous feasibility.

`save_geometry_change` can retain comparisons in fixed exploration mode without enabling convergence.
`optimize_components_from_box` takes a numeric seed. It rejects flat seeds with zero effective growth when exploration is configured.
A numeric seed defines no earlier solution space, so the first accepted batch makes no geometry comparison and cannot converge.
Explicit region inputs preserve their own geometric lifecycle and bypass this numeric-only check.
Leanness and `reuse_previous_samples` receive evaluated rows only. Shape and padding rows exist only during one trim.
The first consolidation batch reuses the last accepted exploration rows when `reuse_previous_samples` is true.

Region measure sample counts are optional. `None` resolves an evidence-derived native default.
`Some(0)` is invalid. Cut regions use ten times at least one retained evidence row unless configured otherwise.
There is no 100000 default-count clamp. An explicit `maximum_membership_rows` cap remains a native admission control.
`evaluation_batch_size` caps the Monte Carlo rows of one batch and changes no estimate; `Some(0)` is invalid before any model call.
Measure refresh defaults to false, and interval confidence defaults to 0.95.
Undefined geometry keeps optional measure and uncertainty fields unavailable.
