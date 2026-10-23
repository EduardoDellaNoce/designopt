# Native solution space optimization

`designopt-sso` approximates acceptable design regions without a Python runtime.
The first workflow grows and trims an axis-aligned box.
One design occupies one matrix row. Coordinates and deficits use double precision.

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
Independent performance and physical scoring policies accept positive scalar or per-requirement weights.
Ranking policies do not change deficit-derived satisfaction labels.
`BoxSsoCallbacks.scorers` also accepts mutable good and bad scoring functions for each deficit group.
The core prepares inactive entries and violations before invoking these functions.
Explicit rejection bypasses custom scoring. Finite custom scores can have either sign.
`label_evaluation_with_callbacks` exposes the same behavior outside a run.
An optional `ordering` callback returns complete local permutations of selected exclusions.
The workflow checks each permutation before trimming or leanness.
Without a callback, leanness uses ascending scores. Multiple custom orders interleave by selected row.
`optimize_box_with_work` accepts a contextual evaluator and an explicit `ModelWorkContext`.
Composite evaluators charge actual leaf rows against every applicable cap before invoking a model.
An exhausted cap returns `WorkLimit`, the prior box, actual leaf counts, and available partial evidence.
Logical completed rows and attempted evaluation batches remain separate from leaf work.
Progress receives every completed iteration, including when `retain_history` is false.
A progress callback returns true to request a normal `Stopped` result.
The seeded entry point records the ChaCha8 algorithm and initial seed.
Equal native seeds do not reproduce NumPy samples.

## Algorithm and evidence

1. During exploration, move each face outward by the growth rate times its domain side length.
2. Sample the resulting box uniformly and evaluate all requested rows.
3. Score deficits and construct acceptance and usefulness labels.
4. Retain prior geometry when the sample cannot support a valid trim.
5. Trim rejected rows while protecting jointly acceptable and useful evidence when possible.
6. Adapt exploration growth from prior purity and estimated accepted added volume.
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

Sampled purity is the acceptable fraction of evaluated rows.
It does not prove that every unsampled design inside the returned box satisfies its requirements.
An iteration or evaluation limit does not imply convergence.
Incomplete trimming takes precedence over a general limit through the `WorkLimit` result.
An invalid consolidation sample retains the prior box and reports `InvalidConsolidationSample`.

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

History keeps scalar metrics by default. Flags select copied samples, evaluation data, labels, and box snapshots.
Disabling history preserves counts, stopping behavior, geometry, and live progress.
`elapsed_seconds` and per-iteration timings use seconds.
The result records the final candidate, effective options, termination, evaluated rows, batches, and optional history.

The native [component workflow](COMPONENTS.md), [family search](family.md),
[batch studies](batch.md), and [composite evaluators](evaluation.md) extend this workflow.
Compensation selection first prefers satisfaction, then physical feasibility.
`CompensationOptions.selection_policy` defaults to `CompensationSelectionPolicy::PerformanceScore` for the remaining ranking.
`PhysicalViolationThenPerformance` instead prioritizes lower physical violation when both examined candidates are infeasible.
This explicit alternative can retain better physical progress while selecting worse performance.
It changes initial-start ranking and actual candidate selection. It does not certify feasible compensation.
Compensation diagnostics record the effective policy independently of optional retained arrays.
Compensation now defaults to native sequential quadratic programming with explicit original physical constraints.
Coordinate polling remains available through `with_optimizer` as an explicit work-versus-quality choice.
Supplied or pooled shared-core distances, explicit covariance fallbacks, mutable metrics and score callbacks,
and full-component projection into fixed A coordinates are documented in [composite evaluators](evaluation.md).
The separate `designopt-xray` crate provides native projections, sessions, exports, and an optional desktop interface.
The component [trimming strategy guide](COMPONENT_STRATEGIES.md) describes independent whole-trimmer and ranking callbacks.
Lazy measures retain per-trial observations. Mandatory postvalidation checks actual geometry and original labels.
Strategy results keep counted native work separate from optional external work and unknown search completion.
These hooks do not change the ordinary component entry points when no strategy is configured.

Each component document states its current numerical limits and remaining differences.
