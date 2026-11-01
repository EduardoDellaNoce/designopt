# Native evaluation adapters

## Native-specific work and retained evidence

PythonPort removed its implicit model-work ledger. Native Rust retains explicit `ModelWorkContext` and leaf-row admission.
Native Python, C++, and Julia bindings expose those controls and their partial-evidence diagnostics.
Logical evaluated-design caps and actual nested leaf-row caps measure different work.
The native `number_of_evaluations` field still counts actual nested leaf rows; it is not a composite invocation count.

Compensation options now use `do_not_optimize_if_initial_is_valid` and `include_invalid_in_closest`.
A valid initial design satisfies both performance and physical feasibility requirements.
The second flag permits invalid selected designs in the nearby-start store, including physically infeasible good designs.
Retired option names have no aliases.

`CompensationRetention::base_evaluations` optionally retains `base_evaluation_records_optimization` for each A-space row.
Each record holds the full design and the actual performance and physical feasibility deficit matrices.
The native record has no opaque host metadata field. Disabled retention returns `None`.
The evaluator creates a record after each completed owned verification of an optimizer proposal.
Retention adds no model evaluation. Failed verification adds no record, so this list can be shorter than `search_outputs`.
Existing solver evidence and selected-evaluation retention remain independent.

These adapters convert native model evidence into requirement deficits.
They do not call Python or another external runtime.
One design occupies one matrix row.
Coordinates and deficits use `f64`.
Finite design coordinates are required.

A nonpositive deficit satisfies its requirement.
Positive infinity rejects model evidence.
Negative infinity disables one requirement.
An empty requirement group confirms that no requirements of that type exist.
Missing retained evidence uses `None`.
Missing evaluation rows are absent from partial results.
They never become zero deficits.

## Mapping and shared conversion

Use `designopt_core::MappedDesignEvaluator` for a native response model.
The model implements `BottomUpMapping`, or is a matching mutable closure.
It returns separate performance and physical response measures.
The shared `DeficitConversionPolicy` converts these measures into signed deficits.
The solution space optimization (SSO) adapters do not implement another conversion algorithm.
Mapped evaluators and `PredictionGroup` prepare immutable owned conversion settings at construction.
Invalid settings fail before model work. Repeated batches reuse limit-based factors and effective side weights.
A shared weight overridden on both sides cannot impose an unrelated response width.
Observed batch-dependent normalization remains unsupported by these evaluators.
Trusted-row screening, skipped positive-infinity deficits, and independent response groups retain their behavior.

Wrap an ordinary evaluator in `LeafEvaluator` when using composite work accounting.
A leaf is an actual model evaluation, rather than an adapter that calls other evaluators.
Do not wrap a contextual composite as a leaf.
Pass that composite directly through `WorkEvaluator`.

```rust
use designopt_core::{
    DeficitConversionPolicy, MappedDesignEvaluator, MappingResponse,
};
use designopt_sso::model_work::{
    LeafEvaluator, ModelWorkContext, ModelWorkPolicy, WorkChannel, WorkEvaluator,
};
use ndarray::{Array2, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let mapping = |designs: ArrayView2<'_, f64>| {
    MappingResponse::new(
        designs.mapv(|x| x * x),
        Array2::zeros((designs.nrows(), 0)),
    )
};
let policy = DeficitConversionPolicy {
    upper_limit: Some(array![1.0]),
    ..DeficitConversionPolicy::default()
};
let mapped = MappedDesignEvaluator::new(
    mapping, policy, DeficitConversionPolicy::default(),
)?;
let mut leaf = LeafEvaluator::new(mapped);
let mut context = ModelWorkContext::new(ModelWorkPolicy {
    maximum_rows: Some(3),
});
let evaluation = leaf.evaluate_with_context(
    array![[0.0], [1.0], [2.0]].view(), &mut context, WorkChannel::Base,
)?;
assert_eq!(evaluation.performance_deficit(), &array![[-1.0], [0.0], [3.0]]);
assert_eq!(context.summary().base_rows, 3);
# Ok(())
# }
```

Conversion scales must not depend on the current stochastic batch.
Mapped and prediction evaluators reject observed-batch normalization.
Estimate any needed observed scales from fixed training data.
Then supply those scales as explicit normalization factors.
This keeps the same design's requirements consistent across changing batches.

## Actual model work

`ModelWorkContext` owns the counters of one enclosing operation.
Reuse that context across optimizer batches.
`with_operation` adds a nested operation with separate counters and an optional row cap.
Every actual leaf batch must satisfy every active cap.
The context checks all caps before changing any counter or invoking the leaf callback.
It rejects an oversized batch as a whole.

Every admitted row increments every enclosing operation's counters.
Logical composite rows add no counts.
Each row belongs to one channel: approximate (`Low`), detailed (`High`), or ordinary (`Base`).
Nested multi-fidelity adapters assign their own leaf channels.
An ordinary compensation base model uses `Base`.
Composite compensation base models report their actual nested channels.

Counts include admitted callbacks that fail.
Rejected batches consume no work.
Repeated deterministic cached evidence consumes no work.
Optional array retention never changes the counters.
Counters describe attempted model rows, rather than successful response conversions.
Operation scopes are removed after success, failure, and panic unwinding.

`evaluate_with_work` creates a fresh enclosing context.
It returns both `EvaluationResult` and unconditional `ModelWorkSummary`.
`EvaluationFailure::work_limit()` distinguishes ordinary work termination from model or configuration errors.
Each limit records the rejecting operation's completed work, requested batch size, cap, and nesting depth.
The innermost rejecting cap supplies this evidence.

Adapters also implement the core `DesignEvaluator` trait.
That convenience interface creates a fresh context for each call.
The core error type has no work-limit variant.
Its convenience conversion therefore returns a descriptive evaluation error.
Use `WorkEvaluator` for typed work-limit termination and partial evidence.
Use `optimize_box_with_work` to carry a persistent work context through box optimization.

## Native prediction and trust

`PredictionGroup::new` accepts a mutable native prediction callback, conversion policy, and explicit `PredictionRange`.
The callback returns response measures with one row per input design.
For a native surrogate, pass a closure that calls its prediction method.
No dependency on a specific surrogate crate is required.

`PredictionRange::TrainingBox` permits designs inside inclusive coordinate bounds.
`PredictionRange::from_training` builds those bounds from satisfying training rows.
It validates finite, aligned training designs and measures.
The returned `TrainingData` range retains design and response widths.
Every prediction must describe those same response quantities, including under explicit empty-range rejection.
`TrainingBox` remains available when callers specify a design trust box without response training metadata.
An empty satisfying subset is an error by default.
`EmptyPredictionRangePolicy::RejectAll` explicitly permits an empty trust region.
Malformed training evidence remains an error under that policy.
`PredictionRange::Unrestricted` explicitly permits extrapolation at all finite designs.

A coordinate box summarizes observed design ranges.
It does not prove prediction accuracy between observations.
An out-of-range prediction receives positive infinity in every column of its response group.
This rejection also overrides inactive requirements.
Trust screening occurs before prediction. The callback receives only trusted rows.
An all-skipped batch still calls the predictor with zero rows to determine its response width.
Diagnostics retain response measures, with positive infinity at skipped rows.
Trust masks use `None` when no applicable predictor trust range exists.
`PredictionRange::from_bounds` accepts signed infinity and reversed bounds for an empty range.
It rejects NaN, empty vectors, and unequal dimensions.
Conversion options are validated during construction before predictor execution.

`PredictionGroup::default_deficit` repeats explicitly supplied deficit values.
An empty vector declares an absent requirement group.
`FastForwardEvaluator` combines separate performance and physical prediction groups.
It acts as one ordinary mapping evaluator for model-work accounting.
Its two response-group callbacks form one model-row evaluation.

## Multi-fidelity evaluation

Multi-fidelity evaluation combines approximate and detailed models.
The approximate model evaluates every input row.
The decision callback receives the designs and complete approximate evaluation.
It returns one Boolean per row.
Selected detailed performance rows replace approximate rows without changing input order.

Any positive infinity in either approximate deficit group forces detailed replacement.
A rejected approximation provides no usable estimate.
Negative infinity alone does not trigger fallback.
Detailed and approximate deficit groups must have equal requirement widths.
An empty batch evaluates the approximate model but skips the decision and detailed model.

`PhysicalFidelityPolicy::VerifyAll` is the native default.
When physical requirements exist, the detailed model evaluates every physical row.
Unselected performance rows still keep their approximate performance deficits.
The default spends more detailed-model work to retain final detailed physical evidence.

`PhysicalFidelityPolicy::TrustLowFidelity` explicitly keeps unselected approximate physical deficits.
It matches the selective physical substitution policy of the Python adapter.
This choice can reduce detailed-model work and change physical labels.
The caller must decide whether the approximate physical evidence is sufficiently reliable.
Detailed evidence describes the configured detailed model, not a certificate about unmodeled physics.

```rust
use designopt_core::DesignEvaluation;
use designopt_sso::{evaluation::MultiFidelityEvaluator, model_work::*};
use ndarray::{Array1, Array2, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let low = LeafEvaluator::new(|x: ArrayView2<'_, f64>| {
    DesignEvaluation::new(
        Array2::from_elem((x.nrows(), 1), -1.0),
        Array2::from_elem((x.nrows(), 1), -1.0),
    )
});
let high = LeafEvaluator::new(|x: ArrayView2<'_, f64>| {
    DesignEvaluation::new(
        x.to_owned(), x.mapv(|value| value - 0.5),
    )
});
let select_none = |x: ArrayView2<'_, f64>, _: &DesignEvaluation| {
    Ok(Array1::from_elem(x.nrows(), false))
};
let mut model = MultiFidelityEvaluator::new(low, high, select_none);
let operation = evaluate_with_work(
    &mut model, array![[0.0], [1.0]].view(), ModelWorkPolicy::default(),
);
let result = operation.result?;
assert_eq!(result.performance_deficit(), &array![[-1.0], [-1.0]]);
assert_eq!(result.physical_feasibility_deficit(), &array![[-0.5], [0.5]]);
assert_eq!(operation.model_work.low_rows, 2);
assert_eq!(operation.model_work.high_rows, 2);
# Ok(())
# }
```

`ScoreThresholdDecision` provides independent inclusive score bands for both groups.
It uses shared core scoring and positive finite weights.
An absent ordinary interval disables its group.
An explicit interval `(0, 0)` selects boundary scores only.
No observed calibration errors does not establish prediction accuracy on untested designs.
The conservative no-error policy and insufficient evidence select every row.
Empirical no-error and observed-error policies require a separately supplied interval.
Conservative policies still validate intervals, weights, and nonempty requirement groups.
Disabled or conservative bands do not calculate unused aggregate scores.
`ScoreThreshold::select_with_callbacks` accepts mutable shared-core good and bad scorers.
`ScoreThresholdDecision::select_with_scorers` accepts the same `LabelScorers` used by other SSO workflows.
Explicit model rejection bypasses custom scoring.

## Controllable-variable compensation

Compensation fixes A variables and searches controllable B variables for each input row.
`CompensationSpace` partitions full-design coordinates with a Boolean mask.
True entries belong to A space.
False entries belong to B space.
Both groups must be nonempty.
Bounds can cover full space or B space only.
B-only bounds leave the A domain explicitly unavailable.
Equal B bounds fix a controllable coordinate.
`a_lower()` and `a_upper()` return the available A bounds, or `None` for B-only bounds.
The A part of a full initial vector remains available through `a_space_initial_design()`.
`CompensationOptions.component_index` accepts full-coordinate component groups.
`a_space_component_index()` projects them into A coordinates and drops emptied B-only groups.
Each supplied group must be nonempty, contain unique indices, and remain inside the full design width.

The default input contains A coordinates only.
Full-design input requires `accept_full_space_samples=true`.
Full input can supply paired current B starts.
Full-space bounds are checked before any model work.
Every trial preserves the current A values and checks finite, inclusive B bounds.

For each A row, the adapter uses these visible steps:

1. Construct enabled nearby, current, given, additional, and center B starts, in that order.
2. Remove identical deterministic starts. Retain repeated starts when noisy repeats are enabled.
3. Evaluate starts at the current A design. Reusing another A row's old deficits is forbidden.
4. Apply the configured initial satisfying shortcut, or rank all evaluated starts.
5. Run at most `maximum_optimizations` ranked starts. `None` permits every ranked start.
6. Verify every returned B proposal using owned actual-model evidence.
7. Select the best examined actual candidate using the configured `selection_policy`.
8. Return selected deficits in original input order.

The selected candidate can come from an initial start or an intermediate solver trial.
Both selection policies rank satisfaction first and physical feasibility second.
`CompensationSelectionPolicy::PerformanceScore` is the default.
It then prefers lower performance scores, including when both candidates are physically infeasible.
This preserves the original compensation selection contract.

`CompensationSelectionPolicy::PhysicalViolationThenPerformance` is an explicit alternative.
When both candidates are physically infeasible, it prefers lower physical violation scores before performance scores.
For example, performance scores -10 and 2 can accompany physical violation scores 5 and 1.
The default selects the first witness. Physical-violation priority selects the second witness.
Both witnesses remain physically infeasible.
The alternative can improve retained physical progress while selecting worse performance.
It does not prove that feasible compensation exists.

Set `CompensationOptions.selection_policy` to choose this tradeoff.
Initial-start ranking, the best-examined tracker, and final actual evidence use the same policy.
The scalar `CompensationDiagnostics.selection_policy` records the effective choice even without retained arrays.
The initial satisfying shortcut still stops at the first satisfying witness when enabled.
Custom optimizer proposals still require owned model evidence.
Noisy final verification returns fresh deficits at the selected design, even when those deficits become worse.

Positive infinity in either group rejects compensation evidence.
Satisfaction depends on deficit signs, independently from ranking scores.
A returned violation means the search did not find satisfying compensation.
It does not prove that compensation is impossible.

### Native search policy and quality

`CompensationEvaluator::new` uses `SequentialCompensationOptimizer` by default.
It calls the native point solver's sequential quadratic programming method.
The method minimizes the configured performance score with explicit physical inequality constraints.
This matches the Python default's constrained algorithm family, rather than reproducing SciPy's numerical trajectory.

`SequentialCompensationOptimizer::new` accepts the point crate's complete `SequentialOptions`.
Default controls permit 100 iterations, bounded numerical derivatives, quadratic model solves, and physical first-order checks.
The native constrained solver requires finite representable B-bound widths.
Use the explicit coordinate strategy or rescale B coordinates when finite endpoints have an overflowing difference.
Original physical deficits retain their signs and signed infinity signals.
Positive physical weights scale constraints.
An additional unweighted rejection inequality excludes model failures in either response group.
No finite objective placeholder can make rejected physical evidence feasible.

Objective and constraint queries share the latest exact deterministic candidate.
This adapter cache is disabled for noisy repeats.
Every actual leaf still passes through the enclosing `ModelWorkContext` before invocation.
Native scalar and residual callback counts remain separate from actual leaf-row counts.
The adapter captures rich callback failures locally and returns them after any native solver result.
Work exhaustion therefore remains a typed stop with partial evidence, even if a solver catches a callback error.

With `retention.searches`, each completed proposal has optional `solver_evidence`.
It records actual native status, convergence, physical feasibility, callback counts, stationarity, and complementarity.
`status` retains the qualified result status. `solver_status` retains the original algorithm termination before final qualification.
Physical feasibility uses `Option<bool>`. `None` means required evidence was unavailable, rather than a negative physical verdict.
Only `Some(true)` supplies a positive feasibility certificate. `final_checked` retains its native observation state.
It also retains native solver duration and effective control values.
Native callback verification can reuse deterministic leaf evidence.
These solver signals do not replace the enclosing compensation adapter's actual selected deficits.
`last_result()` exposes the latest full native point result, including its optional history.
`None` means no native solve completed or fixed coordinates skipped it.

Coordinate polling remains an explicit alternative:
pass `CoordinateCompensationOptimizer` to `CompensationEvaluator::with_optimizer`.
It performs bounded derivative-free coordinate polling.
It searches normalized B coordinates, preserving fixed coordinates and extreme finite bound midpoints.
Each sweep polls both directions of every free coordinate from the incumbent.
The search prefers satisfaction, then physical feasibility.
Among infeasible candidates, it reduces physical violation before performance score.
This native search behavior remains fixed under either final selection policy.
The default final selection can therefore retain a different infeasible witness from the native search incumbent.
After a sweep without improvement, it contracts the step fraction.

Coordinate defaults use an initial fraction of 0.25, contraction of 0.5, and tolerance of 1e-6.
They permit 200 sweeps per start and stop a start when both requirement groups are satisfied.
Every setting is exposed in `CompensationSearchOptions` and retained in scalar call diagnostics.
The concrete optimizer type is also retained.

This explicit alternative differs from the default native and Python constrained solvers.
It can change compensation quality, selected starts, and model work.
Coordinate polling can miss narrow or disconnected feasible regions.
It can stop at a point where coordinate moves fail although a combined-coordinate move would succeed.
A smaller tolerance, more starts, or more sweeps can increase work and improve selected evidence.
They do not certify an optimum.

`do_not_optimize_if_initial_is_valid=true` is an explicit work-saving default.
It can return a different margin than examining every start.
`maximum_optimizations=Some(0)` considers initial designs only.
The stopping enum distinguishes native constrained proposals, custom proposals, satisfaction, mesh tolerance, sweep limit, and fixed coordinates.
None of these signals certifies infeasibility or a global minimum.

Use `CompensationOptimizer` for a different native solver.
Matching mutable solver closures also implement this trait.
Its callback supplies actual candidate evidence with the configured scoring.
The built-in strategies check each returned observation before using it.
Evidence must contain one row for the requested B point, finite nonrejected scores, and deficit-consistent labels.
Native constrained calls also keep the initial requirement widths fixed.
Malformed observations remain model errors, including errors caught internally by a native solver.
The optimizer returns a bounded design proposal and its stopping information.
It cannot replace real deficits with claimed successful evidence.
Final verification reuses owned deterministic evidence at an identical design.
With noisy repeats, the adapter evaluates the selected design again and returns that fresh result.
Fresh evidence can invalidate an earlier satisfying observation.
That result is returned truthfully, even when its deficits become worse.

```rust
use designopt_core::DesignEvaluation;
use designopt_sso::{evaluation::*, model_work::*};
use ndarray::{Array2, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let base = LeafEvaluator::new(|x: ArrayView2<'_, f64>| {
    let performance = Array2::from_shape_fn((x.nrows(), 1), |(row, _)| {
        (x[(row, 0)] + x[(row, 1)]).abs() - 0.01
    });
    DesignEvaluation::new(performance, Array2::zeros((x.nrows(), 0)))
});
let space = CompensationSpace::new(
    vec![true, false], array![-2.0], array![2.0],
)?;
let options = CompensationOptions {
    retention: CompensationRetention {
        designs: true, ..CompensationRetention::default()
    },
    ..CompensationOptions::default()
};
let mut model = CompensationEvaluator::new(base, space, options)?;
let operation = evaluate_with_work(
    &mut model, array![[1.0]].view(),
    ModelWorkPolicy { maximum_rows: Some(100) },
);
assert!(operation.result?.performance_deficit()[(0, 0)] <= 0.0);
let b = model.diagnostics().unwrap().samples[0]
    .b_space_selected.as_ref().unwrap()[0];
assert!((1.0 + b).abs() <= 0.01);
# Ok(())
# }
```

### Paths, starts, and retained data

The default traversal follows one normalized Euclidean nearest-neighbor path.
Additional leading path starts can change the traversal and nearby warm starts.
`maximum_starts` rejects excessive path searches before model work.
Input-order traversal is also available.
Ties prefer the earliest remaining input row.
Positive and negative zero distances form the same tie.
`CompensationOptions.distance` configures both path and nearby-start metrics.
`CompensationDistancePolicy::Supplied` uses validated shared-core parameters without estimating new scales.
Supported metrics include Euclidean, squared Euclidean, Manhattan, Chebyshev, Minkowski, cosine, correlation, standardized Euclidean, and Mahalanobis.
`CompensationDistancePolicy::Pooled { metric }` estimates statistical parameters from the compared data.
It supports standardized Euclidean and Mahalanobis distances.
Path statistics use the path population after optional path normalization.
Nearby-start statistics use the current witness rows only. The query row does not affect these statistics.
The adapter prepares nearby statistics again when newly selected witnesses enter the in-call store.
Zero or one witness needs no statistical fit.
Supplied variances and inverse covariance remain authoritative.
Singular or invalid statistical data returns an error.
Choose `Supplied(DistanceMetric::Euclidean)` explicitly when that distance is intended.
There is no degenerate-distance fallback policy.

`normalize_witness_dimensions=true` is the default for nearby-start comparisons.
Full-space bounds provide the A-coordinate normalization box.
With B-only bounds, one fixed box encloses the input A rows and initial witness rows.
Fixed normalization coordinates become zero. Path normalization remains a separate option.
Diagnostics retain effective path and latest witness metric parameters.

`CompensationCallbacks.distance` accepts an arbitrary mutable native metric and explicitly overrides configured metric preparation.
The callback receives path coordinates after optional path normalization.
Nearby coordinates follow `normalize_witness_dimensions`.
It must return a finite nonnegative distance.
Callback errors remain errors; they do not become rejected model rows.
Ties in nearby-start selection keep insertion order.
Unrepresentable distances return a numerical error.
Rescale A coordinates or enable normalization when warm-start distances overflow.

Nearby stored designs are candidate starts, rather than reusable evaluation evidence.
The store updates within one call.
`append_new_closest` explicitly persists it after a successful call.
The default persistence cap is `None`, which permits unbounded storage.
The in-call witness store remains complete even when a persistence cap is configured.
After a successful append, deterministic deduplication keeps the first occurrence.
The adapter then removes oldest rows to satisfy a finite persistence cap.
A zero cap empties persisted storage. It does not disable in-call witness selection.
Supplying precomputed rows copies every row without applying that cap.

Per-A-row actual leaf counts and completion status are always retained.
Independent flags retain path data, selected B designs, scores, initial counts, solver outputs, and selected deficits.
Disabled fields use `None`.
An empty call performs no model work.
It requires declared requirement widths or widths observed by an earlier successful base evaluation.
Requested empty paths remain `Some(empty)`.
An unavailable schema is an input error.

### Mutable ranking callbacks

`CompensationCallbacks.scorers` uses the shared-core `LabelScorers` interface.
Good callbacks receive inactive requirements as NaN.
Bad callbacks receive finite nonnegative violations, with inactive and satisfied entries replaced by zero.
Both receive expanded positive finite weights and return one finite score per selected row.
Closures can retain typed configuration and mutable diagnostic state.
Consistent rankings assume stable scores for identical deficits during one operation.

`candidate_with_scorers` derives ranking values while leaving satisfaction under the original deficit signs.
A negative custom score cannot make a violating design satisfy its requirements.
Any explicit rejection in either group bypasses all custom candidate scorers.
Initial ranking, native solver objectives, observed candidates, and final selection use the same configured scoring.

Call `evaluate_with_callbacks` with an explicit work context and mutable callbacks for one operation.
Use `with_callbacks` to borrow an evaluator as a contextual adapter inside another composite or box workflow.
Its core `DesignEvaluator` interface remains available for ordinary composition.
Use the contextual interface to retain typed work-limit failures and enclosing run caps.

```rust
use designopt_core::DesignEvaluation;
use designopt_sso::{LabelScorers, evaluation::*, model_work::*};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let base = LeafEvaluator::new(|x: ArrayView2<'_, f64>| {
    DesignEvaluation::new(
        Array2::from_elem((x.nrows(), 1), 1.0),
        Array2::zeros((x.nrows(), 0)),
    )
});
let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0])?;
let options = CompensationOptions {
    maximum_optimizations: Some(0),
    retention: CompensationRetention { scores: true, ..Default::default() },
    ..Default::default()
};
let mut evaluator = CompensationEvaluator::new(base, space, options)?;
let mut score = |rows: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
    Ok(Array1::from_elem(rows.nrows(), -2.0))
};
let operation = {
    let callbacks = CompensationCallbacks {
        scorers: LabelScorers {
            performance_bad: Some(&mut score), ..Default::default()
        },
        ..Default::default()
    };
    let mut borrowed = evaluator.with_callbacks(callbacks);
    evaluate_with_work(
        &mut borrowed, array![[0.0], [1.0]].view(),
        ModelWorkPolicy { maximum_rows: Some(2) },
    )
};
assert_eq!(operation.model_work.total_rows, 2);
assert_eq!(operation.result?.performance_deficit(), &array![[1.0], [1.0]]);
assert_eq!(evaluator.diagnostics().unwrap().samples[0].performance_score, Some(-2.0));
# Ok(())
# }
```

## Partial evidence and limits

`EvaluationFailure::partial_evidence` retains frames from the failing inner adapter outward.
Each frame identifies its adapter, original input indices, actual deficit rows, and completion flags.
Indices belong to that frame's adapter input batch.
They do not automatically index an enclosing adapter's input batch.

A multi-fidelity frame retains the completed approximate evaluation when detailed work stops.
Its `finalized` flags identify rows whose required replacement or physical verification remains unfinished.
Approximate deficits in an unfinished row are partial evidence, not final physical truth.

A compensation frame retains completed A rows and any best actual current-row candidate.
The current row remains unfinished when search or required verification stops.
Completed rows also remain available when a later distance callback fails before model evaluation.
Later rows remain absent.
Nested leaf work performed before the stop remains included in every enclosing applicable count.
Partial failure never synthesizes satisfying zero deficits for unprocessed rows.

## Current boundary

The native adapters cover mapping reuse, response prediction, explicit prediction trust, uncertainty bands,
selective detailed performance, detailed physical verification, controllable compensation, nested work limits,
partial evidence, and optional diagnostics.
They do not claim full Python interface parity.

Compensation supports supplied, pooled, and arbitrary callback distances, strict statistical preparation, and A-space component projection.
Mutable shared-core score callbacks and native constrained optimization are available.
The native constrained solver uses its own quadratic model and numerical checks, so SciPy solver trajectories can differ.
External model metadata uses the native model's typed diagnostics; these adapters do not reproduce arbitrary Python object metadata.
Unsafe trust of external optimizer-supplied deficits is deliberately absent.
Python wrappers require separate binding work.

## Independent solution-space purity

`estimate_solution_space_purity` estimates acceptance among uniformly drawn candidate members.
Pass a `PurityRegion::Box`, or `PurityRegion::Components { regions, layout }`.
Pass the containing full-design `sampling_box`, a draw count, and an independent caller-owned generator.
The component path intersects local memberships using `ComponentLayout` coordinate order.
Only in-region designs reach the evaluator. Both deficit groups must be nonpositive for acceptance.
Positive infinity rejects a row. Negative infinity leaves a requirement inactive.

Zero draws returns `None` after input validation and performs no sampling or evaluation.
Otherwise the result retains the draw count, in-region count, accepted count, evaluated designs, and acceptance labels.
`empirical_purity` and `purity_interval` are `None` when no draw lies inside the region.
The interval is a 95% Wilson score interval for the conditional acceptance probability.
It remains informative for all-accepted and all-rejected finite samples.
This estimate concerns finite validation evidence and does not certify continuous feasibility.
