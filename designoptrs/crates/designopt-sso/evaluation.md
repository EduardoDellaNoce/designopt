# Native evaluation adapters

## Retained evidence

Budgets count logical designs, as in DesignOptPy. No option caps model rows.
Each evaluator reports its row counts as metadata: `MultiFidelityDiagnostics` holds `low_rows` and `high_rows`,
and `CompensationDiagnostics` holds `number_of_evaluations`.

An evaluator can also attach a value of its own type to each returned `DesignEvaluation` with
`with_metadata(Some(EvaluationMetadata::new(value)))`. Box and component runs keep it in the
`evaluation_metadata` field of each iteration record when `save_evaluation_metadata` is true, and also with
`save_evaluation` (box) or `retain_evaluations` (component). The value is shared, not copied, and serialization
skips it. A caller reads it back with `downcast_ref::<T>()`.

Compensation options now use `do_not_optimize_if_initial_is_valid` and `include_invalid_in_closest`.
A valid initial design satisfies both performance and physical feasibility requirements.
The second flag permits invalid selected designs in the nearby-start store, including physically infeasible good designs.
Retired option names have no aliases.

`CompensationRetention::base_evaluations` optionally retains `base_evaluation_records_optimization` for each A-space row.
Each record holds the full design and the actual performance and physical feasibility deficit matrices.
The record also keeps the `EvaluationMetadata` of the verified base evaluation in `evaluation_metadata`, shared and
not copied, or `None` when the base evaluator attached none. Disabled retention returns `None`.
With `retention.evaluations`, `selected_evaluation` keeps the base metadata of the selected candidate too.
DesignOptPy keeps that metadata with its own flag `save_base_evaluation_metadata_optimal`.
The evaluation that a compensation call returns carries the `CompensationDiagnostics` of the call as its metadata,
shared with `diagnostics()`, so a run that retains evaluator metadata keeps the compensation cost of each batch.
DesignOptPy returns its `CompensationEvaluationMetadata` for the same purpose.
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
A missing evaluation never becomes a zero deficit.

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

```rust
use designopt_core::{
    DeficitConversionPolicy, DesignEvaluator, MappedDesignEvaluator, MappingResponse,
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
let mut mapped = MappedDesignEvaluator::new(
    mapping, policy, DeficitConversionPolicy::default(),
)?;
let evaluation = mapped.evaluate(array![[0.0], [1.0], [2.0]].view())?;
assert_eq!(evaluation.performance_deficit(), &array![[-1.0], [0.0], [3.0]]);
# Ok(())
# }
```

Conversion scales must not depend on the current stochastic batch.
Mapped and prediction evaluators reject observed-batch normalization.
Estimate any needed observed scales from fixed training data.
Then supply those scales as explicit normalization factors.
This keeps the same design's requirements consistent across changing batches.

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
Its two response-group callbacks form one model-row evaluation.

## Multi-fidelity evaluation

Multi-fidelity evaluation combines approximate and detailed models.
The approximate model evaluates every input row.
The decision callback receives the designs and complete approximate evaluation.
It returns one Boolean per row.
Selected rows receive both detailed deficit groups, without changing input order.

Any positive infinity in either approximate deficit group forces detailed replacement.
A rejected approximation provides no usable estimate.
Negative infinity alone does not trigger fallback.
Detailed and approximate deficit groups must have equal requirement widths.
An empty batch evaluates the approximate model but skips the decision and detailed model.

`PhysicalFidelityPolicy::TrustLowFidelity` is the default, as in DesignOptPy.
Unselected rows keep their approximate physical deficits, so the approximate model saves detailed rows.
The physical labels of those rows depend on the accuracy of the approximate model.
Detailed evidence describes the configured detailed model, not a certificate about unmodeled physics.

`PhysicalFidelityPolicy::VerifyAll` is an explicit alternative.
When physical requirements exist, the detailed model evaluates every row, at one detailed row per design.
Unselected rows then mix approximate performance deficits with detailed physical deficits.

Every returned evaluation carries a `MultiFidelityEvaluationMetadata` record as its metadata, also for an empty batch.
`is_uncertain` holds the performance selection in input order: the decision mask or the rejected approximate rows.
Rows that reach the detailed model only for `VerifyAll` physical checks are not marked; `high_evaluated` shows them.
`low_fidelity_evaluation_metadata` is the metadata of the approximate call, which the decision callback also reads.
`high_fidelity_evaluation_metadata` is the metadata of the detailed call when one ran, else `None`.
With the default policy, the detailed call runs exactly when a row is selected, as in DesignOptPy.
With `VerifyAll` and physical requirements, it runs for every row of a nonempty batch.
Serialization skips the two member metadata values.

```rust
use designopt_core::{DesignEvaluation, DesignEvaluator};
use designopt_sso::evaluation::{MultiFidelityEvaluator, PhysicalFidelityPolicy};
use ndarray::{Array1, Array2, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let low = |x: ArrayView2<'_, f64>| {
    DesignEvaluation::new(
        Array2::from_elem((x.nrows(), 1), -1.0),
        Array2::from_elem((x.nrows(), 1), -1.0),
    )
};
let high = |x: ArrayView2<'_, f64>| {
    DesignEvaluation::new(
        x.to_owned(), x.mapv(|value| value - 0.5),
    )
};
let select_none = |x: ArrayView2<'_, f64>, _: &DesignEvaluation| {
    Ok(Array1::from_elem(x.nrows(), false))
};
let mut model = MultiFidelityEvaluator::new(low, high, select_none);
let trusted = model.evaluate(array![[0.0], [1.0]].view())?;
assert_eq!(trusted.physical_feasibility_deficit(), &array![[-1.0], [-1.0]]);
assert_eq!(model.diagnostics().unwrap().high_rows, 0);
model.set_physical_policy(PhysicalFidelityPolicy::VerifyAll);
let result = model.evaluate(array![[0.0], [1.0]].view())?;
assert_eq!(result.performance_deficit(), &array![[-1.0], [-1.0]]);
assert_eq!(result.physical_feasibility_deficit(), &array![[-0.5], [0.5]]);
assert_eq!(model.diagnostics().unwrap().high_rows, 2);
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
`ScoreThresholdDecision::select_with_scorers` accepts the same `LabelScorers` that compensation scoring uses.
Box and component runs rank only performance rows, so they take `PerformanceScorers` instead.
Explicit model rejection bypasses custom scoring.

## Compensation with A-space and B-space variables

Compensation fixes A-space variables, the early decisions, and searches B-space variables, the late decisions, for each input row.
`CompensationSpace` partitions full-design coordinates with a Boolean mask.
True entries belong to the A-space.
False entries belong to the B-space.
Both groups must be nonempty.
Bounds can cover the full space or the B-space only.
B-space-only bounds leave the A-space domain explicitly unavailable.
Equal B-space bounds fix a coordinate.
`a_lower()` and `a_upper()` return the available A-space bounds, or `None` for B-space-only bounds.
The A-space part of a full initial vector remains available through `a_space_initial_design()`.
`CompensationOptions.component_index` accepts full-coordinate component groups.
`a_space_component_index()` projects them into A-space coordinates and drops emptied groups.
Each supplied group must be nonempty, contain unique indices, and remain inside the full design width.

The default input contains A-space coordinates only.
Full-design input requires `accept_full_space_samples=true`.
Full input can supply paired current B-space starts.
Full-space bounds are checked before any model work.
Every trial preserves the current A-space values and checks finite, inclusive B-space bounds.

For each A-space row, the adapter uses these visible steps:

1. Construct enabled nearby, current, given, additional, and center B-space starts, in that order.
2. Remove identical deterministic starts. Retain repeated starts when noisy repeats are enabled.
3. Evaluate starts at the current A-space design. Reusing another row's old deficits is forbidden.
4. Keep the best evaluated start as the incumbent.
5. Stop at a valid start when `do_not_optimize_if_initial_is_valid` is true. Otherwise rank all evaluated starts.
6. Run at most `maximum_optimizations` ranked starts. `None` permits every ranked start.
7. Evaluate every returned B-space proposal with owned model evidence. Noisy mode evaluates it again.
8. Let the proposal compete with the incumbent. Stop at the first valid proposal.
9. Return selected deficits in original input order.

The selected candidate is an evaluated start or a verified refinement.
A point that a solver only examines cannot become the selected design, so solver scores do not choose it.

Step 3 evaluates one start per base-evaluator call by default.
`batch_start_evaluation=true` evaluates all starts of the row in one call instead.
It applies only with `do_not_optimize_if_initial_is_valid=false`, because only then every start is evaluated.
The base evaluator must be row independent: each row of a call must get the deficits of a one-row call.
Under that condition the starts, the selected designs, and `number_of_evaluations` stay the same.
The base receives one call per A-space row instead of one call per start.
This saves work for models with a fixed cost per call, such as host-language callbacks.
A failing call charges all its rows. The default `false` keeps one call per start.
The metadata of a batched call describes all its starts, so a batched start has no metadata by default.
`CompensationCallbacks::start_batch_row_metadata` receives the call metadata and the zero-based row of a start, and
returns the metadata of that start. A call without metadata gives `None` without a callback call.
DesignOptPy uses its adapter `start_batch_row_metadata` also as the batching switch; DesignOptRs keeps `batch_start_evaluation`.
Both selection policies rank validity first and physical feasibility second.
`CompensationSelectionPolicy::PerformanceScore` is the default.
It then prefers lower performance scores, including when both candidates are physically infeasible.
Equal rank keeps the earlier candidate, also for scores of opposite zero sign.

`CompensationSelectionPolicy::PhysicalViolationThenPerformance` is an explicit alternative.
When both candidates are physically infeasible, it prefers lower physical violation scores before performance scores.
For example, performance scores -10 and 2 can accompany physical violation scores 5 and 1.
The default selects the first witness. Physical-violation priority selects the second witness.
Both witnesses remain physically infeasible.
The alternative can improve retained physical progress while selecting worse performance.
It does not prove that feasible compensation exists.

Set `CompensationOptions.selection_policy` to choose this tradeoff.
Start ranking, the incumbent, and final evidence use the same policy.
The scalar `CompensationDiagnostics.selection_policy` records the effective choice even without retained arrays.
Custom optimizer proposals still require owned model evidence.
In noisy mode the selected row is one observation of the model, and no final evaluation replaces it.

Positive infinity in either group rejects compensation evidence.
Validity depends on deficit signs, independently from ranking scores.
A returned violation means the search did not find a valid design.
It does not prove that compensation is impossible.

### Native search policy and quality

`CompensationEvaluator::new` uses `SequentialCompensationOptimizer` by default.
It calls the native point solver's sequential quadratic programming method.
The method minimizes the configured performance score with explicit physical inequality constraints.
DesignOptPy uses SciPy SLSQP, so numerical trajectories differ.

`SequentialCompensationOptimizer::new` accepts the point crate's complete `SequentialOptions`.
Default controls permit 100 iterations, bounded numerical derivatives, quadratic model solves, and physical first-order checks.
The native constrained solver requires finite representable B-space bound widths.
Rescale the B-space coordinates when finite endpoints have an overflowing difference.
Original physical deficits retain their signs and signed infinity signals.
Positive physical weights scale constraints.
An additional unweighted rejection inequality excludes model failures in either response group.
No finite objective placeholder can make rejected physical evidence feasible.

Objective and constraint queries share the latest exact deterministic candidate.
This adapter cache is disabled for noisy repeats.
Native scalar and residual callback counts remain separate from the model-row counts.
The adapter captures the first callback failure and returns it after any native solver result, even if a solver catches the error.

With `retention.searches`, each completed proposal has optional `solver_evidence`.
It records actual native status, convergence, physical feasibility, callback counts, stationarity, and complementarity.
`status` retains the qualified result status. `solver_status` retains the original algorithm termination before final qualification.
Physical feasibility uses `Option<bool>`. `None` means required evidence was unavailable, rather than a negative physical verdict.
Only `Some(true)` supplies a positive feasibility certificate. `final_checked` retains its native observation state.
It also retains native solver duration.
Native callback verification can reuse deterministic evidence.
These solver signals do not replace the enclosing compensation adapter's actual selected deficits.
`last_result()` exposes the latest full native point result, including its optional history.
`None` means no native solve completed or fixed coordinates skipped it.

`do_not_optimize_if_initial_is_valid=true` is an explicit work-saving default.
It can return a different margin than examining every start.
`maximum_optimizations=Some(0)` considers initial designs only.
`CompensationSearchTermination` distinguishes native constrained proposals, custom proposals, and fixed coordinates.
`CompensationRowTermination` states why the search of a row stopped: `valid_start`, `valid_refinement`, `refinement_limit`, or `starts_exhausted`.
Each row also holds `attempted_starts`, `attempted_refinements`, `skipped_starts`, and `skipped_refinements`.
None of these signals certifies infeasibility or a global minimum.

Use `CompensationOptimizer` for a different native solver.
Matching mutable solver closures also implement this trait.
Its callback supplies actual candidate evidence with the configured scoring.
The built-in strategies check each returned observation before using it.
Evidence must contain one row for the requested B-space point, finite nonrejected scores, and deficit-consistent labels.
Native constrained calls also keep the initial requirement widths fixed.
Malformed observations remain model errors, including errors caught internally by a native solver.
The optimizer returns a bounded design proposal and its stopping information.
It cannot replace real deficits with claimed successful evidence.
Verification reuses owned deterministic evidence at an identical design.

```rust
use designopt_core::{DesignEvaluation, DesignEvaluator};
use designopt_sso::evaluation::*;
use ndarray::{Array2, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let base = |x: ArrayView2<'_, f64>| {
    let performance = Array2::from_shape_fn((x.nrows(), 1), |(row, _)| {
        (x[(row, 0)] + x[(row, 1)]).abs() - 0.01
    });
    DesignEvaluation::new(performance, Array2::zeros((x.nrows(), 0)))
};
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
let evaluation = model.evaluate(array![[1.0]].view())?;
assert!(evaluation.performance_deficit()[(0, 0)] <= 0.0);
let b: f64 = model.diagnostics().unwrap().samples[0]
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
With several path starts and a built-in metric, each pair distance is computed once and reused by every start.
The paths are the same, because a built-in metric returns the same value for the same pair.
A custom distance callback can hold state, so it is called for every request.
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
Full-space bounds provide the A-space normalization box.
With B-space-only bounds, one fixed box encloses the input A-space rows and initial witness rows.
Fixed normalization coordinates become zero. Path normalization remains a separate option.
Diagnostics retain effective path and latest witness metric parameters.

`CompensationCallbacks.distance` accepts an arbitrary mutable native metric and explicitly overrides configured metric preparation.
The callback receives path coordinates after optional path normalization.
Nearby coordinates follow `normalize_witness_dimensions`.
It must return a finite nonnegative distance.
Callback errors remain errors; they do not become rejected model rows.

The adapter asks for distances in batches through `CompensationDistance::distance_batch`.
One request compares one query vector with a matrix of candidate rows and returns one distance per row.
Each nearest-neighbor step makes one request, from the current row to all remaining rows in input order.
Each A-space row makes one nearby-start request, from that row to all stored witnesses.
The input-order path makes one single-row request per consecutive pair.
The default `distance_batch` calls `distance` once per candidate row, in row order.
It stops at the first error or invalid value, so a pair metric sees the same calls as before.
Override `distance_batch` when one call per request is cheaper, for example across a language boundary.
For `n` rows and one path start, the path then makes `n - 1` requests instead of `n(n-1)/2` pair calls.
The batched form returns the same distances, so the path and the starts do not change.
The built-in metrics use `PreparedDistanceMetric::distances_from`, which keeps the bits of the pair distance.
Ties in nearby-start selection keep insertion order.
Unrepresentable distances return a numerical error.
Rescale A-space coordinates or enable normalization when warm-start distances overflow.

Nearby stored designs are candidate starts, rather than reusable evaluation evidence.
The store updates within one call.
`append_new_closest` explicitly persists it after a successful call.
The default persistence cap is `None`, which permits unbounded storage.
The in-call witness store remains complete even when a persistence cap is configured.
After a successful append, deterministic deduplication keeps the first occurrence.
The adapter then removes oldest rows to satisfy a finite persistence cap.
A zero cap empties persisted storage. It does not disable in-call witness selection.
Supplying precomputed rows copies every row without applying that cap.

Per-row counts, the stop reason, and the completion status are always retained.
Independent flags retain path data, selected B-space designs, scores, solver outputs, and selected deficits.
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

`candidate_with_scorers` derives ranking values while leaving validity under the original deficit signs.
A negative custom score cannot make a violating design valid.
Any explicit rejection in either group bypasses all custom candidate scorers.
Initial ranking, native solver objectives, observed candidates, and final selection use the same configured scoring.

Call `evaluate_with_callbacks` with mutable callbacks for one operation.
Use `with_callbacks` to borrow an evaluator as a `DesignEvaluator` inside another composite or box workflow.

```rust
use designopt_core::{DesignEvaluation, DesignEvaluator};
use designopt_sso::{LabelScorers, evaluation::*};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

# fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
let base = |x: ArrayView2<'_, f64>| {
    DesignEvaluation::new(
        Array2::from_elem((x.nrows(), 1), 1.0),
        Array2::zeros((x.nrows(), 0)),
    )
};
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
let evaluation = {
    let callbacks = CompensationCallbacks {
        scorers: LabelScorers {
            performance_bad: Some(&mut score), ..Default::default()
        },
        ..Default::default()
    };
    let mut borrowed = evaluator.with_callbacks(callbacks);
    borrowed.evaluate(array![[0.0], [1.0]].view())?
};
assert_eq!(evaluator.diagnostics().unwrap().number_of_evaluations, 2);
assert_eq!(evaluation.performance_deficit(), &array![[1.0], [1.0]]);
assert_eq!(evaluator.diagnostics().unwrap().samples[0].performance_score, Some(-2.0));
# Ok(())
# }
```

## Current boundary

The native adapters cover mapping reuse, response prediction, explicit prediction trust, uncertainty bands,
selective detailed performance, optional detailed physical verification, compensation with A-space and B-space variables,
and optional diagnostics.
They do not claim full Python interface parity.

Compensation supports supplied, pooled, and arbitrary callback distances, strict statistical preparation, and A-space component projection.
Mutable shared-core score callbacks and native constrained optimization are available.
The native constrained solver uses its own quadratic model and numerical checks, so SciPy solver trajectories can differ.
External model metadata uses the native model's typed diagnostics; these adapters do not reproduce arbitrary Python object metadata.
Unsafe trust of external optimizer-supplied deficits is deliberately absent.
Python wrappers require separate binding work.

## Independent solution-space purity

`estimate_solution_space_purity` estimates the fraction of valid designs among uniform draws inside the region.
Pass a `PurityRegion::Box`, or `PurityRegion::Components { regions, layout }`, a draw count, and an independent caller-owned generator.
A box draws its rows directly. The component path draws `count` rows inside each component region with `sample_region`
and the default sampler options, one component at a time, and assembles full designs in `ComponentLayout` coordinate order.
Every draw lies inside the region, so every method gets all its draws. Each draw reaches the evaluator.
A valid design has both deficit groups nonpositive. Positive infinity rejects a row. Negative infinity leaves a requirement inactive.

Zero draws returns `None` after input validation and performs no sampling or evaluation.
Otherwise the result retains the draw count, accepted count, evaluated designs, labels, the rejection proposal count, and the sampler termination.
A component region that the sampler cannot fill within its batch limit gives `draw_count = 0`, no evaluation, and `None` purity and interval.
The interval is the 95% Wilson score interval of `wilson_interval`. It stays inside `[0, 1]` and has a positive width when every draw is valid.
Purity is a volume fraction, so a thin bad boundary layer gets few draws.
It remains informative for all-accepted and all-rejected finite samples.
This estimate concerns finite validation evidence and does not certify continuous feasibility.
