# DesignOptRs core

This crate supplies Rust-native numerical contracts. It has no Python or sibling-crate dependency.
All numerical matrices use `ndarray` 0.17 and `f64`. Each sample occupies one row.

`GoodScorePolicy` and `BadScorePolicy` own their canonical names through `as_str` and `from_name`, which matches under the choice-name rule of `designopt_core::choice_names`. The names are hyphenated: `geometric-mean`, `euclidean-norm`, and `worst-case`.
Unknown names return `None`. These methods do not change scoring arithmetic, defaults, or archive serialization.

## Rust Basics Teaching path

Read this path to learn Rust through the existing numerical code.
RBT means Rust Basics Teaching.
Search for `// RBT-` to find the ordinary teaching comments.
The first RBT comment in each source file expands the prefix.
Follow the numbered order below; it differs from the file order.

For broader language explanations, read [The Rust Programming Language](https://doc.rust-lang.org/book/).
Use the source roadmap below to connect those explanations to DesignOptRs.

Ordinary `//` comments explain language mechanisms.
The `//!` comments describe a module. The `///` comments document the following item.
Rust documentation tools collect these documentation comments.
Keep the numerical domains, theory, assumptions, and result signals in those API comments when reading a method.

### Start with values and owned data

| Stop | Exact symbol and source | Language focus |
| --- | --- | --- |
| RBT-01 | [lib.rs](src/lib.rs): `pub use ndarray;` and `mod typed_mapping;` | workspace, crate, module, use, reexport, paths. |
| RBT-02 | [lib.rs](src/lib.rs): `DesignOptError` and `Result<T>` | enum, String, Result, type alias, attributes, derive, macro invocation. |
| RBT-03 | [lib.rs](src/lib.rs): `DesignBox` and `DesignBox::new` | struct, fields, impl, Self, function syntax, f64, ownership, move, return expression. |
| RBT-04 | [lib.rs](src/lib.rs): `DesignBox::lower` and `DesignBox::contains` | shared borrow, reference lifetime, ndarray view, strides, bool, indexing. |
| RBT-05 | [lib.rs](src/lib.rs): `DesignBox::grow` | let, mutability, Clone, Copy, for, range, if expression. |
| RBT-06 | [lib.rs](src/lib.rs): `DesignEvaluation::new` | iterator, chain, any, closure, zip, enumerate, patterns. |

### Build samples and reusable model interfaces

| Stop | Exact symbol and source | Language focus |
| --- | --- | --- |
| RBT-07 | [sampling.rs](src/sampling.rs): `sample_latin_hypercube` | ?, Vec, collect, exclusive borrow, into_iter, usize, numeric casts, explicit type arguments. |
| RBT-08 | [sampling.rs](src/sampling.rs): `SamplingResult`, `SamplingHistory` | Option, Some, None for optional evidence. |
| RBT-09 | [conversion.rs](src/conversion.rs): `expand` | match, pattern guards, wildcards. |
| RBT-10 | [lib.rs](src/lib.rs): `DesignEvaluator` and `impl<F> DesignEvaluator for F` | trait, generic implementation, where bounds, FnMut, static dispatch. |
| RBT-11 | [scoring_policy.rs](src/scoring_policy.rs): `score_deficits_with_callbacks` | trait object, dynamic dispatch. |
| RBT-12 | [typed_mapping.rs](src/typed_mapping.rs): `FeasibilityFunction` and `CallableMapping` | higher-ranked lifetime bound, stored callback lifetime, Box, static lifetime bound, default type parameter, unit type. |

### Follow a prepared setting and an optimized kernel

| Stop | Exact symbol and source | Language focus |
| --- | --- | --- |
| RBT-13 | [conversion.rs](src/conversion.rs): `PreparedDeficitConversion::prepare` | shadowing. |
| RBT-14 | [distance.rs](src/distance.rs): `domain_unscaled_sum` | slice, fixed array, const generic argument, tuple destructuring. |

RBT-13 follows the borrowed setting into `PreparedDeficitConversion::prepare` and its new owned array.
Then read the public `PreparedDeficitConversion::new` and `convert` methods in the same file.
Their numerical documentation explains the retained settings and per-batch validation.
RBT-14 is optional on your first pass. Keep its existing guards and arithmetic order when studying the syntax.

### Read tests and compile-time choices

RBT-15 is a reading stop in [shared_contract.rs](tests/shared_contract.rs).
Start with `box_boundaries_fixed_coordinates_and_extreme_sampling`.
Then read `mutable_evaluator_preserves_rows_and_validates_deficits` to see a closure update a captured counter.
Top-level files in `tests` compile as separate test crates and call the library's public interface.
`#[test]` marks a test function. `array!`, `assert!`, and `assert_eq!` expand as macros.
`unwrap()` extracts an `Ok` value and panics on `Err`; that panic fails a fixture expected to be valid.
`expect("reason")` also panics on `Err`, using its message.
In production, its stated invariant must rule that failure out.
Production methods return typed failures where their public contract permits failure.

RBT-16 starts at `#[cfg(test)]` in [distance_matrices.rs](src/distance_matrices.rs).
This attribute includes the following fixture module only in test builds.
`#[path = ...]` selects that module's source file.
The optional [Python crate root](../designopt-python/src/lib.rs) uses `#[cfg(feature = "python")]`.
Its [Cargo manifest](../designopt-python/Cargo.toml) declares that feature and its optional dependencies.
Cargo features select compiled code. A runtime `if` does not remove a module from compilation.

### Transfer the same mechanisms

- [BottomUpMapping](src/mapping.rs) uses the trait and closure pattern from RBT-10.
- [FunctionalCurve](src/functional_factory.rs) uses the stored callback and lifetime pattern from RBT-12.
- [evaluate_samples](src/function_evaluation.rs) combines callback bounds, optional shapes, and borrowed slices.
- [StencilEvaluationAdapter](src/stencil_differentiation.rs) borrows a model through the trait-object form from RBT-11.
- [box_volumes](src/geometry.rs) combines borrowed matrix views with owned results.

After the core path, read the [operation bridge](../designopt-bridge/README.md),
[C++ guide](../../cpp/README.md), and [Julia guide](../../julia/DesignOptRsWrapper/README.md).

## Design domains and evaluations

`DesignBox::new` validates finite, nonempty, ordered bounds. Equal bounds define fixed coordinates.
`contains` uses inclusive faces. `grow` moves faces by a fraction of domain lengths and clips them.
`sample_box` draws finite uniform rows using a caller-owned `rand` generator.
Fixed coordinates stay exact. Convex interpolation avoids overflowing opposite-bound differences.

`box_volumes(lower, upper, factors)` measures one box per matrix row.
Bounds must have equal shapes, finite ordered values, and a positive coordinate dimension.
Zero rows are valid. Omitted factors use one. A single factor broadcasts across rows.
Otherwise, provide one factor per row. Supplied factors are checked even for an empty batch.
Each result uses the existing scalar unit-weight kernel and its coordinate multiplication order.
Fixed sides and zero factors return zero. Final overflow returns positive infinity.
Final underflow rounds to a subnormal value or zero. This batch interface makes no speedup claim.

`DesignEvaluation::new` validates equal row counts and rejects NaN deficits.
Empty requirement groups are valid. `DesignEvaluator` supports mutable closures without thread-safety constraints.
Solvers must check that an evaluator returns one row per input sample.
Boxes and evaluations support serialization. Their constructors remain the only public construction path.

## Signed requirement deficits

A nonpositive deficit satisfies a requirement. A positive deficit violates it.
Negative infinity disables a requirement. Positive infinity explicitly rejects a sample.
`score_deficits` returns labels and scores. Labels depend on deficits, independently of score magnitudes.

Feasible scores use negative weighted geometric means of finite active margins.
Weights act as exponents, normalized over active requirements in each row.
Logarithmic reduction avoids products that overflow. An active zero margin gives score zero.
An empty or entirely inactive group is feasible with score -1.
Violating scores use Euclidean norms of weighted positive deficits.
The `hypot` reduction avoids unnecessary overflow and underflow from squared values.
Unrepresentable scores return numerical errors. Explicit rejection retains its positive infinity score.

## Measure conversion

`measure_to_deficit(measures.view(), &policy)` returns `(deficits, normalization_factors)`.
The output matrix retains the input shape. The factor vector contains one positive finite scale per measure.
Use `DeficitConversionPolicy::default()` for upper limits of zero and no lower limits.
Policy arrays accept one shared value or one value per measure column.

Each active side calculates `(lower - measure) / factor` or `(measure - upper) / factor`.
Positive side deficits multiply by their weight. Nonpositive side deficits divide by their weight.
The largest side deficit determines the result. Both inactive sides produce negative infinity.
NaN limit entries disable that side. NaN factors request automatic scales.
Automatic scales try the positive finite limit span, absolute upper limit, and absolute lower limit.
The final fallback is one. `normalize_with_measure` permits observed range and absolute mean before this fallback.
Observed factors depend on all batch rows. Avoid these factors inside stochastic evaluators.
Explicit factors permit stable batch-independent normalization.

`PreparedDeficitConversion::new(&policy)` owns checked settings for repeated conversions.
Its `convert` method validates each response batch and returns owned deficits and factors.
Mapped and prediction evaluators prepare these settings before their first model call.
Their automatic factors depend on limits, not on later batches.
The public mutable policy remains ordinary configuration. It holds no hidden cache.
Rebuild preparation after changing that configuration.
When both side weights override a shared weight, the unused shared length does not set the width.
Every supplied weight value still receives validation.

Zero-row batches validate options and return their declared width. Zero-column batches retain their row count.
Finite arithmetic failures return `DesignOptError::Numerical`; they do not silently reject valid finite input.
Signed infinite measures follow the active physical limits during ordinary conversion.
Restrictive infinite limits are configuration errors. An upper limit of negative infinity or lower limit of positive infinity fails.
Scalar factors and weights are validated before expansion, including for zero-column groups.
`finite_solver_residuals` replaces signed infinities with signed unit placeholders, then applies positive finite column weights.
The result is finite solver data. Original deficits remain necessary as engineering evidence.
Solver adapters must append an independent unweighted rejection inequality and qualify final designs against raw evaluations.
Overflow and nonzero product underflow return numerical errors. Solver tolerances can still accept small positive residuals.

## Additional sampling and mapping

`sample_latin_hypercube` uses random permutations and jitter, without a maximin optimization stage.
`sample_full_factorial` enumerates all combinations, with the first coordinate changing fastest.
`sample_box_region` selects uniform or Latin proposals with the source utility's complete-batch iteration controls.
Each iteration proposes the original target row count, shortened by any remaining `max_proposals` allowance.
`adaptive_batch_size`, default false, sizes each uniform batch after an accepted row by the rows still missing instead
(`need_sized_batch`: `ceil(missing * proposals / accepted)` in exact integer arithmetic, between one and the target count).
The rule has no safety factor, so a batch falls short of the need in about half of the cases and one more batch follows.
For a criterion that labels each row by itself, the samples are those of the default, and the criterion labels fewer
discarded rows. The counts, the history, and the generator state after the call differ. A Latin method rejects the option.
The region sampler of designopt-regions uses the same rule for its option of the same name.
The proposal cap defaults to `None`; the iteration limit defaults to 1,000.
Rejected rows consume the cap. Accepted rows retain their original order.
An absent criterion accepts every proposal. A zero target makes no random draws or criterion calls.
Exhausting the iteration limit or the proposal cap returns a numerical error and no partial sample. A partial sample would not follow the requested distribution.
`BoxRegionSamplingResult::sampling` retains counts and optional proposal membership history.
The separate `latin_batches` field retains candidate-quality evidence when the Latin settings request history.
Rejection, truncation, and combining batches can remove final Latin strata or orthogonal-array pair balance.

`sample_latin_hypercube_with_options` adds explicit scrambling, orthogonal-array strength, and quality-search controls.
The default remains one scrambled, unoptimized candidate. Fixed coordinates stay exact and do not affect Latin quality.
Strength two requires a squared prime sample count and at most prime-plus-one free dimensions.
Before optimization, every pair of coarse coordinate symbols occurs once.
Maximin and correlation criteria compare independently generated candidates.
Their automatic optimization uses bounded column swaps to reduce centered discrepancy, a measure of uneven unit-box coverage.
Column swaps preserve marginal Latin strata but can change strength-two pair balance.
An explicit optimization setting can disable this search or change its work limits.
More candidates or swaps cost more work and can change sample quality. They do not guarantee an optimal design.
Optional history retains each candidate's samples, quality, discrepancy, and swap counts.
Explicit `LatinOptimization::Lloyd` selects the separately implemented modified Voronoi-vertex relaxation.
It can remove marginal Latin strata and pair balance. Defaults remain unchanged.
Its results retain actual per-candidate work caps, stopping reasons, and optional geometry and iteration evidence.
Read [LATIN_HYPERCUBE.md](LATIN_HYPERCUBE.md) for its defining steps, numerical domain, and limits.

`sample_hit_and_run` constructs an accepted chain inside a finite box using a caller-owned random generator.
Initialization tests a preferred point, uniform draws, and bounded random ray scans.
An unsuccessful search reports initialization failure. It does not establish that the region is empty.
Directional moves probe both rays and refine sampled label changes by bisection.
The two rays share predicate calls: each call holds the next probe of every unfinished ray.
Optional `line_search_batched_first_search` evaluates the complete initial probe ladders of both rays in one call.
It makes fewer calls but evaluates more rows, and it keeps the samples of a row-independent deterministic predicate.
Every proposed state is checked again. Missed holes in nonconvex regions cannot enter the returned accepted chain.
The hybrid method also proposes adaptive fixed-radius shell moves in unit box coordinates.
Defaults use 100 burn-in steps, ten thinning steps, and explicit shell, radius-adaptation, and ray controls.
Optional `max_steps` preflights `burn_in_steps + count*thinning_steps` before predicate work.
Fixed coordinates remain exact. Optional history keeps actual predicate evaluations and completed transitions.
A failed initialization returns no rows and the status `InitializationFailed`.
Distance-based thinning selects the state farthest from previous samples under explicit metric settings.
`thinning_distance_metric` is a `DistanceMetricSource`. Supplied parameters stay authoritative and are checked before the chain.
`Pooled(StandardizedEuclidean)` or `Pooled(Mahalanobis)` estimates the unbiased variance or covariance at each selection,
from the earlier returned rows and the states of that thinning group, after the optional normalization.
Pooled standardized distance divides each coordinate by its pooled standard deviation, so coordinate units cancel.
A singular estimate returns an input error at that selection and stops the chain.
For example, a fixed box coordinate has zero pooled variance, so pooled standardized distance fails there.
More transitions and ray probes cost more model evaluations and can change the returned sample quality.
Adaptation, local ray evidence, and distance selection do not guarantee independent or uniformly distributed samples.

`BottomUpMapping` supports mutable response-model closures. `FixedVariableMapping` inserts prescribed values.
`FixedVariableMapping::from_mask` accepts a Boolean fixed-coordinate mask and its finite fixed values.
`free_indices`, `reduce_bounds`, and `transform_design_data` reduce full-design setup data in free-coordinate order.
Component conversion removes fixed indices while preserving order, repeated entries, and empty groups.
Absent or empty optional vectors remain unavailable. An available all-fixed vector reduces to an available empty vector.
`MappedDesignEvaluator` converts physical measures using separate requirement-group policies.
Every positive-infinity mapped response preserves model rejection, including lower-only and fully inactive limits.
It rejects observed-scale normalization to keep requirement scales independent of stochastic batches.
Optional mapping diagnostics retain successful-call counts, time, and the latest physical responses.

`ContinuousVariableMapping` reconstructs functional variables from independent nodal values and prescribed fixed supports.
Fixed nodes replace coincident free nodes. Contradictory fixed constraints fail during construction.
Each system-model input row contains one native `InterpolationCurve` per functional variable.
Default curves use a piecewise cubic Hermite interpolating polynomial, abbreviated PCHIP, with extrapolation.
Weighted harmonic support slopes preserve monotone shapes between support locations.
Optional linear interpolation exposes a simpler piecewise rule. One support point defines a constant function everywhere.
Cubic extrapolation can create extrema outside the support interval.
`ContinuousVariableMapping::from_design_spaces` builds node grids and expands value bounds, initial designs, and component indices.
One node uses the location midpoint. Larger grids include both location bounds with equal unit-coordinate spacing.
Equal location endpoints permit exactly one requested node.
`ContinuousMappingOptions::free_interpolation_nodes` replaces the grid with explicit coordinates: one strictly increasing finite vector per functional variable, inside its location bounds.
A node count other than one cannot be combined with explicit nodes; one is the default count and passes.
Fixed supports replace coincident free nodes before expansion. NaN location markers omit absent fixed points.
For example, nodes `([0, 0.25, 1], [15])` with a fixed point at 0.25 for the first variable leave the free nodes `([0, 1], [15])`.
The setup accepts ordered infinite value bounds and finite initial values inside those bounds.
All-fixed variables contribute no independent values. Their prescribed supports remain available to the functional model.
`with_interpolator_factory` selects a caller-owned mutable interpolation factory without changing native curve defaults.
The factory receives sorted finite support locations and values. Its returned curves can capture owned or borrowed state.
`ContinuousVariableMappingWithFactory` passes mutable curves to the system model and propagates callback failures unchanged.
Custom curves define their query shapes, extrapolation, and treatment of nonfinite queries.

`evaluate_samples` adapts mutable real-array callbacks to vectorized or per-row calling conventions.
The vectorized mode passes the complete sample matrix once. The per-row mode passes one design vector per call.
Scalar and vector responses acquire a sample axis. Higher-dimensional responses retain their trailing dimensions.
All samples and responses must be finite. A declared output shape enables empty per-row batches without callback calls.
Callback errors keep their original error category. Shape or response-domain failures return evaluation errors.
`evaluate_samples_per_row` is the per-row form for a thread-safe `Fn + Sync` model and a `WorkerCount`.
The first row runs on the calling thread and fixes the output shape. The other rows run on the worker threads.
Values, checks, and errors equal those of `evaluate_samples` in per-row mode; the lowest failing row decides the error.
A model with shared state can observe its calls in another order, and calls for rows after a failing row.
Stateful `FnMut` models and Python or host callbacks keep the serial `evaluate_samples`.

`MappingResult<M>` adds optional physical groups and caller-selected typed metadata without changing `MappingResponse`.
The declared sample count remains available when both groups are absent. Available zero-column groups remain distinct from absence.
`CallableMapping::new` accepts a mutable typed system callback. Builder methods add a default feasibility row or separate feasibility callback.
System-provided feasibility takes precedence, including an available zero-column group.
The separate callback overrides the default. A default is validated only when used, following Python's response-time behavior.
Callable physical measures retain signed infinity. NaN and mismatched row counts remain errors.
Untouched system metadata uses `CallableMappingResponseMetadata::System`. Separate feasibility execution creates `CallableMappingMetadata` with both auxiliary outputs.
Callbacks capture typed parameters directly. No dynamic argument expansion or opaque Python object is required.

`SurrogateMapping` accepts separate mutable performance and feasibility predictors, plus independently configured default rows.
Predictors return `MappingPrediction<M>`, separating finite mean matrices from retained original typed model output.
`MappingPrediction::from_values` retains a bare matrix as its own output and copies it once for independent ownership.
Missing predictors use their defaults. Absent or empty defaults keep groups unavailable; they do not become zero-valued substitute predictions.
Optional `with_performance_trusted_range` and `with_feasibility_trusted_range` builders restrict each predictor independently.
Each range has two rows: lower and upper coordinate limits. NaN is invalid; infinities and reversed intervals are valid.
Predictors receive only admitted designs. Skipped predictions become positive infinity, which preserves model rejection.
When every row is skipped, one zero-row call declares the output width. Its model output remains unavailable.
Optional `with_performance_measure_index` and `with_feasibility_measure_index` builders select zero-based prediction columns in the given order.
A repeated index repeats its column, and `None` keeps every column; an empty vector is an input error.
The response validates the whole prediction first and then selects; a skipped design gets positive infinity in every selected column.
An index at or above the prediction width is an input error, also when the zero-row prediction of an all-skipped group declares the width.
A trusted range or a measure index applies to model predictions only, so it needs the model of its group.
`SurrogateMapping::validate`, which `response` calls first, rejects a range or an index without its model, because it would change nothing.
The model can be attached before or after the range or the index.
Used defaults and admitted prediction means must be finite.
`SurrogateMappingMetadata` retains each available model output and its optional prediction-skipped mask.
A missing predictor has no mask. A configured unrestricted predictor has an all-false mask.

Both typed adapters offer explicit `response` methods that return metadata to the caller.
Their `BottomUpMapping::map` implementations bridge unavailable groups to zero-column matrices for existing consumers.
That explicit bridge keeps moved metadata in `last_output`; `take_output` retrieves it without a clone requirement.
Metadata and callbacks can borrow caller state. No universal `Send`, `Sync`, or static-lifetime bound applies.

`score_deficits_with_policy` selects independent good-design and bad-design policies.
Worst-case scores use the tightest weighted requirement. This changes ranking without changing labels.
Worst-case weighting multiplies positive deficits by their weights and divides nonpositive deficits by their weights.
The score remains continuous at zero. Positive weights change ranking while preserving each requirement's sign.
`score_deficits_with_callbacks` supports independent mutable good-design and bad-design scorers.
Custom scores never redefine labels. Explicit model rejection bypasses custom scoring.
Custom good rows mark inactive entries with NaN. Custom bad rows contain only finite nonnegative violations.
Each callback must return one finite score per supplied row.

## Ordinary differential equations

`integrate_ode_runge_kutta` advances coupled states across a supplied increasing time grid.
The callback receives the full state, an external-input vector, and physical time.
External inputs have one row per requested time. Each interval holds its starting input row constant.
Returned states use one time point per row, consistent with the native sample-major convention.

Select Euler, Heun, midpoint, third-order Kutta, classical fourth-order, three-eighths, or Dormand-Prince fifth-order.
Their serialized and host names are `ForwardEuler`, `HeunMethod`, `MidpointRule`, `3rdOrder`, `4thOrder`, `3/8Rule`, and `DormandPrince5Fixed`, as in DesignOptPy.
The default remains forward Euler. A custom explicit tableau can override the selected built-in method.
Tableau validation checks dimensions, explicitness, row sums, and first-order consistency.
It does not prove a claimed higher order. Every method uses fixed steps without adaptive error control.
The requested grid must resolve the dynamics and satisfy the method's stability limits.

The grid length bounds the work: `stages * (n_times - 1)` derivative calls.
Optional history retains stage states and derivatives. Numerical failures return typed errors.
`integrate_ode_runge_kutta_with_outputs` accepts derivatives and optional auxiliary output vectors.
Auxiliary evaluations use stored states, stored times, and the external-input row at that exact time.
Automatic, required, and disabled output policies follow Python's default and explicit controls.
The first stage of each interval evaluates the model at the stored interval start, so its output is reused.
Only the last time row needs an additional output call, when the first tableau node is zero.
With `n` times and `s` stages, the model calls drop from `s * (n - 1) + n` to `s * (n - 1) + 1`.
Additional output calls are counted separately from derivative stages, in `output_evaluations`.

## Numerical differentiation

`finite_differences_coefficients` calculates polynomial derivative weights with the Fornberg recurrence.
`finite_differences_derivative` applies shifted stencils to uniformly spaced finite signal samples.
`differentiate` returns model values and Jacobians, with optional Hessians.
Jacobian dimensions are samples by outputs by design coordinates.
Hessian dimensions are samples by outputs by first coordinate by second coordinate.

Three-point central stencils shift near finite box faces. Their weights use actual representable node coordinates.
Fixed coordinates return zero derivatives along permitted box motions.
Default physical steps scale with `max(abs(x), typical_x)`.
Jacobian steps start at `EPSILON.cbrt()`. Hessian steps start at `1e-4`.
Small steps reduce truncation error but amplify roundoff and model noise.
Unrepresentable stencils fail before model evaluation. Polynomial-moment checks reject unusable weights.
The evaluation budget admits only complete sample stencils and returns a completed prefix on exhaustion.
One model call holds the complete stencils of consecutive samples, up to `evaluation_batch_size` rows.
Optional diagnostics retain evaluated rows, model values, physical step sizes, and callback batch counts.

`gradient_from_function_values` reconstructs Jacobians from stored finite-difference response blocks without model calls.
Each sample block contains an optional shared base response, then perturbations grouped by coordinate.
Supplied coefficients retain their literal constant contribution, even when their sum is small and nonzero.
Compensated addition and product residuals reduce cancellation. Unrepresentable arithmetic returns numerical errors.
This reuse path accepts positive finite spacings, including subnormal values, when the final arithmetic is representable.
Repeated divisions avoid requiring a representable product of step sizes. Stored data does not establish derivative accuracy.

`differentiate_stencil` adds caller-selected integer stencils and independently differentiated output groups.
The mutable model returns a nonempty vector of finite response matrices. A group can contain zero output columns.
An optional mutable `StencilEvaluationAdapter` receives the original model and the validated rows of each call.
By default one call receives all rows. Neither callback needs `Send`, `Sync`, or a static lifetime.
A model or adapter can override `evaluate_with_metadata` and return a `FunctionEvaluation` with application metadata.
The result keeps one metadata map per call in `batch_metadata`, in call order, when the trace is retained.
An empty map is a call without metadata. `FunctionEvaluation` is the same record that point coefficient recovery takes.

`StencilDifferentiationOptions` defaults to relative steps and retained evaluation traces.
`StencilStepSize::Default` infers Jacobian steps from the leading error moment and uses `1e-4` for Hessians.
`Automatic` also infers Hessian steps. `Fixed` accepts a positive scalar or one positive step per coordinate.
Relative steps scale by `max(abs(x), typical_x)`. The default `typical_x` is one.
Set `use_relative_step_size=false` for absolute steps. Optional lower and upper bounds can be supplied independently.
Relative steps remain representable at large coordinates, but larger physical steps can increase truncation error.
Use `typical_x` and absolute steps when local curvature does not scale with coordinate magnitude.
Bounds permit outward infinity. Equal finite bounds fix a coordinate and produce zero derivatives without probes.

Three evaluation controls change only the model work, not the derivative of a row-independent model.
`max_evaluations` is a hard row budget. The plan compares its rows with it before any model call and returns `InvalidInput` for an excess.
`evaluation_batch_size` cuts the rows in plan order into consecutive calls of at most that many rows; rows of different samples can share a call.
`base_value` holds one known finite row per output group at the single design sample.
It replaces the base row when a fitted stencil weights offset zero. For f(x) = x0^2 + x1^2 + x2^2 + x0*x1 at (1, 2, 3),
the forward gradient `[0, 1]` then evaluates 3 rows instead of 4, and the default Hessian evaluates 18 rows instead of 19.
The central gradient lists no base row, so the known value is only checked against the output widths.
`StencilDerivativeResult::evaluations` counts the rows sent to the model, also without the retained trace.

For each sample and free coordinate, the plan first shifts a stencil toward the side with more room.
Ties choose the upper side. It then shrinks the step only when needed to fit the bounds.
All nodes must remain finite and distinct. Offset-rounding and polynomial-moment checks run before model calls.
A small conditioning estimate is diagnostic; it does not reject otherwise valid weights.

`StencilDifferentiationPlan::new` separates construction, model evaluation, and derivative assembly.
`evaluation_points()` stores sample blocks in order: a needed shared base, axial probes, then mixed-coordinate probes.
Only exactly nonzero derivative weights require rows. Axial rows serve either requested derivative order.
Mixed probes use nonzero first-derivative weights in both coordinates.
Thus a centered gradient needs two rows per free coordinate and no base row.
An all-fixed request still makes one zero-row model call to establish response-group widths.
The evaluation rows pass to the model or adapter in one call, or in consecutive calls of at most `evaluation_batch_size` rows.
A known base value that replaced the base row is not one of the `evaluation_points()`; `replaces_base_row()` reports this.

`sample_layouts()` returns each sample's `offset`, `size`, optional `base_row`, and coordinate records.
Each free coordinate has a `FittedCoordinateStencil`; fixed coordinates have `None`.
Records retain applied offsets, nodes, first/second weights, step, evaluation rows, and conditioning evidence.
Sample block sizes can differ. The removed scalar layout getters have no compatibility aliases.
Layout row indices are planned rows, so a replaced base row stays planned row 0 there.
`from_function_values` assembles stored output groups against these exact layouts without model calls.
`from_group_values` does the same for one group of several known base rows.
Original result offsets and physical steps describe the requested stencil; coordinate records describe its fitted form.
Derivative assembly divides by steps sequentially. It does not require a normal finite step product.
Disabling trace retention returns empty point and response matrices with declared widths.

`finite_differences_coefficients_with_diagnostics` adds a caller-selected conditioning threshold and a two-norm reciprocal condition estimate.
The estimate uses singular values of the raw polynomial moment matrix. A small value identifies sensitivity to input perturbations.
Ill-conditioned weights remain available when their finite polynomial checks pass. Native diagnostics never print or alter global warning state.
Stencil plans and results expose this evidence for caller-owned warnings, using Python's `1e-12` threshold.
The aggregate condition estimate is the minimum over applied stencils, or one when no stencil is applied.

`signal_derivative` accepts explicit spacing or a complete physical coordinate vector.
Its odd shifted stencils preserve the endpoint rules and use each window's derivative sample as the center.
Sequential step divisions retain representable derivatives when a direct step product would underflow.
Grid interval tolerance uses both coordinate roundoff and the interval magnitude, so a large origin cannot hide irregular spacing.
The result keeps derivative values and the worst reciprocal condition estimate across used windows.

## Signal filters

`low_pass_filter_first_order` and `derivative_with_low_pass_filter` follow the Python trapezoidal recurrences.
They accept irregular increasing time samples and clamp time constants to the largest interval.
This clamp prevents alternating transients. It is more conservative than the stability requirement.
Derivative startup uses polynomial interpolation at actual sample coordinates.
`startup_polynomial_degree` selects its positive degree and defaults to three.
The available sample count can reduce that degree.
`spencer_smoothing` combines fifteen-point interior weights with five-point edge filters and preserves three samples at each end.
These symmetric filters preserve cubic trends on uniform grids, but negative weights can overshoot abrupt transitions.

`filter_first_order` adds explicit clamp/error policy, startup overrides, and validated chunk continuation.
Continuation retains the effective time constant and rejects longer new intervals.

## Basic geometry and distances

Boxes support interpolation, unit coordinates, signed membership scores, and an owned bounds matrix.
Fixed box coordinates map to zero when matching and positive infinity otherwise, following Python conventions.
Scaled coordinate differences support some finite boxes whose raw domain widths overflow.
`box_relative_change` uses scaled differences so overflowing domain widths cannot hide nonzero face changes.
`bounding_boxes` returns included-point extrema and relaxed faces limited by projected excluded points.
Its relaxed result describes the supplied data and does not certify a feasible region.

`box_measure` multiplies a nonnegative factor by positive weighted side lengths, optionally relative to reference widths.
It validates every weight and reference before returning zero for a fixed coordinate or zero factor.
Binary fractions and separately accumulated exponents preserve compensating very large and very small widths.
Final overflow returns positive infinity; final underflow returns zero. An unrepresentable weighted exponent is an error.
`DesignBox.measure` rejects nonfinite final results. Workflow callbacks retain their own stricter finite-measure requirements.

`Ellipsoid` validates centers, positive semi-axes, and orthonormal local-to-global rotation columns.
Membership uses principal-axis coordinates. Quadratic forms separately validate inverse-square representability.
Circle, ellipse, sphere, and three-dimensional ellipsoid constructors use the Python rotation conventions.
Volume uses the unit-ball recurrence and logarithmic axis products.

`compute_affine_rank` returns the affine rank of a finite point matrix: the dimension of the smallest affine subspace
(a point, a line, a plane, and so on) that contains its rows. It equals the matrix rank of the offsets `x_i - x_0` from
the first row. No row gives rank 0. One coordinate gives 1 when `min < max` and 0 otherwise. More coordinates count the
singular values above `(max(rows, d) * eps) * s_max`; the small factor comes first, so a finite `s_max` cannot overflow.
`Ok(None)` means unavailable, never zero: a length, an offset, or a singular value exceeds the float64 range.
For example, `(0, 0)`, ten rows `(8e307, 0)`, and `(0, 8e307)` have finite offsets but an infinite singular value.
The tolerance grows with the row count, and the coordinates are not scaled. Zero columns and nonfinite entries are input errors.
`designopt_regions::compute_convex_hull` applies this test to its unique rows.

`PreparedDistanceMetric` fixes metric parameters before comparisons.
Supported metrics include Euclidean, squared Euclidean, Manhattan, Chebyshev, Minkowski, standardized Euclidean, Mahalanobis, cosine, and correlation.
Mahalanobis preparation validates positive definiteness and stores a Cholesky factor.
Singular metrics fail explicitly. No hidden fallback changes the geometry.
`PreparedDistanceMetric::from_population` estimates unbiased pooled variances or covariance exactly once.
Apply coordinate normalization before preparation and reuse the result for every participating comparison.
Singular or ill-conditioned estimates return input errors. Choose another metric explicitly when needed.
The `metric()` getter exposes the fixed parameters. Preparation never replaces the requested metric.
The `new` constructor keeps supplied statistical parameters authoritative.
Mahalanobis covariance and inverse covariance require a Cholesky factor and reciprocal 1-norm condition above `100 * EPSILON`.
Their symmetry allowance is `100 * spacing(max(abs(matrix)))`, measured over the complete matrix.
A supplied inverse covariance is already inverted. Preparation does not invert it again.
`pairwise_distances` returns one row per first point and one column per second point.
`pairwise_distances_with_workers` returns the same matrix and fills blocks of output rows on several threads.
Each output row depends only on its own first row and on shared read-only data, so every value keeps its bits.
The error is the first failing pair in row-major order, as in the serial fill. Small outputs stay serial.
`PreparedDistanceMetric::distances_from` compares one query with each row of a matrix.
Each of its values has the bits of the scalar `distance`, and the first failing row decides the error.
Decision algorithms that need the scalar rounding, such as nearest-neighbor paths, use it.
Stable norm and scaled cosine reductions support extreme representable distances.
Unrepresentable positive weighted products and squared distances return numerical errors instead of exact zero distances.

Pairwise batches validate finite input matrices once and reuse prepared metric data.
Ordinary Euclidean, squared Euclidean, and standardized Euclidean matrices use four positive squared-difference sums.
The final square root gives a norm. Squared Euclidean returns the sum directly.
Shorter sum chains avoid repeated stable hypotenuse calculations. Their rounding can differ from scalar `distance` results.
Numerical guards admit only normal, finite products and sums. They retain positive exact zeros and real nonzero distances.
A whole-input bound permits contiguous ordinary rows to skip repeated coordinate guards.
Strided rows use checked coordinate reductions. Extreme inputs and dimensions above 1024 retain stable norm calculations.
The earliest row-major pair error and its coordinate-error priority remain unchanged.
Standardized comparisons subtract coordinates before dividing by cached square roots of fixed variances.
Cosine and correlation batches prepare scaled coordinates and stable norms once per row.
Their temporary cache stores one scaled copy of each input row, plus row metadata.
Their pair products retain the scalar method's coordinate and division order.
Bounded contiguous Manhattan, Chebyshev, cosine, and correlation batches evaluate four independent pairs per coordinate loop.
Each pair retains its scalar reduction order and output bits. Packing adds one copy of the second input's relevant coordinates.
Undefined rows still fail at their original first pair. Empty pair matrices skip row-domain checks.
Bounded contiguous Mahalanobis batches subtract each input pair before applying the fixed factor.
Factor columns use contiguous temporary storage. Each column skips only exact leading zeros.
This retains the original transformed vector, including cancellation.
Triangular Cholesky factors retain their original nonzero product order.
Ordinary transformed vectors use four positive squared sums and a final square root.
Every nonzero transformed magnitude must lie in `[2^-450, 2^450]`. Otherwise, the vector keeps scalar-order hypot.
Compared with scalar hypot, guarded Mahalanobis norms use the conditional relative envelope `1024 * EPS * (d + 1)`.
Here `d` is the dimension, `EPS = 2^-52`, `u = EPS/2`, and `gamma(n) = n*u / (1 - n*u)`.
This assumes each library hypot has relative error at most `256*EPS` for nonzero exact norms.
Representable norms must return finite nonnegative results. Hypot of two zeros must return positive zero.
These are explicit library assumptions. Rust does not guarantee this precision on every platform.
Basic squared-sum arithmetic uses the ordinary round-to-nearest model with unit roundoff `u`.
Let `N` be the shared transformed vector's exact norm, `F` its guarded result, and `H` its scalar hypot result.
Then `|F-N| <= alpha*N`, with `alpha = gamma(d+8)`.
The library model gives `|H-N| <= beta*N`, with `beta = gamma(512*d)`.
Thus `|F-H| <= ((alpha+beta)/(1-alpha))*F < 1024*EPS*(d+1)*F` for widths `1..=1024`.
Independent checks against the true mathematical metric retain their separate quality budgets.
Whole-input coordinate and factor bounds exclude original product underflow and overflow before entering this path.
Coordinates must be zero or have magnitude in `[2^-256, 2^256]`; factor entries use `[2^-128, 2^128]`.
Width must lie in `1..=1024`. Other ranges and layouts keep the checked stable path.
Mahalanobis temporary memory uses factor coefficients, column starts, and four independent transformed-vector lanes.
Each lane keeps the original difference-first transformation and coordinate order.
Manhattan, Chebyshev, cosine, and correlation retain scalar result bits while calculating independent pairs together.

Nearest-point and boundary scans can first calculate bounded distance estimates, then refine possible winners with scalar arithmetic.
The same conditional library envelope bounds the difference from stable scalar norm reductions.
Overlapping or tied candidates receive the original scalar calculation before any selection update.
This preserves first-index ties, selected indices, and returned winning distance bits under that envelope.
Block-local row and column minima can exclude pairs that cannot win either comparison.
The original row-major strict updates still select the winners. Block size does not select a cheaper search policy.
Nearest-distance scans take query rows in blocks of at most one million pairs; only references beyond one million rows stream every pair.
Farthest-first selection updates its nearest distances after every accepted point.
Its bounded reference batch can store at most one million distance entries; larger batches retain streaming scans.
For ordinary norms, city-block, Chebyshev, cosine, correlation, and Mahalanobis distances, its range proof covers the
whole query set once instead of once per selected point. Cosine and correlation rows are also scaled once.
Extra estimate storage is bounded by the existing boundary block limit or that reference-batch limit.
Distance paths retain their stable scalar matrix and original tie rules.
Logical pair counts count compared point pairs. Internal rounding refinement does not count a pair twice.
Logical pair counts remain unchanged. Wall-clock timings can change.
Undefined zero-vector cosine and constant-vector correlation return numerical errors.

## Region point utilities

`prepare_distance_metric` selects authoritative supplied parameters or one pooled statistical estimate through `DistanceMetricSource`.
`RegionDistanceOptions` selects supplied or pooled metric preparation. Singular statistical geometry fails explicitly.
The removed degenerate-policy interface has no fallback or pseudoinverse alias.
`closest_points_with_different_labels` marks the nearest opposite-class neighbor of every sample.
`boundary_samples` combines these masks under its selected metrics. Its five defaults match Python's geometric choices.
One fixed population estimate serves every block. Block limits change stored matrix size and actual block counts, without changing tie rules.
Ties retain the lower original row index. Single-class inputs return no selected rows without preparing a metric.

`select_max_distance` chooses the query farthest from its nearest reference or earlier selected row at each step.
An empty reference population starts with query zero. Its initial infinite distance denotes absent references, not a computed metric failure.
`sort_min_distance` compares greedy nearest-neighbor paths from the requested leading starts and minimizes the longest segment.
Both use `PointDistanceOptions`, which defaults to pooled-box unit coordinates and Euclidean distance.
Coordinate normalization precedes metric preparation and changes origin-sensitive geometries such as cosine.
Fewer path starts reduce work and can worsen path quality. Neither greedy algorithm guarantees a global optimum.
Results retain effective metric parameters, normalization bounds, and actual pair counts. Path sorting stores the full quadratic-memory distance matrix.
Except for cosine and correlation, it computes one triangle of that symmetric matrix and mirrors it.
A start stops early once one of its segments reaches the best longest segment, because it can no longer win.

A `DistanceFunction`, also called a custom metric, replaces a named metric in the four `_with` selector variants:
`closest_points_with_different_labels_with`, `boundary_samples_with`, `select_max_distance_with`, and
`sort_min_distance_with`. A closure `FnMut(ArrayView2<f64>, ArrayView2<f64>) -> Result<Array2<f64>>` implements it.
It receives two blocks of rows, `first` and `second`, in the coordinates of the operation after any normalization,
and returns the `(n_first, n_second)` matrix of finite nonnegative distances: entry `(i, j)` is the distance from row `i`
of `first` to row `j` of `second`. Each entry must depend only on its own two rows, because the block size is not part
of the contract; a row-independent function gives the same selections for every block size.
The selection rules, ties, validation, and normalization are those of the plain functions. The two point selectors take
`normalize_dimensions` directly, because no metric is prepared.
The opposite-label selector passes negative blocks as `first` and positive blocks as `second`.
Farthest-point selection passes query blocks of at most one million pairs against all references, then all query rows
against the chosen row after each selection except the last. The path selector makes one call with all rows twice and
uses the returned `(n, n)` matrix without symmetrization, so a function need not be symmetric.
`boundary_samples_with` takes the union of `options.metrics` and then of each function.
A wrong returned shape is `InvalidInput`. A NaN, infinite, or negative entry is `Numerical`. An error of the function
propagates unchanged. Pair counts are the sums of the requested block sizes. A distance function adds no entry to
`BoundarySelectionResult::effective_metrics` and leaves `effective_metric` `None` in the point-selection results.
Metrics without a `DistanceMetric` variant, such as a weighted city-block, Hamming, or Spearman distance, use this form.
Hit-and-run thinning keeps named metrics and pooled statistics only.

`region_limit_line_search` probes bounded rays and refines observed state changes with interval halving, called bisection.
It reuses `RaySearchStrategy` and mutable `BoxRegionCriterion` callbacks, with optional complete row-level history.
Optional `batched_first_search` evaluates every initial probe in one call. It makes fewer calls but evaluates more rows.
Initial states can be true or false. Returned endpoint names describe agreement with that initial state.
No sampled change does not prove constant membership. Multiple crossings and narrow intervals can be missed.
Per-ray results distinguish absent predicates, undetected transitions, initial search limits, requested tolerance, refinement limits, and representational limits.
Work counters retain actual callback calls, rows, and per-ray refinement evaluations. Box-only queries make no callbacks.

`grow_positive_label_region` moves points outward and inward about the positive centroid in unit-box coordinates.
The centroid calculation sums the binary unit coordinates exactly using floating-point expansions.
An expansion retains rounding remainders as separate terms. It costs more arithmetic than an ordinary rounded sum.
For each coordinate, the exact numerator `n * point - positive_sum` determines its direction; `n` counts positive samples.
The common count cancels during L1 normalization. Exactly zero numerators stay stationary, including asymmetric nonconstant populations.
The returned centroid rounds the exact mean to nearest `f64`, with ties to even.
Directions use exact numerators before binary row scaling and final rounding, without an epsilon cutoff.
This preserves real normal and subnormal offsets even when the reported centroid rounds to an input point or zero.
Each nonzero radial direction has unit L1 length, the sum of absolute coordinate displacements.
Zero offsets remain stationary. Fixed coordinates remain unchanged.
Unrepresentable nonzero direction components return numerical errors instead of false zeros.
Unique moved points receive labels from their nearest original positive sample using separately prepared distance parameters.
The growth rate controls radial L1 displacement and the separate labeling threshold. Changing the metric changes labels without changing directions.
These sample-derived region utilities do not certify a physical feasible region.
`grow_positive_label_region` remains an existing native extension after removal of the target Python helper.
Its continued availability is not a target-parity claim.

## Masked-subset positions

A Boolean mask over a full list selects a subset: its true entries, in their order.
`convert_index_base(is_in_subset, query, direction)` translates zero-based positions between the two lists.
`IndexBaseDirection::SubsetToFull` (`"subset-to-full"`) reads subset positions and returns full-list positions
through the list of true positions. `IndexBaseDirection::FullToSubset` (`"full-to-subset"`) reads full-list positions
and returns subset positions through the running count of true entries minus one, a prefix sum.
For the mask `[true, false, true, false, true]`, subset positions `[0, 1, 2]` map to `[0, 2, 4]`, and full positions
`[0, 1, 2, 3, 4]` map to `[0, None, 1, None, 2]`. On the selected entries the two maps are inverse, and the conversion is exact.
`IndexQuery::Positions` holds positions, one query per column; each entry is converted on its own, so shape, order,
and repetitions stay. `IndexQuery::Mask` holds a Boolean mask over the source list, one query per column; its result has
`k` rows, the largest true count of one column, and shorter columns end with `None` padding.
`IndexBaseConversion::positions` marks an unavailable position with `None`: a full position outside the subset, or padding.
`IndexBaseConversion::mask` is the `(n_destination, p)` destination mask of every available position; it cannot show order.
The direction has no default, and its names follow the choice-name rule of `designopt_core::choice_names`. A one-dimensional query is one column.
An empty mask, a position at or above the source length, and a Boolean query without one row per source entry are input errors.

## Structured grids and classification

`compute_design_space_grid_value` evaluates scalar primary and optional secondary outputs over one to three free coordinates.
Grid counts accept one shared value or one value per free coordinate.
NaN fixed-variable entries mark free coordinates. Other entries must be finite and within the domain.
A single grid level uses its interval midpoint. Larger counts include both bounds.
Two-dimensional and three-dimensional grids follow Python meshgrid xy indexing.
Returned data keeps full design rows, raw output groups, structured grids, and optional typed caller metadata.
Invalid fixed slices fail before model evaluation.

`confusion_matrix` returns Boolean classification masks with the input label shape.
`classification_metrics` calculates accuracy, precision, recall, specificity, F1, balanced accuracy, error rates, and Matthews correlation.
Boolean true is the positive class. `ClassificationCounts` also accepts finite nonnegative externally weighted counts.
Undefined ratios return NaN, following Python. A missing participating population does not become a zero score.
`classification_membership_metrics` reduces four Boolean membership arrays along sample axis zero.
Its nine metric arrays preserve every remaining test dimension, including scalar outputs from one-dimensional memberships.
Matthews correlation uses the factored form `(sqrt(tp)/sqrt(tp+fp))*(sqrt(tp)/sqrt(tp+fn))*(sqrt(tn)/sqrt(tn+fp))*(sqrt(tn)/sqrt(tn+fn))`
minus the same product of the error counts. Each factor lies in [0, 1], so no product overflows and a tiny count beside a huge count is kept.
Empty sample populations retain NaN ratios. Membership arrays need not form mutually exclusive masks, following Python's count interface.

## Opt-in parallel loops

`designopt_core::parallel` runs independent work items on several threads when a caller asks for it.
`WorkerCount` gives the number of threads. Its default, `WorkerCount::ONE`, runs every item on the calling thread in input order.
`map_ordered` and `try_map_ordered` return one output per item, at the position of its item.
`try_map_ordered` returns the error of the lowest failing index, which is the error that a serial loop returns.
`item_stream(seed, item)` returns one ChaCha8 random stream per work item.

Results do not depend on the worker count when each item depends only on its own input.
The functions keep each output at its input position, so a reduction in input order gives the serial value.
A shared random stream breaks this property, because the order of draws then depends on the schedule.
A parallel random method therefore uses one stream per item.
The loops use `std::thread::scope`, so workers can borrow the caller's data. No thread pool lives between calls.
A thread start costs some tens of microseconds, so a parallel loop pays only for items that take clearly longer.

## Number text in progress records

`format_general(value, precision)` writes a value with `precision` significant digits in the general format,
the `%.<precision>g` conversion of C. DesignOptPy writes its progress records with `%.6g` and `%.3g`,
so the native records use `format_general(value, 6)` and `format_general(value, 3)` and get the same text.
The function rounds the value once, and the decimal exponent `x` of the rounded value selects the notation.
Exponent notation applies when `x < -4` or `x >= precision` (`1.23457e+06`, `1e-05`). Fixed notation applies otherwise (`0.333333`, `10`).
Both notations drop trailing zeros. NaN gives `nan`, the infinities give `inf` and `-inf`, and a negative zero gives `-0`.
Precision 0 counts as 1. The function caps the precision at 800 digits, because every finite `f64` has at most
767 significant decimal digits. The cap changes no text and avoids the panic of the Rust formatter above precision 65535.
`tests/general_number_format.rs` compares the function with Python texts in `tests/data/reference-vectors`.

## SHA-256 digests

`sha256_hex(bytes)` returns the SHA-256 digest of one message as 64 lowercase hexadecimal digits,
the text of Python `hashlib.sha256(bytes).hexdigest()`. `Sha256` hashes a message that arrives in pieces:
`Sha256::new()` (or `Sha256::default()`) starts an empty message, `update(bytes)` adds the next bytes,
and `finish()` returns the 32 digest bytes. The digest does not depend on how the message is split.
SHA-256 (FIPS 180-4) gives equal digests for equal messages, and no collision of two different messages is known,
so a digest identifies a message in practice. A digest is not a signature: anyone who changes a message can compute its new digest.
X-Ray identifies stored observations with it, and `designopt_plotting::batch::export_component` shortens long folder names with it.
`tests/sha256_digest.rs` checks the published FIPS 180-2 test vectors.

## Staged renames

`rename_staged(staged, destination)` renames a complete staged file or folder onto its destination with `std::fs::rename`.
`retry_staged_rename(attempt)` applies the same rule to any one rename attempt, such as `tempfile::NamedTempFile::persist`.
On Windows, an attempt that fails with the access-denied error (Windows error 5) or the sharing violation (Windows error 32)
is tried again after waits of 10, 20, 40, 80, 160, 320, 640, and 640 ms (1.91 s in all).
Then the error of the last attempt is returned unchanged. On other systems, and for other errors, the functions make one attempt.
Windows refuses to rename a file, or a folder that holds a file, while another process holds that file open without permission to delete it.
Virus scanners and the search indexer open new files for a short time, so a short retry usually succeeds.
The bound keeps a lasting refusal from stalling the caller. `designopt-io`, `designopt-plotting`, `designopt-examples`, and `designopt-xray`
publish their staged output through these functions; on other systems than Windows, the X-Ray bundle export keeps its earlier retry of `PermissionDenied`.
DesignOptPy `designoptpy.core.io.rename_staged` has the same rule.

## Qualification

Run `cargo test -p designopt-core` from `designoptrs` with the toolchain environment in `../../PORTING.md`.
Behavior tests live in `tests`.
This crate does not yet claim full feature parity with DesignOptPy.
