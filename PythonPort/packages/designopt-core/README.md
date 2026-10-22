# designopt-core

`designopt-core` provides shared DesignOpt algorithms and data interfaces.
An interface specifies the accepted inputs, callable methods, and returned values.
A callable is a function or object that accepts a parentheses call.
Classes can provide the required methods without a shared parent class; this is structural typing.
Install and version this component independently. Import it through `designopt.core`.

After publication, install it with `python -m pip install designopt-core`.
From the source workspace, use `uv sync --package designopt-core`.
To install the complete family, use `designopt`.
That distribution includes X-Ray and optional workbook and color-palette support.
See the [workspace documentation](../../README.md) for development and release procedures.

## Conventions

Core arrays use sample-major shapes: each row represents one sample, and each column one variable or response.
Indices are zero-based: the first index is 0.
`designopt.core.arrays` holds the shared array aliases `FloatArray`, `BoolArray`, and `IntArray` and the conversion helpers.
`designopt.core.arrays.as_integer_array` checks original values before integer conversion.
This prevents fractional truncation and integer overflow from changing indices.
`designopt.core.validation.validate_integer` checks one integer control, such as a count, a work limit, or a seed.
It accepts a Python or NumPy integer and returns a built-in `int`.
A value of the wrong type, such as a Boolean, a float, or text, raises `TypeError`.
An integer below the required minimum raises `ValueError`.
Converting inputs to a required numeric representation is coercion.
Real-valued validators reject complex data before coercion can discard imaginary components.
A supplied function invoked by another function is a callback.
An adapter changes a callback's calling or result convention to match an interface.
Unavailable or unprocessed information is `None`. Numeric zero is a processed value.

## Requirements, deficits, and scores

A requirement limits a measured response, such as a stress or a distance.
A deficit is a signed distance from the allowed measure limits: positive violates a limit; nonpositive satisfies it.
`measure_to_deficit` divides each limit difference by a positive normalization factor `s`:

```text
d_lower = (lower_limit - measure) / s
d_upper = (measure - upper_limit) / s
```

It applies each positive weight `w` to the corresponding normalized limit difference `d`.
It uses `w*d` when `d > 0` and `d/w` otherwise, then selects the larger weighted lower/upper difference.
For weight 2, differences -2 and 2 become -1 and 4.
Increasing a weight raises violations and moves satisfying margins toward zero.
Positive weights preserve feasibility signs in exact arithmetic. Rankings and the controlling limit can change.
An absent limit is NaN, `-inf` for a lower limit, or `+inf` for an upper limit.
A lower limit of `+inf` or an upper limit of `-inf` admits no measure. It is a configuration error, so `measure_to_deficit` raises `ValueError`.
It does not label every design as rejected by the model.

`deficit_to_label_score` turns deficit rows into labels and ranking scores.
A row is good when every deficit is at or below zero.
By default, a good row scores the negative weighted geometric mean of its margins.
A bad row scores the weighted Euclidean norm of its positive violations.

```python
import numpy as np
from designopt.core.evaluation import deficit_to_label_score

label, score = deficit_to_label_score([[-3.0, -12.0, -np.inf]], [2.0, 2.0, 200.0])
print(label, score)  # [ True] [-6.]
```

The third requirement is inactive, so only the first two margins count.
Their geometric weights normalize to one half each, and `sqrt(3 * 12) = 6`.
Scaling all geometric weights by the same positive factor leaves the score unchanged because their relative weights stay equal.
Geometric weights are normalized over active requirements in each row.
Every built-in good scorer returns `-1` when all requirements are inactive or the row has no requirements.
A `(2, 0)` deficit matrix therefore gives two good labels and two scores of `-1`.
Violation norms use absolute weights and stable reductions to preserve representable extreme magnitudes.
The violations `[6e200, 8e200]` give a bad label and the norm `1e201`.
Custom good and bad scorers can replace the defaults. Labels always come from the deficits, not from a score's sign.

Requirement scoring treats negative-infinity deficits as inactive requirements.
Raw negative infinity satisfies an upper-only requirement; a finite lower limit rejects it.
By default, raw positive infinity satisfies a lower-only requirement, and a column without active limits gives `-inf`.
A model can also return `+inf` to reject a design. `reject_positive_infinity=True` on `measure_to_deficit` or `DeficitConversionPolicy` serves this case: every raw `+inf` measure then gives a `+inf` deficit, whatever the limits.
The `designopt.sso` mapping evaluator and the surrogate uncertainty validators set it.
Mapping results preserve signed infinity but reject NaN.
Positive infinity explicitly rejects the affected requirement group and receives a false label and positive-infinity score.
`DesignEvaluation.model_rejected` combines explicit rejection from both deficit groups.
Surrogate predictions remain finite; numerical prediction failures cannot become structural rejection signals.
`finite_solver_residuals` supplies a finite solver view while raw evaluations retain the original signals.
Adapters must also keep an unweighted rejection inequality and independently qualify the returned raw model result.

### Normalization and reusable policies

`measure_normalization_factor` returns one positive factor per measure column.
An explicit factor takes precedence. Otherwise, the order is the finite limit span, the absolute upper limit, and the absolute lower limit.
With `normalize_with_measure=True`, the observed range and then the absolute mean follow.
The final fallback is one. Observed statistics ignore nonfinite response signals.
Positive scaling changes deficit magnitude without changing its satisfaction sign.

`DeficitConversionPolicy` stores limits, normalization factors, and directional weights for `measure_to_deficit`.
`DeficitScoringPolicy` stores ranking weights, good and bad scorers, and their options for `deficit_to_label_score`.
These conversion weights are separate from the scoring weights.
Both policies store independent copies of their values.
Observed statistics change from batch to batch.
To compare batches on one scale, derive the factors once from a chosen reference batch.
Then pass those factors explicitly in a `DeficitConversionPolicy` for the later batches.

## Evaluator and mapping results

An evaluator returns requirement deficits from `evaluate(samples)`.
A mapping returns raw measures from `response(samples)` or as a plain function.
`designopt.core` owns one contract for these results.
Every package converts them with the same two functions, `coerce_evaluation` and `coerce_mapping_result`.

`coerce_evaluation(value, n)` accepts three forms:

- a `DesignEvaluation`;
- a tuple `(performance_deficit[, physical_feasibility_deficit[, metadata]])`;
- an object with the attributes `performance_deficit`, `physical_feasibility_deficit`, and `metadata`.

`coerce_mapping_result(value, n, *, finite=False)` accepts three forms:

- a `MappingResult`;
- a tuple `(performance[, physical_feasibility[, metadata]])`;
- a bare array, which is the performance group alone.

A `response` method and a plain mapping function return the same forms. Other values raise `TypeError`.
The protocol return types name these forms. `BottomUpMapping.response` and `FunctionalDesignMapping.response` return a `MappingResponse`: the three mapping forms.
`DesignEvaluator.evaluate` returns an `EvaluationResponse`: a `DesignEvaluation` or the tuple form. `coerce_evaluation` also accepts the attribute-object form; the protocol type does not name it.
`coerce_evaluation` rejects a bare array and a measure result, such as `MappingResult`.
`coerce_mapping_result` rejects a deficit record, such as `DesignEvaluation`.
`finite=True` also rejects infinite measures. Surrogate regression training and surrogate predictions use it.

An output group, also called a channel, is the performance or the physical-feasibility part of a result.
Its columns are requirements for deficits and measured quantities for measures.
Both functions apply one shape rule to each returned group, implemented by `designopt.core.arrays.as_output_group`.
For `n` requested designs:

| Returned group | Result |
| --- | --- |
| Matrix with `n` rows | Unchanged |
| Empty vector, such as `[]` | `(n, 0)`: the group has no columns |
| Vector with `n` entries | `(n, 1)`: one column |
| Vector with `k` entries, for one design | `(1, k)` |
| Scalar, for one design | `(1, 1)` |

For example, `coerce_mapping_result(([1.0, 2.0, 3.0], []), 3)` returns a `(3, 1)` performance matrix.
Its physical-feasibility matrix has shape `(3, 0)`.

Any other shape raises `ValueError`. NaN always raises `ValueError`.
A deficit group returned as `None` becomes `(n, 0)`: that group has no requirements.
A measure group returned as `None` stays `None`: the mapping did not produce it.

These rules keep each result row paired with the design that produced it.
An empty vector holds no value for any design.
Its only consistent meaning is "no columns", and the request supplies its row count.
A vector becomes a column only when its length equals the request size. It becomes a row only for one design.
A bare array is accepted for a mapping, because a mapping always has a performance group first.
It is rejected for an evaluation, because it does not state which deficit group it holds.
Measures are rejected where deficits are required, and deficits where measures are required.
A raw measure read as a deficit gives wrong satisfaction signs and scores.

`DesignEvaluator` is runtime-checkable.
`isinstance(value, DesignEvaluator)` checks only that `value` has an `evaluate` attribute.
Evaluator and mapping protocols take the input batch as a positional argument.
Caller-supplied objects can therefore name that parameter freely.

`evaluate_samples(function, samples, vectorized=..., output_shape=...)` calls a function once with all rows or once per row.
An empty per-row batch requires an explicit `output_shape`; without one it raises `ValueError`, because no output layout has been observed.
The declared trailing dimensions are preserved. `output_shape=()` declares a scalar result stored as one column.

### Mapping adapters

`CallableMapping` wraps a system function and an optional separate physical-feasibility function.
Each function has its own parameter payload, and metadata from both calls is retained.
`FixedVariableMapping.from_mask` accepts a Boolean mask of the fixed variables.
`transform_design_data` converts full bounds, an initial design, and component indices to the free-variable representation.
`SurrogateMapping` presents fitted surrogate models as a mapping and retains each model's prediction details.
`CallableMapping` and `SurrogateMapping` are frozen: a field cannot be reassigned after construction, so the construction checks hold for every call.
They do not copy supplied functions, models, or parameter objects. A change to such a mutable object changes later responses.

`ContinuousVariableMapping.from_design_spaces` describes functional variables, such as a stiffness profile along a bar.
It expands functional bounds, initial values, and component indices over a configurable number of free interpolation nodes.
Interpolation estimates values between support locations. Extrapolation evaluates beyond the outer support locations.
The default interpolator is the shape-preserving piecewise cubic Hermite interpolating polynomial (PCHIP), with extrapolation.
One support point gives a constant function. `interpolator_factory` and `interpolation_options` replace the default.
Fixed interpolation constraints replace free nodes at the same locations.
Bounds, initial values, and component indices then describe the remaining free values.
Repeated fixed constraints with equal values merge. Conflicting values at the same location are rejected.
A fully fixed functional variable exposes zero free values and still produces a callable interpolation function.
This keeps the function available while removing independent values that cannot change.
`ContinuousVariableMapping.from_design_spaces` accepts `FunctionalDesignMapping` or a callable receiving functional designs.
A `FunctionalDesignBatch` is a sequence of design rows.
Each row is a tuple with one real-valued interpolation function per functional variable, instead of numeric values.
Each supplied output group must return one measure row per design.

## Geometry and region search

Geometry objects are constructed first and then queried.
For example, `ellipse_2d`, `circle_2d`, `ellipsoid_3d`, and `sphere_3d` return an `Ellipsoid`:

```python
from designopt.core.geometry import ellipse_2d

ellipse = ellipse_2d(center=[0, 0], semi_axes=[2, 1])
print(ellipse.normalized_radius_squared([[0, 0], [2, 0]]))  # [0. 1.]
```

The call form `(samples, parameter_vector)` is not accepted.

`Box.interpolate` maps unit coordinates to points between the bounds.
For opposite-sign bounds, it uses the convex combination `(1 - u) * lower + u * upper`.
This combination stays finite for any finite bounds, even when the full width `upper - lower` overflows.
Scaling each unit coordinate and adding its lower bound forms an affine transformation.
Per-coordinate bounds apply across sample rows through NumPy broadcasting, which expands compatible shapes during arithmetic.
An axis with one entry is a singleton dimension; NumPy can expand it to match a longer compatible axis.
Ellipsoid membership uses local principal-axis coordinates divided by the corresponding semi-axis lengths.
Principal axes are perpendicular directions aligned with the ellipsoid.
Each semi-axis length runs from the center to the boundary.
It does not require the explicit quadratic-form matrix.
The section "Supported numeric domain" states the radius and `quadratic_form` signals outside the domain.
A convex-hull facet is a boundary face.
Facet construction requires points that span every coordinate direction.
`ConvexPolytope` checks that each facet equation passes through its facet vertices and keeps every hull point inside,
within a rounding allowance. Equations that fail a check raise `HullConsistencyError`, a `ValueError`.
These checks are local. They do not detect a missing facet, which lets classification accept points beyond that facet.
A caller that constructs `ConvexPolytope` directly must therefore supply the complete facet set, as `convex_hull` does.
Qhull rounds each facet normal, so a nearly coplanar point can lie slightly outside the plane through the facet vertices.
`convex_hull` therefore keeps the Qhull normal and sets the offset to `-max(points @ normal)`.
Each plane then passes through the outermost point, and every point satisfies every facet inequality.
Membership changes only for points within this rounding distance of a facet.
`ConvexPolytope.classify` places each plane at the stored offset or at the outermost stored point, whichever lies farther out.
It measures projections from a facet vertex, so a common translation of all coordinates does not change the rounding.
`convex_hull` also raises `HullConsistencyError` when Qhull fails. For nearly degenerate points, the rounded normal
can also leave a facet vertex farther inside its plane than the allowance.
A caller that computes a hull from its own points can therefore report this error as unavailable geometry.
Linear-programming (LP) membership also supports segments, planes, and single-point hulls.
The LP method tests whether nonnegative weights that sum to one can express each query as a convex combination.
LP membership scores are `-1` for feasible, `1` for infeasible, and `NaN` for another solver status.
A false membership label with `NaN` is inconclusive. It does not prove that the query is outside the hull.

### Distances, boundary searches, and growth

Distance selection, boundary extraction, and path traversal estimate missing variances or covariance once from the pooled operation population.
Variance measures squared spread along one coordinate. Covariance measures how coordinates vary together.
Mahalanobis distance uses inverse covariance to account for their joint variation.
Reusing those parameters keeps distance comparisons consistent across rows, blocks, and selection steps.
By default, a singular estimate raises `ValueError`.
To use Euclidean distance after a singular estimate, select `degenerate_distance_policy="euclidean"` explicitly.
The `"pseudoinverse"` policy also permits Mahalanobis distance with a singular covariance matrix.
A singular matrix has an unresolved zero direction and no ordinary inverse.
A pseudoinverse inverts its nonzero directions and leaves unresolved directions zero.
Supplied variance and inverse-covariance arrays must pass validation. The functions do not repair invalid parameters.
`designopt.core.regions.prepare_distance_metric` exposes the same pooled parameters to consumers that process one row or block at a time.

Successful distance rankings use finite nonnegative distances.
An undefined distance, such as a cosine distance to a zero vector, or an unrepresentable separation raises `DistanceMetricError`.
The default `normalize_dimensions=True` translates and scales columns, which changes origin-sensitive geometry.
For cosine distance, it can create a zero vector. Select `normalize_dimensions=False` when the original origin is meaningful.
Rescale coordinates when their separation cannot be represented.

`sort_min_distance` builds paths by repeatedly visiting the nearest unvisited row, a greedy rule.
It tries every row as a start by default and returns the path with the smallest maximum segment.
`n_initial_points` tries only that many leading rows. It saves work and can give a worse path.
The result is always a permutation of all rows, and the first segment distance is zero.
Comparing starts improves the heuristic but does not guarantee a globally optimal path.

`region_limit_line_search` returns a sampled and refined bracket of different membership states along each bounded ray.
The default `first_search="bracketing"` probes exponentially increasing steps before repeated interval halving, called bisection.
The `"linear"` policy probes equally spaced steps; `"none"` probes only the box boundary before refinement.
A nearest-boundary interpretation requires one membership transition along the ray.
Multiple transitions or narrow intervals can fall between probes. No sampled change does not prove that no transition exists.

`grow_positive_label_region` normalizes radial directions by the sum of absolute coordinates, the L1 or Manhattan norm.
Before box truncation, a nonzero ray move has L1 length `growth_rate`.
For direction `[0.5, 0.5]` and rate `0.2`, the move is `[0.1, 0.1]`.
Box truncation can shorten a move; a zero offset produces no radial displacement.
Labeling separately compares nearest-positive-sample distances under the selected metric, which defaults to Euclidean distance.
The same `growth_rate` supplies that distance threshold. Changing the metric can change labels without changing radial moves.

## Numerical differentiation

`designopt.core.numdiff.gradient` and `hessian` estimate derivatives of a sample-major callback by finite differences.
A finite difference combines responses at offset points, called a stencil, with fixed weights.
Returned tensors put output axes before derivative directions:

| Function | `values` shape |
| --- | --- |
| `gradient`, `gradient_from_function_values` | `(n_samples, n_outputs, n_dimensions)` |
| `hessian` | `(n_samples, n_outputs, n_dimensions, n_dimensions)` |

For one output, a gradient row holds the first derivatives with respect to the design coordinates.
For several outputs, these rows form a Jacobian, with one derivative row per output.
Each output's Hessian holds its second derivatives with respect to pairs of coordinates.
The `hessian` result also retains `gradient_values`.
Results also retain the evaluation points, function values, relative stencil points, and step sizes.
Set `retain_evaluation_trace=False` to return shaped empty evaluation-point and response matrices.
The derivative, step, and stencil evidence stays available.
Empty batches with a known output width keep these axes.
A design with no free dimensions has an empty derivative tensor with the required shape.
Declare an empty output width with an `(0, n_outputs)` matrix and the dimensions with an `(0, n_dimensions)` step matrix.

`hessian` uses the default absolute step `1e-4`.
`gradient` infers its default base step from its stencil as `epsilon**(1/m)`, where `epsilon` is float64 machine precision.
The degree `m` identifies the first uncancelled stencil moment beyond the reproduced polynomial degrees.
A stencil moment sums each weight times its offset raised to that degree.
For smooth functions, the truncation error of the first derivative scales as `h**(m-1)`.
Response rounding error grows roughly as `epsilon/h`.
Balancing these terms gives `h` proportional to `epsilon**(1/m)`.
The three-point centered stencil `(-1, 0, 1)` has `m=3` and a cube-root scale.
The two-point forward stencil `(0, 1)` has `m=2` and a square-root scale.
This heuristic omits unknown derivative magnitudes, response scale, and function noise.
It does not guarantee an accurate derivative or an optimal step.

A small absolute step can disappear or round substantially at a large coordinate.
Both functions check the realized offsets before calling the function.
The section "Supported numeric domain" states the resulting `ValueError` signals.
The checks detect loss from numeric representation. They cannot certify derivatives from noisy or poorly scaled callbacks.
Use relative steps or nondimensional coordinates when a physical coordinate has a large origin:

```python
from designopt.core.numdiff import gradient, hessian

linear = gradient(lambda rows: rows[:, 0] - 1e20, [[1e20]], use_relative_step_size=True)
print(linear.values)  # [[[1.]]]

# This binary step is exactly representable at the chosen large origin.
quadratic = hessian(lambda rows: (rows[:, 0] - 1e10) ** 2, [[1e10]], step_size=2**-10)
print(quadratic.values)  # [[[[2.]]]]
```

Relative scaling multiplies the base step by the coordinate's absolute magnitude.
It keeps the base step as a minimum near zero.
The default absolute step fails for the first example, because `1e20 + h` rounds back to `1e20`.
Alternatively, differentiate a function of a dimensionless coordinate and convert the derivatives with the declared physical scale.
The bounded point algorithms use their own relative-step stencils; see the
[point README](../designopt-point/README.md#finite-difference-derivatives).

## Sampling, grids, integration, and signals

Each random sampler requires the keyword `rng`: a NumPy `Generator`, an integer seed, or `None`.
`numpy.random.default_rng` converts it: a Generator is used directly, an integer seed creates a new seeded generator, and `None` draws fresh operating-system entropy.
Their algorithms and random values follow the Python implementations.
Each generator retains state that determines later draws. Reusing its initial state reproduces its draws.
`designopt.core.sampling` provides random, full-factorial, Latin-hypercube, and hit-and-run samplers.
Latin-hypercube sampling uses SciPy optimization and candidate ranking.
Each coordinate initially places one sample in each marginal interval, called a stratum.
Randomized coordinate descent (`random-cd`) preserves those strata.
Lloyd optimization and feasibility rejection can remove the final design's Latin property.
SciPy's Latin-hypercube sampler does not draw from the supplied generator itself. It spawns a child generator from the generator's seed sequence, which changes the spawn count but not `rng.bit_generator.state`.
Restoring only that bit state therefore does not replay a Latin-hypercube design. Pass a full copy of the generator made before the call with `copy_generator(rng)`, or the same integer seed again.
`copy_generator` copies the seed sequence and the bit state with every supported NumPy version. `copy.deepcopy(rng)` keeps the seed sequence only with NumPy 2.0 and later; NumPy 1.26 gives the copy a new seed sequence.
Some generators have no seed sequence: a Philox built with an explicit key, such as `Generator(Philox(key=42))`, and an MT19937 from legacy `RandomState` seeding.
They cannot spawn children, so a Latin-hypercube call raises an error for them. `copy_generator` gives their copies no seed sequence too, so a copy fails in the same way and never spawns from fresh entropy.
Another seed source, such as a user-defined `ISeedSequence`, makes `copy_generator` raise `TypeError`.

`compute_design_space_grid_value` evaluates a callback on a structured grid with one to three free dimensions.
NaN entries of `fixed_variables` mark free dimensions; finite entries fix the others.
Single-point design grids and initialization scans use the interval midpoint.
One `role` selects the callback convention:

| `role` | Accepted callback result |
| --- | --- |
| `"scalar"` (default) | One scalar channel |
| `"objective"` | Values, or `(values, metadata)` |
| `"constraint"` | Inequalities, or `(inequalities, equalities[, metadata])` |

Constraint results always contain an inequality grid and an equality grid.
An absent equality channel keeps its coordinates without inventing equality values.
`callback_options` supplies keyword arguments in every role.

`integrate_runge_kutta` integrates an ordinary differential equation (ODE) over the supplied time points.
`RungeKuttaMethod` selects forward Euler, Heun, midpoint, third-order, fourth-order, 3/8-rule, or fixed-step Dormand-Prince coefficients.
Integration uses the supplied time intervals and an explicit Runge–Kutta coefficient table, without adaptive error control.
The Dormand-Prince method therefore uses fixed steps and has no adaptive step-size control.
For a single-time state query, `integrate_runge_kutta` returns the initial state without calling the derivative.
To request validated auxiliary data at that time, set `evaluate_auxiliary_outputs=True`.
For multiple times, the default `None` collects available auxiliary output groups and requires consistent output-group presence and shape.
The value `False` returns states alone.

`designopt.core.signal` provides a first-order low-pass filter, a low-pass filtered derivative, and Spencer smoothing.
Both filters use the time constant `max(filter_time_constant, largest sample interval)`, so a smaller requested value has no effect.
This clamp keeps the weight of the previous output nonnegative. It so prevents a homogeneous transient, the part of the output set by the initial value, that alternates sign from sample to sample. For a constant input, such a transient makes the output alternate around the input.
The trapezoidal recurrence is stable for every positive time constant; the clamp does not serve stability.
Spencer smoothing preserves the first and last three values, including at the minimum supported length of nine.
Its interior weights and polynomial edge filters smooth the remaining signal.

## Records, files, and plots

Public result and option records hold independent, read-only snapshots of their arrays and nested containers.
These records are immutable: ordinary code cannot change them after construction.
`snapshot_value` applies the same copy rule for other consumers.
Arrays become read-only copies, mappings become read-only mappings, sequences become tuples, and sets become frozensets.
Copying nested containers recursively is deep copying. Other objects, such as supplied functions, keep their identity.
Record equality compares the same concrete record type field by field, with exact array shapes and contents.
Corresponding NaNs compare equal as unavailable markers; equality uses no numerical tolerance.
Fields declared opaque keep the caller's object and compare by identity.
These records are unhashable: they cannot be dictionary keys or set members.
Pickle round trips restore the read-only snapshots.
A saved function reference does not prove that later imported code has the same behavior.
Closures and external handles are not portable; archive values and their provenance explicitly.

`InputLimits` limits untrusted file input: file bytes, ZIP archive members and expansion, table extents, text length, and spreadsheet literals.
Workbook readers, the spreadsheet literal parser, and the `designopt.sso` batch-table reader take one `InputLimits` object.
Each reader applies the given limits as they are, including limits raised above the defaults.
A reader rejects input that exceeds a limit before it creates the related data.
The spreadsheet literal parser reads data values only; it never executes input expressions.
Numerical and plotting functions take no input limits.
Their method options, such as sample counts, iteration budgets, and grid sizes, set their work.

`designopt.core.io.staged_output_files` writes outputs to temporary sibling files.
A normal exit from its `with` block replaces every destination; an exception leaves the prior files untouched.
A context manager controls setup and cleanup for a Python `with` block.
It backs up existing files first and restores prior bytes if a handled replacement fails.
It rejects overlapping paths, directories, and symbolic-link destinations.
If recovery also fails, an exception group lists the retained backups for manual recovery.
The contract does not provide process-crash recovery, reader isolation, or locks.
`save_figure`, `save_print_figure`, and `save_gif_video_3d_azimuth_rotation` use this contract for their output sets.
Caller-supplied figures remain open.
After a failed export, `save_print_figure` restores figure size, background color, and properties selected through `figure_options`.
It does not store a graphical window position, so supported window movement can remain.
Rotation export restores the original camera view.
Matplotlib's `savefig_options` override basic export defaults, including dots per inch (DPI).
The export functions write no reopenable figure files and change no global graphics defaults. Export portable formats instead.
These are renderer, content type, page layout, paper-position mode, EPS language level, EPS preview, EPS color space, and the `eps-b&w` format.

`RunArchive` creates a unique results folder below `root/RESULTS`, copies selected input files, and can capture console output.
`RESULTS` and its category folder must be ordinary directories below the resolved root. A symbolic link or Windows junction at either level raises `ValueError` before anything is written through it.
Archive requests are relative paths resolved inside the search roots; links that leave a root are rejected.
An active instance cannot be entered again. After exit, the instance can be reused.

`colormap_viridis` and `colormap_cmocean` return ordered red, green, and blue (RGB) rows with shape `(n_levels, 3)`, normalized to [0, 1].
Both preserve the source table when `number_levels=None` and use linear interpolation by default for requested levels.
Their function help lists constant, polynomial, and slope-based interpolation choices and the accepted SciPy options.
Higher-order interpolation can exceed the channel range; the result clips each channel to [0, 1].
`colormap_cmocean(invert=True)` uses its dedicated inverted palette data from the optional cmocean package.
Paul Tol's nightfall and iridescent intermediate colors follow his
[Figure 14 and Figure 20 definitions](https://sronpersonalpages.nl/~pault/).

## Supported numeric domain

The supported numeric domain is ordinary engineering magnitudes in double precision.
The functions below use their plain formulas. They do not rescale sums, products, or differences that leave the float64 range.
Outside the domain, a local check raises `ValueError` that names the quantity.
A normal float64 number is finite and at least about 2.2e-308 in magnitude.
A subnormal number is smaller and has fewer significant bits.

- Finite differences in [`numdiff.py`](src/designopt/core/numdiff.py) divide a weighted response sum by a step product.
  The product is `h` for a gradient, `h_i*h_j` for a Hessian, and `h**k` for a k-th signal derivative.
  A step product that is not a normal float64 number raises before the function is called.
  A step that collapses, overflows, or rounds by more than `1e-4` of its size at the base coordinate also raises before the call.
  That error names `step_size`.
  A derivative that is not finite raises and names its sample, output, and dimensions.
  Derivative weights sum to zero, so the weighted sum first subtracts the first response.
  This keeps a large constant response offset out of the sum and reduces cancellation error.
- Ellipsoid membership in [`ellipsoid.py`](src/designopt/core/geometry/ellipsoid.py) uses `sum(((x - center) @ rotation / semi_axes)**2)`.
  A squared normalized radius that is not finite raises and names its sample.
  `quadratic_form` raises when an inverse squared semi-axis underflows to zero or the matrix is not finite.
- `measure_to_deficit` uses `(lower_limit - measure) / factor` and `(measure - upper_limit) / factor`.
  A deficit that is not finite for a finite measure and a finite active limit raises.
  Conversion skips inactive limits before subtraction, so matching infinities cannot produce NaN.
- `convert_base10hexcode_to_rgb` divides each channel by `16**number_digits - 1`.
  A channel width above 255 hexadecimal digits makes this scale infinite and raises.
- Classification ratios divide plain count sums. For example, precision is the true-positive count divided by the sum of true-positive and false-positive counts.
  These count ratios return `NaN` when their denominator is zero.
  A count sum that is not finite raises `ValueError` that names the metric.
- `Box` in [`box.py`](src/designopt/core/geometry/box.py) uses the side length `upper - lower`.
  `Box.measure` multiplies the side lengths. `Box.unit_coordinates` uses `(x - lower) / (upper - lower)`.
  `grow_box` moves each face by `growth_rate` times the design-space side length.
  A side length, a measure, or a unit coordinate of a nonfixed dimension that is not finite raises.
  `points_in_box` and `Box.classify` use unit coordinates, so they raise for such a box too.
  `Box.lengths` returns an infinite side length when `upper - lower` overflows.

`Box.interpolate` and the default violation norm keep the scale-aware forms described above.
