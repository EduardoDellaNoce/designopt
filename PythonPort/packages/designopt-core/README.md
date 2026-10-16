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

Core arrays use sample-major shapes: each row represents one sample.
`designopt.core.arrays.as_integer_array` checks original values before integer conversion.
This prevents fractional truncation and integer overflow from changing indices.
Converting inputs to a required numeric representation is coercion.
Real-valued validators reject complex data before coercion can discard imaginary components.
A supplied function invoked by another function is a callback.
An adapter changes a callback's calling or result convention to match an interface.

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
Linear-programming (LP) membership also supports segments, planes, and single-point hulls.
The LP method tests whether nonnegative weights that sum to one can express each query as a convex combination.
LP membership scores are `-1` for feasible, `1` for infeasible, and `NaN` for another solver status.
A false membership label with `NaN` is inconclusive. It does not prove that the query is outside the hull.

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

`region_limit_line_search` returns a sampled and refined bracket of different membership states along each bounded ray.
The default `first_search="bracketing"` probes exponentially increasing steps before repeated interval halving, called bisection.
The `"linear"` policy probes equally spaced steps; `"none"` probes only the box boundary before refinement.
A nearest-boundary interpretation requires one membership transition along the ray.
Multiple transitions or narrow intervals can fall between probes. No sampled change does not prove that no transition exists.

`grow_positive_label_region` normalizes radial directions by the sum of absolute coordinates, the L1 or Manhattan norm.
Before box truncation, a nonzero ray move has L1 length `growth_rate`.
Labeling separately compares nearest-positive-sample distances under the selected metric, which defaults to Euclidean distance.
The same `growth_rate` supplies that distance threshold. Changing the metric can change labels without changing radial moves.

`InputLimits` limits untrusted file input: file bytes, ZIP archive members and expansion, table extents, text length, and spreadsheet literals.
Workbook readers, the spreadsheet literal parser, and the `designopt.sso` batch-table reader take one `InputLimits` object.
A reader rejects input that exceeds a limit before it creates the related data.
Numerical and plotting functions take no input limits.
Their method options, such as sample counts, iteration budgets, and grid sizes, set their work.

Single-point design grids and initialization scans use the interval midpoint.
Fixed interpolation constraints replace free nodes at the same locations.
Bounds, initial values, and component indices then describe the remaining free values.
Repeated fixed constraints with equal values merge. Conflicting values at the same location are rejected.
A fully fixed functional variable exposes zero free values and still produces a callable interpolation function.
Interpolation estimates values between support locations. Extrapolation evaluates beyond the outer support locations.
This keeps the function available while removing independent values that cannot change.
`ContinuousVariableMapping.from_design_spaces` accepts `FunctionalDesignMapping` or a callable receiving functional designs.
Each design is a tuple of interpolation functions. Each supplied output group must return one measure row per design.

For a single-time state query, `integrate_runge_kutta` returns the initial state without calling the derivative.
To request validated auxiliary data at that time, set `evaluate_auxiliary_outputs=True`.
For multiple times, the default `None` collects available auxiliary output groups and requires consistent output-group presence and shape.
The value `False` returns states alone.
Integration uses the supplied time intervals and an explicit Runge–Kutta coefficient table, without adaptive error control.
Spencer smoothing preserves the first and last three values, including at the minimum supported length of nine.
Its interior weights and polynomial edge filters smooth the remaining signal.

Latin-hypercube sampling uses SciPy optimization and candidate ranking.
Each coordinate initially places one sample in each marginal interval, called a stratum.
Randomized coordinate descent (`random-cd`) preserves those strata.
Lloyd optimization and feasibility rejection can remove the final design's Latin property.
Samplers receive explicit NumPy random generators. Their algorithms and random values follow the Python implementations.
Each generator retains state that determines later draws. Reusing its initial state reproduces its draws.

Requirement scoring treats negative-infinity deficits as inactive requirements.
Raw negative infinity satisfies an upper-only requirement; a finite lower limit rejects it.
Mapping results preserve signed infinity but reject NaN.
Positive infinity explicitly rejects the affected requirement group and receives a false label and positive-infinity score.
`DesignEvaluation.model_rejected` combines explicit rejection from both deficit groups.
Surrogate predictions remain finite; numerical prediction failures cannot become structural rejection signals.
`finite_solver_residuals` supplies a finite solver view while raw evaluations retain the original signals.
Adapters must also keep an unweighted rejection inequality and independently qualify the returned raw model result.
A deficit is a signed distance from the allowed measure limits: positive violates a limit; nonpositive satisfies it.
`measure_to_deficit` applies each positive weight `w` to the corresponding normalized limit difference `d`.
It uses `w*d` when `d > 0` and `d/w` otherwise, then selects the larger weighted lower/upper difference.
For weight 2, differences -2 and 2 become -1 and 4.
Increasing a weight raises violations and moves satisfying margins toward zero.
Positive weights preserve feasibility signs in exact arithmetic. Rankings and the controlling limit can change.
Geometric weights are normalized over active requirements in each row.
Every built-in good scorer returns `-1` when all requirements are inactive or the row has no requirements.
Scaling all geometric weights by the same positive factor leaves the score unchanged because their relative weights stay equal.
Violation norms use absolute weights and stable reductions to preserve representable extreme magnitudes.
Classification ratios divide plain count sums. For example, precision is the true-positive count divided by the sum of true-positive and false-positive counts.
These count ratios return `NaN` when their denominator is zero.
Their supported domain is ordinary counts. A count sum that is not finite raises `ValueError` that names the metric.

`colormap_viridis` and `colormap_cmocean` return ordered red, green, and blue (RGB) channels normalized to [0, 1].
Both preserve the source table when `number_levels=None` and use linear interpolation by default for requested levels.
Their function help lists constant, polynomial, and slope-based interpolation choices and the accepted SciPy options.
Higher-order interpolation can exceed the channel range; the result clips each channel to [0, 1].

## Supported numeric domain

The supported numeric domain is ordinary engineering magnitudes in double precision.
The functions below use their plain formulas. They do not rescale sums, products, or differences that leave the float64 range.
Outside the domain, a local check raises `ValueError` that names the quantity.
A normal float64 number is finite and at least about 2.2e-308 in magnitude.
A subnormal number is smaller and has fewer significant bits.

- Finite differences in [`numdiff.py`](src/designopt/core/numdiff.py) divide a weighted response sum by a step product.
  The product is `h` for a gradient, `h_i*h_j` for a Hessian, and `h**k` for a k-th signal derivative.
  A step product that is not a normal float64 number raises before the function is called.
  A step that collapses or rounds by more than `1e-4` of its size at the base coordinate also raises before the call.
  A derivative that is not finite raises and names its sample, output, and dimensions.
  Derivative weights sum to zero, so the weighted sum first subtracts the first response.
  This keeps a large constant response offset out of the sum and reduces cancellation error.
- Ellipsoid membership in [`ellipsoid.py`](src/designopt/core/geometry/ellipsoid.py) uses `sum(((x - center) @ rotation / semi_axes)**2)`.
  A squared normalized radius that is not finite raises and names its sample.
  `quadratic_form` raises when an inverse squared semi-axis underflows to zero or the matrix is not finite.
- `measure_to_deficit` uses `(lower_limit - measure) / factor` and `(measure - upper_limit) / factor`.
  A deficit that is not finite for a finite measure and a finite active limit raises.
- `convert_base10hexcode_to_rgb` divides each channel by `16**number_digits - 1`.
  A channel width above 255 hexadecimal digits makes this scale infinite and raises.
- Classification ratios divide plain count sums, as stated above.
- `Box` in [`box.py`](src/designopt/core/geometry/box.py) uses the side length `upper - lower`.
  `Box.measure` multiplies the side lengths. `Box.unit_coordinates` uses `(x - lower) / (upper - lower)`.
  `grow_box` moves each face by `growth_rate` times the design-space side length.
  A side length, a measure, or a unit coordinate of a nonfixed dimension that is not finite raises.
  `points_in_box` and `Box.classify` use unit coordinates, so they raise for such a box too.
  `Box.lengths` returns an infinite side length when `upper - lower` overflows.

`Box.interpolate` and the default violation norm keep the scale-aware forms described above.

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
