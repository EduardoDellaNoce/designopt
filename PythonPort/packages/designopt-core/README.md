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

`Box.interpolate` and `Box.unit_coordinates` support finite opposite-sign bounds whose full width exceeds floating-point range.
They use scaled differences and convex interpolation to avoid an overflowing intermediate width.
Scaling each unit coordinate and adding its lower bound forms an affine transformation.
Per-coordinate bounds apply across sample rows through NumPy broadcasting, which expands compatible shapes during arithmetic.
An axis with one entry is a singleton dimension; NumPy can expand it to match a longer compatible axis.
Ellipsoid membership uses local principal-axis coordinates divided by the corresponding semi-axis lengths.
Principal axes are perpendicular directions aligned with the ellipsoid.
Each semi-axis length runs from the center to the boundary.
It does not require the explicit quadratic-form matrix.
If the requested `quadratic_form` cannot be represented, that property raises `OverflowError`.
A convex-hull facet is a boundary face.
Facet construction requires points that span every coordinate direction.
Linear-programming (LP) membership also supports segments, planes, and single-point hulls.
The LP method tests whether nonnegative weights that sum to one can express each query as a convex combination.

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

`ResourceBudgetPolicy` sets maximum known memory and work estimates for coordinates, outputs, grids, and sampling.
It also bounds derivative stencils: the offsets where finite differences evaluate the function.
The estimates exclude hidden NumPy and SciPy workspace and workspace in arbitrary user-supplied functions.
An explicit policy therefore limits known work without promising a bound on every allocation inside a dependency.

Single-point design grids and initialization scans use the interval midpoint.
Fixed interpolation constraints replace free nodes at the same locations.
Bounds, initial values, and component indices then describe the remaining free values.
Repeated fixed constraints with equal values merge. Conflicting values at the same location are rejected.
A fully fixed functional variable exposes zero free values and still produces a callable interpolation function.
Interpolation estimates values between support locations. Extrapolation evaluates beyond the outer support locations.
This keeps the function available while removing independent values that cannot change.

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
Geometric weights are normalized over active requirements in each row.
Every built-in good scorer returns `-1` when all requirements are inactive or the row has no requirements.
Scaling all geometric weights by the same positive factor leaves the score unchanged because their relative weights stay equal.
Violation norms use absolute weights and stable reductions to preserve representable extreme magnitudes.
Classification ratios scale only the counts that participate in the ratio.
These count ratios return `NaN` when their denominator is zero.
