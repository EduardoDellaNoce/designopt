# Core numerical controls

Core numerical routines use sample-major inputs: one design per row and one variable per column.
Returned tensors put output axes before derivative directions.
`gradient` returns `(samples, outputs, dimensions)`.
`hessian` adds a second dimension axis and also retains `gradient_values`.
Empty batches with known output width retain these axes.
A design with no free dimensions has an empty derivative tensor with the required shape.
`gradient_from_function_values` follows the same contract.
Declare empty output width with an `(0, outputs)` matrix.
Declare design dimensions with an `(0, dimensions)` step matrix.

Gradients infer the default absolute step from their finite-difference stencil.
Hessians use the default absolute step `1e-4`.
A stencil specifies the offset points and weights used to estimate a derivative.
Floating-point coordinates can make a small absolute step disappear or round substantially.
Both routines validate actual offsets before calling the function.
They raise a `step_size` error if an offset collapses, overflows, or differs by more than `1e-4` of its requested magnitude.
This detects loss from numeric representation.
It does not certify derivatives from noisy or poorly scaled callbacks.

Use relative steps or nondimensional coordinates when a physical coordinate
has a large origin:

```python
import numpy as np
from designopt.core.numdiff import gradient, hessian

linear = gradient(
    lambda rows: rows[:, 0] - 1e20,
    [[1e20]],
    use_relative_step_size=True,
)
# linear.values is approximately [[[1.0]]].

# This binary step is exactly representable at the chosen large origin.
quadratic = hessian(
    lambda rows: (rows[:, 0] - 1e10) ** 2,
    [[1e10]],
    step_size=2**-10,
)
# quadratic.values is approximately [[[[2.0]]]].
```

Relative scaling multiplies the configured base step by the coordinate's
absolute magnitude and keeps the base step as a minimum near zero. A useful
alternative is to differentiate a function of a dimensionless coordinate and
convert its derivatives back using the declared physical scale. The bounded
point algorithms carry `DerivativePolicy` through their derivative consumers;
its gradient, Jacobian and Hessian controls are relative steps, with the
existing point defaults preserved.

`ResourceBudgetPolicy` bounds planned stencil work before callbacks. Once
callback widths are known, a shared planner checks the simultaneously live
owned coordinate, response, derivative, snapshot and stencil-scratch arrays
for every tuple channel before assembling derivatives. Callback-owned
workspace and opaque NumPy/SciPy workspace are outside the estimate. Set
`retain_evaluation_trace=False` to return shaped empty evaluation-point and
response matrices while preserving the derivative, step and stencil evidence.

All successful distance rankings use finite nonnegative backend distances.
Undefined cosine distances and unrepresentable separations raise
`designopt.core.regions.DistanceMetricError`. Translation and scaling change
origin-sensitive geometry: for cosine, default normalization may create a
zero vector. Select `normalize_dimensions=False` when the original origin is
meaningful, and ensure the metric is defined for every participating row.
Rescale coordinates when their separation cannot be represented.

`sort_min_distance` keeps its exhaustive start search by default. An explicit
small start count trades some path quality for less planned work:

```python
from designopt.core.regions import sort_min_distance

order, segment_distances = sort_min_distance(points, n_initial_points=4)
```

The effective start count cannot exceed the available row count.
The method tries the leading rows deterministically.
The result remains a permutation of all input rows, with first segment distance zero.
The budget diagnostic reports the effective start count so the caller can choose a smaller count.

Structured scalar grids live in `designopt.core.grid`. One `role` determines
the callback convention: `"scalar"` returns a scalar channel, `"objective"`
also permits `(values, metadata)`, and `"constraint"` also permits
`(inequalities, equalities[, metadata])`. `callback_options` supplies keyword
arguments in each role. Constraint results always contain two grids; an
absent equality channel keeps coordinates without inventing equality values.
General tensor callback outputs retain their separate `evaluate_samples`
contract.

Native geometry code constructs an object and then queries it explicitly:

```python
from designopt.core.geometry import ellipse_2d

ellipse = ellipse_2d(center=[0, 0], semi_axes=[2, 1])
radius_squared = ellipse.normalized_radius_squared([[0, 0], [2, 0]])
```

The documented parameter-vector call forms remain available
for existing comparison workflows. New native code should use the explicit
factory/query form to keep the returned object type clear.
