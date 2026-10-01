# designopt-core

Independently installable and versioned `core` component of DesignOpt.
Use the existing `designopt.core` Python imports.

After publication, install with `python -m pip install designopt-core`. From the source
workspace, use `uv sync --package designopt-core`. To install the complete family,
including X-Ray and optional workbook and palette support, use `designopt`.

See the [workspace documentation](../../README.md) for development and release workflows.

Core arrays use sample-major shapes. `designopt.core.arrays.as_integer_array`
checks raw integer values before conversion, and real-valued array/callback
boundaries reject complex data before a floating-point cast.

`Box.interpolate` and `Box.unit_coordinates` support finite opposite-sign bounds
whose full width exceeds floating-point range. Ellipsoid membership uses local
principal-axis coordinates and stays independent of the explicit quadratic form;
requesting an unrepresentable `quadratic_form` raises `OverflowError`. Convex-hull
facet construction requires full ambient span, while LP membership also supports
segments, planes, and single-point hulls.

Distance selection, boundary extraction, and traversal estimate omitted scales
or covariance once from the pooled operation population. Singular estimates raise
`ValueError` by default. Select `degenerate_distance_policy="euclidean"` explicitly
to substitute Euclidean distance; Python also supports the explicit
`"pseudoinverse"` Mahalanobis policy. Supplied variance and inverse-covariance
arrays are validated rather than silently repaired. Known coordinate, output,
stencil, grid, and sampler allocations/work are bounded by `ResourceBudgetPolicy`;
opaque NumPy/SciPy and user-callback workspace is outside these estimates.
`designopt.core.regions.prepare_distance_metric` provides the same pooled metric
parameters to consumers that compute distances one row or block at a time.

Single-point design grids and initialization scans use their interval midpoint.
Fixed functional interpolation constraints replace coincident free nodes and
transform bounds, initial values, and component indices accordingly. Repeated
consistent fixed constraints collapse; conflicting fixed values are rejected.
An entirely fixed functional variable exposes zero free values and still produces
a callable interpolant.

`integrate_runge_kutta` returns a single-time initial-state query without calling
the derivative. `evaluate_auxiliary_outputs=True` explicitly requests validated
auxiliary data at that time. The default `None` collects consistent available
auxiliary channels for multi-time trajectories; `False` returns states alone.
Spencer smoothing preserves the first and last three values at its minimum
supported length of nine.

Latin-hypercube criteria use native SciPy optimization and candidate ranking.
Random-CD preserves coordinate strata, while Lloyd optimization and rejection can
lose the global Latin property. Each sampler owns an explicit NumPy generator;
the algorithms and random values are native Python behavior.

Requirement scores treat negative-infinity deficits as inactive. Geometric
weights are normalized over active requirements per row, and every built-in
good scorer returns `-1` for all-inactive or zero-requirement rows. Common
positive geometric-weight scaling leaves scores unchanged. Violation norms
retain absolute weights and use stable reductions, preserving representable
extreme magnitudes. Classification count ratios likewise scale their relevant
components and return `NaN` only when their denominator is zero.
