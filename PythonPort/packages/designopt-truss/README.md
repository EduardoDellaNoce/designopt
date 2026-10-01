# designopt-truss

Independently installable and versioned `truss` component of DesignOpt.
Use the existing `designopt.truss` Python imports.

After publication, install with `python -m pip install designopt-truss`. From the source
workspace, use `uv sync --package designopt-truss`. To install the complete family,
including X-Ray and optional workbook and palette support, use `designopt`.

See the [workspace documentation](../../README.md) for development and release workflows.

The direct-stiffness model uses small-displacement linear axial elasticity.
Coordinates, displacements, areas, loads and moduli must use a consistent unit
system, such as metres, square metres, newtons and pascals. Result stress and
strain are tensile positive and satisfy `stress = young_moduli * strain`.
`truss_strain` separately measures geometric deformed-length strain; these
definitions can differ for large displacement.

All mechanical arrays and material callback results must be real before
numeric conversion. Boolean support masks and numeric `NaN` free-DOF markers
remain supported; movable-node definitions use `NaN` coordinate placeholders.
Complex values raise a `ValueError` naming the offending input or estimator.

Compatibility rank rejects unsupported mechanisms independently of applied
loads and material magnitudes. Stiffness equations are diagonally equilibrated
and checked against a dimensionless componentwise equilibrium tolerance of
`1e-8`, including recovered element forces. Verified stable ill-conditioned
systems are accepted with a conditioning warning above `1e12` and returned
`conditioning_estimate` and `equilibrium_backward_error`. A high estimate
indicates sensitivity to perturbed data. Unresolved geometric rigidity and
unrepresentable numerical ranges fail explicitly.

Application models always start with one `displacement_in_load_direction`
column: `dot(force, displacement) / norm(force)` over the complete load case,
zero for zero load. Mass, stress and buckling columns follow in that order.
Compression demand is nonnegative and tension has zero buckling demand.
Movable-node models preserve absent mass/buckling as `-inf`, or omit those
columns with `available_measures_only=True`. Endpoint marker colors follow
their element colors in both two and three dimensions.
