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
Tube/material stress channels are dimensionless `stress_to_yield_ratio[index]`
with upper acceptance limit one; movable-node `stress[index]` channels use
physical force/area units. Use returned `performance_names` to align requirements.
Compression demand is nonnegative and tension has zero buckling demand.
Movable-node models preserve absent mass/buckling as `-inf`, or omit those
columns with `available_measures_only=True`. Endpoint marker colors follow
their element colors in both two and three dimensions.

`TrussGeometry` derives lengths, directions and assembly indices from source
coordinates/connectivity; derived data cannot be supplied by callers.
`prepare_truss_geometry(model)` also qualifies supports using column-normalized
compatibility QR with one `eps * max(block.shape)` threshold per independent
supported subsystem. QR workspace is preflighted through the retained resource
policy; a resource rejection does not claim a mechanism. Reuse the result with
`analyze_truss(model, geometry=geometry)` when materials or loads change but
coordinates/connectivity match. Supports are requalified when their mask changes.
Material stiffness and factorization are rebuilt for every solve. Condition
estimation is deterministic and preserves NumPy's legacy global random state;
above 32 free coordinates the returned estimate is an evaluated-vector lower bound.

`PreparedTrussApplication(definition, work_policy=TrussWorkPolicy(...))` prepares
fixed geometry for repeated application batches. Its `evaluate()` method and
both material convenience wrappers retain every supplied
`material_feasibility_estimator`, including false-valued callable objects.
`None` omits that channel. Empty batches retain their known output widths.
Definitions accept array-like source values and validate force/support shapes
and exact in-range connectivity at construction. Movable NaN coordinates are
filled and prepared separately for each movable-node design.

`TrussWorkPolicy` combines a shared `ResourceBudgetPolicy` with `batch_size=256`.
Owned assembly, dense rank workspace, returned snapshots and convenience-design
expansion use integer allocation estimates before those allocations. Wrappers
expand bounded chunks; full returned arrays must still fit the policy. Results
retain the effective policy and batch estimate. Sparse solver factor fill and
collaborator allocations are outside these deterministic estimates.

Representable material products and quotients use binary exponent scaling.
Continuous compliance normalizes profiles and the integration coordinate before
material products. Available response channels must be finite; unrepresentable
mass, stress or stiffness raises a contextual range error. For tubes, use radius
plus wall fraction (`thickness = radius * fraction`, `0 < fraction <= 1`) to
avoid invalid independent radius/thickness draws. Thin-section formulas avoid
subtracting nearly equal radius powers.

Borrowed-axis plot operations remove their own artists/colorbars and restore
the borrowed view on failure, preserving caller-owned artists.
