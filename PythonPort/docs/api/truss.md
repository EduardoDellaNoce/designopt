# Truss API

Application evaluators always return one work-conjugate displacement column,
`dot(force, displacement) / norm(force)`, followed by mass and element
stress/buckling channels. The displacement is zero for a zero-load model, so
loaded and unloaded definitions retain the same schema. Tube/material models
name their dimensionless stress channels `stress_to_yield_ratio[index]`;
their upper acceptance limit is one. Movable-node models return physical
`stress[index]` in force/area units. Use
`truss_performance_names(definition, normalized_stress=True)` for tube models,
or the default for movable-node physical stresses.

`TrussResult.strain` is infinitesimal axial strain, consistent with
`stress = Young_modulus * strain`. The standalone `truss_strain` function retains
its geometric deformed-length measure. Use that standalone function explicitly
when geometric elongation is the intended postprocessing quantity.

Movable-node evaluation retains legacy negative-infinity placeholders for
unavailable mass/buckling measures by default. For finite core mapping responses,
set `available_measures_only=True`; unavailable columns are then omitted, and
`truss_performance_names(..., include_mass=..., include_buckling=...)` describes
the selected layout. Material-property results provide `.to_mapping_result()`.
For example, given an application `definition` and a compatible design row:

```python
from designopt.core.mapping import CallableMapping
from designopt.truss import evaluate_truss_bar_properties_fixed_material


def evaluate(designs):
    return evaluate_truss_bar_properties_fixed_material(
        designs, definition, density=7800.0, yield_strength=250e6
    ).to_mapping_result()


mapping = CallableMapping(evaluate)
```

For repeated area/modulus evaluations, `prepare_truss_geometry(model)` returns
validated geometry and sparse assembly indices reusable through
`analyze_truss(model, geometry=geometry)`. Each solve rebuilds numerical stiffness
and factorization, so material changes cannot reuse stale numerical state.

`TrussGeometry` derives lengths, directions and assembly maps from coordinates
and connectivity at construction; callers cannot supply derived fields. When
supports are known, preparation also qualifies material-independent rigidity.
Independent supported subsystems use the same column-normalized compatibility
QR threshold, `eps * max(block.shape)`. Mechanisms and numerically unresolved
geometry fail explicitly. High stiffness conditioning alone does not reject a
verified equilibrium. The condition diagnostic is deterministic: exact inverse
one-norm for at most 32 free coordinates and evaluated-vector lower estimates
for larger systems; it does not mutate global random state.

Use `PreparedTrussApplication(definition, work_policy=...)` to retain fixed
geometry across separate five-property batches. Its `evaluate()` method and
both fixed/dependent material wrappers accept the optional material-feasibility
estimator, including callable objects whose Boolean value is false. Supplied
channels retain their widths for empty batches. Coordinates with movable NaNs
require the movable-node path, which prepares the changed geometry for each row.

`TrussWorkPolicy(resource_policy=ResourceBudgetPolicy(), batch_size=256)` limits
owned assembly, QR workspace, output snapshots and convenience design expansion
using integer pre-allocation estimates. Wrappers expand at most `batch_size`
rows at once; complete returned arrays still need to fit the policy. Results
retain the effective policy and batch memory estimate. Sparse factor fill and
collaborator allocations are outside these deterministic estimates. All
available response channels must be finite; explicit absent mass/buckling
sentinels remain separate. Representable physical products use binary exponent
scaling and continuous compliance uses normalized interpolation/integration.

Sample tubes as radius plus wall fraction: `thickness = radius * wall_fraction`
with `0 < wall_fraction <= 1`. Thin tube area uses
`pi * radius * thickness * (2 - thickness/radius)`, avoiding subtraction of
nearly equal squared radii. Euler calculations avoid unnecessary intermediate
fourth powers. Invalid or unrepresentable candidate responses raise `ValueError`;
a search must choose a physically evaluable parameterization or deliberately
handle that outcome. See the [physical example](../examples/applications.md).

Plotting into borrowed axes is transactional on failure: operation-created
artists/colorbars are removed and the original limits and axes position are
restored. Caller-owned artists remain attached.

## Trusses

::: designopt.truss
    options:
      show_root_heading: true
      members_order: source

::: designopt.truss.plotting
    options:
      show_root_heading: true
      members_order: source
      members:
        - plot_truss_deformation
        - plot_truss_element_response

