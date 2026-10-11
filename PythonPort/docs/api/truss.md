# Truss application programming interface (API)

Read the [`designopt.truss` reference](modules/designopt/truss.md) for signatures and source docstrings.
Use the [source module index](modules/index.md) to find individual implementation modules.
The sections below explain domain behavior and its mechanisms.

Application evaluators first return one displacement column: `dot(force, displacement) / norm(force)`.
This work-conjugate displacement measures movement in the applied load direction.
Mass and element stress and buckling channels, each a group of output columns, follow it.
For a zero-load model, the displacement is zero.
Loaded and unloaded definitions therefore retain the same output layout. Tube/material models
name their dimensionless stress channels `stress_to_yield_ratio[index]`;
their upper acceptance limit is one. Movable-node models return physical
`stress[index]` in force/area units. Use
`truss_performance_names(definition, normalized_stress=True)` for tube models,
or the default for movable-node physical stresses.

`TrussResult.strain` is infinitesimal axial strain, consistent with
`stress = Young_modulus * strain`. The standalone `truss_strain` function retains
its geometric deformed-length measure. Use that standalone function explicitly
when geometric elongation is the intended postprocessing quantity.

Movable-node evaluation retains negative-infinity signals for unavailable
mass/buckling measures by default. `CallableMapping` preserves these signals.
An upper-only requirement accepts them; a finite lower limit rejects them.
Set `available_measures_only=True` to omit unavailable columns, and
`truss_performance_names(..., include_mass=..., include_buckling=...)` describes
the selected layout. Known geometry or equilibrium failures return positive infinity
in the affected movable-node design row. Other rows retain their responses.
`TrussDesignRejectedError` identifies these failures in the low-level analysis.
Malformed inputs, resource failures, and numerical range errors still raise diagnostic errors.
Surrogate training and predictions require finite physical data.
Material-property results provide `.to_mapping_result()`.
For example, given an application `definition` and a compatible design row:
This example uses metres, newtons, and kilograms.
Use pascals for Young's modulus and yield strength, and kilograms per cubic metre for density.
Consistent units make stiffness, force, displacement, and mass calculations agree.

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
Sparse assembly stores the nonzero stiffness entries. Factorization prepares the matrix for solving the displacement equations.

`TrussGeometry` derives lengths, directions, and assembly maps from coordinates and connectivity at construction.
Callers cannot supply those derived fields. When
supports are known, preparation also qualifies material-independent rigidity.
Independent supported subsystems use the same column-normalized compatibility
QR factorization threshold, `eps * max(block.shape)`.
QR factorization separates the compatibility matrix into orthogonal and triangular factors to detect independent constraints. Mechanisms and numerically unresolved
geometry fail explicitly. A mechanism is a free motion that does not stretch the bars.
An ill-conditioned stiffness matrix can amplify small input or arithmetic errors in the displacement solution.
Large stiffness differences can cause ill-conditioning even when the geometry is rigid.
High stiffness conditioning alone does not reject a verified equilibrium. The condition diagnostic is deterministic.
For at most 32 free coordinates, it uses the exact inverse one-norm.
For larger systems, it uses lower estimates from evaluated vectors.
It does not change global random state.

Use `PreparedTrussApplication(definition, work_policy=...)` to retain fixed
geometry across separate five-property batches. Its `evaluate()` method and
both fixed/dependent material wrappers accept the optional material-feasibility
estimator, including callable objects whose Boolean value is false. Supplied
channels retain their widths for empty batches.
Not-a-number (NaN) placeholders mark movable coordinates in the application definition.
These coordinates require the movable-node path, which prepares the changed geometry for each row.

`TrussWorkPolicy(resource_policy=ResourceBudgetPolicy(), batch_size=256)` limits
owned assembly, QR workspace, output snapshots and convenience design expansion
using integer pre-allocation estimates. Wrappers expand at most `batch_size`
rows at once; complete returned arrays still need to fit the policy. Results
retain the effective policy and batch memory estimate. Sparse factor fill and
allocations inside caller-supplied functions are outside these repeatable estimates. All
available calculated response channels must be finite. Explicit absent mass/buckling
signals and rejected movable-node design rows remain separate.
Representable physical products use binary exponent scaling.
Continuous compliance interpolates positive material profiles and integrates over a unit spatial coordinate.
Local interpolation scales preserve small endpoints without normalizing the entire material profile.
Compliance measures extension per unit force. Parallel stiffness sums the reciprocals of the two bar compliances.
Configured quadrature counts set the uniform points used to approximate reciprocal-rigidity integrals.
Increasing a count increases interpolation and integration work and can resolve more profile variation.
The minimum valid count permits the numerical rule; it does not certify integration accuracy.
The result supplies no quadrature error bound.
Read the [truss model reference](modules/designopt/truss/models.md) for each profile's count and interpolation options.

Sample tubes as radius plus wall fraction: `thickness = radius * wall_fraction`
with `0 < wall_fraction <= 1`. Thin tube area uses
`pi * radius * thickness * (2 - thickness/radius)`, avoiding subtraction of
nearly equal squared radii. Euler calculations avoid unnecessary intermediate
fourth powers. Invalid or unrepresentable candidate responses raise `ValueError`.
A search must use a physically evaluable parameterization or handle that outcome explicitly. See the [physical example](../examples/applications.md).

If plotting into caller-supplied axes fails, remove artists and colorbars created by that operation.
An artist is a Matplotlib drawing object, such as a line or patch.
Restore the original limits and axes position.
Caller-owned artists remain attached.
