# designopt-truss

This package provides truss analysis, plotting, and parametric design models.
Install and version it independently. Import its functions through `designopt.truss`.

After publication, install with `python -m pip install designopt-truss`.
In the source workspace, use `uv sync --package designopt-truss`.
To install all DesignOpt components, including X-Ray and optional workbook and palette support, use `designopt`.
See the [workspace documentation](../../README.md) for development and release procedures.

## Analyze one supported bar

This bar has one free axial coordinate. Its fixed end has zero displacement.
Use a numeric NaN to mark the free coordinate.

```python
import numpy as np

from designopt.truss import TrussModel, analyze_truss

model = TrussModel(
    node_positions=[[0.0], [2.0]],
    connectivity=[[0, 1]],
    cross_section_areas=2.0,
    young_moduli=100.0,
    node_forces=[[0.0], [10.0]],
    prescribed_displacements=[[0.0], [np.nan]],
)
result = analyze_truss(model)
print(result.displacements[1, 0])  # 0.1
```

Axial stiffness is E*A/L, where E is Young's modulus, A is area, and L is length.
Here, stiffness is 100 and applied force F is 10. The extension F*L/(E*A) is 0.1.
The fixed end reacts with force -10. Positive extension and stress indicate tension.

## Mechanical model and units

The solver returns nodal displacements, support reactions, element forces, strain, and stress.
Use one consistent unit system for coordinates, displacements, cross-section areas, loads, and Young's moduli.
For example, use metres, square metres, newtons, and pascals.

The direct-stiffness model assembles bar force/displacement relations into one stiffness matrix.
It assumes small displacements and linear axial elasticity.
Positive stress and strain indicate tension and satisfy `stress = young_moduli * strain`.
`truss_strain` separately computes geometric strain from the change in element length.
Geometric strain can differ from linear constitutive strain for large displacements.

Require real mechanical arrays and material callback results before numeric conversion.
Boolean support masks remain supported: `True` fixes a displacement coordinate at zero.
Numeric `NaN` values mark free degrees of freedom (DOFs), meaning free nodal displacement coordinates.
Movable-node definitions use `NaN` placeholders for design-dependent node coordinates.
Complex values raise a `ValueError` that names the invalid input or estimator.

## Rigidity and numerical accuracy

The solver rejects unsupported mechanisms regardless of load values or positive material magnitudes.
A mechanism is a free displacement pattern that produces no first-order axial extension.
The compatibility matrix maps nodal displacement to first-order bar extension.
Its rank checks whether the supported geometry prevents such motion.

The solver scales stiffness equations by their diagonal entries before solving equilibrium.
This scaling is equilibration; it reduces differences in equation magnitudes.
The difference between internal and applied forces is an equilibrium residual.
The solver scales each residual by its equation's force magnitudes and checks a tolerance of `1e-8`.
This componentwise backward error measures relative force imbalance, including recovered element forces.
Strong sensitivity to small input changes is ill-conditioning.
Stable systems with verified equilibrium can remain valid despite ill-conditioning.
Condition estimates above `1e12` produce a warning and indicate sensitivity to perturbed input data.
Results include `conditioning_estimate` and `equilibrium_backward_error`.
Unresolved rigidity at floating-point precision raises `TrussDesignRejectedError`.

## Application output columns

Application models first return one `displacement_in_load_direction` column.
Its value is `dot(force, displacement) / norm(force)` over the complete load case.
For zero load, this value is zero.
Mass, stress, and buckling columns follow in that order.
Use returned `performance_names` to align requirements with output columns.
`truss_performance_names(definition, normalized_stress=True)` gives the same names for tube and material models.
The default `normalized_stress=False` names the physical stresses of movable-node models.
`include_mass` and `include_buckling` describe a layout without those columns.

Tube and material models return dimensionless `stress_to_yield_ratio[index]` output columns.
An upper acceptance limit of one represents the yield-strength condition.
Movable-node models return physical `stress[index]` output columns in force-per-area units.
Compression gives nonnegative buckling demand; tension gives zero buckling demand.
If mass or buckling inputs are absent, movable-node models preserve those values as `-inf`.
Set `available_measures_only=True` to omit unavailable columns.
In both two and three dimensions, endpoint marker colors follow their element colors.

Material-property evaluations provide `.to_mapping_result()`, so an application model can serve as a mapping.
This example uses metres, newtons, kilograms, and pascals.
Each design row holds `radius, thickness, modulus` for each of the two bars.

```python
import numpy as np

from designopt.core.mapping import CallableMapping
from designopt.truss import (
    PreparedTrussApplication,
    evaluate_truss_bar_properties_fixed_material,
    truss_performance_names,
    two_bar_definition,
)

definition = two_bar_definition()  # 60 kN downward load at the free node
prepared = PreparedTrussApplication(definition)


def evaluate(designs):
    return evaluate_truss_bar_properties_fixed_material(
        designs, definition, density=7800.0, yield_strength=250e6, prepared=prepared
    ).to_mapping_result()


result = CallableMapping(evaluate).response([[0.03, 0.003, 210e9, 0.03, 0.003, 210e9]])
names = truss_performance_names(definition, normalized_stress=True)
print(dict(zip(names, np.round(result.performance[0], 3))))
```

Both bars use half their yield strength (`stress_to_yield_ratio` 0.499).
The compressed bar uses 0.185 of its Euler buckling load; the bar in tension has zero buckling demand.
The physical-feasibility group holds one wall-thickness deficit per bar, `thickness - radius`, here -0.027.

## Prepared geometry and repeated batches

`TrussGeometry` derives lengths, directions, and assembly indices from coordinates and connectivity.
Callers cannot supply those derived fields.
`prepare_truss_geometry(model)` also checks supports with QR factorization of the compatibility matrix after scaling each column to unit length.
QR expresses a matrix as an orthogonal matrix times an upper triangular matrix.
Each independent supported subsystem uses the threshold `eps * max(block.shape)`.

Reuse prepared geometry with `analyze_truss(model, geometry=geometry)` when materials or loads change.
Coordinates and connectivity must still match.
If supports change, the solver repeats their rigidity check.
Every solve rebuilds material stiffness and factorization.

Condition estimation uses fixed vectors without random draws and preserves NumPy's global random state.
The same operator gives the same result under these fixed rules, so the estimate is deterministic.
For more than 32 free coordinates, it returns a lower bound from evaluated vector norm ratios.
For smaller systems, all basis vectors give the inverse one-norm used by the estimate.
A low large-system estimate does not certify low sensitivity; the true condition number can be larger.
The separate equilibrium backward error checks force balance at the returned displacement.

`PreparedTrussApplication(definition)` prepares fixed geometry once for repeated batches.
Pass it as `prepared=` to `evaluate_truss_bar_properties` and to both material wrappers.
Each of these evaluators retains every supplied `material_feasibility_estimator`.
This includes callable objects whose Boolean value is false. A callable object supports calls with parentheses, like a function.
Only `None` omits the material-feasibility output group.
Empty batches retain the defined output widths.

Definitions accept array-like source values.
At construction, they validate force and support dimensions and exact integer connectivity within node bounds.
For movable-node designs, fill the NaN coordinates and prepare geometry separately for each design.

## Supported numeric domain

The supported input domain is ordinary engineering magnitudes in double precision.
The formulas use their plain form, for example `E*A/L` for axial stiffness.
They do not rescale products that leave the double-precision range.
A response that is not finite raises `ValueError` that names the quantity, such as stiffness, displacement, mass, or stress.
This error is not a `TrussDesignRejectedError`, so a range failure never appears as a structural rejection.

## Continuous bars and response signals

Continuous-bar models return the sum of two axial stiffnesses.
Interpolate positive modulus and area profiles over a unit spatial coordinate with
`scipy.interpolate.PchipInterpolator`, a shape-preserving piecewise cubic Hermite interpolator (PCHIP).
Compliance is extension per unit axial force; stiffness is its reciprocal.
Integrating reciprocal axial rigidity gives each bar's compliance.
The required `interpolation_points` count sets a uniform compliance quadrature grid for each bar.
More points increase work and can better resolve narrow low-rigidity regions.
A coarse grid can miss those regions, although they can dominate compliance.
No quadrature error bound is returned. Repeat with a finer grid and check that stiffness stabilizes.
Available calculated response output groups must be finite: they cannot contain NaN or infinity.
Movable-node evaluation preserves unavailable mass and buckling as negative infinity by default.
These signals satisfy upper-only requirements and retain the fixed column layout.
Known geometry or equilibrium failures return positive infinity in the affected design row.
Other rows remain usable. Low-level analysis identifies these failures with `TrussDesignRejectedError`.
Malformed inputs and numeric range failures remain `ValueError` diagnostics.

For tube designs, specify radius and wall fraction with `thickness = radius * fraction` and `0 < fraction <= 1`.
This parameterization avoids invalid independent radius and thickness draws.
The tube area uses the factored form `pi*t*(2*r - t)` instead of subtracting nearly equal squared radii.

## Plotting on caller axes

Plot functions draw on axes supplied by the caller.
They validate inputs and build their line collections and marker settings before they add anything to the axes.
An invalid input or option therefore raises `ValueError` and leaves the caller's axes unchanged.
An error that Matplotlib raises while drawing can leave partly drawn objects.
