# Truss API

Application evaluators return one displacement column per nonzero loaded degree
of freedom, in row-major node/coordinate order, followed by mass and element
stress/buckling ratios. `truss_performance_names(definition)` supplies matching
column names; a zero-load model has no loaded-displacement columns.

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

