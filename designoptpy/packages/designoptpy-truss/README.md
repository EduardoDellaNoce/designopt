# designoptpy-truss

`designoptpy-truss` analyzes pin-jointed trusses and turns them into requirement models for design studies.
Its tube and movable-node models take one design per row and return a mapping result,
so the point optimizers and the solution space methods of DesignOptPy can use a truss directly.
A design that the solver cannot analyze, such as a mechanism, gets a rejection signal and does not stop the batch.
Named truss topologies give ready-made teaching studies.

## Install

```shell
python -m pip install designoptpy-truss  # import it as designoptpy.truss
```

## Analyze one bar

```python
import numpy as np
from designoptpy.truss import TrussModel, analyze_truss

model = TrussModel(
    node_positions=[[0.0], [2.0]],
    connectivity=[[0, 1]],
    cross_section_areas=2.0,
    young_moduli=100.0,
    node_forces=[[0.0], [10.0]],
    prescribed_displacements=[[0.0], [np.nan]],  # node 0 is fixed; NaN marks a free coordinate
)
result = analyze_truss(model)
print(result.displacements[1, 0], result.axial_force[0])  # 0.1 10.0
```

The extension is `F*L/(E*A) = 10*2/(100*2) = 0.1`. A positive axial force, strain, or stress is tension.
Use one consistent unit system, for example metres, newtons, and pascals.

## Evaluate tube designs

Each row holds the outer radius, the wall thickness, and Young's modulus of each bar.
The second design has a wall thicker than its radius, so it is not a tube.

```python
import numpy as np
from designoptpy.truss import evaluate_truss_bar_properties_fixed_material, two_bar_definition

result = evaluate_truss_bar_properties_fixed_material(
    [[0.03, 0.003, 210e9, 0.03, 0.003, 210e9], [0.03, 0.04, 210e9, 0.03, 0.003, 210e9]],
    two_bar_definition(),  # 60 kN downward load at the free node, in m and N
    density=7800.0,  # kg/m**3
    yield_strength=250e6,  # Pa
)
print(dict(zip(result.metadata, result.performance[0].round(3).tolist())))
print(result.physical_feasibility.round(3))
```

```text
{'displacement_in_load_direction': 0.001, 'mass': 9.37, 'stress_to_yield_ratio[0]': 0.499, 'stress_to_yield_ratio[1]': 0.499, 'buckling_ratio[0]': 0.185, 'buckling_ratio[1]': 0.0}
[[-0.027 -0.027   -inf]
 [ 0.01  -0.027    inf]]
```

Both bars of the first design use half of their yield strength, and the compressed bar uses 0.185 of its Euler buckling load.
The physical feasibility group holds one wall deficit `thickness - radius` per bar and a last structural-rejection column.
The second design has a positive wall deficit, `+inf` in the structural-rejection column, and `+inf` in every performance column.

## Capabilities

| Capability | Entry points | When to use it |
| --- | --- | --- |
| Static analysis | `TrussModel`, `analyze_truss` | Get displacements, reactions, axial forces, strain, and stress of one truss. The solver rejects mechanisms and systems that rounding would decide. |
| Repeated analysis | `prepare_truss_geometry`, `analyze_truss(model, geometry=...)` | Reuse the rigidity check when only materials or loads change. |
| Fast condition numbers | `condition_method="hager-higham-estimate"` | Analyze large trusses faster. The estimate is a lower bound, so a design near the rejection limit can pass. The default `"exact"` cannot miss a locally singular joint. |
| Tube bar properties | `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material` | Size the bars of a fixed geometry. `stacked_solve=True` is much faster for many designs of a small truss. It changes responses by rounding error that the condition number amplifies. |
| Movable nodes | `evaluate_movable_node_truss`, `movable_node_positions` | Choose node coordinates. Each design gets its own geometry. |
| Bars and nodes together | `evaluate_truss_bar_properties_movable_nodes` | Size bars and move nodes in one design row. Density, yield strength, and Poisson ratio can be functions of Young's modulus. A Poisson ratio adds a local (thin-wall) buckling ratio per bar. |
| Section formulas | `tube_section_properties` | Get the area, the second moment of area, and the wall deficit that the tube models use. |
| Topology catalogues | `truss_topology`, `bar_property_truss_study`, `movable_node_truss_study`, `truss_topology_tuning` | Start a study from a named, rigid truss with its start design, design space, and SSO settings. |
| Plots | `designoptpy.truss.plotting`: `plot_truss_deformation`, `plot_truss_element_response`, `plot_truss_supports_and_loads`, `plot_truss_response_ranking`, `plot_truss_structure` | Draw on your axes. An invalid input raises before anything is drawn. |

The function docstrings give the column layouts, input domains, defaults, and errors.
The module docstrings explain the solver, the models, and the catalogues.

## Use the rejection signal

A model rejection puts `+inf` in every performance column and in the structural-rejection column.
Use the structural-rejection column as the signal. A lower-only performance limit, such as a minimum displacement,
counts `+inf` as satisfied unless the deficit conversion rejects positive infinity.
An evaluated design has `-inf` in this column: the check is satisfied and has no margin to report.

Malformed inputs and values outside the double-precision range raise `ValueError`.
A tube model raises `TrussDesignRejectedError` for the whole call when its shared fixed geometry is a mechanism.

To sample tube designs, use the radius and the wall fraction `thickness = radius * fraction`, with `0 < fraction <= 1`.
Independent radius and thickness draws produce many walls thicker than their radius.

## Per-bar and per-node solution spaces

A truss design row holds one block of `d` consecutive variables per bar or per movable node.
`plot_component_boxes` and `plot_component_regions` of `designoptpy.sso.plotting` draw each block in its own variables.
For `n` blocks, pass `ComponentLayout(tuple(np.arange(n * d).reshape(n, d)), dimension=n * d)` from `designoptpy.sso.regions`.
Movable nodes follow the coordinate order of `movable_node_positions`.

## Examples

- [truss_analysis_cases.py](../../examples/application_examples/truss_analysis_cases.py): five planar and spatial trusses with deformation, strain, and stress plots.
- [truss_bar_property_solution_spaces.py](../../examples/application_examples/truss_bar_property_solution_spaces.py): solution spaces of bar properties.
- [truss_movable_node_optimization.py](../../examples/application_examples/truss_movable_node_optimization.py) and
  [truss_movable_node_solution_spaces.py](../../examples/application_examples/truss_movable_node_solution_spaces.py): node positions by point optimization and by solution spaces.

The [application examples index](../../examples/application_examples/README.md) lists the other truss studies.
