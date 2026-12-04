# Application examples: connect the code to physical systems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Mathematical examples](../simple_examples/README.md)

These examples use physical design variables, such as bar dimensions, crash forces, and drone components.
A model predicts responses, such as stress or acceleration, and requirements limit them.
Several problems have an exact answer, so you can compare a computed solution space or optimum with it.
Each script states its model, units, assumptions, and limits in its module docstring.
Read them before you apply a model to another physical system.
How to run a script, and what a run saves, is in the [examples README](../README.md#run-a-script).
Read tutorial 01 for the design-to-response mapping and tutorial 02 before the solution space studies.

```python
from examples.application_examples.crash_box_solution_space import run

result = run(results_folder=None, show_figures=False)  # No file and no window.
print(result.area_ratio, result.good_area_fraction)  # Above 1, so the box holds bad designs.
```

## Trusses and bars

| Script | What it shows |
| --- | --- |
| [truss_analysis.py](truss_analysis.py) | A three-bar truss solved with the stiffness method and checked against hand statics. Start here. |
| [truss_analysis_cases.py](truss_analysis_cases.py) | Displacements, strains, and stresses of five planar and spatial trusses, with figures. |
| [truss_bar_restrictions.py](truss_bar_restrictions.py) | The stiffness, mass, yield, and buckling boundaries of a hollow bar, and the band of sections that meets all of them. |
| [two_bar_truss_closed_form.py](two_bar_truss_closed_form.py) | A two-bar tube truss in closed form, with the bar lengths as design variables, checked against the stiffness solver. |
| [truss_bar_property_solution_spaces.py](truss_bar_property_solution_spaces.py) | Box and component solution spaces for the cross-section and material of each bar. Component regions are much larger. |
| [truss_movable_node_optimization.py](truss_movable_node_optimization.py) | Node positions optimized for displacement, for mass, and for both margins together. |
| [truss_movable_node_solution_spaces.py](truss_movable_node_solution_spaces.py) | Where each free node may move while the displacement or mass limit holds, one region per node. |

[truss_movable_node_figures.py](truss_movable_node_figures.py) holds the model, limits, and figures that the two movable-node scripts share.

## Beams, springs, and distributed properties

| Script | What it shows |
| --- | --- |
| [two_link_beams.py](two_link_beams.py) | Tip displacement, mass, and physical feasibility of two-link cantilever arms, checked against the closed form. |
| [springs_series_parallel.py](springs_series_parallel.py) | Planar trimming against corner removal on six springs in series and in parallel. |
| [continuous_area_stiffness.py](continuous_area_stiffness.py) | Solution spaces for a sampled area distribution along two bars: many variables per component. |

## Bead slide

| Script | What it shows |
| --- | --- |
| [engineering_applications.py](engineering_applications.py) | The fastest-descent curve (cycloid) of a bead, and the crash models of the next section. |
| [bead_slide_solution_spaces.py](bead_slide_solution_spaces.py) | Box and component solution spaces of the curve heights around the numerical minimum-time curve. |

## Car crash

The two-variable crash has an exact region of good designs (`car_crash_good_geometry` in `engineering_applications.py`),
so these studies measure their results against it.

| Script | What it shows |
| --- | --- |
| [crash_box_solution_space.py](crash_box_solution_space.py) | A box solution space of the two crash forces against the exact largest good box. |
| [crash_score_landscape.py](crash_score_landscape.py) | Latin hypercube designs ranked by normalized requirement margins, against the analytic best score. |
| [crash_point_optimization.py](crash_point_optimization.py) | One design optimized by a quantity and one by a score, each checked independently of the solver. |
| [xray_session.py](xray_session.py) | The five-variable crash in the interactive Box X-Ray window, configured by [a workbook](data/XRayInputCarCrash.xlsx). |
| [xray_stored_data.py](xray_stored_data.py) | X-Ray on stored model results, without new model calls. |

## Drones

| Script | What it shows |
| --- | --- |
| [quadrotor_uav.py](quadrotor_uav.py) | Performance and catalogue-based physical feasibility of one quadrotor design. |
| [uav_seed_search.py](uav_seed_search.py) | A phase I repair that finds a starting design meeting every requirement of each of five products. |
| [uav_product_family.py](uav_product_family.py) | A five-product drone family that shares component designs, against independent designs. |

[uav_product_family_figures.py](uav_product_family_figures.py) draws the figures of the family study, and
[uav_product_family_results.py](uav_product_family_results.py) saves and reads its results.
The component catalogues are snapshots in [data/quadrotor_catalogues](data/quadrotor_catalogues/README.md),
which states their source, file format, license, and the limits of a catalogue hull.
