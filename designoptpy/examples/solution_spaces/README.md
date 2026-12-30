# Solution spaces

[All examples](../README.md) · [Run a script](../README.md#run-a-script)

Start with [tutorial 02](../tutorials/tutorial_02_box_solution_space.py) to see how a box grows.
[Tutorial 09](../tutorials/tutorial_09_component_solution_space.py) introduces a separate region for each component.

## Find and validate a box

| Script | What it shows |
| --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | How to estimate the fraction of good designs in a box with independent samples. |
| [geometric_models.py](geometric_models.py) | Ellipse scores and distances that the other lessons use as requirement measures. |
| [growth_and_measure_alternatives.py](growth_and_measure_alternatives.py) | How the growth-rate models and the box measure change a box search on an ellipse. |
| [trimming_proposals.py](trimming_proposals.py) | Where a planar cut or a corner cut goes around one rejected sample. |

## Compare boxes and component regions

| Script | What it shows |
| --- | --- |
| [candidate_region_growth_and_update.py](candidate_region_growth_and_update.py) | How planar-trimming and convex-hull regions fit, grow, and update. |
| [product_sampling_comparison.py](product_sampling_comparison.py) | Why component searches sample each component separately. |
| [two_ellipses_box_requirement_space.py](two_ellipses_box_requirement_space.py) | What each Omega rule accepts in a box search between a performance ellipse and a physical feasibility ellipse. Read [tutorial 08](../tutorials/tutorial_08_requirement_spaces.py) first. |
| [two_ellipses_component_requirement_space.py](two_ellipses_component_requirement_space.py) | How a two-variable planar component follows the accepted region more closely than a box. |

## Explore a hollow sphere

| Script | What it shows |
| --- | --- |
| [hollow_sphere_projection.py](hollow_sphere_projection.py) | Where good designs lie in each variable pair around a fixed box, with both violations marked apart. |
| [hollow_sphere_component_solution_spaces.py](hollow_sphere_component_solution_spaces.py) | Component regions of the xy plane and the z axis against one box inside a spherical shell. |
| [hollow_sphere_surrogate_comparison.py](hollow_sphere_surrogate_comparison.py) | Four training methods for a surrogate of a spherical shell, at an equal training count. |

See [surrogate models](../surrogate_models/README.md) for training methods.
Try a [box search on crash forces](../application_examples/crash_box_solution_space.py) for a physical problem.
