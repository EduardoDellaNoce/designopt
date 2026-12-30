# Relative run times in November 2026

[All examples](README.md) · [Fast first runs](README.md#default-runs-and-fast-first-runs)

These measurements cover a subset of the examples. The paths below use the current folder names.
The timings describe the scripts and settings used on the measurement dates.

The table gives the time of one direct script run as a multiple of the `solution_space_sphere.py` run (1.607 s).
The runs took place on 2026-11-27 and 2026-11-28, one at a time, on one development computer with no other heavy work.
Each script ran as `uv run --project designoptpy python <script>` from a separate current folder, with `--no-show` where the script accepts it.
The Agg Matplotlib backend and the `offscreen` Qt platform made sure that no window appeared.
A default run below 60 s is the shortest of five runs; a longer one ran once ("one run").
Each `--fast-first-run` value is the shortest of three runs.
The tutorials were measured against tutorial 02 (9.204 s) and converted to this reference.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest scripts.
Another computer or another load changes the times, so read the values as rough ratios.
The length class follows the measured time: short below 15 s, medium to 2 min, long to 15 min, and very long above 15 min.

| Script | Default run | `--fast-first-run` | Length |
| --- | --- | --- | --- |
| [`tutorials/tutorial_01_system_mapping.py`](tutorials/tutorial_01_system_mapping.py) | about 0.29 | none | short |
| [`tutorials/starting_recipes.py`](tutorials/starting_recipes.py) | about 1.1 | none | short |
| [`tutorials/tutorial_06_point_optimization.py`](tutorials/tutorial_06_point_optimization.py) | about 1.3 | none | short |
| [`tutorials/tutorial_03_surrogate_model.py`](tutorials/tutorial_03_surrogate_model.py) | about 2.9 | none | short |
| [`tutorials/tutorial_05_compensation.py`](tutorials/tutorial_05_compensation.py) | about 3.3 | about 1.7 | short |
| [`tutorials/tutorial_02_box_solution_space.py`](tutorials/tutorial_02_box_solution_space.py) | about 5.7 | none | short |
| [`tutorials/tutorial_10_independent_replicates.py`](tutorials/tutorial_10_independent_replicates.py) | about 8.6 | about 2.7 | short |
| [`tutorials/tutorial_04_multi_fidelity.py`](tutorials/tutorial_04_multi_fidelity.py) | about 11 | about 1.8 | medium |
| [`tutorials/tutorial_09_component_solution_space.py`](tutorials/tutorial_09_component_solution_space.py) | about 14 | about 5.7 | medium |
| [`tutorials/tutorial_08_requirement_spaces.py`](tutorials/tutorial_08_requirement_spaces.py) | about 16 | about 9.2 | medium |
| [`tutorials/tutorial_07_batch_analysis.py`](tutorials/tutorial_07_batch_analysis.py) | about 18 | none | medium |
| [`solution_spaces/geometric_models.py`](solution_spaces/geometric_models.py) | about 0.21 | none | short |
| [`product_families/product_family_restricted_assignments.py`](product_families/product_family_restricted_assignments.py) | about 0.32 | none | short |
| [`product_families/product_family_commonality_frontier.py`](product_families/product_family_commonality_frontier.py) | about 0.32 | none | short |
| [`surrogate_models/surrogate_workbook_layouts.py`](surrogate_models/surrogate_workbook_layouts.py) | about 0.39 | none | short |
| [`surrogate_models/surrogate_linear_model.py`](surrogate_models/surrogate_linear_model.py) | about 0.64 | none | short |
| [`surrogate_models/surrogate_weighted_cross_validation.py`](surrogate_models/surrogate_weighted_cross_validation.py) | about 0.66 | none | short |
| [`numerical_tools/runge_kutta_oscillator.py`](numerical_tools/runge_kutta_oscillator.py) | about 0.66 | none | short |
| [`surrogate_models/surrogate_formula_versus_network.py`](surrogate_models/surrogate_formula_versus_network.py) | about 0.66 | none | short |
| [`product_families/product_family_design.py`](product_families/product_family_design.py) | about 0.68 | none | short |
| [`surrogate_models/surrogate_line_search_samplers.py`](surrogate_models/surrogate_line_search_samplers.py) | about 0.72 | none | short |
| [`numerical_tools/performance_score_contour.py`](numerical_tools/performance_score_contour.py) | about 0.74 | none | short |
| [`product_families/product_family_shared_intervals.py`](product_families/product_family_shared_intervals.py) | about 0.75 | none | short |
| [`optimization_algorithms/comparisons/point_optimization.py`](optimization_algorithms/comparisons/point_optimization.py) | about 0.77 | none | short |
| [`numerical_tools/signal_filtering.py`](numerical_tools/signal_filtering.py) | about 0.79 | none | short |
| [`solution_spaces/product_sampling_comparison.py`](solution_spaces/product_sampling_comparison.py) | about 0.80 | none | short |
| [`solution_spaces/hollow_sphere_projection.py`](solution_spaces/hollow_sphere_projection.py) | about 0.81 | none | short |
| [`solution_spaces/growth_and_measure_alternatives.py`](solution_spaces/growth_and_measure_alternatives.py) | about 1.0 | none | short |
| [`solution_spaces/solution_space_sphere.py`](solution_spaces/solution_space_sphere.py) | 1 (reference) | none | short |
| [`numerical_tools/bounding_box_samples.py`](numerical_tools/bounding_box_samples.py) | about 1.0 | none | short |
| [`numerical_tools/convex_hull_membership.py`](numerical_tools/convex_hull_membership.py) | about 1.0 | none | short |
| [`numerical_tools/coefficient_extraction.py`](numerical_tools/coefficient_extraction.py) | about 1.1 | none | short |
| [`product_families/product_family_box_optimization.py`](product_families/product_family_box_optimization.py) | about 1.1 | none | short |
| [`surrogate_models/surrogate_regression.py`](surrogate_models/surrogate_regression.py) | about 1.2 | none | short |
| [`product_families/product_family_component_sharing.py`](product_families/product_family_component_sharing.py) | about 1.2 | none | short |
| [`optimization_algorithms/comparisons/point_population_search.py`](optimization_algorithms/comparisons/point_population_search.py) | about 1.3 | none | short |
| [`surrogate_models/surrogate_mapping_equivalence.py`](surrogate_models/surrogate_mapping_equivalence.py) | about 1.4 | none | short |
| [`optimization_algorithms/comparisons/point_gradient_search.py`](optimization_algorithms/comparisons/point_gradient_search.py) | about 1.4 | none | short |
| [`numerical_tools/color_gallery.py`](numerical_tools/color_gallery.py) | about 1.4 | none | short |
| [`numerical_tools/ellipse_classification.py`](numerical_tools/ellipse_classification.py) | about 1.5 | none | short |
| [`product_families/product_family_clique_policies.py`](product_families/product_family_clique_policies.py) | about 1.8 | none | short |
| [`optimization_algorithms/comparisons/point_constrained_search.py`](optimization_algorithms/comparisons/point_constrained_search.py) | about 2.1 | none | short |
| [`surrogate_models/surrogate_cross_validation_plots.py`](surrogate_models/surrogate_cross_validation_plots.py) | about 2.1 | none | short |
| [`surrogate_models/surrogate_svm_classifier_views.py`](surrogate_models/surrogate_svm_classifier_views.py) | about 2.2 | none | short |
| [`optimization_algorithms/comparisons/point_progress_views.py`](optimization_algorithms/comparisons/point_progress_views.py) | about 2.4 | none | short |
| [`solution_spaces/trimming_proposals.py`](solution_spaces/trimming_proposals.py) | about 2.5 | none | short |
| [`surrogate_models/data_to_model_to_solution_space.py`](surrogate_models/data_to_model_to_solution_space.py) | about 3.1 | none | short |
| [`solution_spaces/two_ellipses_box_requirement_space.py`](solution_spaces/two_ellipses_box_requirement_space.py) | about 3.1 | none | short |
| [`solution_spaces/candidate_region_growth_and_update.py`](solution_spaces/candidate_region_growth_and_update.py) | about 3.1 | none | short |
| [`optimization_algorithms/comparisons/programming_solver_demos.py`](optimization_algorithms/comparisons/programming_solver_demos.py) | about 3.4 | none | short |
| [`optimization_algorithms/comparisons/inspect_optimization_decisions.py`](optimization_algorithms/comparisons/inspect_optimization_decisions.py) | about 3.9 | none | short |
| [`solution_spaces/two_ellipses_component_requirement_space.py`](solution_spaces/two_ellipses_component_requirement_space.py) | about 4.0 | none | short |
| [`optimization_algorithms/comparisons/population_progress_views.py`](optimization_algorithms/comparisons/population_progress_views.py) | about 4.1 | none | short |
| [`numerical_tools/sampling_methods.py`](numerical_tools/sampling_methods.py) | about 5.5 | none | short |
| [`research_studies/visualize_benchmark_functions.py`](research_studies/visualize_benchmark_functions.py) | about 9.6 | about 2.1 | medium |
| [`solution_spaces/hollow_sphere_component_solution_spaces.py`](solution_spaces/hollow_sphere_component_solution_spaces.py) | about 14 | about 8.9 | medium |
| [`solution_spaces/hollow_sphere_surrogate_comparison.py`](solution_spaces/hollow_sphere_surrogate_comparison.py) | about 100 (one run) | about 20 | long |
| [`research_studies/benchmarking_surrogate.py`](research_studies/benchmarking_surrogate.py) | about 240 (one run) | about 3.8 | long |
| [`research_studies/benchmarking_solution_compensation_spaces.py`](research_studies/benchmarking_solution_compensation_spaces.py) | about 1100 (one run) | about 4.8 | very long |
| [`application_examples/quadrotor_uav.py`](application_examples/quadrotor_uav.py) | about 0.22 | none | short |
| [`application_examples/two_link_beams.py`](application_examples/two_link_beams.py) | about 0.22 | none | short |
| [`application_examples/two_bar_truss_closed_form.py`](application_examples/two_bar_truss_closed_form.py) | about 0.48 | none | short |
| [`application_examples/truss_analysis.py`](application_examples/truss_analysis.py) | about 0.61 | none | short |
| [`application_examples/engineering_applications.py`](application_examples/engineering_applications.py) | about 0.64 | none | short |
| [`application_examples/truss_bar_restrictions.py`](application_examples/truss_bar_restrictions.py) | about 1.1 | none | short |
| [`application_examples/crash_point_optimization.py`](application_examples/crash_point_optimization.py) | about 1.4 | none | short |
| [`application_examples/crash_score_landscape.py`](application_examples/crash_score_landscape.py) | about 1.7 | none | short |
| [`application_examples/truss_analysis_cases.py`](application_examples/truss_analysis_cases.py) | about 2.2 | none | short |
| [`application_examples/xray_session.py`](application_examples/xray_session.py) | about 3.5 | none | short |
| [`application_examples/uav_seed_search.py`](application_examples/uav_seed_search.py) | about 3.6 | none | short |
| [`application_examples/crash_box_solution_space.py`](application_examples/crash_box_solution_space.py) | about 3.8 | none | short |
| [`application_examples/xray_stored_data.py`](application_examples/xray_stored_data.py) | about 4.6 | none | short |
| [`application_examples/truss_movable_node_optimization.py`](application_examples/truss_movable_node_optimization.py) | about 24 | about 16 | medium |
| [`application_examples/bead_slide_solution_spaces.py`](application_examples/bead_slide_solution_spaces.py) | about 150 (one run) | about 26 | long |
| [`application_examples/springs_series_parallel.py`](application_examples/springs_series_parallel.py) | about 250 (one run) | about 17 | long |
| [`application_examples/truss_movable_node_solution_spaces.py`](application_examples/truss_movable_node_solution_spaces.py) | about 730 (one run) | about 14 | very long |
| [`application_examples/continuous_area_stiffness.py`](application_examples/continuous_area_stiffness.py) | about 900 (one run) | about 28 | very long |
| [`application_examples/uav_product_family.py`](application_examples/uav_product_family.py) | about 2500 (one run) | about 46 | very long |
| [`application_examples/truss_bar_property_solution_spaces.py`](application_examples/truss_bar_property_solution_spaces.py) | about 19000 (one run) | about 60 | very long |
| [`research_studies/product_family_scaling.py`](research_studies/product_family_scaling.py) | about 0.79 | none | short |
| [`research_studies/component_ball_volume_fraction.py`](research_studies/component_ball_volume_fraction.py) | about 0.89 | none | short |
| [`research_studies/compensation_evaluation_order.py`](research_studies/compensation_evaluation_order.py) | about 0.96 | none | short |
| [`research_studies/growth_rate_update_factors.py`](research_studies/growth_rate_update_factors.py) | about 0.98 | none | short |
| [`research_studies/partial_commonality_score.py`](research_studies/partial_commonality_score.py) | about 1.4 | none | short |
| [`research_studies/trimming_slack.py`](research_studies/trimming_slack.py) | about 1.5 | none | short |
| [`research_studies/trimming_method_schematics.py`](research_studies/trimming_method_schematics.py) | about 2.4 | none | short |
| [`research_studies/candidate_space_geometry.py`](research_studies/candidate_space_geometry.py) | about 4.5 | about 2.5 | short |
| [`research_studies/product_family_ellipses.py`](research_studies/product_family_ellipses.py) | about 4.7 | none | short |
| [`research_studies/uav_compensation_benchmark.py`](research_studies/uav_compensation_benchmark.py) | about 83 (one run) | about 1.9 | long |

A run that shows figures or the X-Ray window lasts until you close the windows.
