# Learn DesignOptPy through examples

DesignOptPy selects design variables that meet requirements.
**Point optimization** searches for one best design.
**Solution Space Optimization (SSO)** searches for a region of acceptable designs.
For example, a truss model predicts displacement, and requirements limit the permitted displacement.
A sphere example teaches the same design-and-requirement workflow with a mathematical model.
The example, tutorial, and research programs carry no [stability label](../README.md#stability-labels), because they are learning and research material, not library API; DesignOptRs has its own native lessons.

## Choose a starting example

| Folder | Purpose | Start here |
| --- | --- | --- |
| [tutorials](tutorials/README.md) | Learn concepts and the application programming interface (API) in sequence. | [01: predict outputs from design choices](tutorials/tutorial_01_system_mapping.py), then [02: find acceptable regions](tutorials/tutorial_02_box_solution_space.py). |
| [simple_examples](simple_examples/README.md) | Apply a method to a mathematical problem that requires no engineering background. | [Find a box inside a sphere](simple_examples/solution_space_sphere.py). |
| [application_examples](application_examples/README.md) | Connect design variables and requirements to a physical system. | [Analyze a loaded truss](application_examples/truss_analysis.py), then examine car crashes or drones. |
| [research_studies](research_studies/README.md) | Draw and study the mechanics of the method itself, compare search methods on small constructed problems, and answer one research question with a complete study that records its numbers. | [Compare the trimming slacks](research_studies/trimming_slack.py) after tutorial 09, [compare three product-family searches](research_studies/product_family_ellipses.py) after the product-family lessons of `simple_examples`, [count product-family assignment schemes](research_studies/product_family_scaling.py), or compare [compensation policies on a drone](research_studies/uav_compensation_benchmark.py). |

Tutorials follow learning objectives.
The `simple_examples` and `application_examples` folders group examples by the problem they describe.
The `research_studies` folder groups illustrations and studies of the method itself, and complete studies by their research question.

- Trusses and drones are physical applications.
- Spheres, analytical functions, synthetic data, and abstract component-sharing intervals are mathematical examples.
  Analytical functions provide formula-based results.
  Synthetic data are generated, not measured from a physical system.
- Some mathematical and physical examples contain advanced studies that take longer to run.

## Run the first examples

Install Python 3.12–3.14 and `uv` as described in the
[workspace setup guide](../README.md#installation-and-availability).
From the repository root, run:

```shell
cd designoptpy
uv sync --locked --all-packages --group dev
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

What the three scripts print:

- The first script prints model outputs for a small set of designs.
- The sphere script prints box bounds and the good fraction of an independently sampled validation set.
- The truss script prints displacements, stresses, and bar forces beside hand statics.
  It also counts the sampled tube designs that meet the strength limits.

These three examples print terminal output and open no plot window.
Each script first prints the path of a new run folder below `RESULTS` in the current folder.
The run folder keeps a copy of the printed output (see [what a run saves and shows](#what-a-run-saves-and-shows)).
Each folder guide describes the remaining scripts, required data, and figures.

## Read and modify an example

1. Read the module description to understand its problem and assumptions.
2. Read the `run()` docstring, or the named study function, for inputs and outputs.
   A docstring is the help text of a function. The final script block shows its call.
3. Change one input or requirement, then run the example again.
   NumPy design arrays contain one design per row and one variable per column.
4. Inspect the returned result for details beyond the printed summary.

You can also import examples from a Python session started in `designoptpy`:

```python
from examples.simple_examples.solution_space_sphere import run

box, validation = run(results_folder=None)  # Print the results and write no file.
print(box.lower, box.upper, validation.purity_interval)
```

Importing a module does not run its example.
A plain call, such as `run()`, saves and shows the same output as the script.
The installed `designoptpy` packages contain the numerical methods.
These scripts demonstrate the public APIs. They are licensed under the MIT OR Apache-2.0 license.
For algorithm options, read the component guides listed in the
[workspace README](../README.md#solve-and-check-a-design).

## What a run saves and shows

Every example script and every example entry function, such as `run()`, saves its results and shows its figures by default.
A script run and a plain function call print, save, and show the same output.

- The run first prints the path of a new run folder, `RESULTS/<workflow>/<timestamp>`, below the current folder.
- The run folder holds `Console Output.txt`, a copy of the console output while the run folder is open.
  It also holds the saved figures and copied input data, such as the X-Ray workbook or the case table of tutorial 07.
  `coefficient_extraction.py` also saves its recovered coefficients there as `coefficients.json`.
  Tutorials 02 to 10, thirteen `simple_examples` scripts (`programming_solver_demos.py`, `pareto_search_demo.py`,
  `point_gradient_search.py`, `point_constrained_search.py`, `point_population_search.py`,
  `benchmarking_solution_compensation_spaces.py`, `two_ellipses_box_requirement_space.py`,
  `two_ellipses_component_requirement_space.py`, `data_to_model_to_solution_space.py`,
  `hollow_sphere_component_solution_spaces.py`, `hollow_sphere_projection.py`, `hollow_sphere_surrogate_comparison.py`,
  and `bayesian_feasibility_search.py`),
  fifteen `application_examples` scripts (`bead_slide_solution_spaces.py`, `crash_box_solution_space.py`,
  `crash_score_landscape.py`, `crash_point_optimization.py`, `xray_session.py`, `xray_stored_data.py`,
  `truss_bar_property_solution_spaces.py`, `truss_movable_node_optimization.py`, `truss_movable_node_solution_spaces.py`,
  `continuous_area_stiffness.py`, `truss_bar_restrictions.py`, `two_bar_truss_closed_form.py`, `springs_series_parallel.py`,
  `two_link_beams.py`, and the drone product-family study `uav_product_family.py`), and ten `research_studies` scripts
  (`compensation_evaluation_order.py`, `component_ball_volume_fraction.py`, `growth_rate_update_factors.py`,
  `candidate_space_geometry.py`, `partial_commonality_score.py`, `trimming_method_schematics.py`, `trimming_slack.py`,
  `product_family_scaling.py`, `uav_compensation_benchmark.py`, and
  `product_family_ellipses.py`) also write `Results.json`, their settings and numerical results in one strict JSON file
  (see [Run results files](../packages/designoptpy-core/README.md#run-results-files)).
  The compensation study `benchmarking_solution_compensation_spaces.py` replaces its `Results.json` after each finished run,
  so a failed study keeps its finished runs.
  `product_family_scaling.py`, `uav_compensation_benchmark.py`, and `product_family_ellipses.py` replace the file after each
  finished unit of work (each enumerated variant count, each run, and each method), so it always holds the finished work.
  The drone product-family study also writes one checkpoint per product, `checkpoint-product-<p>.json`, and its `Results.json` holds the figure data,
  so `redraw_figures` (or `--redraw RESULTS_FILE`) draws the figures of a saved run again without any search.
  The run folder never holds copies of source files.
- An example with figures saves them in the run folder as Portable Network Graphics (PNG) files.
  The continuous-area, bead-slide solution-space, and drone product-family studies also save each figure as a PDF file.
  The spring study (`springs_series_parallel.py`) saves its component, metric, and comparison figures also as PDF files, and its evolution figures as PNG files only.
  The compensation study (`benchmarking_solution_compensation_spaces.py`) saves one figure per benchmark as a PNG and a PDF file.
  After the run folder closes, the example shows the figures in windows.
  The run ends when you close the windows.
- The X-Ray examples save an `XRay-<timestamp>` export folder inside the run folder.
  Then they open the interactive X-Ray window.
- The continuous-area, bead-slide solution-space, drone product-family, truss element-property, movable-node solution-space, spring, and hollow-sphere component studies and tutorial 07 also make many diagnostic figures, the case figures.
  A study saves each case figure and closes it at once. It shows only its summary figures.
  Tutorials 02 and 08 treat the convergence views of their searches the same way: they save them (in `sphere_metrics` and `metrics/<rule>`) and close them at once.
  The surrogate study (`benchmarking_surrogate.py`) does the same with its snapshot figures, one per method and retained model:
  it shows only its comparison and results figures.
  The continuous-area, drone product-family, and spring studies make case figures only with a run folder.
  The hollow-sphere component study with `results_folder=None` and `case_figures=True` shows its case figures with the summary figures instead.
- The two movable-node truss examples also save a rotating view of each spatial truss figure: one camera turn as a GIF file beside the PNG file.
  A video of the turn is written only on request, because it needs the external program FFmpeg.
- `point_optimization.py` and `starting_recipes.py` call two entry functions, so each script run creates two run folders.

These scripts have figures or a window:

| Folder | Scripts with figures or a window |
| --- | --- |
| [tutorials](tutorials/README.md) | `tutorial_02_box_solution_space.py`, `tutorial_03_surrogate_model.py`, `tutorial_04_multi_fidelity.py`, `tutorial_05_compensation.py`, `tutorial_06_point_optimization.py`, `tutorial_07_batch_analysis.py`, `tutorial_08_requirement_spaces.py`, `tutorial_09_component_solution_space.py`, and `starting_recipes.py` |
| [simple_examples](simple_examples/README.md) | `inspect_optimization_decisions.py`, `data_to_model_to_solution_space.py`, `steepest_descent.py`, `surrogate_regression.py`, `visualize_benchmark_functions.py`, `benchmarking_surrogate.py`, `benchmarking_solution_compensation_spaces.py`, `trimming_proposals.py`, `growth_and_measure_alternatives.py`, `candidate_region_growth_and_update.py`, `product_sampling_comparison.py`, `product_family_component_sharing.py`, `product_family_shared_intervals.py`, `product_family_box_optimization.py`, `surrogate_mapping_equivalence.py`, `surrogate_cross_validation_plots.py`, `surrogate_svm_classifier_views.py`, `hollow_sphere_component_solution_spaces.py`, `hollow_sphere_projection.py`, `hollow_sphere_surrogate_comparison.py`, `two_ellipses_box_requirement_space.py`, and `two_ellipses_component_requirement_space.py`; the point-optimization lessons `point_gradient_search.py`, `point_constrained_search.py`, `point_population_search.py`, `programming_solver_demos.py`, `pareto_search_demo.py`, `point_progress_views.py`, `population_progress_views.py`, and `bayesian_feasibility_search.py`; and the numerical tool demos `convex_hull_membership.py`, `ellipse_classification.py`, `bounding_box_samples.py`, `sampling_methods.py`, `runge_kutta_oscillator.py`, `signal_filtering.py`, `color_gallery.py`, and `performance_score_contour.py` |
| [application_examples](application_examples/README.md) | `continuous_area_stiffness.py`, `bead_slide_solution_spaces.py`, `crash_box_solution_space.py`, `crash_score_landscape.py`, `crash_point_optimization.py`, `truss_analysis_cases.py`, `truss_bar_restrictions.py`, `truss_bar_property_solution_spaces.py`, `truss_movable_node_optimization.py`, `truss_movable_node_solution_spaces.py`, `springs_series_parallel.py`, `uav_product_family.py`, `xray_session.py`, and `xray_stored_data.py` |
| [research_studies](research_studies/README.md) | `compensation_evaluation_order.py`, `component_ball_volume_fraction.py`, `growth_rate_update_factors.py`, `candidate_space_geometry.py`, `partial_commonality_score.py`, `trimming_method_schematics.py`, `trimming_slack.py`, `product_family_scaling.py`, `uav_compensation_benchmark.py`, and `product_family_ellipses.py` |

The other scripts draw no figure.

Script options:

- `--no-save` writes no file. Every script accepts it.
- `--no-show` opens no window. Only the scripts with figures or a window accept it.
  The figures are still saved in the run folder.
- A script rejects an option that it does not use, with a usage error.

Function options:

- `results_folder` sets the parent of the run folder. The default is `"RESULTS"`.
  A relative path starts at the current folder. `None` writes no file.
- Entry functions with figures or a window also accept `show_figures` (default `True`) and `keep_figures` (default `False`).
    - `show_figures=False` opens no window.
    - `keep_figures=True` keeps the figures open after the call returns, for work at a Python prompt.
      With `show_figures=True`, the windows open and the call returns without waiting.
      With `show_figures=False`, call `matplotlib.pyplot.show()` to display the figures later.
      An X-Ray example returns its kept window in `result.controller`.
    - Without `keep_figures`, the call closes its figures before it returns.
    - A function draws a figure only when it saves, shows, or keeps it.
      With `results_folder=None` and both options false, it draws no figure.
- On a computer without a display, use `--no-show`, or `show_figures=False` from Python.

Why the windows open last:
while a run folder is open, it copies the console output of the whole process into `Console Output.txt`.
It also holds a lock on the console streams.
The windows therefore open only after the run folder closes.
The console log is then complete, and a window that waits for you does not hold the console.

More details of the run records:

- The run folder restores the console streams when the function returns or raises an exception.
- An entry function checks its own inputs before it creates the run folder, so such an invalid input creates no folder.
  An input that a library function rejects during the run can still leave a run folder with its console log.
- The output options do not change the numerical results.
- Individual model and plotting helpers have no run-recording side effects.
- Tests pass their own small budgets, `results_folder=None` or a temporary folder, and `show_figures=False`.

## Default runs and fast first runs

The default call of each example runs the full example configuration, the study as designed.
It therefore shows the method working, not a shortened preview.
The tutorial defaults are the lesson configurations.
Some example studies are long; the [run-time table](#relative-run-times) compares them.

- Each long study defines a module constant `FAST_FIRST_RUN` with small settings.
  Its module docstring shows the call.
  The application studies with `FAST_FIRST_RUN` are `continuous_area_stiffness.py`, `bead_slide_solution_spaces.py`,
  `truss_bar_property_solution_spaces.py`, `truss_movable_node_optimization.py`, `truss_movable_node_solution_spaces.py`,
  `springs_series_parallel.py`, and `uav_product_family.py`.
  The research studies with `FAST_FIRST_RUN` are `research_studies/candidate_space_geometry.py` and
  `research_studies/uav_compensation_benchmark.py`.
- `uv run python <script> --fast-first-run` runs these small settings directly.
  Add `--no-save` and `--no-show` for a short run with no file and no window.
- From Python, pass them in the form that the study defines.
  Keyword settings: `run(**FAST_FIRST_RUN)`; then you can still change any other keyword.
  An options record: `run_surrogate_sweep(FAST_FIRST_RUN)` or `uav_product_family.run(FAST_FIRST_RUN)`;
  change other settings with `dataclasses.replace(FAST_FIRST_RUN, ...)`.
- Smaller settings reduce work and can change solution quality.

Tutorials 04, 05, 08, 09, and 10 define `FAST_FIRST_RUN` too and accept `--fast-first-run`; the other lessons are short.
Tutorial 04 needs it because its default training uses one million candidates per acquisition.
The tutorials accept their search settings as keywords too.
For example, configure a shorter box lesson explicitly:

```python
from designoptpy.sso import BoxSsoOptions
from examples.tutorials.tutorial_02_box_solution_space import run

short = BoxSsoOptions(
    number_samples=40,
    maximum_iterations=4,
    maximum_exploration_iterations=2,
    maximum_consolidation_iterations=2,
)
result = run(options=short, sphere_search_options=short, rng=7)
print(result.disk.candidate_box, result.sphere.candidate_box)
```

The call saves the console log, `figure.png`, `sphere_box.png`, `sphere_projection.png`, the convergence views in `metrics` and `sphere_metrics`,
and `Results.json` in a new `RESULTS/tutorial_02_box_solution_space/<timestamp>` folder.
Then it shows the figures and returns when you close the windows.
Smaller search limits reduce work and can change solution quality.
The default problem constants stay fixed, so the analytical reference of each lesson remains valid.
To inspect individual steps, use breakpoints and the debugger.
Or import the function and inspect its result.

### Relative run times

The table gives the time of one direct script run, `uv run python examples/<folder>/<file>`, as a multiple of the
`solution_space_sphere.py` run.
Each run saved its run folder. Scripts with figures or a window ran with `--no-show`,
so the times exclude the time that a window stays open.
The Qt window platform was set to `offscreen` as a guard, so no window could appear.
Each value of a short default run is the shortest of five runs, and each `--fast-first-run` value is the shortest of at least three runs.
The runs used one development computer while other work ran on it.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest scripts.
Another computer or another load changes the times, so read the values as rough ratios.
The [tutorial guide](tutorials/README.md#relative-run-times) compares the tutorials, including the fast first runs of tutorials 04, 05, 08, 09, and 10.

| Script | Default run | `--fast-first-run` | Length of the default run |
| --- | --- | --- | --- |
| `simple_examples/solution_space_sphere.py` | 1 (reference) | none | short |
| `simple_examples/geometric_models.py` | about 0.2 | none | short |
| `simple_examples/product_family_restricted_assignments.py` | about 0.3 | none | short |
| `simple_examples/surrogate_workbook_layouts.py` | about 0.5 | none | short |
| `simple_examples/surrogate_line_search_samplers.py` | about 0.6 | none | short |
| `simple_examples/surrogate_weighted_cross_validation.py` | about 0.6 | none | short |
| `simple_examples/hollow_sphere_projection.py` | about 0.6 | none | short |
| `simple_examples/point_optimization.py` | about 0.7 | none | short |
| `simple_examples/product_family_design.py` | about 0.7 | none | short |
| `simple_examples/runge_kutta_oscillator.py` | about 0.7 | none | short |
| `simple_examples/surrogate_linear_model.py` | about 0.7 | none | short |
| `simple_examples/surrogate_formula_versus_network.py` | about 0.7 | none | short |
| `simple_examples/product_family_shared_intervals.py` | about 0.7 | none | short |
| `simple_examples/performance_score_contour.py` | about 0.8 | none | short |
| `simple_examples/bounding_box_samples.py` | about 0.9 | none | short |
| `simple_examples/convex_hull_membership.py` | about 0.9 | none | short |
| `simple_examples/signal_filtering.py` | about 0.9 | none | short |
| `simple_examples/product_family_box_optimization.py` | about 0.9 | none | short |
| `simple_examples/product_family_commonality_frontier.py` | about 0.9 | none | short |
| `simple_examples/product_family_component_sharing.py` | about 1.1 | none | short |
| `simple_examples/growth_and_measure_alternatives.py` | about 1.2 | none | short |
| `simple_examples/product_sampling_comparison.py` | about 1.2 | none | short |
| `simple_examples/surrogate_regression.py` | about 1.2 | none | short |
| `simple_examples/coefficient_extraction.py` | about 1.3 | none | short |
| `simple_examples/point_gradient_search.py` | about 1.3 | none | short |
| `simple_examples/point_population_search.py` | about 1.3 | none | short |
| `simple_examples/ellipse_classification.py` | about 1.4 | none | short |
| `simple_examples/surrogate_mapping_equivalence.py` | about 1.4 | none | short |
| `simple_examples/color_gallery.py` | about 1.6 | none | short |
| `simple_examples/product_family_clique_policies.py` | about 1.6 | none | short |
| `simple_examples/pareto_search_demo.py` | about 1.9 | none | short |
| `simple_examples/point_constrained_search.py` | about 1.9 | none | short |
| `simple_examples/surrogate_cross_validation_plots.py` | about 2.2 | none | short |
| `simple_examples/steepest_descent.py` | about 2.2 | none | short |
| `simple_examples/inspect_optimization_decisions.py` | about 2.3 | none | short |
| `simple_examples/surrogate_svm_classifier_views.py` | about 2.4 | none | short |
| `simple_examples/two_ellipses_box_requirement_space.py` | about 2.5 | none | short |
| `simple_examples/trimming_proposals.py` | about 2.7 | none | short |
| `simple_examples/point_progress_views.py` | about 2.7 | none | short |
| `simple_examples/data_to_model_to_solution_space.py` | about 3.5 | none | short |
| `simple_examples/programming_solver_demos.py` | about 3.6 | none | short |
| `simple_examples/candidate_region_growth_and_update.py` | about 3.8 | none | short |
| `simple_examples/two_ellipses_component_requirement_space.py` | about 4 | none | short |
| `simple_examples/bayesian_feasibility_search.py` | about 4.4 | none | short |
| `simple_examples/population_progress_views.py` | about 4.6 | none | short |
| `simple_examples/visualize_benchmark_functions.py` | about 6 | about 3 | short |
| `simple_examples/sampling_methods.py` | about 7 | none | short |
| `simple_examples/hollow_sphere_component_solution_spaces.py` | about 13 | about 11 | medium |
| `simple_examples/hollow_sphere_surrogate_comparison.py` | about 90 | about 17 | long |
| `simple_examples/benchmarking_surrogate.py` | about 500 (one run, upper estimate) | about 3.6 | long |
| `simple_examples/benchmarking_solution_compensation_spaces.py` | about 2000 (estimate) | about 5 | very long |
| `application_examples/quadrotor_uav.py` | about 0.3 | none | short |
| `application_examples/two_link_beams.py` | about 0.4 | none | short |
| `application_examples/truss_analysis.py` | about 0.6 | none | short |
| `application_examples/two_bar_truss_closed_form.py` | about 0.6 | none | short |
| `application_examples/engineering_applications.py` | about 0.7 | none | short |
| `application_examples/crash_point_optimization.py` | about 0.9 | none | short |
| `application_examples/crash_score_landscape.py` | about 1.1 | none | short |
| `application_examples/truss_bar_restrictions.py` | about 1.2 | none | short |
| `application_examples/truss_analysis_cases.py` | about 2.1 | none | short |
| `application_examples/xray_session.py` | about 3 | none | short |
| `application_examples/crash_box_solution_space.py` | about 3.5 | none | short |
| `application_examples/uav_seed_search.py` | about 3.5 | none | short |
| `application_examples/xray_stored_data.py` | about 4 | none | short |
| `application_examples/truss_movable_node_optimization.py` | about 70 (estimate) | about 16 | long |
| `application_examples/bead_slide_solution_spaces.py` | about 200 (one run) | about 45 | long |
| `application_examples/springs_series_parallel.py` | about 540 (upper estimate) | about 23 | long |
| `application_examples/truss_movable_node_solution_spaces.py` | more than 1100 (estimate) | about 14 | very long |
| `application_examples/continuous_area_stiffness.py` | about 1700 (estimate) | about 12 | very long |
| `application_examples/uav_product_family.py` | about 3000 | about 19 | very long |
| `application_examples/truss_bar_property_solution_spaces.py` | more than 15000 (estimate) | about 80 | very long |
| `research_studies/component_ball_volume_fraction.py` | about 0.8 | none | short |
| `research_studies/growth_rate_update_factors.py` | about 0.9 | none | short |
| `research_studies/compensation_evaluation_order.py` | about 1.2 | none | short |
| `research_studies/partial_commonality_score.py` | about 1.4 | none | short |
| `research_studies/trimming_slack.py` | about 1.5 | none | short |
| `research_studies/trimming_method_schematics.py` | about 2.1 | none | short |
| `research_studies/candidate_space_geometry.py` | about 5 | about 2.7 | short |
| `research_studies/product_family_scaling.py` | about 1.6 | none | short |
| `research_studies/uav_compensation_benchmark.py` | about 150 (one run) | about 3.5 | long |
| `research_studies/product_family_ellipses.py` | about 4.4 | none | short |

The rows of `product_family_scaling.py` and `uav_compensation_benchmark.py`
come from a later session (2026-11-26) with a heavier and more variable load:
the reference run took 3.2 s to 11 s there. Each value is the shortest run of the study divided by the shortest
of 16 reference runs of the same session: the shortest of nine or more runs for the short study and the fast first run,
and one run for the default drone study. Read them as rough ratios.

The row of `bayesian_feasibility_search.py` was measured on 2026-11-26 while parallel work loaded the computer: five runs of the
lesson, each directly after a run of `solution_space_sphere.py`; the ratio divides the shortest lesson run (11.5 s) by the shortest
reference run (2.6 s).

The rows of `surrogate_regression.py` and `steepest_descent.py` were measured on 2026-11-25: the shortest of two runs each,
between three runs of the reference on the same computer under heavy load.

On 2026-11-25, the rows of `visualize_benchmark_functions.py` and `benchmarking_surrogate.py` were measured again while other work loaded the computer heavily.
Each of their runs ran directly after a run of `solution_space_sphere.py`, and each ratio divides the shortest time of the script by the shortest time of these reference runs.
The default surrogate study ran once (1,363 s). Its ratio divides by the shortest reference run of that session (2.7 s), so it is an upper estimate.

On 2026-11-25, the `benchmarking_solution_compensation_spaces.py` row was measured again for the three-policy study.
Its `--fast-first-run` ran five times, each directly after a run of `solution_space_sphere.py`.
The ratio divides the shortest time of the script (13.0 s) by the shortest time of these reference runs (2.5 s).
Its default study is too long for one timed run, so its value is an estimate.
One run of each of the 23 benchmarks, with every other default setting, took 575 s.
The preparation time plus 10 times the run time, summed over the benchmarks, gives about 5,200 s, and the ratio divides it by the same reference time.
The default runs of the two other long studies were not measured again.
Their values come from earlier measurements, which also opened no window.
The seven `surrogate_` lessons were timed later, with the same method and a new `solution_space_sphere.py` reference run.

The rows of the ten tool lessons, the [numerical tool demos](simple_examples/README.md#numerical-tool-demos) and
`truss_analysis_cases.py`, were measured later, on 2026-11-25, while other heavy work ran on the computer.
Each of their values is the shortest of eight or nine runs, against the shortest of nine reference runs, with the Agg Matplotlib backend.
In the same session, `geometric_models.py` and `truss_analysis.py` measured about 0.17 and 0.65, close to their rows,
so the two measurements compare.

The rows of the seven point-optimization lessons were measured later, while other heavy work ran on the computer.
Each is the shortest of at least eight runs, divided by the shortest reference run of the same sessions.
The rows of `surrogate_mapping_equivalence.py` and of the `product_family_*` lessons other than `product_family_design.py` come from a later session with its own reference run.
In that session, `product_family_design.py` measured about 0.5.

The two ellipse lessons and the bead-slide study were timed later, in one session with a new `solution_space_sphere.py` reference,
while much other work ran on the computer. The default bead-slide study was timed once.
Its three searches took about seven tenths of that run, and the export of its figures most of the rest.
Most of its fast first run is the export of the summary, comparison, and case figures in PNG and PDF; the three searches take about one eighth of it.

The three crash studies and the data-to-model lesson were measured later, together with a new reference run, on a computer under heavy load;
their values are rougher than the others.

The three truss studies were measured later, while other work kept the processor fully loaded, so read their values as upper estimates.
The reference run took 1.7 s then. Each `--fast-first-run` value comes from two runs.
The element-property `--fast-first-run` value comes from two later runs, after its reduced configuration changed; the reference run took 1.8 s then.
Their default values are estimates:

- Movable-node optimization: one default run without a run folder and without figures. Its displacement problem stalled after 12 SQP iterations.
- Movable-node solution spaces: the searches with 5 instead of 300 iterations per phase, scaled linearly to 300 iterations.
  The searches can slow down as their padding grows, and the truss figures and their rotating views add to that time.
- Element properties: one earlier timed run of the default 12-bar truss with 50 and 100 samples and 20 iterations per phase (about 380),
  scaled by the iteration count (200 instead of 20), the number of cases (20 instead of 4),
  and the padding rows of each component iteration, which bound the work of one iteration from below. Larger sample counts add to that time.

The three hollow-sphere rows come from one later session on a development computer, under heavy load from other work.
That session timed the reference script 11 times and used its shortest run.
The default runs of the hollow-sphere component and surrogate studies are single runs.
Most of the time of the component study goes to its figures, the case figures included, so its fast first run is almost as long as its default run.

The default continuous-area study is too long for one timed run, so its value is an estimate.
The four runs with 500 samples (division counts 1 to 4) and the run with 4 divisions and 100 samples were timed one by one.
The growth of the time with the sample count at 4 divisions scales them to the other sample counts, and the estimate sums the 20 runs. The 4-division runs are the most expensive,
and corner removal takes most of their time. Most of the fast first run is the export of the figures of each run.

The default drone product-family row was measured with an earlier version of the script that drew no figures.
Drawing and saving the figures add to that time.
Its component searches (step 2) took about four fifths of that run and the metaheuristic study about one eighth.

The seven `research_studies` rows from `component_ball_volume_fraction.py` to `candidate_space_geometry.py`
were measured on 2026-11-26 in one session with a new `solution_space_sphere.py` reference run,
while parallel runs of other work loaded the computer heavily.
Each script ran five times, also with `--fast-first-run`, interleaved with five reference runs.
Each value divides the shortest time of the script by the shortest reference run (3.3 s; the reference runs took 3.3 s to 12.3 s).
The load changed from run to run, so read these values as rough ratios.

The four rows of `two_link_beams.py`, `two_bar_truss_closed_form.py`, `truss_bar_restrictions.py`, and `springs_series_parallel.py`
were measured on 2026-11-26 in one session with 12 new `solution_space_sphere.py` reference runs,
while other work kept the processor fully loaded; the times of one script varied by a factor of up to ten.
Each short value is the shortest of five runs, and the spring `--fast-first-run` value the shortest of three runs (72.6 s),
each divided by the shortest reference run of the session (3.2 s).
Most of the spring fast first run is the drawing and export of its figures; its two searches took about 12 s of it.
The default spring study is too long for one timed run under this load, so its value is an estimate.
The searches alone, with 300 samples and without figures, took 252 s with 10 + 10 iterations and 540 s with 20 + 20.
A per-iteration time that grows linearly with the iteration count fits both runs and gives about 1,600 s for 50 + 50 iterations.
The estimate adds 100 s for the figures, about twice their time in the fast first run, because the regions of the default run have more cuts.
The ratio divides this sum of about 1,700 s by the shortest reference run, so it is an upper estimate:
the reference runs directly after the searches took 8 to 17 s, which would give a ratio of about 100 to 200.

The `research_studies/product_family_ellipses.py` row was measured on 2026-11-26 while other heavy work loaded the computer:
the shortest of five runs (22.2 s), each directly after a run of `solution_space_sphere.py`, divided by the shortest of these five reference runs (5.0 s).

A run that shows figures or the X-Ray window lasts until you close the windows.

## If the first run fails

- **Import or setup failure.**
    - Run source examples from `designoptpy` after the [source installation](../README.md#installation-and-availability).
    - Example modules are development assets under `examples/`, not installed runtime modules.
    - If a required dependency is missing, repair the environment. Do not substitute an unrelated model.
- **Shape or real-value diagnostic.**
    - Keep design arrays `(n_samples, n_variables)` and response arrays `(n_samples, n_measures)`.
    - Keep a response column even for one measure.
    - The library rejects complex values before numeric conversion, including arrays with zero imaginary parts.
    - Read the named parameter in the diagnostic and check that input.
- **Budget exhausted or solver unsuccessful.**
    - Inspect `status`, `success`, `converged`, `budget_exhausted`, and the actual counts of a point result.
    - Evaluate final bounds and physical residuals independently. Inequality callbacks use `c(x) <= 0`.
    - An incumbent is the best design found so far.
      A feasible incumbent from a limited search does not establish an optimum.
    - For a solution space region, inspect the termination evidence and sample the returned region independently.
    - A validation fraction describes the tested samples.
      It does not guarantee that unsampled designs are good.
- **Physical model rejects a candidate.**
    - Keep coordinate, force, mass, and modulus units consistent with the requirements.
    - For tubes, sample radius and wall fraction. Then set `thickness = radius * wall_fraction` with `0 < wall_fraction <= 1`.
      Independent radius and thickness bounds can create invalid sections.
    - Use the returned measure names to align limits with output columns.
- **Headless figure export fails, or a run waits for a window.**
    - Run the script with `--no-show`, or pass `show_figures=False` to the function.
      The figures are still saved in the run folder.
    - Set `MPLBACKEND=Agg` before starting Python, and choose a writable `results_folder`.
      Agg is the Matplotlib plotting backend for image output without a display.
    - Do not change the global backend after importing plotting libraries.
    - Save returned figures with `figure.savefig(path)`. Close only figures that your code owns.

## Source layout and verification

- Scripts reside in the three script folders `simple_examples`, `application_examples`, and `research_studies`.
  Include the folder in commands and imports.
  `research_studies/uav_compensation_benchmark.py` imports modules of `application_examples` and `simple_examples`;
  run directly, it adds the folder above `examples` to the module search path, and it imports nothing else across folders.
  The ellipse and distance models are in [simple_examples/geometric_models.py](simple_examples/geometric_models.py).
- The [tests](tests/) folder verifies behavior.
  The `examples` Nox session, a separate check group, runs the scripts without a display in temporary working directories.
  Each script saves its run folder in its temporary directory, so the default save path runs.
  A script that declares `--no-show` runs there with that option, so it opens no window.
  A script with `FAST_FIRST_RUN` runs there with `--fast-first-run`, so the check stays short.
  A file whose name starts with `_`, such as `tutorials/_lesson_records.py`, is a helper module, not a script, and is not run.
  See [local checks](../CONTRIBUTING.md#local-checks).
- Application inputs reside under `application_examples/data`.
    - Drone snapshots, saved copies of catalogue data, reside in its `quadrotor_catalogues` subdirectory.
    - Keep that directory when copying source examples.
    - Read the [source and license](application_examples/data/quadrotor_catalogues/README.md#source-and-license) of the snapshots.
    - Runtime distributions exclude these source-example inputs.
- The two model-data workbooks of `surrogate_workbook_layouts.py` reside in `simple_examples/data/model_data_workbooks`.
  Read their [format and license](simple_examples/data/model_data_workbooks/README.md).
  Keep that directory when copying the lesson. Runtime distributions exclude these inputs too.
- The two noisy linear workbooks of `data_to_model_to_solution_space.py` reside under `simple_examples/data/noisy_linear_data`.
  Read their [format and source](simple_examples/data/noisy_linear_data/README.md).
- Research inputs reside under `research_studies/data`, one subfolder per topic: the fixed designs of `candidate_space_geometry.py`
  in `candidate_space_geometry`.
  Read their formats and sources in the [index](research_studies/data/README.md). Runtime distributions exclude these inputs too.
- Importing the library or an example creates no result folders. Only a run of an example creates one.
