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
- Each saved figure is a PNG file at 200 dots per inch (a full-width figure is 1280 pixels wide), sometimes with PDF or SVG copies,
  and an editable figure file `<name>.pickle.gz` with the same name.
  `designoptpy.core.plotting.load_figure("<name>.pickle.gz")` opens that file again as a live Matplotlib figure: show it with `plt.show()`
  (inside `plt.rc_context(figure_style())`, so three-dimensional tick labels keep their font), rotate a three-dimensional view with the mouse
  or `view_init`, change titles or limits, and save it again.
  Load only files that you made or trust, because loading a pickle can run code; loading needs the same Matplotlib version,
  and mouse handlers and slider widgets are not stored
  (see [Editable figure files](../packages/designoptpy-core/README.md#editable-figure-files)).
- Figures have one of three shapes (`designoptpy.core.plotting.style.figure_size`): a golden landscape, 6.4 by 3.955 inches, for histories,
  bar charts, and fits; a square, 4.8 by 4.8 inches, for three-dimensional views and views whose axes share one scale;
  and a golden portrait, 5.253 by 8.5 inches, for tall content. Grids of panels, side-by-side comparisons, drawings to scale,
  and three-dimensional views with a legend beside them keep their own sizes. Saved PNG files show the whole figure, so they have its shape:
  a landscape is 1280 by 791 pixels and a square 960 by 960 pixels. Legends and labels stay inside the figure.
  A few figures of their own size whose content needs no fixed frame, such as the color gallery, are cut to their drawn content (`crop=True`).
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

Tutorials 04, 05, 08, 09, and 10 define `FAST_FIRST_RUN` too and accept `--fast-first-run`.
The other lessons are short, except the saved default run of tutorial 07, which draws 61 figures.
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

The table gives the time of one direct script run as a multiple of the `solution_space_sphere.py` run.
The runs took place on 2026-11-27 and 2026-11-28, one at a time, on one development computer with no other heavy work.
Each script ran as `uv run --project designoptpy python <script>` from a separate current folder, so each run saved its run folder there.
Scripts that accept `--no-show` ran with it, so the times exclude the time that a window stays open.
Each run also used the Agg Matplotlib backend and the `offscreen` Qt platform as guards, so no window could appear.
The value of a default run below 60 s is the shortest of five runs. A default run of 60 s or more ran once, and its value says "one run".
Each `--fast-first-run` value is the shortest of three runs.
The shortest reference run took 1.607 s.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest scripts.
Another computer or another load changes the times, so read the values as rough ratios.
The [tutorial guide](tutorials/README.md#relative-run-times) compares the tutorials, including the fast first runs of tutorials 04, 05, 08, 09, and 10.

| Script | Default run | `--fast-first-run` | Length of the default run |
| --- | --- | --- | --- |
| `simple_examples/geometric_models.py` | about 0.21 | none | short |
| `simple_examples/product_family_restricted_assignments.py` | about 0.32 | none | short |
| `simple_examples/product_family_commonality_frontier.py` | about 0.32 | none | short |
| `simple_examples/surrogate_workbook_layouts.py` | about 0.39 | none | short |
| `simple_examples/surrogate_linear_model.py` | about 0.64 | none | short |
| `simple_examples/surrogate_weighted_cross_validation.py` | about 0.66 | none | short |
| `simple_examples/runge_kutta_oscillator.py` | about 0.66 | none | short |
| `simple_examples/surrogate_formula_versus_network.py` | about 0.66 | none | short |
| `simple_examples/product_family_design.py` | about 0.68 | none | short |
| `simple_examples/surrogate_line_search_samplers.py` | about 0.72 | none | short |
| `simple_examples/performance_score_contour.py` | about 0.74 | none | short |
| `simple_examples/product_family_shared_intervals.py` | about 0.75 | none | short |
| `simple_examples/point_optimization.py` | about 0.77 | none | short |
| `simple_examples/signal_filtering.py` | about 0.79 | none | short |
| `simple_examples/product_sampling_comparison.py` | about 0.80 | none | short |
| `simple_examples/hollow_sphere_projection.py` | about 0.81 | none | short |
| `simple_examples/growth_and_measure_alternatives.py` | about 1.0 | none | short |
| `simple_examples/solution_space_sphere.py` | 1 (reference) | none | short |
| `simple_examples/bounding_box_samples.py` | about 1.0 | none | short |
| `simple_examples/convex_hull_membership.py` | about 1.0 | none | short |
| `simple_examples/coefficient_extraction.py` | about 1.1 | none | short |
| `simple_examples/product_family_box_optimization.py` | about 1.1 | none | short |
| `simple_examples/surrogate_regression.py` | about 1.2 | none | short |
| `simple_examples/product_family_component_sharing.py` | about 1.2 | none | short |
| `simple_examples/point_population_search.py` | about 1.3 | none | short |
| `simple_examples/surrogate_mapping_equivalence.py` | about 1.4 | none | short |
| `simple_examples/point_gradient_search.py` | about 1.4 | none | short |
| `simple_examples/color_gallery.py` | about 1.4 | none | short |
| `simple_examples/ellipse_classification.py` | about 1.5 | none | short |
| `simple_examples/steepest_descent.py` | about 1.7 | none | short |
| `simple_examples/pareto_search_demo.py` | about 1.8 | none | short |
| `simple_examples/product_family_clique_policies.py` | about 1.8 | none | short |
| `simple_examples/point_constrained_search.py` | about 2.1 | none | short |
| `simple_examples/surrogate_cross_validation_plots.py` | about 2.1 | none | short |
| `simple_examples/surrogate_svm_classifier_views.py` | about 2.2 | none | short |
| `simple_examples/point_progress_views.py` | about 2.4 | none | short |
| `simple_examples/trimming_proposals.py` | about 2.5 | none | short |
| `simple_examples/data_to_model_to_solution_space.py` | about 3.1 | none | short |
| `simple_examples/two_ellipses_box_requirement_space.py` | about 3.1 | none | short |
| `simple_examples/candidate_region_growth_and_update.py` | about 3.1 | none | short |
| `simple_examples/programming_solver_demos.py` | about 3.4 | none | short |
| `simple_examples/inspect_optimization_decisions.py` | about 3.9 | none | short |
| `simple_examples/two_ellipses_component_requirement_space.py` | about 4.0 | none | short |
| `simple_examples/population_progress_views.py` | about 4.1 | none | short |
| `simple_examples/bayesian_feasibility_search.py` | about 4.6 | none | short |
| `simple_examples/sampling_methods.py` | about 5.5 | none | short |
| `simple_examples/visualize_benchmark_functions.py` | about 9.6 | about 2.1 | medium |
| `simple_examples/hollow_sphere_component_solution_spaces.py` | about 14 | about 8.9 | medium |
| `simple_examples/hollow_sphere_surrogate_comparison.py` | about 100 (one run) | about 20 | long |
| `simple_examples/benchmarking_surrogate.py` | about 240 (one run) | about 3.8 | long |
| `simple_examples/benchmarking_solution_compensation_spaces.py` | about 1100 (one run) | about 4.8 | very long |
| `application_examples/quadrotor_uav.py` | about 0.22 | none | short |
| `application_examples/two_link_beams.py` | about 0.22 | none | short |
| `application_examples/two_bar_truss_closed_form.py` | about 0.48 | none | short |
| `application_examples/truss_analysis.py` | about 0.61 | none | short |
| `application_examples/engineering_applications.py` | about 0.64 | none | short |
| `application_examples/truss_bar_restrictions.py` | about 1.1 | none | short |
| `application_examples/crash_point_optimization.py` | about 1.4 | none | short |
| `application_examples/crash_score_landscape.py` | about 1.7 | none | short |
| `application_examples/truss_analysis_cases.py` | about 2.2 | none | short |
| `application_examples/xray_session.py` | about 3.5 | none | short |
| `application_examples/uav_seed_search.py` | about 3.6 | none | short |
| `application_examples/crash_box_solution_space.py` | about 3.8 | none | short |
| `application_examples/xray_stored_data.py` | about 4.6 | none | short |
| `application_examples/truss_movable_node_optimization.py` | about 24 | about 16 | medium |
| `application_examples/bead_slide_solution_spaces.py` | about 150 (one run) | about 26 | long |
| `application_examples/springs_series_parallel.py` | about 250 (one run) | about 17 | long |
| `application_examples/truss_movable_node_solution_spaces.py` | about 730 (one run) | about 14 | very long |
| `application_examples/continuous_area_stiffness.py` | about 900 (one run) | about 28 | very long |
| `application_examples/uav_product_family.py` | about 2500 (one run) | about 46 | very long |
| `application_examples/truss_bar_property_solution_spaces.py` | about 19000 (one run) | about 60 | very long |
| `research_studies/product_family_scaling.py` | about 0.79 | none | short |
| `research_studies/component_ball_volume_fraction.py` | about 0.89 | none | short |
| `research_studies/compensation_evaluation_order.py` | about 0.96 | none | short |
| `research_studies/growth_rate_update_factors.py` | about 0.98 | none | short |
| `research_studies/partial_commonality_score.py` | about 1.4 | none | short |
| `research_studies/trimming_slack.py` | about 1.5 | none | short |
| `research_studies/trimming_method_schematics.py` | about 2.4 | none | short |
| `research_studies/candidate_space_geometry.py` | about 4.5 | about 2.5 | short |
| `research_studies/product_family_ellipses.py` | about 4.7 | none | short |
| `research_studies/uav_compensation_benchmark.py` | about 83 (one run) | about 1.9 | long |

The length of a default run follows its measured time on that computer, where the reference run took 1.607 s: short below 15 s, medium from 15 s to 2 min, long from 2 to 15 min, and very long above 15 min.

The fast first run of the hollow-sphere component study draws the same figures as its default run, the case figures included.
In the default bead-slide study, the three searches take most of the run, and the export of its figures most of the rest.
Most of its fast first run is the export of the summary, comparison, and case figures in PNG and PDF; the three searches take a small part of it.
In the default continuous-area study, the 4-division runs are the most expensive, and corner removal takes most of their time.
Most of its fast first run is the export of the figures of each run.
The two searches take most of the default spring study, and the drawing and export of its figures take most of its fast first run.
The component searches of step 2 take most of the default drone product-family study.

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
