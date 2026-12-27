# DesignOptPy examples

These runnable scripts teach DesignOptPy: point optimization, solution spaces, surrogate models, and product families.
Each script explains its problem, method, assumptions, and limits in its module docstring.
Read that docstring first, run the script, then change one input and run it again.

## Start here

1. [Tutorial 01](tutorials/tutorial_01_system_mapping.py): turn designs into outputs, deficits, and good/bad labels.
2. [Tutorial 02](tutorials/tutorial_02_box_solution_space.py): grow a box solution space inside a disk and a sphere,
   and compare it with the exact largest box.
3. [solution_space_sphere.py](simple_examples/solution_space_sphere.py): the shortest complete box search, with an independent validation.
4. [truss_analysis.py](application_examples/truss_analysis.py): a physical model, checked against hand statics.
5. Continue with the [tutorial sequence](tutorials/README.md), or choose a topic in a folder index.

| Folder | Content | Use it to |
| --- | --- | --- |
| [tutorials](tutorials/README.md) | Ten numbered lessons and three starting recipes | Learn the concepts and the main functions in order. |
| [optimization_algorithms](optimization_algorithms/README.md) | One solver per lesson | Trace one decision and check a complete run. |
| [simple_examples](simple_examples/README.md) | Mathematical problems with known answers | Study one method without an engineering model. |
| [application_examples](application_examples/README.md) | Trusses, beams, springs, a bead slide, car crashes, and drones | See the methods on physical models with units. |
| [research_studies](research_studies/README.md) | Figures of single mechanisms and complete studies | Look inside the method, or reproduce one research question. |

## Run a script

Set up the workspace as described in [CONTRIBUTING.md](../CONTRIBUTING.md#set-up). Then, from `designoptpy`:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

These three print their results and open no window.

| Script option | Effect |
| --- | --- |
| `--no-save` | Writes no file. Every script accepts it. |
| `--no-show` | Opens no window. The figures are still saved. Only scripts with figures or a window accept it. |
| `--fast-first-run` | Runs the small settings of `FAST_FIRST_RUN`. Only scripts that define this constant accept it. |

A script rejects an option that it does not use. On a computer without a display, use `--no-show`.

## Use an example from Python

Start Python in `designoptpy`. Import an entry function, call it, and inspect the returned record:

```python
from examples.simple_examples.solution_space_sphere import run

box, validation = run(results_folder=None)  # Print the results and write no file.
print(box.lower, box.upper, validation.purity_interval)
```

Importing a module runs nothing. A plain call, such as `run()`, prints, saves, and shows the same output as the script.
The entry functions take the same output choices as keywords:

- `results_folder` sets the parent of the run folder. The default is `"RESULTS"`. `None` writes no file.
- `show_figures=False` opens no window.
- `keep_figures=True` keeps the figures open after the call returns, for work at a Python prompt.
  With `show_figures=True`, the windows open and the call returns without waiting.
  With `show_figures=False`, call `matplotlib.pyplot.show()` to display them later.
- With `results_folder=None` and both figure options false, a function draws no figure.

The output options do not change the numerical results.
Set a breakpoint in an entry function to inspect each algorithm step in a debugger.

## What a run saves

- A run creates `RESULTS/<workflow>/<timestamp>` below the current folder and prints its path first.
- `Console Output.txt` holds a copy of the console output.
- Each figure is a Portable Network Graphics (PNG) file at 200 dots per inch. Some studies also save PDF files.
  Beside each image, `<name>.pickle.gz` is an editable figure file.
  [`load_figure`](../packages/designoptpy-core/src/designoptpy/core/plotting/figures.py) opens it again as a live figure,
  and its docstring states the limits. Load only files that you made or trust, because loading a pickle can run code.
- Many scripts also write `Results.json`: the settings and the numerical results in one strict JSON file
  ([`write_run_results`](../packages/designoptpy-core/src/designoptpy/core/io/run_results.py)).
- Input data, such as an X-Ray workbook or a case table, is copied into the run folder. Source files are never copied.
- An entry function checks its own inputs before it creates the run folder, so an invalid input creates no folder.

Each script docstring lists the files of its run.

The windows open last. While the run folder is open, it copies the console output of the whole process into `Console Output.txt`.
The windows open after it closes, so the log is complete and an open window does not hold the console.
The run ends when you close the windows.

## Default runs and fast first runs

The default call of each example runs the full configuration: the study as designed, not a shortened preview.
Some studies are therefore long; the [run-time table](#relative-run-times) compares them.
Each long study defines a module constant `FAST_FIRST_RUN` with small settings, and its module docstring shows the call.

- From a shell: `uv run python <script> --fast-first-run --no-save --no-show`.
- From Python, keyword settings: `run(**FAST_FIRST_RUN)`. You can still change other keywords.
- From Python, an options record (`benchmarking_surrogate.py`, `uav_product_family.py`): `run_surrogate_sweep(FAST_FIRST_RUN)`.
  Change other settings with `dataclasses.replace(FAST_FIRST_RUN, ...)`.

Smaller settings reduce work and can change solution quality.

### Relative run times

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
| `tutorials/tutorial_01_system_mapping.py` | about 0.29 | none | short |
| `tutorials/starting_recipes.py` | about 1.1 | none | short |
| `tutorials/tutorial_06_point_optimization.py` | about 1.3 | none | short |
| `tutorials/tutorial_03_surrogate_model.py` | about 2.9 | none | short |
| `tutorials/tutorial_05_compensation.py` | about 3.3 | about 1.7 | short |
| `tutorials/tutorial_02_box_solution_space.py` | about 5.7 | none | short |
| `tutorials/tutorial_10_independent_replicates.py` | about 8.6 | about 2.7 | short |
| `tutorials/tutorial_04_multi_fidelity.py` | about 11 | about 1.8 | medium |
| `tutorials/tutorial_09_component_solution_space.py` | about 14 | about 5.7 | medium |
| `tutorials/tutorial_08_requirement_spaces.py` | about 16 | about 9.2 | medium |
| `tutorials/tutorial_07_batch_analysis.py` | about 18 | none | medium |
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

A run that shows figures or the X-Ray window lasts until you close the windows.

## If the first run fails

- **Import or setup failure.** Run the examples from `designoptpy` after the [source installation](../CONTRIBUTING.md#set-up).
  The example modules are source files under `examples/`; the installed packages do not contain them.
- **Shape diagnostic.** Keep design arrays `(n_samples, n_variables)` and response arrays `(n_samples, n_measures)`,
  also for one measure. Complex values are rejected, also with zero imaginary parts.
- **Budget exhausted or solver unsuccessful.** Inspect `status`, `success`, and the evaluation counts of the result.
  A feasible incumbent from a limited search does not establish an optimum.
  Check a solution space with new, independent samples; a sampled fraction does not prove that unsampled designs are good.
- **No display, or a run waits for a window.** Use `--no-show`, or `show_figures=False`.
  Set `MPLBACKEND=Agg` before Python starts, and choose a writable `results_folder`.

## Data

Some examples read packaged input files. Each data folder states the format, source, and license of its files:
[tutorials/data](tutorials/data/README.md), [simple_examples/data/model_data_workbooks](simple_examples/data/model_data_workbooks/README.md),
[simple_examples/data/noisy_linear_data](simple_examples/data/noisy_linear_data/README.md),
[application_examples/data/quadrotor_catalogues](application_examples/data/quadrotor_catalogues/README.md),
and [research_studies/data](research_studies/data/README.md).
Keep a data folder beside its script when you copy an example. The installed packages do not contain these inputs.

The scripts are licensed under MIT OR Apache-2.0, as the library is.
