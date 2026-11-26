# Simple examples: learn with mathematical problems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Physical applications](../application_examples/README.md)

These examples use mathematical coordinates, functions, or synthetic data.
They explain methods without requiring a physical-system model.
Synthetic data are generated observations.
Analytical functions provide formula-based reference results.
The benchmark studies use more advanced methods than the small examples.

## Small examples

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | How can we find ranges of variables whose combinations lie inside a sphere? | Box bounds and an independent validation purity with its 95 percent Wilson interval, from `estimate_solution_space_purity`. Start here after tutorials 01–02. |
| [point_optimization.py](point_optimization.py) | How do we find a minimum of an analytical function, with or without constraints? | A Rosenbrock solution, pattern-search and sequential least squares programming (SLSQP) phase results, and a mixed-integer genetic-algorithm result. See tutorial 06 first. |
| [steepest_descent.py](steepest_descent.py) | How does steepest descent with a line search reach the minimum of a paraboloid, and how do its progress views show the search? | The status, the returned point beside the analytic minimum `[1, -2]`, the gradient norm, and two figures: the design and objective histories with the objective contour and surface, and the trial steps of the first line search. Read tutorial 01 first. |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | Inspect decisions in trust-region, curvature, simplex, population, Bayesian, multiplier, and least-squares methods. | Known solutions and selected decisions from nine method histories, plus eight figures: the differential-evolution stage view and the Bayesian frames. Read tutorial 06 and `steepest_descent.py` first. Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores curvature pairs; covariance matrix adaptation evolution strategy (CMA-ES) adapts a population's sampling distribution. |
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres. |
| [product_family_design.py](product_family_design.py) | When can several products share a component value? | Heuristic and optimal sharing assignments, a common design, and cost for three abstract good intervals. Shared interval intersections determine compatible values. The cost combines variant count and squared design magnitude. The six lessons below check further product-family steps against exact references. |
| [product_family_clique_policies.py](product_family_clique_policies.py) | How many common-design searches does each clique policy need, and does it reach the smallest group count? | One record per family and policy for five constructed families whose regions accept only a few known points: group count, exact minimum, stored subset answers, searches, cache hits, search misses, and time. A summary line per family and the file `clique-policy-evidence.csv`. |
| [product_family_component_sharing.py](product_family_component_sharing.py) | Which products with circular solution spaces can share one component design, and what does sharing cost? | Common and all-inclusive bounds with what each proves, the checked commonality patterns, each assignment with its verified cost and verification evidence, the best assignment, and a figure of the circles and the shared designs. |
| [product_family_shared_intervals.py](product_family_shared_intervals.py) | Which complete grouping of six intervals needs the fewest variants, and which subsets can share a value at all? | The greedy grouping (minimal in one dimension), the feasible patterns of each size, and a figure that overlays the first feasible patterns on the product intervals. |
| [product_family_box_optimization.py](product_family_box_optimization.py) | How do box solution spaces of two components give shared designs and costs? | The feasible patterns and assignments of each component, every verified cost beside its analytic minimum, the greedy grouping, and a figure of the component-1 boxes and designs. |
| [product_family_restricted_assignments.py](product_family_restricted_assignments.py) | Does the pruned assignment search return exactly the assignments of an exhaustive filter? | One line per random trial with the allowed patterns, the assignments, the search states, and the Bell number of partitions, and a two-component enumeration. |
| [product_family_commonality_frontier.py](product_family_commonality_frontier.py) | How does the level-wise commonality validation grow patterns and skip supersets of a failed pattern? | Seven checked cases of the cardinality expansion and the frontier tables of two interval families, solved with a midpoint rule. |
| [surrogate_mapping_equivalence.py](surrogate_mapping_equivalence.py) | Does a fitted surrogate used as a mapping return exactly the model's own predictions? | A zero difference between mapping response and direct prediction, the fitted coefficients beside the analytic ones, the residuals, and a parity figure of each output. |
| [surrogate_regression.py](surrogate_regression.py) | How do a polynomial and a Gaussian process fit the same oscillating one-variable response? | Validation root-mean-square errors (RMSE) of both models at withheld midpoints, a constant-prediction reference, the fitted Gaussian-process settings, and one figure with both predictions and their errors. Read tutorial 01 first. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | Can we learn from noisy measurements and use the learned model to find acceptable designs? | Cross-validation metrics, box bounds, and validation against the noise-free synthetic system, with a 95 percent Wilson interval; the returned result also retains the good seed design. Read tutorials 02–03 first. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/product_family_design.py
uv run python examples/simple_examples/product_family_clique_policies.py
uv run python examples/simple_examples/surrogate_mapping_equivalence.py
```

These scripts need no external datasets.
One lesson reads bundled input files: [surrogate_workbook_layouts.py](surrogate_workbook_layouts.py) reads the two small workbooks in [data/model_data_workbooks](data/model_data_workbooks/README.md).

The product-family lessons and the mapping lesson construct their data, so each result has an exact reference or an invariant.
Each lesson checks its results and raises `RuntimeError` with the name of the check when one fails.
A default run never fails a check.
Printed product numbers are one-based; arrays, pattern masks, and group labels are zero-based, as the library returns them.

- The clique comparison counts deterministic searches on constructed site families.
  The counts explain policy differences; they do not calibrate the automatic thresholds or predict engineering workloads.
- The component-sharing and box lessons optimize with local sequential least squares programming (SLSQP).
  The box lesson compares each cost with its analytic minimum; the component-sharing lesson checks that each design lies in its circles.
  Neither proves a global optimum in general.
- `product_family_restricted_assignments.run(rng=...)` draws random allowed sets. Small random cases do not prove correctness for every family.

The validation fraction of the sphere example estimates the fraction of good designs in the box from sampled points.
Finite samples cannot prove that every point in the box meets the requirement.

`point_optimization.run_constrained_workflows()` returns a `SequentialOptimizationResult` and a mixed-integer population result.
Its defaults are the default settings of each solver, so every phase runs until its own stopping rules end it.
The sequential result keeps `search_result` and `refinement_result` separately.
`returned_phase` names the phase whose design the workflow returns.
Inspect each phase's status and actual evaluation counts before using the final point.
Inequality residuals use `c(x) <= 0`; check those residuals and the bounds independently.
The [bounded starting recipes](../tutorials/README.md#choose-a-bounded-workflow) add an analytic acceptance check and a deliberately budget-limited outcome.

## Numerical tool demos

Each tool demo teaches one numerical tool of `designoptpy-core` or `designoptpy-point` with fixed inputs.
It prints its results with a known reference value where one exists, and it states the theory in its module docstring.
A default run is short. `sampling_methods.py` takes longest, because of its three hit-and-run chains;
the [run-time table](../README.md#relative-run-times) compares the lessons.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [convex_hull_membership.py](convex_hull_membership.py) | How do the facet-normal and the linear-programming tests decide whether a point lies in a convex hull? | The area 2 of a rectangle hull, the labels and scores of four queries from both methods (they agree), the rank error of a segment hull, and the linear-programming labels of two segment queries. Figure `convex_hull_membership.png`. |
| [ellipse_classification.py](ellipse_classification.py) | How does the normalized squared radius classify samples against a rotated ellipse and a rotated ellipsoid? | Inside counts and sampled inside fractions (0.472 and 0.258 with the default seed) beside the exact area and volume ratios 0.4712389 and 0.2617994. Figures `ellipse_2d.png` and `ellipsoid_3d.png`. |
| [bounding_box_samples.py](bounding_box_samples.py) | How do strict and relaxed bounding boxes, boundary samples, and shape-definition samples describe labeled samples? | The bounds of both boxes, the count of excluded samples inside the strict box, and the counts of boundary and shape-definition samples. Figure `bounding_boxes.png`. |
| [sampling_methods.py](sampling_methods.py) | How do random, Latin-hypercube, hit-and-run, and full factorial samples cover a box, a region outside a circle, and a narrow corner? | The row count and the smallest distance between two rows of each method and region. Figures `sampling_box.png`, `sampling_outside_circle.png`, and `sampling_corner.png`. |
| [runge_kutta_oscillator.py](runge_kutta_oscillator.py) | How accurate are explicit Runge-Kutta methods on a mass-spring oscillator with an analytic solution? | The largest position errors (about 4.3e-08 for `4thOrder` and 1.5e-02 for `ForwardEuler`), the final states, and the energy ratios, with the analytic energy growth of Forward Euler. Figure `oscillator_position.png`. |
| [signal_filtering.py](signal_filtering.py) | How do Spencer smoothing, a low-pass filter, and a derivative filter treat a noisy signal? | Root-mean-square errors of the smoothed and filtered signals and derivatives, a chunked filter run equal to the complete run, and the outcomes of both time-constant policies. Figures `signal_smoothing.png` and `signal_derivative.png`. |
| [coefficient_extraction.py](coefficient_extraction.py) | How do probe designs recover the coefficients of affine and quadratic callbacks? | The exact coefficients of two known four-variable polynomials, the probe row counts, and the symbolic Hessian `H = 2 Q` of the quadratic program form. It writes `coefficients.json` and draws no figure. |
| [color_gallery.py](color_gallery.py) | Which palettes and colormaps does DesignOptPy offer, and when is each one used? | 21 palettes and 54 colormaps with their color counts and the usage rules of the figure style. Figures `palettes.png` and `colormaps.png`. |
| [performance_score_contour.py](performance_score_contour.py) | How do two measures become deficits, good/bad labels, and ranking scores? | The grid summary (49 good rows of 441), the score range, and two worked examples. Figure `score_contour.png` with the signed score contours. |

## Inside the solution space searches

These lessons call the building blocks of solution space optimization (SSO) one at a time, outside a complete search.
Each one uses a small problem with a known answer, prints its numbers, and draws figures.
Read tutorials 02 and 09 first.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [trimming_proposals.py](trimming_proposals.py) | Where does a trimming proposal place a planar cut or a corner cut around one rejected sample? | Every planar and corner proposal for one fixed target in two and three coordinates: its anchor, its normal or corner direction, and the rows that it removes. One figure for each kind, with one panel for each proposal and its cut geometry. |
| [growth_and_measure_alternatives.py](growth_and_measure_alternatives.py) | How do the growth-rate models and the box measure change a box search? | Four box SSO runs on an ellipse from one random stream: the returned boxes, an exact check of each box against the ellipse, the exploration growth rates, and the analytic largest inscribed boxes. One figure of the growth rates and the boxes. |
| [candidate_region_growth_and_update.py](candidate_region_growth_and_update.py) | How do planar trimming and the convex hull fit, grow, and update a candidate region? | Fitted, grown, and updated regions of annulus samples for both representations, and two corner-removal components trimmed before and after growth. Counts of the samples inside each region, region measures, and three stage figures. |
| [product_sampling_comparison.py](product_sampling_comparison.py) | Why does component SSO sample each component separately? | The proposal and membership-test counts of `sample_individual_feasible` and `sample_all_feasible` beside their expected counts, for three analytic component regions. One figure of both samples. |

The lesson functions return frozen records without drawing, for example `fit_and_grow(candidate_method="convex-hull")`.
Each module docstring names the keywords to change and what to look for.

## Point-optimization lessons

These lessons compare point-optimization methods on problems whose minima are known from a short derivation.
Read [tutorial 06](../tutorials/README.md#tutorial-06-point-optimization) first: it runs one gradient method on a bowl.

| Lesson | Question it answers | What running it produces | Read first |
| --- | --- | --- | --- |
| [point_gradient_search.py](point_gradient_search.py) | How do steepest descent, conjugate gradient, quasi-Newton, and modified Newton differ in a narrow curved valley? | A checked table of four runs on the bounded Rosenbrock valley, the Hessian condition number at the minimum `[1, 1]`, and the search-path and objective-error figures. | Tutorial 06 |
| [point_constrained_search.py](point_constrained_search.py) | How do sequential linear programming (SLP), sequential quadratic programming (SQP), penalty, augmented-Lagrangian, and barrier searches approach a constrained minimum? | A checked table of five runs on the Rosenbrock valley with `x1 <= 0.5`, the final multiplier beside its analytical value 1, and the two figures. | `point_gradient_search.py` |
| [point_population_search.py](point_population_search.py) | How do the genetic algorithm, differential evolution, and particle swarm explore a function with four minima? | A checked table of three seeded runs on the Himmelblau function, the objective rows of each search, the order-2 stability test of the swarm, and the two figures. | `point_gradient_search.py` |
| [programming_solver_demos.py](programming_solver_demos.py) | How do the linear, quadratic, SLP, SQP, and moving-asymptotes solvers reach hand-derived solutions? | Ten checked runs (five problems and four experiments), the linear-program multipliers and dual bound, the recovered quadratic-program coefficients, and five result dashboards. | Tutorial 06 |
| [pareto_search_demo.py](pareto_search_demo.py) | How close does a Pareto archive come to a known constrained front? | The archive status, its distance from the front `sqrt(f1) + sqrt(f2) = 1`, its hypervolume against the exact `1251/1536`, two hypervolume-target experiments, the archive view, and a front-check figure. | `point_population_search.py` |
| [point_progress_views.py](point_progress_views.py) | How do the progress views replay a gradient search, its line search, and a constrained search? | Four views: gradient progress, line-search progress, constraint progress, and scalarized objectives. | `point_gradient_search.py` |
| [population_progress_views.py](population_progress_views.py) | How does each population method build its next population? | Six views: the stages of the three population methods, the generic population view, and the objective progress in two and three variables. | `point_population_search.py` |

[point_lessons.py](point_lessons.py) is the shared check and figure module of the comparison lessons and the programming demos.
The lessons import it; it does not run on its own.

- `summarize_point_result` evaluates the original objective and constraints once more at a returned design, outside the solver counts.
  It reports the largest constraint or bound excess, a feasibility verdict at one shared tolerance, the distance to the nearest analytical minimum, and the objective error.
- A nonfinite design or objective gives the termination reason `invalid_numerical_result`, with `None` for the unavailable values.
- A useful completion needs a feasible design and the solver's own success verdict.
  A `max_iterations` status does not prove that a design is poor, and `converged` does not prove a global minimum.
- `plot_point_lesson` draws the search path of every run on the objective contours, with the constraint boundaries and the analytical minima,
  and the objective error `|f - f*|` of the best design on a logarithmic axis, which cannot show an exact zero.

"Feasible" in these lessons refers to the constraints and bounds of the optimization problem only.
The programming and Pareto demos run their experiments inside `run()`, so every run prints the comparison.
The module docstrings of the comparison lessons list experiments to try, for example `point_population_search.run(seed=7)`.
The progress views show a slider when they are shown or kept; a saved view shows the last frame.

## Surrogate model lessons

A surrogate model is a fast approximation of an expensive response, learned from evaluated designs.
Each of these seven lessons teaches one step of that work on a small problem with a known reference.
Each lesson prints its reference next to its result, so you can check the method.
Read tutorial 03 first.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [surrogate_workbook_layouts.py](surrogate_workbook_layouts.py) | How do I read designs and measures from a one-sheet or a two-sheet workbook, and find the rows with missing values? | The names, matrices, and row diagnostics of three reads of the two bundled workbooks. Reference: the five known observations; both layouts give identical matrices, and a wrong header choice makes the header an invalid data row 0. Limit: the reader cannot detect a header row; the caller states the choice. |
| [surrogate_linear_model.py](surrogate_linear_model.py) | What do the coefficients of a least-squares linear model mean when the design variables move together? | The coefficient table, the residuals and their root-mean-square error (RMSE), and two well-determined coefficient combinations. Reference: the slope sum of each response is near 10, and the shifted intercepts are near 100 and 300. Limit: the individual coefficients of nearly collinear designs depend on the noise. |
| [surrogate_formula_versus_network.py](surrogate_formula_versus_network.py) | When does a fixed regression formula fail, and can a neural network do better? | The test RMSE of a quadratic formula without cross term and of a cascade-forward network. Reference: no formula without interaction reaches an RMSE below `1/12`, about 0.083, on the unit square. Limit: test errors on the unit square say nothing about accuracy outside it, and the network result depends on its random initial weights. |
| [surrogate_weighted_cross_validation.py](surrogate_weighted_cross_validation.py) | Do observation weights help when the noise size changes along the data? | The weighted held-out RMSE of an ordinary and a weighted line fit on identical folds, and a study over 100 new data sets. Reference: the Gauss-Markov theorem; inverse-variance weights give the smaller mean coefficient error. Limit: one data set is noisy and can favor either fit. |
| [surrogate_cross_validation_plots.py](surrogate_cross_validation_plots.py) | How do I inspect data, held-out predictions, and a fitted model in figures? | A fold table, the out-of-fold metrics, the fitted and true coefficients, and three figures: a scatter matrix, the held-out predictions of each fold, and model sections. Reference: the true affine coefficients; every slope lies within 1 of its true value. Limit: a section shows the model only through the training means, and the intercept is poorly determined. |
| [surrogate_line_search_samplers.py](surrogate_line_search_samplers.py) | How do line-search samplers propose new designs on and inside a predicted requirement region? | One design on the predicted boundary, one inside the predicted region, and a top-down active-learning run with the limit line-search sampler. Reference: the quadratic surrogate is exact, so the predicted boundary is the pair of curves `x2 = 0.2 - x1^2` and `x2 = 0.8 - x1^2`. Limit: in general the samplers follow the surrogate boundary, not the true one. |
| [surrogate_svm_classifier_views.py](surrogate_svm_classifier_views.py) | How does a support vector machine (SVM) classifier separate a circle or a sphere from its surroundings? | The class counts, support-vector counts, and training accuracy of a 2-D and a 3-D classifier, and two figures of their training data and decision boundaries. Reference: the true boundaries, a circle of radius 0.707 and a sphere of radius 0.775. Limit: training accuracy does not validate predictions for new designs. |

From `designoptpy`:

```shell
uv run python examples/simple_examples/surrogate_workbook_layouts.py
uv run python examples/simple_examples/surrogate_cross_validation_plots.py
```

Each lesson runs in a few seconds and has no `FAST_FIRST_RUN`.
Its `run()` function returns a result record with the fitted models and data, for inspection at a Python prompt:

```python
from examples.simple_examples.surrogate_linear_model import run

result = run(results_folder=None)
print(result.model.coefficients, result.slope_sums)
```

The lessons with random data take an `rng` keyword with a fixed default seed, so a repeated run prints the same values.
Another seed gives other values; the references do not depend on the seed.

## What a run saves and shows

Each script prints its results and saves them in a new `RESULTS/<workflow>/<timestamp>` folder below the current folder.
The folder holds `Console Output.txt`, a copy of the console output.
`point_optimization.py` runs two workflows, so it saves two folders.
`coefficient_extraction.py` also saves the recovered coefficients as `coefficients.json`.
`product_family_clique_policies.py` also saves its records in `clique-policy-evidence.csv`, one row per family and policy.
`inspect_optimization_decisions.py`, `steepest_descent.py`, `surrogate_regression.py`, `visualize_benchmark_functions.py`,
`trimming_proposals.py`, `growth_and_measure_alternatives.py`, `candidate_region_growth_and_update.py`, `product_sampling_comparison.py`,
`product_family_component_sharing.py`, `product_family_shared_intervals.py`, `product_family_box_optimization.py`,
`surrogate_mapping_equivalence.py`, `surrogate_cross_validation_plots.py`, `surrogate_svm_classifier_views.py`,
the seven [point-optimization lessons](#point-optimization-lessons),
and every [numerical tool demo](#numerical-tool-demos) except `coefficient_extraction.py` also draw figures.
They save each figure as a Portable Network Graphics (PNG) file in the run folder.
At the end, they show the figures and wait until you close the windows.
The other examples draw no figure.

- `--no-save` writes no file. Every script accepts it.
- `--no-show` opens no window. Only the scripts with figures accept it.

A call of an entry function from Python saves and shows the same output.
Its keywords select the same choices:

- `results_folder=None` writes no file. Another path becomes the parent of the run folder instead of `RESULTS`.
- `show_figures=False` opens no window.
- `keep_figures=True` keeps the figures open after the call.
  With `show_figures=True`, the windows open without waiting, so you can work with them at the prompt.
  With `show_figures=False`, nothing opens until you call `matplotlib.pyplot.show()`.

```python
from examples.simple_examples.inspect_optimization_decisions import run

results = run(results_folder=None, keep_figures=True)
```

The windows open only after the run folder closes, because the run folder copies the console output of the whole process while it is open.

## Benchmark studies and plots

| Example | Purpose | Output when run directly |
| --- | --- | --- |
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Inspect analytical test functions before comparing algorithms. | A statistics table, and a surface and a classification projection for each of four two-variable benchmarks. Import its plotting functions to create other curves, surfaces, or projections. |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Compare two evaluator configurations that adjust some variables to compensate for fixed choices in others. | Found-satisfying and returned-violating compensation counts for every catalogue benchmark with A-space and B-space variables. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Compare random sampling and active learning when training Gaussian-process approximations. | Classification-error curves printed as tables across training-set sizes, measured on 100,000 test designs. Read tutorial 03 first. |

The library registry `designoptpy.point.benchmarks.BENCHMARK_REGISTRY` defines objectives, bounds, output limits, and variable partitions.
The default call of each study runs the full study, so the two studies are the longest simple examples.
The [run-time table](../README.md#relative-run-times) compares them with the other examples.

- Each study module defines `FAST_FIRST_RUN`, the small settings of a short first run.
  These are the former defaults of the study.
- `uv run python examples/simple_examples/benchmarking_surrogate.py --fast-first-run` runs them directly.
- From Python, `run_surrogate_sweep(**FAST_FIRST_RUN)` runs them.
- `run_compensation_sweep` and `run_surrogate_sweep` print their summary tables at the end and save the console output in a new `RESULTS/<study>/<timestamp>` folder.
  `results_folder=None` writes no file.
- Direct script execution also reports current work through a progress callback.
  Without a callback, a call prints only the run folder and the summary.

Select benchmarks and sample counts explicitly for a bounded study.
For live surrogate progress in a session, supply a callback:

```python
from examples.simple_examples.benchmarking_surrogate import run_surrogate_sweep

results = run_surrogate_sweep(
    benchmark_keys=("Booth",),
    budgets=(10, 15),
    n_test_samples=200,
    fast_model_fitting=True,
    progress=lambda key, stage, count: print(key, stage, count, flush=True),
)
```

The surrogate callback receives a benchmark key, a stage, and a count while work occurs:

- `random-fit` and `active-fit` start requested training-row checkpoints.
- `active-learning` starts the requested training-row target.
- `active-round` reports completed acquisition rounds.

The compensation callback receives `(benchmark_key, mode_name, repetition)` before it evaluates each mode.
Repetition is one-based.
A callback exception stops the study.
Neither callback changes the selected scientific policy.

Scope of the studies:

- The compensation example has no independent B-space witness search and draws no figure.
- The surrogate example compares random Gaussian-process sampling with active learning only.
- By default, every Gaussian-process fit of the surrogate example selects its kernel and basis by cross-validation, as the default `GaussianProcessSurrogate` does.
- `fast_model_fitting=True` fits one fixed family instead (squared-exponential kernel, constant basis).
  It skips about 100 selection fits per output in every fit, so it is faster.
  It can change accuracy and the designs that active learning selects. It is off by default.

Import `plot_benchmark` from `examples.simple_examples.visualize_benchmark_functions` to create supported one- and two-dimensional figures.
Save a returned Matplotlib figure with `figure.savefig(path)`.
To display a curve, surface, or projection, supply an interactive figure to its concrete plot helper.
From a session with a graphical Matplotlib backend, run:

```python
import matplotlib.pyplot as plt
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark_1d,
)

statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=100)
figure = plt.figure(figsize=(6.5, 5.0))
try:
    plot_benchmark_1d(statistics, figure=figure)
    plt.show()
finally:
    plt.close(figure)
```

`plot_benchmark_2d_surface` and `plot_benchmark_2d_projection` also accept a caller-owned figure.
The helpers add their axes without clearing existing figure content.
Their defaults and `plot_benchmark` return unmanaged figures for saving or embedding in an application.
An unmanaged figure has no window controller and cannot display itself with `figure.show()`.
The entry function `run` passes each figure of `plot_benchmark` to `matplotlib.pyplot.figure(figure)`.
This call adds the figure to the pyplot figure list and gives it a window controller, so `matplotlib.pyplot.show()` can display it.
Read the function docstrings, their help text, for other plotting entry points.

`compute_benchmark_statistics` evaluates a complete one- or two-dimensional grid, or random designs in higher dimensions, in one call.
The two-dimensional setting is levels per axis: `n_levels_2d=100` requests 10,000 evaluations.
A grid with two or more levels per axis includes both bounds.
A one-level axis uses its midpoint.
Higher-dimensional samples use a private NumPy random generator.
The result keeps every evaluated design, output, and label.
The default sizes evaluate at most 20,000 rows.
Reported minima are observed sample minima, not certified continuous minima.

Complete two-dimensional grids with at least two levels per axis support surface plots.
By default, plot helpers return caller-owned, unmanaged `Figure` objects.
These defaults open no windows and create no global pyplot figures.
Save them with `figure.savefig(...)`.
Release rendering data with `figure.clear()` after use.
Automated tasks should keep these figures headless.

```python
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark,
)

statistics = compute_benchmark_statistics("Booth", n_levels_2d=50)
figures = plot_benchmark("Booth", statistics=statistics)
try:
    for index, figure in enumerate(figures):
        figure.savefig(f"booth-projection-{index}.png")
finally:
    for figure in figures:
        figure.clear()
```

### Parallel benchmark studies

`run_compensation_sweep` and `run_surrogate_sweep` accept an optional `executor`, for example a `concurrent.futures.ProcessPoolExecutor`.
Without one (the default), they run their units one after another in the current process.

- A unit is one benchmark repetition of the compensation study, or one benchmark of the surrogate study.
  Each unit draws from its own seed and builds its own evaluators or generators, so the results do not depend on the executor.
- The searches and fits are many small Python-level calls that hold the interpreter lock, so threads give little; processes work in parallel.
- With an executor, the progress callback runs in the current process after the result of a unit arrives, in benchmark and repetition order.
  The surrogate study needs a picklable `active_learning_function`, such as the default `train_active`.
- The total work stays the same. In one measurement with four processes, the fast compensation settings with four repetitions took 4.9 s instead of 10.1 s,
  and four surrogate benchmarks with budgets (10, 12, 14) and 5,000 test designs took 28 s instead of 81 s.

### Compensation study

- Each compensation repetition creates fresh evaluators, so cached candidates do not pass between repetitions.
- A found satisfying compensation supplies a B-space witness for the sampled fixed A-space choice.
- A returned violating compensation shows that the returned candidate fails a requirement.
  It does not prove that every allowed B-space choice fails.
  It does not show that the A-space choice is infeasible.
- ModeA reuses one successful nearby candidate and leaves optimization attempts uncapped.
- ModeB reuses all nearby candidates, including unsuccessful ones, and caps attempts at three.
  Three attempts can reduce work and the chance of finding a satisfying compensation.
- The modes change the cache policy and the search policy together.
  They do not isolate the effect of the cap.
- The default study draws 10 repetitions of 50 A-space samples per benchmark.
- A count of zero does not prove that no good A-space choice exists.
  If good choices fill the fraction `p` of the A-space box, `N` uniform samples miss them all with the probability `(1 - p)**N`, about `exp(-1)` for `p = 1/N`.

### Surrogate study

- Surrogate comparisons use nested random sample sets and paired initial designs.
- Each benchmark runs one active-learning call, without a restart between checkpoints.
  The learner fits a model after each acquired row. Each checkpoint reuses the learner's model whose training designs and measures equal the acquired rows up to that count.
  It fits a new model only when no learner model matches, for example for an injected learner that does not use the study factory.
  The fit is deterministic for the same rows, so the reused model equals a new fit, and the error rates do not change.
  After an early stop, budgets that share one observed count share one error-rate computation.
- The default test set holds 100,000 designs.
  An error fraction `p` from `N` test designs has the standard error `sqrt(p * (1 - p) / N)`, about 0.0007 near `p = 0.05`.
- The zero exploration factor ranks signed predicted-mean margins near the requirement boundary.
  It does not select designs solely by the largest Gaussian-process deviation.
- The acquisition function is `gaussian_straddle_acquisition`.
  Its score is a boundary-seeking heuristic, not a probability of misclassification.
- Active-learning checkpoints report actual observed training rows and requested rows separately.
- If initialization returns no model, the benchmark study stops with the termination reason of the learner.
  An early acquisition stop therefore cannot appear to have reached every requested training count.

A single seeded curve describes one run.
A seed initializes the random number generator for repeatable sampling.
For scientific comparisons, repeat the study across seeds and report the uncertainty.
