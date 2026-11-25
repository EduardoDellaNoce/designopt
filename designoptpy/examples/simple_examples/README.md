# Simple examples: learn with mathematical problems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Physical applications](../application_examples/README.md)

These examples use mathematical coordinates, functions, synthetic data, or packaged example data.
They explain methods without requiring a physical-system model.
Synthetic data are generated observations.
Analytical functions provide formula-based reference results.
The benchmark studies use more advanced methods than the small examples.

## Small examples

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | How can we find ranges of variables whose combinations lie inside a sphere? | Box bounds and an independent validation purity with its 95 percent Wilson interval, from `estimate_solution_space_purity`. Start here after tutorials 01–02. |
| [point_optimization.py](point_optimization.py) | How do we find a minimum of an analytical function, with or without constraints? | A Rosenbrock solution, pattern-search and sequential least squares programming (SLSQP) phase results, and a mixed-integer genetic-algorithm result. See tutorial 06 first. |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | Inspect decisions in trust-region, curvature, simplex, population, Bayesian, multiplier, and least-squares methods. | Known solutions and selected decisions from nine method histories, plus eight figures: the differential-evolution stage view and the Bayesian frames. Read tutorial 06 first. Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores curvature pairs; covariance matrix adaptation evolution strategy (CMA-ES) adapts a population's sampling distribution. |
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres. |
| [product_family_design.py](product_family_design.py) | When can several products share a component value? | Heuristic and optimal sharing assignments, a common design, and cost for three abstract good intervals. Shared interval intersections determine compatible values. The cost combines variant count and squared design magnitude. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | Can we learn a model from workbook data and use it to find acceptable designs? | Reads the packaged data and X-Ray workbooks, fits and cross-validates an affine model, and writes a model record and a problem record. Then it grows a box from an optimized seed and checks the box against the reference relation of the data, or (`use_xray=True`) opens the X-Ray window on the fitted model. Saves and shows the data, cross-validation, model-section, and projection figures. See [Data to model to solution space](#data-to-model-to-solution-space). Read tutorials 02–03 first. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/product_family_design.py
```

Only `data_to_model_to_solution_space.py` reads data files: the two workbooks packaged in [data/noisy_linear_data](data/noisy_linear_data/README.md).
The other scripts need no datasets.

The validation fraction of the sphere example estimates the fraction of good designs in the box from sampled points.
Finite samples cannot prove that every point in the box meets the requirement.

`point_optimization.run_constrained_workflows()` returns a `SequentialOptimizationResult` and a mixed-integer population result.
Its defaults are the default settings of each solver, so every phase runs until its own stopping rules end it.
The sequential result keeps `search_result` and `refinement_result` separately.
`returned_phase` names the phase whose design the workflow returns.
Inspect each phase's status and actual evaluation counts before using the final point.
Inequality residuals use `c(x) <= 0`; check those residuals and the bounds independently.
The [bounded starting recipes](../tutorials/README.md#choose-a-bounded-workflow) add an analytic acceptance check and a deliberately budget-limited outcome.

## Data to model to solution space

`data_to_model_to_solution_space.run()` learns a model from workbook data and uses it as the system of a solution space study.

- Data: `data_file` (default: the packaged `NoisyLinearData.xlsx`, 100 rows of `x1, x2, x3 -> y1, y2`) with the measures in the
  zero-based `quantity_columns=(3, 4)`. Problem: `xray_file` (default: the packaged `XRayInputNoisyLinearData.xlsx`), which must declare
  the data columns in data order. Both accept `.xlsx` and `.ods` workbooks, and both are copied into the run folder.
- The fit uses only the complete rows, the rows that are finite in every column (`WorkbookModelData.complete_rows`).
  An affine model (`include_intercept=True`) is cross-validated with `cross_validation_folds=5` random folds and refitted on all complete rows.
  The run prints the held-out R-squared and root-mean-square error (RMSE) of each measure.
- The fitted model becomes the system through a `SurrogateMapping`.
  The run writes `model_record.json` and `problem_record.json` (below) and checks that the model record reproduces the model predictions.
- Box branch (default): `optimize_performance_score` searches a seed from the design-space midpoint
  (`seed_max_evaluations` caps its model rows), and box Solution Space Optimization (SSO) grows a box from the seed
  with `iterations_per_phase=20` iterations of `samples_per_iteration=100` designs in each phase.
  For the packaged data, `validation_samples=5000` new uniform designs check the box against the reference relation
  `y1 = 100 + x1 + 2 x2 + 3 x3`, `y2 = 200 + 4 x1 + 5 x2 + 6 x3`, which the data follow within noise of at most 5 and 10.
  For other data, the check is skipped: no system is known, and a check against an unrelated relation would be a false signal.
- X-Ray branch (`use_xray=True`): the X-Ray window opens on the fitted model with the projections, limits, and box of the X-Ray workbook.
  A saved run also writes an `XRay-<timestamp>` export folder.
- Figures: `data_scatter.png`, `cross_validation_predictions.png` (one panel per measure and fold; the library places at most
  three fold panels in a row, so with five folds each measure takes two rows), `model_sections.png`,
  and in the box branch `solution_box_projections.png` (the workbook pairs around the box, in the workbook violation colors).
- The default run (seed 4) prints the held-out R-squared `[0.9248, 0.9373]`, the seed `[10, 21.73, 38.03]`,
  the box `x1 in [11.14, 16.22]`, `x2 in [22.36, 24.58]`, `x3 in [34.3, 35.66]`, and the reference purity 0.9948.

The two records hold numbers and text only, so a later session can rebuild the model predictions without the model class.

- `model_record.json` (`"record": "linear-model"`, `"version": 1`) holds the intercept flag, the column names,
  the coefficients (intercept row first, then one row per design variable; one column per measure), the training arrays,
  and the retained and excluded data rows. `LinearModelRecord.from_json(...).predict(x)` gives `[1, x] @ coefficients`.
- `problem_record.json` (`"record": "xray-problem"`, `"version": 1`) holds the design variables, the quantities of interest,
  the parameters, the plot pairs, the design space, and the performance limits. `XRayProblemRecord.from_json` reads it back.
- A finite number is a JSON number. An infinite or NaN number is `{"state": "nonfinite", "value": "positive_infinity"}`
  (or `"negative_infinity"`, `"nan"`). The readers check every key and name the key of a malformed value.

```python
from examples.simple_examples.data_to_model_to_solution_space import run

result = run(results_folder=None, show_figures=False)  # No files or windows.
print(result.model_record.predict([[15.0, 25.0, 35.0]]))
capped = run(seed_max_evaluations=30, results_folder=None, show_figures=False)
```

The solution spaces describe the model, not the physical system, and the model can be inaccurate outside its data.

## What a run saves and shows

Each script prints its results and saves them in a new `RESULTS/<workflow>/<timestamp>` folder below the current folder.
The folder holds `Console Output.txt`, a copy of the console output.
`point_optimization.py` runs two workflows, so it saves two folders.
`inspect_optimization_decisions.py`, `visualize_benchmark_functions.py`, and `data_to_model_to_solution_space.py` also draw figures.
They save each figure as a Portable Network Graphics (PNG) file in the run folder.
At the end, they show the figures and wait until you close the windows.
The other examples draw no figure.

- `--no-save` writes no file. Every script accepts it.
- `--no-show` opens no window. Only the three scripts with figures accept it.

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
