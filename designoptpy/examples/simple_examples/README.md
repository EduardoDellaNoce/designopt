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
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | Inspect decisions in trust-region, curvature, simplex, population, Bayesian, multiplier, and least-squares methods. | Known solutions and selected decisions from nine method histories, plus eight figures: the differential-evolution stage view and the Bayesian frames. Read tutorial 06 first. Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores curvature pairs; covariance matrix adaptation evolution strategy (CMA-ES) adapts a population's sampling distribution. |
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres; the hollow-sphere studies use these distances. |
| [product_family_design.py](product_family_design.py) | When can several products share a component value? | Heuristic and optimal sharing assignments, a common design, and cost for three abstract good intervals. Shared interval intersections determine compatible values. The cost combines variant count and squared design magnitude. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | Can we learn from noisy measurements and use the learned model to find acceptable designs? | Cross-validation metrics, box bounds, and validation against the noise-free synthetic system, with a 95 percent Wilson interval; the returned result also retains the good seed design. Read tutorials 02–03 first. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/product_family_design.py
```

These scripts need no external datasets.

The validation fraction of the sphere example estimates the fraction of good designs in the box from sampled points.
Finite samples cannot prove that every point in the box meets the requirement.

`point_optimization.run_constrained_workflows()` returns a `SequentialOptimizationResult` and a mixed-integer population result.
Its defaults are the default settings of each solver, so every phase runs until its own stopping rules end it.
The sequential result keeps `search_result` and `refinement_result` separately.
`returned_phase` names the phase whose design the workflow returns.
Inspect each phase's status and actual evaluation counts before using the final point.
Inequality residuals use `c(x) <= 0`; check those residuals and the bounds independently.
The [bounded starting recipes](../tutorials/README.md#choose-a-bounded-workflow) add an analytic acceptance check and a deliberately budget-limited outcome.

## Hollow-sphere studies

In these studies, a design is good when its distance from a center lies between an inner and an outer radius, both included.
The good designs fill a hollow sphere, also called a spherical shell. The problems have no physical feasibility requirement.
The distance comes from `distance_to_centers` of `geometric_models.py`.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [hollow_sphere_component_solution_spaces.py](hollow_sphere_component_solution_spaces.py) | Can component solution spaces of the xy plane and the z axis follow a curved shell better than one box? | One line for the box and one for each component method (planar trimming and corner removal; the convex hull on request) with their measures. Four summary figures: the spheres, the xy component, the z component, and the solution spaces in 3D with the product surface of each method. The box-versus-component comparison views, and, with a run folder, the metric views of each search. Read tutorials 02 and 09 first. |
| [hollow_sphere_projection.py](hollow_sphere_projection.py) | Where do good designs exist in each pair of variables around a fixed design box? | Per pair, the counts of good designs, of designs outside the outer radius, and of designs inside the inner radius. One figure with three selective projections that mark the two violations apart. Read tutorial 02 first. |
| [hollow_sphere_surrogate_comparison.py](hollow_sphere_surrogate_comparison.py) | With the same number of training designs, which training method gives the best surrogate of a shell? | For top-down active learning, a Latin hypercube, Bayesian uncertainty, and support vector machine (SVM) active learning: the error fraction with its standard error and the false positives and false negatives on one shared validation set. A training figure, an error figure, and a predicted-boundary figure per method. Read tutorial 03 first. |

- The component study searches every space from the same initial design with the same selected options, and gives every search its own copy of one start generator.
  The 3D view draws each product of an xy region and a z interval as a sample envelope (`designoptpy.sso.plotting.component_product_mesh`), not as a certified region.
  The convex-hull method is opt-in, because it is much slower: `run(component_methods=("planar-trimming", "convex-hull"))`.
- The projection study states the two radii as two requirements, so each bad design shows which sphere it crosses.
  A call with `results_folder=None`, `show_figures=False`, and `keep_figures=False` evaluates the same designs without a figure.
- The surrogate study trains every method with the top-down training count and validates every model on the same independent designs.
  Its validation generator is separate, so the number of validation designs never changes the training.
- The component and surrogate studies define `FAST_FIRST_RUN`, the small settings of a short first run.
  `--fast-first-run` runs them directly, and `run(**FAST_FIRST_RUN)` runs them from Python. Fewer samples or iterations can reduce solution quality.
  The projection study is short and has no fast first run.

## What a run saves and shows

Each script prints its results and saves them in a new `RESULTS/<workflow>/<timestamp>` folder below the current folder.
The folder holds `Console Output.txt`, a copy of the console output.
`point_optimization.py` runs two workflows, so it saves two folders.
`inspect_optimization_decisions.py`, `visualize_benchmark_functions.py`, `hollow_sphere_component_solution_spaces.py`,
`hollow_sphere_projection.py`, and `hollow_sphere_surrogate_comparison.py` also draw figures.
They save each figure as a Portable Network Graphics (PNG) file in the run folder.
At the end, they show the figures and wait until you close the windows.
The other examples draw no figure.
The component study also saves the metric views of each search, its case figures, in `metrics/` and closes each one at once.
Without a run folder, `case_figures=True` shows them with the summary figures instead.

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
