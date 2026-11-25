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
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres. |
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

## What a run saves and shows

Each script prints its results and saves them in a new `RESULTS/<workflow>/<timestamp>` folder below the current folder.
The folder holds `Console Output.txt`, a copy of the console output.
`point_optimization.py` runs two workflows, so it saves two folders.
`inspect_optimization_decisions.py`, `visualize_benchmark_functions.py`, and `benchmarking_solution_compensation_spaces.py` also draw figures.
They save each figure as a Portable Network Graphics (PNG) file in the run folder.
The compensation study also saves each figure as a PDF file.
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
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Compare three start-reuse policies (Old, ModeA, ModeB) of the compensation search. | Per benchmark: valid and failed-search counts with their model evaluations, witnessed false negatives, and a figure. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Compare random sampling and active learning when training Gaussian-process approximations. | Classification-error curves printed as tables across training-set sizes, measured on 100,000 test designs. Read tutorial 03 first. |

The library registry `designoptpy.point.benchmarks.BENCHMARK_REGISTRY` defines objectives, bounds, output limits, and variable partitions.
The default call of each study runs the full study, so the two studies are the longest simple examples.
The [run-time table](../README.md#relative-run-times) compares them with the other examples.

- Each study module defines `FAST_FIRST_RUN`, the small settings of a short first run.
  For the surrogate study, these are the former defaults of the study.
  The compensation `FAST_FIRST_RUN` holds six benchmarks, 2 runs of 20 A-space designs, and a witness budget of 10,000 rows per A-space design.
  It is not a former default, because the former study had no witness search.
- `uv run python examples/simple_examples/benchmarking_surrogate.py --fast-first-run` runs them directly.
- From Python, `run_surrogate_sweep(**FAST_FIRST_RUN)` and `run_compensation_sweep(**FAST_FIRST_RUN)` run them.
- `run_surrogate_sweep` prints its summary table at the end and saves the console output in a new `RESULTS/<study>/<timestamp>` folder.
  `run_compensation_sweep` prints the summary of each benchmark after its runs. Its run folder also holds one figure per benchmark,
  `<key>-ModelEvaluations.png` and `<key>-ModelEvaluations.pdf`.
  `results_folder=None` writes no file.
- Direct script execution also reports current work through a progress callback.
  Without a callback, a call prints only the run folder and the summary.
  A compensation call also prints one line for each skipped benchmark key and a last `Elapsed time` line.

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

The compensation callback receives `(benchmark_key, stage, count)` immediately before the work of each stage:

- `preparation` starts the preparation of a benchmark; `count` is the number of preparation starts.
- `witness-search`, `Old`, `ModeA`, and `ModeB` start the stages of one run, in this order; `count` is the one-based run number.

A callback exception stops the study.
Neither callback changes the selected scientific policy.

Scope of the studies:

- The compensation example checks each A-space design with an independent B-space witness search, and it draws one figure per benchmark:
  the model evaluations of each policy per run, for the searches that found a valid design and for the failed searches.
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

- A unit is one preparation or one run of one benchmark of the compensation study, or one benchmark of the surrogate study.
  The compensation study submits the preparations first and the runs of a benchmark when its preparation arrives, because every run reuses the prepared designs.
  Each unit draws from its own random streams or seed and builds its own evaluators or generators, so the results do not depend on the executor.
- The searches and fits are many small Python-level calls that hold the interpreter lock, so threads give little; processes work in parallel.
- With an executor, the progress callback runs in the current process after the result of a unit arrives, in benchmark and run order.
  The compensation study then needs a picklable `solver`, such as the default `slsqp_solver`.
  The surrogate study needs a picklable `active_learning_function`, such as the default `train_active`.
- The total work stays the same. In one measurement with four processes, the compensation `FAST_FIRST_RUN` took 2.7 s instead of 5.8 s,
  and four surrogate benchmarks with budgets (10, 12, 14) and 5,000 test designs took 28 s instead of 81 s.

### Compensation study

The study compares three start-reuse policies of the compensation search on the same A-space designs.
The A-space holds the fixed early-decision variables, and the B-space holds the late-decision (compensation) variables that a search changes.
The benchmarks have no physical feasibility requirements, so a valid design is a good design here.
A valid design found for a fixed A-space design is a witness: it proves that the B-space can compensate that A-space design.

- Preparation: once per benchmark, the study solves from Latin hypercube starts in the whole design space (10 per design variable)
  until it holds one valid design per design variable, the prepared designs. Every policy of every run receives them.
- Old reuses no earlier result. Its starts are the B-space values of the prepared designs and the B-space center.
  It ranks with the worst-case score, the largest deficit, and each of its solves stops at the first evaluated design with a score below 0, a valid design.
- ModeA stores the prepared designs and the valid results of the run, and reuses the one stored design nearest in the A-space.
- ModeB reuses every stored design, also the results of failed searches, and refines at most three starts.
- Stopping rules: every solve has a limit of 1,000 SLSQP iterations and 3,000 evaluations.
  The preparation and Old stop SLSQP at an absolute score change of `1e-6`, ModeA and ModeB at `1e-3`.
  Part of the cost difference between the policies therefore comes from these stopping rules, not from the start reuse.
- Each run creates fresh evaluators, so stored designs do not pass between runs.
- The independent check draws uniform B-space values for each A-space design, in batches of 10,000 rows, until it finds a witness or uses its budget.
  A witnessed false negative is an A-space design whose policy search failed although the check found a witness.
- The counts are model rows. The preparation, the policy searches, and the witness search have separate counts.
- Each benchmark, run, and purpose (`preparation` or `witness-samples`) draws from its own random stream (see `benchmark_streams.py`),
  so the other selected benchmarks never change the results of a benchmark.
- The default study runs 10 runs of 100 A-space designs on each of the 23 study benchmarks (`DEFAULT_BENCHMARK_KEYS`),
  with a witness budget of 1,000,000 rows per A-space design. `benchmark_keys=None` selects every registry key.
- A failed search and a witness search without a witness prove nothing.
  If valid B-space values fill the fraction `p` of the B-space box, `N` uniform samples miss them all with the probability `(1 - p)**N`, about `exp(-1)` for `p = 1/N`.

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
