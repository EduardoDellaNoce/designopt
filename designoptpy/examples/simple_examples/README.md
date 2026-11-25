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
`inspect_optimization_decisions.py`, `visualize_benchmark_functions.py`, and `benchmarking_surrogate.py` also draw figures.
They save each figure as a Portable Network Graphics (PNG) file in the run folder.
At the end, they show the figures and wait until you close the windows.
Examples that this section does not name draw no figure.

- `visualize_benchmark_functions.py` also saves `benchmark_summaries.json` and one `<key>_retained.npz` file per benchmark.
- `benchmarking_surrogate.py` also saves its record files: `<key>-run-<run>.json` and `<key>-run-<run>.npz` per benchmark and run, and `study.json`.
  It saves one snapshot figure per method and retained model and closes each one at once.
  It shows only its comparison and results figures.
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
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Inspect analytical test functions before comparing algorithms. | A statistics table of 28 benchmarks from bounded summaries (batched evaluation, at most 20,000 retained rows each), the saved summaries, and a view of each benchmark: a curve, a surface and a good and bad projection, or a 3-D view of three or more variables. `output_index` selects the displayed output. Import its plotting functions to create other views. |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Compare two evaluator configurations that adjust some variables to compensate for fixed choices in others. | Found-satisfying and returned-violating compensation counts for every catalogue benchmark with A-space and B-space variables. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Compare four ways to choose training designs at an equal budget of new reference evaluations: random sampling and Bayesian, top-down, and support vector machine (SVM) active learning. | Holdout error rates and false-positive and false-negative rates of every retained model on 100,000 holdout designs, record files, and comparison, results, and snapshot figures. Read tutorial 03 first. `surrogate_regression.py` holds the Gaussian-process regression lesson of the former tutorial 03. |

The library registry `designoptpy.point.benchmarks.BENCHMARK_REGISTRY` defines objectives, bounds, output limits, and variable partitions.
The default call of each study runs the full study, so the two studies are the longest simple examples.
The [run-time table](../README.md#relative-run-times) compares them with the other examples.

- Each study module and `visualize_benchmark_functions.py` define `FAST_FIRST_RUN`, the reduced settings of a short first run.
  For the compensation study, these are its former defaults.
- `uv run python examples/simple_examples/benchmarking_surrogate.py --fast-first-run` runs them directly.
- From Python, `run_surrogate_sweep(FAST_FIRST_RUN)` runs the reduced surrogate study: there, `FAST_FIRST_RUN` is an options record.
  Change other settings with `dataclasses.replace(FAST_FIRST_RUN, ...)`.
  `visualize_benchmark_functions.run(**FAST_FIRST_RUN)` runs the reduced visualization.
- `run_compensation_sweep` and `run_surrogate_sweep` print their summary tables at the end and save the console output in a new `RESULTS/<study>/<timestamp>` folder.
  `results_folder=None` writes no file.
- Direct execution of the compensation study also reports current work through a progress callback.
  Without a callback, a compensation call prints only the run folder and the summary.
- The surrogate study prints a progress line for each benchmark, run, and method as the work occurs.

Select benchmarks and sample counts explicitly for a bounded study.
The surrogate study takes one options record:

```python
from examples.simple_examples.benchmarking_surrogate import (
    SurrogateStudyOptions,
    run_surrogate_sweep,
)

result = run_surrogate_sweep(
    SurrogateStudyOptions(
        benchmark_keys=("Booth",),
        additional_sample_budget=8,
        number_holdout_samples=2_000,
        fast_model_fitting=True,
    ),
    results_folder=None,
)
```

It prints these progress lines while the work occurs:

- `Benchmark <key>, run <r>/<n>:` starts one benchmark run.
- `<n0> initial observations; holdout of <N> designs: <good> good, <bad> bad.` reports the shared data.
- `Training <method> with at most <budget> new observations...` starts a method.
- One line per method then reports its observed training designs, its stop reason, its retained models, its final holdout error, and its training and validation times.

The trainers also write progress records through their module loggers (`designoptpy.surrogate.*`).
Direct execution shows them with `logging.basicConfig(level=logging.INFO)`.

The compensation callback receives `(benchmark_key, mode_name, repetition)` before it evaluates each mode.
Repetition is one-based.
A callback exception stops the study.
The callback does not change the selected scientific policy.

Scope of the studies:

- The compensation example has no independent B-space witness search and draws no figure.
- The surrogate example compares four methods, each with at most `additional_sample_budget` new reference evaluations:
  `random` (one Latin hypercube sample with a Gaussian process refitted at each checkpoint), `bayesian` (the most uncertain prediction of each output),
  `top-down` (designs near the predicted requirement limits, plus exploration rounds), and `svm` (the candidate nearest the SVM decision boundary).
- By default, every Gaussian-process fit of the surrogate example selects its kernel and basis by cross-validation, as the default `GaussianProcessSurrogate` does.
  Every two-class SVM fit searches its box constraint and kernel scale with 50 random trials.
- `fast_model_fitting=True` fits one fixed Gaussian-process family instead (squared-exponential kernel, constant basis),
  and the SVM with the box constraint 1 and the kernel scale `sqrt(d)` without a search.
  It skips about 100 selection fits per output in every Gaussian-process fit, so it is faster.
  It can change accuracy and the designs that active learning selects. It is off by default.

Import `plot_benchmark` from `examples.simple_examples.visualize_benchmark_functions` to create the views of any benchmark.
It returns a dictionary of figures keyed by view name: `curve`, `surface`, `projection`, or `projection-3d`.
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

`plot_benchmark_2d_surface`, `plot_benchmark_2d_projection`, and `plot_benchmark_3d_projection` also accept a caller-owned figure.
The helpers add their axes without clearing existing figure content.
Their defaults and `plot_benchmark` return unmanaged figures for saving or embedding in an application.
An unmanaged figure has no window controller and cannot display itself with `figure.show()`.
The entry function `run` passes each figure of `plot_benchmark` to `matplotlib.pyplot.figure(figure)`.
This call adds the figure to the pyplot figure list and gives it a window controller, so `matplotlib.pyplot.show()` can display it.
Read the function docstrings, their help text, for other plotting entry points.

`compute_benchmark_statistics` evaluates a complete one- or two-dimensional grid, or random designs in higher dimensions, in batches of at most `batch_size` rows.
The two-dimensional setting is a row budget: `n_samples_2d=10_000` gives the 100 by 100 grid, and `n_samples_2d=7` gives the 2 by 3 grid of six rows.
The result reports both the requested budget and the evaluated rows.
A grid with two or more levels per axis includes both bounds.
A one-level axis uses its midpoint.
Higher-dimensional samples use a private NumPy random generator; the default draws 1,000,000 rows.
Every evaluated row enters the counts, the extrema, the mean, and the standard deviation.
The result keeps at most `max_retained_points` rows (default 20,000), the retained rows, spread evenly over the evaluation order.
The median is reported only when every evaluated row is retained; otherwise it is unavailable (`None`, `n/a` in the table).
`output_index` selects the output that the views show; the good and bad labels always use every output requirement.
Reported minima are observed sample minima, not certified continuous minima.

Complete retained two-dimensional grids with at least two levels per axis support surface plots.
A benchmark with three or more variables gets a 3-D view of its first three coordinates in three panels:
the retained designs colored by the displayed output, the good ones, and the bad ones.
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

statistics = compute_benchmark_statistics("Booth", n_samples_2d=2_500)
figures = plot_benchmark("Booth", statistics=statistics)
try:
    for name, figure in figures.items():
        figure.savefig(f"booth-{name}.png")
finally:
    for figure in figures.values():
        figure.clear()
```

### Parallel benchmark studies

`run_compensation_sweep` and `run_surrogate_sweep` accept an optional `executor`, for example a `concurrent.futures.ProcessPoolExecutor`.
Without one (the default), they run their units one after another in the current process.

- A unit is one benchmark repetition of the compensation study, or one benchmark and run of the surrogate study.
  Each unit draws from its own seed and builds its own evaluators or generators, so the results do not depend on the executor.
- The searches and fits are many small Python-level calls that hold the interpreter lock, so threads give little; processes work in parallel.
- With an executor, the compensation progress callback runs in the current process after the result of a unit arrives, in benchmark and repetition order.
  The surrogate study prints the progress lines of each unit when its result arrives, in unit order.
  Its records travel by pickling, so every retained model must be picklable; the Gaussian-process and scikit-learn SVM models are.
- The total work stays the same. In one measurement with four processes, the fast compensation settings with four repetitions took 4.9 s instead of 10.1 s.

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

- All methods of one benchmark and run start from the same uniform initial observations and are measured on the same independent holdout set.
  Each benchmark, run, and purpose (`initialization`, `holdout`, and each method name) has its own random stream, derived from `random_seed` and recorded as a `RngStreamIdentity` (see `benchmark_streams.py`).
  Holdout draws therefore never repeat training draws, and the other selected benchmarks never change a benchmark's results.
- Each active-learning method runs as one trainer call that resumes the shared initial model, so the top-down cadences run as scheduled.
  The trainers never evaluate a design twice, so new observations equal new reference evaluations.
- The study keeps a snapshot of the model at the checkpoints `number_initial_samples + {0, checkpoint_stride, ..., budget}`:
  for each checkpoint, the first model whose training-design count reaches it, or the final model.
  One update can add several designs, so a retained model can hold more designs than its checkpoint.
- Each method record reports the observed training counts of its retained models and the stop reason of its trainer
  (`evaluation-budget`, `iterations-completed`, or `no-novel-designs`); it never reports a requested count as reached.
- Each retained model is measured on the holdout set: the error rate, the false-positive and false-negative masks, and the conditional rates.
  A false positive is a bad design that the model accepts, and a false negative a good design that it rejects.
  The false-positive rate divides by the bad holdout designs, the false-negative rate by the good ones.
  A rate is NaN when its class is absent, because an absent class is no evidence of zero error.
- The default holdout set holds 100,000 designs.
  An error rate `p` from `N` holdout designs has the standard error `sqrt(p * (1 - p) / N)`, 0.00044 at `p = 0.02` for `N = 100,000`.
- Labels use every output requirement, so two-output benchmarks such as `MicroActuator3D` work; `output_index` selects only the output that the figures show.
  A benchmark without bad designs (regime `all-good-shape-only`, for example `Levy-2`) gets a `shape-only` record, and no method trains on it.
- The default benchmark `MicroActuator3D-Log10Voltage` models `log10` of the pull-in voltage with the limit 2.
  It has the same good and bad designs as `MicroActuator3D`, which models volts with the limit 100 V; the scale changes only what the Gaussian process fits.
- `load_surrogate_record(path)` reads a saved record back without models, and `plot_benchmarking_surrogate` from `benchmarking_surrogate_figures.py` redraws its figures without training.
  `plot_surrogate_snapshot(record, method, index)` draws one retained model for interactive inspection.

A single seeded curve describes one run.
A seed initializes the random number generator for repeatable sampling.
For scientific comparisons, repeat the study across seeds and report the uncertainty.
