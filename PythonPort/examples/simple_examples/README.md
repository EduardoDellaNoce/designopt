# Simple examples: learn with mathematical problems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Physical applications](../application_examples/README.md)

These examples use mathematical coordinates, functions, or synthetic data.
They explain methods without requiring a physical-system model.
Synthetic data are generated observations. Analytical functions provide formula-based reference results.
The benchmark studies use more advanced methods than the small examples.

## Small examples

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | How can we find ranges of variables whose combinations lie inside a sphere? | Box bounds and an independent validation fraction. Start here after tutorials 01–02. |
| [point_optimization.py](point_optimization.py) | How do we find a minimum of an analytical function, with or without constraints? | A Rosenbrock solution, pattern-search and sequential least squares programming (SLSQP) phase results, and a mixed-integer genetic-algorithm result. See tutorial 06 first. |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | Inspect decisions in trust-region, curvature, simplex, population, multiplier, and least-squares methods. | Known solutions and selected decisions from seven method histories. Read tutorial 06 first. Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores curvature pairs; covariance matrix adaptation evolution strategy (CMA-ES) adapts a population's sampling distribution. |
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres. |
| [product_family_design.py](product_family_design.py) | When can several products share a component value? | Heuristic and optimal sharing assignments, a common design, and cost for three abstract feasible intervals. Shared interval intersections determine compatible values. The cost combines variant count and squared design magnitude. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | Can we learn from noisy measurements and use the learned model to find acceptable designs? | Cross-validation metrics, box bounds, and validation against the noise-free synthetic system; the returned result also retains the feasible seed. Read tutorials 02–03 first. |

From `PythonPort`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/product_family_design.py
```

These scripts print numerical results and do not need external datasets.
The sphere's validation fraction estimates feasibility from sampled points.
Finite samples cannot prove that every point in the box meets the requirement.

`point_optimization.run_constrained_workflows()` returns a `SequentialOptimizationResult` and a mixed-integer population result.
The sequential result keeps `search_result` and `refinement_result` separately.
Inspect each phase's status and actual evaluation counts before using the final point.
Inequality residuals use `c(x) <= 0`; check those residuals and the bounds independently.
The [bounded starting recipes](../tutorials/README.md#choose-a-bounded-workflow) add an analytic acceptance check and a deliberately budget-limited outcome.

## Benchmark studies and plots

| Example | Purpose | Output when run directly |
| --- | --- | --- |
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Inspect analytical test functions before comparing algorithms. | A statistics table; import its plotting functions to create curves, surfaces, or classification projections. |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Compare two evaluator configurations that adjust some variables to compensate for fixed choices in others. | Found-satisfying and returned-violating compensation counts across a benchmark selection. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Compare random sampling and active learning when training Gaussian-process approximations. | Classification-error curves printed as tables across training-set sizes. Read tutorial 03 first. |

The library's `designopt.point.benchmarks.BENCHMARK_REGISTRY` is a stored list that defines objectives, bounds, output limits, and variable partitions.
The study scripts run selected benchmark configurations with modest work limits.
They may take longer than the small examples.
Direct script execution reports current work before printing the final tables.
Imported `run_compensation_sweep` and `run_surrogate_sweep` calls stay quiet by default.
Select benchmarks and sample counts explicitly for a bounded study.
For live surrogate progress in a session, supply a callback:

```python
from examples.simple_examples.benchmarking_surrogate import run_surrogate_sweep

results = run_surrogate_sweep(
    benchmark_keys=("Booth",),
    budgets=(10, 15),
    n_test_samples=200,
    progress=lambda key, stage, count: print(key, stage, count, flush=True),
)
```

The callback receives a benchmark key, stage, and count while work occurs.
`random-fit` and `active-fit` start requested training-row checkpoints.
`active-learning` starts the requested training-row target; `active-round` reports completed acquisition rounds.
The compensation callback receives `(benchmark_key, mode_name, repetition)` before evaluating each mode.
Repetition is one-based. Callback exceptions stop the study.
Neither callback changes the selected scientific policy.
The compensation example has no million-point validation and saves no archived plots.
The surrogate example compares random Gaussian-process sampling with active learning only.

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
Read the function docstrings, their help text, for other plotting entry points.

`compute_benchmark_statistics` evaluates complete one- and two-dimensional grids in bounded batches.
The two-dimensional setting remains levels per axis: `n_levels_2d=100` requests 10,000 evaluations.
`batch_size` limits rows sent to the reference function together. It does not remove grid combinations.
Higher-dimensional samples use a private NumPy random generator. Batch partitions preserve its sampled sequence.
`maximum_projection_points` optionally limits retained designs, outputs, and labels across the full sample range.
All evaluated rows still contribute to response statistics and good counts.
`number_samples_requested`, `number_evaluations`, and `number_good` distinguish total work from retained plotting rows.
Exact median calculation temporarily retains every output value. Its memory grows with row count and output width.
Reported minima are observed sample minima, not certified continuous minima.

Omitting the retention limit preserves the complete plot data.
Complete two-dimensional grids support surface plots. Bounded subsets support classification projections instead.
By default, plot helpers return caller-owned, unmanaged `Figure` objects. These defaults open no windows and create no global pyplot figures.
Save them with `figure.savefig(...)`. Release rendering data with `figure.clear()` after use.
Automated tasks should keep these figures headless.
Run the export and reload check separately from unit tests:

```shell
python -m examples.tests.run_benchmark_export_checks --save-directory ../artifacts/python-corrections/benchmark-export
```

```python
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark,
)

statistics = compute_benchmark_statistics(
    "Booth",
    batch_size=500,
    maximum_projection_points=2000,
)
figures = plot_benchmark("Booth", statistics=statistics)
try:
    for index, figure in enumerate(figures):
        figure.savefig(f"booth-projection-{index}.png")
finally:
    for figure in figures:
        figure.clear()
```

Each compensation repetition creates fresh evaluators, so cached candidates do not pass between repetitions.
A found satisfying compensation supplies a B-space witness for the sampled fixed A-space choice.
A returned violating compensation shows that the returned candidate fails a requirement.
It does not prove that every allowed B-space choice fails, or certify the A-space choice as infeasible.
ModeA reuses one successful nearby candidate and leaves optimization attempts uncapped.
ModeB reuses all nearby candidates, including unsuccessful ones, and caps attempts at three.
Three attempts can reduce work and the chance of finding a satisfying compensation.
These modes change cache and search policies together; they do not isolate the cap's effect.
Surrogate comparisons use nested random sample sets and paired initial designs.
The unchanged zero exploration factor ranks signed predicted-mean margins near the requirement boundary.
It does not select designs solely by largest Gaussian-process deviation.
Active-learning checkpoints report actual observed training rows and requested rows separately.
If initialization returns no model, the benchmark study stops with the learner's termination reason.
An early acquisition stop cannot appear to have reached every requested training count.
A single seeded curve describes one run.
A seed initializes the random number generator for repeatable sampling.
For scientific comparisons, repeat across seeds and report uncertainty.
