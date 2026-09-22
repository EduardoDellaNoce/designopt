# Simple examples: learn with mathematical problems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Physical applications](../application_examples/README.md)

These problems use abstract coordinates, functions, or synthetic data. They
let you focus on how a method works without first learning a physical model.
“Simple” describes the problem context; the benchmark studies are more advanced.

## Small examples

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | How can we find ranges of variables whose combinations lie inside a sphere? | Box bounds and an independent validation fraction. Start here after tutorials 01–02. |
| [point_optimization.py](point_optimization.py) | How do we find a minimum of an analytical function, with or without constraints? | A Rosenbrock solution, retained pattern-search/SLSQP phase results, and a mixed-integer genetic-algorithm result. See tutorial 06 first. |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | What changes inside a trust-region, L-BFGS, simplex, CMA-ES, multiplier, or least-squares step? | Known solutions and selected decisions from all seven methods' histories. Read tutorial 06 first. |
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres. |
| [product_family_design.py](product_family_design.py) | When can several products share a component value? | Heuristic and optimal sharing assignments, a common design, and cost for three abstract feasible intervals. There is no physical component model in this example. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | Can we learn from noisy measurements and use the learned model to find acceptable designs? | Cross-validation metrics, box bounds, and validation against the noise-free synthetic system; the returned result also retains the feasible seed. Read tutorials 02–03 first. |

From `PythonPort`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/product_family_design.py
```

These scripts print numerical results and do not need external datasets.
The sphere's sampled validation fraction is an empirical check, not a proof
that every point in the box is feasible.

## Benchmark studies and plots

| Example | Purpose | Output when run directly |
| --- | --- | --- |
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Inspect analytical test functions before comparing algorithms. | A statistics table; import its plotting functions to create curves, surfaces, or classification projections. |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Compare two evaluator configurations that adjust some variables to compensate for fixed choices in others. | Feasible/infeasible sample summaries across a benchmark selection. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Compare random sampling and active learning when training Gaussian-process approximations. | Classification-error curves printed as tables across training-set sizes. Read tutorial 03 first. |

The analytical objectives and their bounds, output limits, and variable
splits are defined in the library's `designopt.point.benchmarks.BENCHMARK_REGISTRY`.
The sweep scripts run benchmark studies
at native scale and may take longer than the small examples. Import
`run_compensation_sweep` or `run_surrogate_sweep` to select benchmarks and
sample counts before running a larger study.

For figures, import `plot_benchmark` from
`examples.simple_examples.visualize_benchmark_functions`; it returns Matplotlib
figures for supported one- and two-dimensional functions. Save a returned
figure with `figure.savefig(path)`, or display it in an interactive session.
See the function docstrings for the other plotting entry points.

Compensation repetitions construct fresh evaluator modes. Surrogate
comparisons use nested random prefixes and paired initial designs. A single
seeded curve illustrates a run; comparisons intended as scientific evidence
should repeat across seeds and report uncertainty.
