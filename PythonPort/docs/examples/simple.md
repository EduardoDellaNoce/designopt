# Mathematical examples

These modules in the repository copy use abstract geometry and analytical functions, defined by mathematical formulas,
to explain algorithms. After [installation](../releasing.md#installation-and-registry-status),
run them from `PythonPort` or import their documented entry points to select
a smaller workload.

| Source module under `examples/simple_examples/` | Result to inspect |
| --- | --- |
| `solution_space_sphere.py` | Box bounds and an independent empirical validation fraction. |
| `point_optimization.py` | Analytical objective solutions and retained solver phase results. |
| `inspect_optimization_decisions.py` | Selected decisions from native optimization histories. |
| `geometric_models.py` | Ellipse scores and distance-based requirement measures. |
| `product_family_design.py` | Component-sharing assignments and a common design for feasible intervals. |
| `data_to_model_to_solution_space.py` | Cross-validation errors and a region validated against the noise-free system. |

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/product_family_design.py
```

The validation fraction estimates feasibility from tested samples.
It does not certify every design in the returned region. Benchmark modules
`visualize_benchmark_functions.py`, `benchmarking_solution_compensation_spaces.py`,
and `benchmarking_surrogate.py` expose plotting or sweep entry points. Select
benchmarks, sample counts, and maximum repetition counts before a large study.
Figures returned by plotting functions can be saved with `figure.savefig(path)`.
For an interactive benchmark curve, supply a caller-owned figure with a graphical Matplotlib backend:

```python
import matplotlib.pyplot as plt
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark_1d,
)

statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=100)
figure = plt.figure()
try:
    plot_benchmark_1d(statistics, figure=figure)
    plt.show()
finally:
    plt.close(figure)
```

The plot helper's default figure has no window controller and supports saving or embedding.
Supplying a pyplot figure gives the backend a window to display; closing it releases that owned window.
The two-dimensional surface and projection helpers accept the same `figure` option.
A seed selects a reproducible initial state for the random number generator.
Repeat scientific comparisons across seeds and report uncertainty.

## Solve, inspect and refine one point

`run_constrained_workflows()` returns a `SequentialOptimizationResult` with
`search_result` and `refinement_result`, plus a separate mixed-integer population
result. Inspect each phase's status and actual evaluation counts before using
the final point. Inequality residuals use `c(x) <= 0`.
Check those residuals and bounds independently. Use the [bounded starting recipes](tutorials.md#choose-a-bounded-workflow)
for an analytic acceptance check and a deliberately budget-limited outcome.

<!-- example-source: simple_examples/point_optimization.py -->

[First-run troubleshooting](../troubleshooting.md) ·
[Tutorials](tutorials.md) · [Physical applications](applications.md) ·
[All examples](../examples.md)
