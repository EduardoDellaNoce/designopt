# DesignOpt

## Solve and check a design

After the [source installation](releasing.md#installation-and-registry-status),
run this complete example. Objective inputs are sample-major: one design per
row, one variable per column, and one scalar objective value per row.

```python
import numpy as np
from designopt.point import Bounds, OptimizationProblem, solve

problem = OptimizationProblem(
    objective=lambda x: np.sum((x - [1.0, -2.0]) ** 2, axis=1),
    initial_design=np.array([[0.0, 0.0]]),
    bounds=Bounds([-3.0, -3.0], [3.0, 3.0]),
)
result = solve(problem, "scipy-minimize")
if not result.success:
    raise RuntimeError(f"{result.status}: {result.message}")
np.testing.assert_allclose(result.x, [1.0, -2.0], atol=1e-3)
assert result.fun < 1e-6
print(np.round(result.x, 3))  # [ 1. -2.]
```

The objective is a sum of squares, so its analytic minimum is zero at
`[1, -2]`. Checking this answer is stronger than checking termination alone.
For constrained problems, also evaluate the final physical residuals; a
budget-limited or infeasible outcome needs inspection before using its design.

For a reproducible stochastic search, reuse that problem:

```python
from designopt.point import DifferentialEvolutionOptions

result = solve(
    problem,
    "differential-evolution",
    options=DifferentialEvolutionOptions(
        generator=np.random.default_rng(7),
        population_size=30,
        max_iterations=100,
    ),
)
print(result.status, result.fun)  # Small objective; exact floating output varies.
assert result.fun < 1e-4
```

Continue with [point optimization](point-optimization.md), the
[examples gallery](examples.md), or the [API by domain](api.md).

## Package layout and compatibility

DesignOpt is a Python library for engineering design optimization. One reusable `designopt`
distribution contains engineering-design foundations, point optimization,
surrogate modeling, solution-space optimization, and truss analysis. Those
five modules are architectural boundaries, not separately installable
projects: they share one version, dependency declaration, wheel, and source
distribution.

The interactive `designopt-xray` application is a second, independently
versioned distribution. Both distributions contribute modules to the PEP 420
`designopt` namespace: the library supplies `core`, `point`, `surrogate`,
`sso`, and `truss`, while the app supplies `xray`.

```python
from designopt.core.geometry import Box
from designopt.point import OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

Start with the [architecture](architecture.md) to find the package that owns a task.
Runnable workflows are listed in the [examples gallery](examples.md).

The distribution names were not available from PyPI when these instructions
were last verified on 2026-08-23. Use the source-checkout installation in the
[distribution guide](releasing.md#installation-and-registry-status); do not
assume a name-only `pip install` command identifies this project until a
release owner records and verifies the published artifact.

The claimed runtime range is CPython 3.12 through 3.14 on Windows. The local
release gate executes all three minors. Python 3.15+, Linux, and macOS are not
claimed until metadata and retained qualification evidence are extended.

## Recommended starting points

| Goal | Start here |
| --- | --- |
| Find a single optimal design | [Point optimization](point-optimization.md) |
| Find a region of good designs | [Solution-space optimization](solution-space-optimization.md) |
| Approximate an expensive model | [Surrogates](surrogates.md) |
| Inspect a box interactively | [Box X-Ray](xray.md) |
| Learn by running code | [Examples](examples.md) and `examples/tutorials/` |
| Understand the package layout | [Architecture](architecture.md) |
| Look up every public name | [API reference](api.md) |
