# DesignOpt

## Solve and check a design

Choose [one constrained point or an empirical region](examples/tutorials.md#choose-a-bounded-workflow)
before selecting a method. The runnable recipes specify bounds, deficit signs, budgets, acceptance checks, independent validation, and export controls without a display.

| Your task | A small starting choice |
| --- | --- |
| One smooth design with bounds and `c(x) <= 0` constraints | [Constrained point recipe](examples/tutorials.md#choose-a-bounded-workflow), then the `scipy-minimize` Sequential Least Squares Programming (SLSQP) adapter. |
| One design with a nonsmooth or multimodal objective | [Point methods](point-optimization.md): pattern search for local polling, or seeded differential evolution for broader search. |
| A region meeting inclusive response limits | [Seeded box recipe](examples/tutorials.md#choose-a-bounded-workflow); use the separate sample check before relying on the region. |
| An expensive evaluator | [Surrogate lessons](examples/tutorials.md), then [surrogate evaluation and active learning](surrogates.md). |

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
np.testing.assert_allclose(result.point, [1.0, -2.0], atol=1e-3)
assert result.objective_value < 1e-6
print(np.round(result.point, 3))  # [ 1. -2.]
```

The objective is a sum of squares, so its analytic minimum, derived directly from the formula, is zero at
`[1, -2]`. Checking this answer is stronger than checking termination alone.
For constrained problems, also evaluate the final physical residuals.
If the outcome is budget-limited or infeasible, inspect it before using its design.

For a reproducible stochastic search, whose results depend on random sampling, reuse that problem:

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
print(result.status, result.objective_value)  # Small objective; exact floating output varies.
assert result.objective_value < 1e-4
```

Continue with [point optimization](point-optimization.md), the
[examples gallery](examples.md), or the [API by domain](api.md).

For setup, shape, budget and headless plotting issues, use the
[first-run troubleshooting guide](troubleshooting.md).

## Package layout and compatibility

DesignOpt is a Python library for engineering design optimization.

The `designopt` umbrella installs independently versioned core, point, surrogate, solution space optimization (SSO), truss, and X-Ray distributions.
Each component contributes its import subtree to the shared `designopt` namespace.
A distribution is an installable project. The namespace is the common prefix of its modules' import names.
The namespace follows Python Enhancement Proposal (PEP) 420, which lets separate distributions share the parent namespace.

```python
from designopt.core.geometry import Box
from designopt.point import OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

Start with the [architecture](architecture.md) to find the package that owns a task.
Runnable workflows are listed in the [examples gallery](examples.md).

Use the source-checkout installation in the [distribution guide](releasing.md#installation-and-registry-status).
Check registry ownership and published artifacts before relying on installation by name.
A name in local metadata does not prove that the package has been published.

Each distribution declares its Python support range in its owning `pyproject.toml`.
Those ranges can differ between independently released components.
Dedicated runtime and installation lanes check selected declared environments.
The report identifies which Python versions, platforms, and dependency combinations actually ran.
A declaration alone does not establish that every supported combination has been exercised.

## Recommended starting points

| Goal | Start here |
| --- | --- |
| Find a single optimal design | [Point optimization](point-optimization.md) |
| Find a region of good designs | [Solution space optimization](solution-space-optimization.md) |
| Approximate an expensive model | [Surrogates](surrogates.md) |
| Inspect a box interactively | [Box X-Ray](xray.md) |
| Learn by running code | [Examples](examples.md) and `examples/tutorials/` |
| Understand the package layout | [Architecture](architecture.md) |
| Look up interfaces and source documentation | [API reference](api.md) |
