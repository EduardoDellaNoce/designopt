# DesignOptPy

DesignOptPy is the Python implementation of DesignOpt, a library for engineering design optimization.

- **Point optimization you can see into.** Each solver can record its iterations, decisions, evaluation counts,
  and timings. Plot functions show each stage of the algorithm. SciPy gives an answer; DesignOptPy also shows
  how the algorithm reached it.
- **Multidisciplinary design optimization (MDO).** Connect models that use each other's outputs.
  Compare how different architectures make the models agree.
- **Solution spaces.** A point optimum usually sits on a requirement boundary, so a small deviation makes it bad.
  A solution space gives each variable a range of good values. This range gives design freedom, and it lets teams
  work on separate variables in parallel.

![Differential evolution: donor selection, donor vectors, recombination, and survivor selection](https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptpy/media/differential_evolution.gif)

The [repository README](https://github.com/EduardoDellaNoce/designopt#readme) explains these ideas with figures.
DesignOptPy is the reference implementation. [DesignOptRs](https://github.com/EduardoDellaNoce/designopt/tree/main/designoptrs)
implements confirmed methods in Rust, for native speed. It is usable from Python (`pip install designoptrs`), Rust, Julia, and C++.

## Install

```shell
python -m pip install designoptpy        # every component, the X-Ray application, and all extras
python -m pip install designoptpy-point  # point optimization only
```

Every distribution supports Python 3.12 to 3.14.
The optional extras are `io`, `colors`, and `all` for `designoptpy-core`, and `symbolic` (SymPy) for `designoptpy-point`.
Only `designoptpy-surrogate` requires scikit-learn.
For a source checkout, see [CONTRIBUTING.md](CONTRIBUTING.md#set-up).

## Solve and check a design

Objectives receive one design per row and return one value per row.

```python
import numpy as np
from designoptpy.point import Bounds, OptimizationProblem, solve

problem = OptimizationProblem(
    objective=lambda x: np.sum((x - [1.0, -2.0]) ** 2, axis=1),
    initial_design=np.array([[0.0, 0.0]]),
    bounds=Bounds([-3.0, -3.0], [3.0, 3.0]),
)
result = solve(problem, "scipy-minimize")
if not result.success:
    raise RuntimeError(f"{result.status}: {result.message}")
print(np.round(result.point, 3))  # [ 1. -2.]
```

Check `result.success` and `result.status` before you use a design.
A solver that stops at its budget, or ends infeasible, still returns its best design.

## Find a solution space

Requirements are upper limits on the responses of a model. `optimize_box` finds a box in which all designs are good.

```python
import numpy as np
from designoptpy.core.geometry import Box
from designoptpy.sso import MappingEvaluator, optimize_box


def responses(x):  # x1 * x2 >= 0.5 and x1**2 + x2**2 <= 3, written as upper limits
    return np.column_stack((0.5 - x[:, 0] * x[:, 1], x[:, 0] ** 2 + x[:, 1] ** 2))


evaluator = MappingEvaluator(responses, performance_upper=[0.0, 3.0])
result = optimize_box(evaluator, [1.0, 1.0], Box([0.0, 0.0], [2.0, 2.0]), rng=5)
print(result.candidate_box)  # one range for x1 and one for x2
```

The box comes from finite samples. `estimate_solution_space_purity` checks it with new, independent samples.

## Components

| Distribution | Import | Content |
| --- | --- | --- |
| [`designoptpy-core`](packages/designoptpy-core/README.md) | `designoptpy.core` | Evaluation, sampling, geometry, numerics, plotting, and file input and output |
| [`designoptpy-mdo`](packages/designoptpy-mdo/README.md) | `designoptpy.mdo` | Multidisciplinary design optimization with coupled models |
| [`designoptpy-point`](packages/designoptpy-point/README.md) | `designoptpy.point` | Point optimization |
| [`designoptpy-sso`](packages/designoptpy-sso/README.md) | `designoptpy.sso` | Solution spaces, product families, and the X-Ray engine |
| [`designoptpy-surrogate`](packages/designoptpy-surrogate/README.md) | `designoptpy.surrogate` | Surrogate models and active learning for expensive models |
| [`designoptpy-truss`](packages/designoptpy-truss/README.md) | `designoptpy.truss` | Truss analysis for requirement models |
| [`designoptpy-xray`](apps/designoptpy-xray/README.md) | `designoptpy.xray` | Box X-Ray, an interactive view of a design box |
| `designoptpy` | none | Installs all of the above |

The [examples](examples/README.md) are the best place to start learning. Each example is a runnable script.

## Conventions

- Design arrays have the shape `(n_samples, n_variables)`: one design per row.
- Stochastic functions take one argument `rng`: a `numpy.random.Generator`, an integer seed, or `None` for fresh entropy.
- Unavailable data is `None`. It is never replaced by zero.
- Choice names, such as solver names, ignore ASCII letter case and read `_` as `-`.
  The module `designoptpy.core.choices` defines the rule.

## Stability labels

Most public items have a counterpart in DesignOptRs with the same names and behavior. The two change together.
A docstring that starts with one of these labels marks an exception:

- **Not yet in DesignOptRs:** no complete counterpart exists. The item can change in DesignOptPy alone.
- **Python only:** the item wraps SciPy, scikit-learn, or SymPy. DesignOptRs uses a native algorithm instead.

## Code in callbacks and files

Objectives, evaluators, and X-Ray evaluator modules are ordinary Python code. They run with your permissions.
Pickle and joblib model files can also run code when they load.
Use these only from sources that you trust. Workbooks and comma-separated values (CSV) tables are read as data and run no code.

## License

MIT or Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
