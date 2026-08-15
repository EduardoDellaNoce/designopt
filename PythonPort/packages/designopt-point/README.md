# designopt-point

Point-based engineering optimization under `designopt.point`: local gradient methods, LP/QP,
sequential constrained methods, MMA, GA/DE/PSO, Bayesian optimization, sampling and pattern search,
SciPy adapters, result traces, visualization, coefficient extraction, and benchmark functions.

Install with `pip install designopt-point`. Optional Bayesian model adapters,
symbolic operations, and external solver integrations are available through
the `bayesian`, `symbolic`, and `solvers` extras.

```python
from designopt.point import Bounds, OptimizationProblem, quasi_newton
```
