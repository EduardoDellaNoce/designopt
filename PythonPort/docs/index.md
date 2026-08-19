# DesignOpt

DesignOpt is the Python package family produced by DesignOpt port. It
combines reusable engineering-design foundations, point optimization,
surrogate modeling, solution-space optimization, and truss analysis without
coupling their release cycles.

The five library distributions share the PEP 420 namespace `designopt`. Install
only the distributions a workflow needs; Python merges their import namespaces
at runtime.

```python
from designopt.core.geometry import Box
from designopt.point import OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

Start with the [architecture](architecture.md) to find the package that owns a task.
Runnable workflows are listed in the [examples gallery](examples.md).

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
