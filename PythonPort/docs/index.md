# DesignOpt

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
