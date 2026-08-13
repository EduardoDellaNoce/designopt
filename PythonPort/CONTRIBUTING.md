# Contributing

Contributions should preserve the package boundaries and keep
the dependency graph acyclic. Public APIs use snake_case, complete type hints,
sample-major arrays, and validated slotted dataclasses. Stochastic functions
receive an explicit `numpy.random.Generator` and must not mutate global random
state.

Add focused tests for every behavior change. From `PythonPort` run:

```shell
python -m unittest discover -s tests -v
python -m compileall -q src examples tutorials tests
ruff check src tests examples tutorials
mypy src
```

Plot tests must select a noninteractive Matplotlib backend and close figures.
Optional dependencies belong behind local imports with an actionable error.
Do not add a runtime dependency when NumPy, SciPy, Matplotlib, or the standard
library already provides a clear solution.

New source files are governed by MIT OR Apache-2.0 and should contain the SPDX identifier
`MIT OR Apache-2.0`.
