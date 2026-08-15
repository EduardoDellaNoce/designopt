# Contributing

Keep changes inside the owning distribution and preserve the dependency graph
documented in `docs/architecture.md`. Cross-distribution imports must use the
installed `designopt.*` namespace; never reach into another package's `src`
tree. Do not add `designopt/__init__.py`, because `designopt` is a PEP 420
namespace shared by multiple wheels.

Public APIs use snake_case, complete type hints, sample-major arrays, and
validated dataclasses. Stochastic functions receive an explicit
`numpy.random.Generator` and must not mutate global random state. Add focused
tests to the owning package for every behavior change; cross-package workflows
belong in `examples/tests`.

From `PythonPort`, run the relevant Nox sessions or the equivalent commands:

```shell
uv sync --locked --all-packages --group dev --group docs
uv run pytest -q
uv run ruff check .
uv run mypy
uv run lint-imports
uv run mkdocs build --strict
uv run nox -s isolated
```

Plot tests must use a noninteractive backend and close figures. Optional
dependencies belong behind actionable import errors. New library source files
and example code are MIT OR Apache-2.0.
