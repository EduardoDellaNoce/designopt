# DesignOpt Python workspace

This directory holds the idiomatic, sample-major Python implementation of
DesignOpt: one design per row and one variable per column.

The repository is a `uv` monorepo with two publishable distributions:

| Distribution | Import namespaces | Responsibility |
| --- | --- | --- |
| `designopt` | `designopt.core`, `designopt.point`, `designopt.surrogate`, `designopt.sso`, `designopt.truss` | the complete reusable optimization library |
| `designopt-xray` | `designopt.xray` | the interactive Matplotlib X-Ray application and console command |

The five library modules are deliberately strong internal boundaries, not
separate PyPI projects. They are built, installed, and versioned together in
one `designopt` wheel. Import-linter contracts keep their dependency graph
acyclic and prevent accidental coupling.

The X-Ray controller remains a separate application because it is a user-facing
program with its own entry point and release cadence. Its reusable state,
workbook parser, and computation engine live in `designopt.sso.xray`; only the
interactive shell lives in `designopt.xray`.

`examples/` is a development workspace member. `docs/` is
development-only and is not published.

## Installation

Python 3.12 or newer is required. A library user installs DesignOpt with:

```shell
pip install designopt
```

The standard install includes NumPy, SciPy, Matplotlib, and scikit-learn. Two
optional feature groups are available:

```shell
pip install "designopt[io]"       # Excel workbook support via openpyxl
pip install "designopt[colors]"   # cmocean palettes
pip install "designopt[all]"      # every supported optional dependency
```

Install the interactive application separately:

```shell
pip install designopt-xray
```

`designopt-xray` depends on `designopt[io]`, so that command also installs the
library and workbook support. From a repository checkout, install the complete
locked development workspace with:

```shell
uv sync --locked --all-packages --group dev --group docs
```

The name passed to `pip` is a distribution name; the name in an `import`
statement is a Python package name. Distribution names conventionally use
hyphens, while Python imports use identifiers and dots. Thus users install
`designopt-xray` but run `import designopt.xray`.

There is deliberately no `designopt/__init__.py`. The top level is a PEP 420
namespace so the separately installed X-Ray wheel can add `designopt.xray`
beside the modules supplied by the library wheel.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based.
- Stochastic APIs accept an explicit `numpy.random.Generator`. Where the
  argument is optional, omitting it draws a fresh unseeded generator; the only
  documented exception is
  `designopt.surrogate.validation.cross_validation`, whose fold partition falls
  back to `CROSS_VALIDATION_PARTITION_SEED` so reported metrics are reproducible.
- Shared array aliases (`FloatArray`, `BoolArray`, `IntArray`) and coercion
  helpers live in `designopt.core.arrays`; integer arrays use `numpy.int64`.
- Public APIs use typed dataclasses and protocols.
- Missing or unprocessed data remains `None`; it is not converted to zero.
- Names are Python-native. `designopt.point.solve` dispatches solvers by name; see
  [docs/point-optimization.md](docs/point-optimization.md).

For example:

```python
from designopt.core.geometry import Box
from designopt.point import Bounds, OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

## Internal boundaries

The library ships as one artifact, but its source remains divided by domain:

- `designopt.core` owns shared protocols and foundations.
- `designopt.point`, `designopt.surrogate`, `designopt.sso`, and
  `designopt.truss` may depend on core but not on one another.
- No library module imports the X-Ray application.
- The application may use SSO and core, but not the unrelated point,
  surrogate, or truss modules.

These are executable rules in `pyproject.toml`, checked by import-linter and by
the repository quality tests. This keeps later extraction possible without
making ordinary users manage several packages today.

## Local verification

The Python workspace uses local verification scripts rather than hosted CI.
Prepare the locked environment once:

```shell
uv sync --locked --all-packages --group dev --group docs
```

Run all tests or a focused internal-module suite:

```shell
uv run python run_all_tests.py
uv run python run_all_tests.py tests/core
```

Create the local equivalents of hosted test artifacts with:

```shell
uv run python run_local_quality_checks.py
```

This enforces the configured combined and branch-coverage floors and writes
JUnit, XML coverage, and HTML coverage artifacts below `artifacts/`.

Before a release or important handoff, run:

```shell
uv run python run_pre_release_checks.py
```

The composed gate checks release metadata, the lockfile, Ruff, strict mypy,
internal dependency contracts, documentation,
isolated installs, built-wheel imports, tests, and coverage. Individual Nox
sessions remain available, including `isolated`, `package`, `lint`, `types`,
and `docs`.

## Versions and releases

All five reusable library modules share the `designopt` version because they
ship in the same artifact. `designopt-xray` has an independent version because
it is a separate distribution. Prepare metadata locally with:

```shell
uv run python prepare_release.py designopt 0.2.0.dev0 --dry-run
uv run python prepare_release.py designopt 0.2.0.dev0
```

Use `designopt-xray` instead when preparing the app. The helper updates only
the selected distribution's version and release notes, refreshes `uv.lock`,
and updates `CITATION.cff` for a `designopt` release. It never builds, tags,
pushes, or publishes.

See [the architecture guide](docs/architecture.md) and
[the distribution and release guide](docs/releasing.md) for details.

The library, the application, and the examples are licensed under MIT OR Apache-2.0.
