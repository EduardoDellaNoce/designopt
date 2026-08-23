# DesignOpt Python workspace

This directory holds the idiomatic, sample-major Python implementation of
DesignOpt: one design per row and one variable per column.

The project is a `uv` monorepo of independently buildable distributions sharing
the PEP 420 namespace `designopt`:

| Distribution | Import namespace | Responsibility |
| --- | --- | --- |
| `designopt` | *(none; metadata only)* | convenience installation of the complete package family and all supported optional dependencies |
| `designopt-core` | `designopt.core` | protocols, evaluation, mappings, sampling, geometry, numerics, I/O, and common plotting |
| `designopt-point` | `designopt.point` | inspectable point, population, constrained, and Bayesian optimization |
| `designopt-surrogate` | `designopt.surrogate` | surrogate models, validation, and active learning |
| `designopt-sso` | `designopt.sso` | box/component solution-space optimization, product families, batch analysis, and the X-Ray engine |
| `designopt-truss` | `designopt.truss` | sparse truss analysis, plots, and reusable parametric models |
| `designopt-xray` | `designopt.xray` | interactive Matplotlib X-Ray application and console command |

The existing interactive X-Ray controller is isolated in the
`designopt-xray` application under `apps/`; its reusable state, workbook
parser, and computation engine stay in `designopt.sso.xray`. The application
keeps the completed Matplotlib implementation while preserving the engine/UI
boundary proposed for a later standalone app.

`examples/` is a workspace member, while `docs/` is
development-only. Each library package has its own metadata, tests,
license, notice, README, and changelog so it can be split without reorganizing
its source.

## Installation

Python 3.12 or newer is required. From this directory, install the complete
development workspace with:

```shell
uv sync --locked --all-packages --group dev --group docs
```

Library users can install only what they need, for example:

```shell
pip install designopt
pip install designopt-core
pip install "designopt-sso[io]"
pip install "designopt-truss[plot]"
```

The distribution name used by `pip` and the name imported by Python are
separate metadata choices. Hyphens are conventional in distribution names but
are not valid in an `import` statement. Every code-bearing distribution in
this workspace contributes one dotted subtree to the shared PEP 420 namespace
`designopt.*`, including the `designopt.xray` application. Installing the
umbrella adds no import package of its own.

During development, normal imports cross package boundaries through the
installed distributions; source-tree-relative imports are not used.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based.
- Stochastic APIs accept an explicit `numpy.random.Generator`. Where the
  argument is optional, omitting it draws a fresh unseeded generator; the only
  documented exception is
  `designopt.surrogate.validation.cross_validation`, whose fold partition falls
  back to `CROSS_VALIDATION_PARTITION_SEED` so reported fold metrics stay
  reproducible.
- Shared array aliases (`FloatArray`, `BoolArray`, `IntArray`) and the array
  coercion helpers live in `designopt.core.arrays`; integer arrays are always
  `numpy.int64`.
- Public APIs use typed dataclasses and protocols.
- Missing or unprocessed data remains `None`; it is not converted to numeric zero.
- Module, class, and option names follow Python conventions. The one deliberate
  exception is the solver dispatch of `designopt.point.solve`, which also accepts
  the names of the `optimization_*_wrapper` functions; see
  [docs/point-optimization.md](docs/point-optimization.md).

For example:

```python
from designopt.core.geometry import Box
from designopt.point import Bounds, OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

## Local verification without hosted CI

The Python workspace is verified with scripts run
from a local checkout. It does not use GitHub Actions or GitLab CI. Prepare the
locked development environment once with:

```shell
uv sync --locked --all-packages --group dev --group docs
```

During development, run the complete test suite or pass one or more
PythonPort-relative test paths:

```shell
uv run python run_all_tests.py
uv run python run_all_tests.py packages/designopt-core/tests
```

Create the local equivalents of hosted test artifacts with:

```shell
uv run python run_local_quality_checks.py
```

This command enforces both the combined coverage threshold
(`[tool.coverage.report] fail_under`) and the branch-only coverage floor
(`[tool.designopt.coverage] branch_fail_under`) configured in
`pyproject.toml`, and writes:

- `artifacts/test-results.xml`
- `artifacts/coverage.xml`
- `artifacts/coverage/index.html`

Before a release or important handoff, run the composed local gate:

```shell
uv run python run_pre_release_checks.py
```

It checks each distribution's independent release metadata, the lock file, Ruff (lint and
format), strict mypy across production packages/apps and executable examples,
package dependency contracts, strict documentation (via the isolated `docs`
Nox session), each
distribution in dependency isolation, built-wheel imports, the complete test
suite, and branch coverage. Results and environment information are saved in
`artifacts/pre-release/pre-release-report.json`; JUnit and coverage artifacts
are written beside that report. The report is also updated after a failed
stage, so a local failure remains diagnosable.

Pass `--test-paths` to restrict the final test stage, `--skip-stage NAME`
(repeatably) to skip named stages during iteration, and `--fail-on-skips` to
fail the gate if any collected test is skipped.

Individual isolated checks remain available as Nox sessions, for example
`uv run nox -s isolated`, `uv run nox -s package`, and
`uv run nox -s lint types docs`.

Each distribution has its own version and changelog. Prepare one version bump
without publishing it by previewing and then applying the release helper:

```shell
uv run python prepare_release.py designopt-core 0.2.0.dev0 --dry-run
uv run python prepare_release.py designopt-core 0.2.0.dev0
```

For a non-development version, the helper moves that distribution's pending
changelog entries under a dated version heading. It also refreshes `uv.lock`,
but it never builds, tags, or uploads a release. See
[the distribution and release guide](docs/releasing.md) for the complete model.

Deterministic behavior is checked with tolerances. Stochastic behavior is
checked through invariants, reproducibility with explicit seeds, and
statistical properties.

See [the architecture guide](docs/architecture.md) and
[the distribution and release guide](docs/releasing.md) for details.

Library packages and examples are licensed under MIT OR Apache-2.0.
