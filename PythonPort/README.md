# DesignOpt Python workspace

This directory holds the idiomatic, sample-major Python implementation of
DesignOpt: one design per row and one variable per column.

The project is a `uv` monorepo of independently buildable distributions sharing
the PEP 420 namespace `designopt`:

| Distribution | Import namespace | Responsibility |
| --- | --- | --- |
| `designopt-core` | `designopt.core` | protocols, evaluation, mappings, sampling, geometry, numerics, I/O, and common plotting |
| `designopt-point` | `designopt.point` | inspectable point, population, constrained, and Bayesian optimization |
| `designopt-surrogate` | `designopt.surrogate` | surrogate models, validation, and active learning |
| `designopt-sso` | `designopt.sso` | box/component solution-space optimization, product families, batch analysis, and the X-Ray engine |
| `designopt-truss` | `designopt.truss` | sparse truss analysis, plots, and reusable parametric models |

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
pip install designopt-core
pip install "designopt-sso[io]"
pip install "designopt-truss[plot]"
```

During development, normal imports cross package boundaries through the
installed distributions; source-tree-relative imports are not used.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based.
- Stochastic APIs accept an explicit `numpy.random.Generator`.
- Public APIs use typed dataclasses and protocols.
- Missing or unprocessed data remains `None`; it is not converted to numeric zero.
- Public names are Python-native only. Compatibility aliases are intentionally omitted.

For example:

```python
from designopt.core.geometry import Box
from designopt.point import Bounds, OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

## Development

```shell
uv run pytest -q
uv run ruff check .
uv run mypy
uv run lint-imports
uv run mkdocs build --strict
uv run nox
```

Deterministic behavior is checked with tolerances. Stochastic behavior is
checked through invariants, reproducibility with explicit seeds, and
statistical properties.

See [the architecture guide](docs/architecture.md) for details.

Library packages and examples are licensed under MIT OR Apache-2.0.
