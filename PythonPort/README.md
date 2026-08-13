# DesignOpt for Python

This directory is an idiomatic Python implementation of solution space
optimization (SSO). The public APIs use Python
naming, typed dataclasses, explicit protocols, sample-major NumPy arrays, and
injected random-number generators.

The project has two deliberately separate namespaces:

- `designopt` finds and studies feasible *regions* for engineering design,
  including box and component solution spaces, evaluators, surrogate models,
  product-family methods, and engineering utilities.
- `transparent_optimization` finds individual optima. Its intentionally small
  algorithms retain complete typed traces so that their behavior can be
  inspected and visualized consistently. It has no dependency on
  `designopt`, allowing it to become an independent project later.

The required dependencies are NumPy, SciPy, and Matplotlib. Scikit-learn is an
optional extra for specialized surrogate models; openpyxl is an optional extra
for Excel input; cmocean is an optional palette backend. Pydantic is
intentionally not used: these are internal, trusted scientific objects, for
which validated dataclasses provide a clearer and lighter contract.

Bottom-up mappings and design evaluators compose directly. A mapping's
`response()` returns separate performance measures, physical-feasibility
measures, and optional metadata. `MappingEvaluator` converts those two measure
groups independently and records their normalization factors;
`FastForwardEvaluator` provides the corresponding surrogate-model workflow.

## Where to import public APIs

The package root intentionally exposes the most common solution-space entry
points: `Box`, `BoxSsoOptions`, `ComponentSsoOptions`, `optimize_box`,
`optimize_components`, `XRayDomain`, and the mapping interfaces. Specialized APIs
live in cohesive public subpackages:

| Task | Public namespace |
| --- | --- |
| Candidate regions, box/component SSO, batch studies, X-Ray | `designopt.solution_spaces` |
| Active learning, surrogate models, validation, classifiers | `designopt.surrogates` |
| Product-family assignment and common-design optimization | `designopt.product_family` |
| Sampling, geometry, numerics, plotting, workbooks, trusses | matching `designopt.*` subpackage |
| Point, population, constrained, LP/QP, and wrapper optimization | `transparent_optimization` |

Every public top-level function, class, protocol, and result record is required
by the repository quality tests to carry API documentation.

## Array conventions

Every collection of designs is a two-dimensional array with shape
`(n_samples, n_dimensions)`. A single design is a one-dimensional array with
shape `(n_dimensions,)`. Python indices are zero-based. Public functions do
not silently transpose column vectors, and stochastic APIs accept an explicit
`numpy.random.Generator`.

## Installation

Python 3.12 or newer is required. Install the core with `pip install .`, or
use `pip install ".[surrogates]"` for scikit-learn model adapters and
`pip install ".[excel]"` for workbook ingestion, `pip install ".[colors]"`
for cmocean, or `pip install ".[all]"` for every optional runtime backend. The
default installation has only NumPy, SciPy, and Matplotlib as runtime
dependencies.

`sso_stochastic_options("box" | "component", ...)` accepts native Python field
names and the CamelCase option spellings. Callback option payloads are
bound into closures for custom callbacks and built-in defaults alike; nested
callback payloads compose in the same way. `RandomStream` maps to the explicit
Python random state instead of becoming a silent no-op.

Batch studies accept CSV, XLSX, and XLSM case tables and return every solution,
metric record, and optimization trace. `plot_batch_box_metrics` and
`plot_batch_component_metrics` provide the original individual, collated,
final-value, and option-sensitivity plot families, including component-measure
normalization against a box result.

Box X-Ray is available as both a scriptable workflow and an interactive
Matplotlib application. `solution_space_box_xray_excel_file_parser` reads the
original five-sheet `.xlsx` format into `XRayDomain` and `XRaySession`, while
`solution_space_box_xray_create_gui` adds sliders, draggable boundaries, QOI
activation, point selection, optimization, and export. Pass `show=False` for
headless rendering or embedding; workbook support is installed with the
`excel` extra.

## Development

From this directory:

```shell
uv sync --locked --all-extras
uv run pytest -q --cov=designopt --cov=transparent_optimization
uv run ruff check src tests examples tutorials
uv run mypy src
```

`uv.lock` pins the complete development and optional dependency graph. The
GitLab pipeline repeats these checks on Python 3.12, 3.13, and 3.14, enforces
at least 80% statement coverage, and verifies the built wheel. Plain `pip`
installation remains supported for library users.

The source tree is licensed under MIT OR Apache-2.0.
