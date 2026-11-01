# DesignOpt Python workspace

This directory contains DesignOpt, a Python library for solution space optimization (SSO).
DesignOpt selects design variables that meet requirements.
**Point optimization** searches for one best design.
**Solution space optimization** searches for a region of acceptable designs.
Start with the [example navigation guide](examples/README.md) for guided tutorials,
mathematical examples, and physical applications.

The tests check each behavior with independently justified expectations.

## Solve and check a design

Objective inputs are sample-major: one design per row, one variable per column, and one scalar objective value per row.

```python
import numpy as np
from designopt.point import Bounds, OptimizationProblem, solve

problem = OptimizationProblem(
    objective=lambda x: np.sum((x - [1.0, -2.0]) ** 2, axis=1),
    initial_design=np.array([[0.0, 0.0]]),
    bounds=Bounds([-3.0, -3.0], [3.0, 3.0]),
)
result = solve(problem, "scipy-minimize")
if not result.success:
    raise RuntimeError(f"{result.status}: {result.message}")
np.testing.assert_allclose(result.point, [1.0, -2.0], atol=1e-3)
assert result.objective_value < 1e-6
print(np.round(result.point, 3))  # [ 1. -2.]
```

The objective is a sum of squares, so its analytic minimum is zero at `[1, -2]`.
Checking this answer is stronger than checking termination alone.
For constrained problems, also evaluate the final physical residuals.
If the outcome is budget-limited or infeasible, inspect it before using its design.

A stochastic search depends on random sampling. Pass an integer seed as `rng` to reproduce it:

```python
from designopt.point import DifferentialEvolutionOptions

result = solve(
    problem,
    "differential-evolution",
    options=DifferentialEvolutionOptions(rng=7, population_size=30, max_iterations=100),
)
assert result.objective_value < 1e-4  # Exact floating-point output varies.
```

Choose a component guide for the task:

| Task | Read |
| --- | --- |
| One smooth design with bounds and `c(x) <= 0` constraints | [Point optimization](packages/designopt-point/README.md), then the `scipy-minimize` adapter. |
| One design with a nonsmooth or multimodal objective | [Point optimization](packages/designopt-point/README.md): pattern search or seeded differential evolution. |
| A region of designs meeting inclusive response limits | [Solution space optimization](packages/designopt-sso/README.md) and the [bounded starting recipes](examples/tutorials/README.md#choose-a-bounded-workflow). |
| An expensive evaluator | [Surrogate models and active learning](packages/designopt-surrogate/README.md). |
| Interactive inspection of a design box | [Box X-Ray application](apps/designopt-xray/README.md). |
| Truss responses for requirements | [Truss analysis](packages/designopt-truss/README.md). |
| Shared evaluation, geometry, and numerics | [Core](packages/designopt-core/README.md). |

## Distributions

The repository is a `uv` workspace with independently installable distributions.
A workspace manages related Python projects together. `uv` installs and runs their selected dependency environment.
A distribution is an installable project; its import namespace is the prefix used to load its Python modules.
The umbrella installs the component family. Extras select optional dependency groups:

| Distribution | Import namespace | Responsibility |
| --- | --- | --- |
| `designopt` | No code of its own | Umbrella installing the complete family and all extras |
| `designopt-core` | `designopt.core` | Shared input/result rules, numerics, geometry, plotting, and input and output (I/O) |
| `designopt-point` | `designopt.point` | Point optimization |
| `designopt-surrogate` | `designopt.surrogate` | Surrogate models and active learning |
| `designopt-sso` | `designopt.sso` | Solution spaces, product families, and reusable X-Ray engine |
| `designopt-truss` | `designopt.truss` | Truss analysis and models |
| `designopt-xray` | `designopt.xray` | Interactive X-Ray application and console command |

Each component owns its source, tests, metadata, README, changelog, wheel, and source archive.
A wheel is an installable Python distribution archive.
Components and the umbrella can have separate versions and releases.
The umbrella wheel contains metadata only.

`examples/` is a development member.
`tooling/` supports development and is not published as library modules.

## Installation and availability

Use a CPython version accepted by the selected distribution's `requires-python` metadata.
CPython is the standard Python implementation. This checkout defines the intended
package names; publication and registry ownership must be verified by the
release owner. A registry or package index stores distributions for installation.
After the packages have been published to your index:

```shell
python -m pip install designopt        # all components, X-Ray, workbook, color, and symbolic extras
python -m pip install designopt-point  # point optimization and its dependencies only
```

For source development, run from `PythonPort`:

```shell
uv sync --locked --all-packages --group dev
# Or select one component and its runtime dependencies:
uv sync --locked --package designopt-point --no-dev
```

To install the complete source family with pip before registry publication,
pass all local projects together (pip does not resolve uv workspace sources):

```shell
python -m pip install . ./packages/designopt-core ./packages/designopt-point ./packages/designopt-surrogate ./packages/designopt-sso ./packages/designopt-truss ./apps/designopt-xray
```

For point optimization alone, pass `./packages/designopt-core` and
`./packages/designopt-point` together. Core offers optional `io`, `colors`, and
`all` extras. Point offers optional `symbolic` (SymPy, for exact symbolic coefficient
extraction) and `all` extras. The umbrella always installs core and point with all of
them, so the umbrella declares no extras of its own.
Only the surrogate component requires scikit-learn.
Every component that uses SciPy requires SciPy 1.12 or later, before 2 (`scipy>=1.12,<2`).
Every component and the X-Ray application require Matplotlib 3.11 or later, before 4 (`matplotlib>=3.11,<4`).
Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with `facecolor="none"`.

Read each version with `importlib.metadata.version("designopt-point")` or `version("designopt")`.
The namespace follows Python Enhancement Proposal (PEP) 420 and has no `designopt/__init__.py`.
This lets separate wheels contribute `designopt.*` packages without sharing source files.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based: the first index is 0.
- Stochastic entry points, whose results can vary with random sampling, take one random-generator argument named
  `rng`: a `numpy.random.Generator`, a nonnegative integer seed, or `None`. `numpy.random.default_rng` converts it.
  A Generator is used directly, an integer seed creates a new seeded generator, and `None` draws fresh
  operating-system entropy. Operators and strategy callbacks that a running method calls with its own generator,
  such as genetic-algorithm operators and candidate samplers, also name it `rng` but require a Generator.
  Four documented defaults differ, so default fits and reported metrics are reproducible: the fold partition of
  `designopt.surrogate.validation.cross_validate` falls back to `CROSS_VALIDATION_PARTITION_SEED`, the SVM
  hyperparameter search of `designopt.surrogate.classification.train_svm_classifier` falls back to
  `SVM_HYPERPARAMETER_SEED`, and `CascadeForwardSurrogate.rng` and `GaussianProcessSurrogate.rng` default to
  the seed 0.
  The Monte Carlo `estimate_measure` of planar and corner SSO regions takes an integer `seed` instead,
  because the count and the seed also identify its cached estimate.
- Shared array aliases (`FloatArray`, `BoolArray`, `IntArray`) and coercion
  helpers live in `designopt.core.arrays`; integer arrays use `numpy.int64`.
  An alias gives an array type a reusable name. Coercion converts accepted inputs to the required array type.
- Public APIs use typed dataclasses and protocols.
  A dataclass stores named settings or result fields.
  A protocol specifies required methods and attributes without requiring inheritance from one class.
  This interface-based compatibility is structural typing.
- Missing or unprocessed data remains `None`; it is not converted to zero.
- Names follow Python conventions, including the solver names of `designopt.point.solve`.
- Plotting functions return Matplotlib figures, axes, or artists and do not change global figure defaults.

Mappings return responses. Evaluators compare those responses with requirements.
Their result records keep contextual `metadata` fields. Nested payloads use descriptive
names such as `response_metadata` and `evaluation_metadata`.
A good design meets all performance requirements. A physically feasible design meets all
physical feasibility requirements. A valid design meets both sets of requirements.
A model rejection, represented by `+inf`, means that the model did not provide a usable response.
Projection legends say "Good design" when no physical feasibility requirement exists.
Otherwise, they say "Valid design" for the accepted category.

SSO retains requested-design counts. Composite evaluation costs remain available through
optional evaluation metadata, including compensation evaluation counts and multifidelity
uncertainty flags. The model-work ledger and its total model-row cap are removed.
Use `save_evaluation_metadata=True` when later inspection needs these per-design records.

Each component README states its method, options, result signals, and supported numeric domain.
The [core README](packages/designopt-core/README.md#evaluator-and-mapping-results) states the shared evaluator and mapping result contract.

```python
from designopt.core.geometry import Box
from designopt.point import Bounds, OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

## Module map

The library implements the mathematics and the workflows with Python data layouts and names.
Options are keyword arguments or typed option dataclasses.
Stochastic functions take an explicit `numpy.random.Generator` instead of global random state.

| Responsibility | Module |
| --- | --- |
| Bottom-up mappings and design evaluation | `designopt.core.mapping`, `designopt.core.evaluation`, `designopt.sso.evaluation` |
| Sampling, region distances, and validation | `designopt.core.sampling`, `designopt.core.regions`, `designopt.core.validation` |
| Convex hulls and ellipses | `designopt.core.geometry` |
| Numerical differentiation, numerical integration, and signal filtering | `designopt.core.numdiff`, `designopt.core.integrate`, `designopt.core.signal` |
| Classification metrics | `designopt.core.metrics` |
| Colors and figure handling | `designopt.core.plotting` |
| Logging and spreadsheet parsing | `designopt.core.io` |
| Point-based optimization and linear-quadratic coefficient extraction | `designopt.point` |
| Surrogate modeling and support vector machine (SVM) visualization | `designopt.surrogate` |
| Solution spaces, including batch analysis | `designopt.sso` |
| Product family design | `designopt.sso.family` |
| Box X-Ray engine and workbook parser | `designopt.sso.xray` |
| Box X-Ray interactive window | `designopt.xray` |
| Trusses | `designopt.truss` |

Matplotlib supplies the plotting primitives, including arrows.
Results retain the normalized solver data in typed records.

## Internal boundaries

The distributions follow domain boundaries:

- `designopt.core` owns shared protocols and foundations.
- `designopt.point`, `designopt.surrogate`, `designopt.sso`, and
  `designopt.truss` may depend on core but not on one another.
- No library module imports the X-Ray application.
- The application may use SSO and core, but not the unrelated point,
  surrogate, or truss modules.

These are executable rules in `pyproject.toml`, checked by import-linter in
the local static quality checks. Users can install one component or use the umbrella for
the complete family.

## Executable inputs and untrusted files

Optimization, sampling, mapping, and X-Ray evaluator callbacks run ordinary Python code with the permissions of the current process.
A callback is a supplied function that an operation calls.
The X-Ray option `--evaluator MODULE:ATTRIBUTE` imports and runs that module.
Use callbacks, evaluator modules, and saved model files only from sources that you trust.

The safe input contract covers data that the readers parse without running supplied code:
workbooks, comma-separated values (CSV) tables, and spreadsheet literals.
Pickle and joblib files can run code while they load. Loading them, arbitrary Python modules,
or untrusted model files is outside this contract.
The [core README](packages/designopt-core/README.md#records-files-and-plots) states the limits that the readers apply to untrusted files.
These limits do not sandbox code. A sandbox restricts the access of code to the computer.

## Development and releases

Run all quality assurance (QA) checks locally. The workspace uses no hosted continuous integration (CI) service.
From `PythonPort`, run both commands against the same source before review:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips
```

Each run keeps its reports in a new `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/` folder.
[CONTRIBUTING.md](CONTRIBUTING.md) explains component ownership, test rules, local checks, security checks, and the release process.

The library, the application, and the examples are licensed under MIT OR
Apache-2.0. Each component carries its own `LICENSE-MIT`, `LICENSE-APACHE`,
and `NOTICE` files. Consult the license files shipped with the component or
artifact you use.
