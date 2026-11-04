# DesignOpt Python workspace

This directory contains DesignOpt, a Python library for solution space optimization (SSO).
DesignOpt selects design variables that meet requirements.
**Point optimization** searches for one best design.
**Solution space optimization** searches for a region of acceptable designs.
Start with the [example navigation guide](examples/README.md) for guided tutorials,
mathematical examples, and physical applications.

The tests check each behavior against expectations that follow from the mathematics.

## Solve and check a design

An objective receives a sample-major array: one design per row and one variable per column.
It returns one scalar objective value per row.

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
Comparing the result with this known answer is a stronger check than checking termination alone.
For constrained problems, also evaluate the final physical residuals.
A budget-limited or infeasible outcome needs inspection before the design is used.

A stochastic search depends on random sampling.
An integer seed passed as `rng` makes the search reproducible:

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
A workspace manages related Python projects together.
`uv` installs and runs the selected dependency environment.
A distribution is an installable project.
Its import namespace is the prefix that loads its Python modules.
The umbrella `designopt` installs the whole family.
An extra is an optional dependency group that a user selects at install time.

| Distribution | Import namespace | Responsibility |
| --- | --- | --- |
| `designopt` | No code of its own | Umbrella installing the complete family and all extras |
| `designopt-core` | `designopt.core` | Shared input/result rules, numerics, geometry, plotting, and input and output (I/O) |
| `designopt-point` | `designopt.point` | Point optimization |
| `designopt-surrogate` | `designopt.surrogate` | Surrogate models and active learning |
| `designopt-sso` | `designopt.sso` | Solution spaces, product families, and reusable X-Ray engine |
| `designopt-truss` | `designopt.truss` | Truss analysis and models |
| `designopt-xray` | `designopt.xray` | Interactive X-Ray application and console command |

X-Ray is an interactive view of a box of designs.
Each panel projects sampled requirement results onto two design variables.

Each component owns its source, tests, metadata, README, changelog, wheel, and source archive.
A wheel is an installable Python distribution archive.
Components and the umbrella can have separate versions and releases.
The umbrella wheel contains metadata only.

`examples/` is a development member.
`tooling/` supports development and is not published as library modules.

## Installation and availability

Use a CPython version that the `requires-python` metadata of the selected distribution accepts.
CPython is the standard Python implementation.
Every distribution accepts Python 3.12 to 3.14.
This checkout defines the intended package names.
The release owner must verify publication and registry ownership.
A package index stores distributions for installation.
After the packages are published to your index, run:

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

To install the complete source family with pip before publication, pass all local projects together.
Pip does not resolve `uv` workspace sources.

```shell
python -m pip install . ./packages/designopt-core ./packages/designopt-point ./packages/designopt-surrogate ./packages/designopt-sso ./packages/designopt-truss ./apps/designopt-xray
```

For point optimization alone, pass `./packages/designopt-core` and `./packages/designopt-point` together.

Extras and requirements:

- Core offers the optional extras `io`, `colors`, and `all`.
- Point offers the optional extras `symbolic` and `all`.
  `symbolic` adds SymPy for exact symbolic coefficient extraction.
- The umbrella installs core and point with all of their extras, so it declares no extras of its own.
- Only the surrogate component requires scikit-learn.
- Every component that uses SciPy requires `scipy>=1.12,<2`.
- Every component and the X-Ray application require `matplotlib>=3.11,<4`.
  Older Matplotlib cannot draw a three-dimensional polygon collection, such as a surface, with `facecolor="none"`.

Read a version with `importlib.metadata.version("designopt-point")` or `version("designopt")`.
The namespace follows Python Enhancement Proposal (PEP) 420 and has no `designopt/__init__.py`.
Separate wheels can therefore contribute `designopt.*` packages without sharing source files.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based: the first index is 0.
- Stochastic entry points take one random-generator argument named `rng`.
  Their results can vary with random sampling.
  The argument is a `numpy.random.Generator`, a nonnegative integer seed, or `None`.
  `numpy.random.default_rng` converts it.
  A Generator is used directly.
  An integer seed creates a new seeded generator.
  `None` draws fresh operating-system entropy.
- Operators and strategy callbacks receive the generator of the running method.
  Examples are genetic-algorithm operators and candidate samplers.
  They also name it `rng`, but they require a Generator.
- Four defaults use a fixed seed instead of fresh entropy, so default fits and reported metrics are reproducible:
    - `designopt.surrogate.validation.cross_validate` has `rng=None`, and its fold partition then uses `CROSS_VALIDATION_PARTITION_SEED`.
    - `designopt.surrogate.classification.train_svm_classifier` has `rng=None`, and its hyperparameter search then uses
      `SVM_HYPERPARAMETER_SEED`.
    - `CascadeForwardSurrogate.rng` and `GaussianProcessSurrogate.rng` default to the seed 0.
- The Monte Carlo `estimate_measure` of planar and corner SSO regions takes an integer `seed` instead.
  The sample count and the seed also identify its cached estimate.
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

Terms of the result contract:

- A mapping returns responses.
- An evaluator compares those responses with requirements.
- Result records keep contextual `metadata` fields.
  Nested payloads use descriptive names such as `response_metadata` and `evaluation_metadata`.
- A good design meets all performance requirements.
- A physically feasible design meets all physical feasibility requirements.
- A valid design is good and physically feasible.
- A model rejection, represented by `+inf`, means that the model gave no usable response.
- A projection legend says "Good design" when no physical feasibility requirement exists.
  Otherwise, it says "Valid design" for the accepted category.

SSO keeps the count of requested designs.
Optional evaluation metadata keeps composite evaluation costs.
These include compensation evaluation counts and multifidelity uncertainty flags.
Pass `save_evaluation_metadata=True` when later inspection needs these per-design records.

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
Results keep the normalized solver data in typed records.

## Internal boundaries

The distributions follow domain boundaries:

- `designopt.core` owns shared protocols and foundations.
- `designopt.point`, `designopt.surrogate`, `designopt.sso`, and
  `designopt.truss` may depend on core but not on one another.
- No library module imports the X-Ray application.
- The application may use SSO and core, but not the unrelated point,
  surrogate, or truss modules.

These rules are executable contracts in `pyproject.toml`.
The local static quality checks verify them with import-linter.
Users can install one component or use the umbrella for the complete family.

## Executable inputs and untrusted files

Optimization, sampling, mapping, and X-Ray evaluator callbacks run ordinary Python code.
They have the permissions of the current process.
A callback is a supplied function that an operation calls.
The X-Ray option `--evaluator MODULE:ATTRIBUTE` imports and runs that module.
Use callbacks, evaluator modules, and saved model files only from sources that you trust.

The safe input contract covers data that the readers parse without running supplied code.
This data is workbooks, comma-separated values (CSV) tables, and spreadsheet literals.
Pickle and joblib files can run code while they load.
Loading them, arbitrary Python modules, or untrusted model files is outside this contract.
The [core README](packages/designopt-core/README.md#records-files-and-plots) states the limits that the readers apply to untrusted files.
These limits do not sandbox code.
A sandbox restricts the access of code to the computer.

## Development and releases

The workspace runs all quality assurance (QA) checks locally.
It uses no hosted continuous integration (CI) service.
Before review, run both commands from `PythonPort` against the same source:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips
```

Each run keeps its reports in a new `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/` folder.
[CONTRIBUTING.md](CONTRIBUTING.md) explains component ownership, test rules, local checks, security checks, and the release process.

The library, the application, and the examples are licensed under MIT OR Apache-2.0.
Each component carries its own `LICENSE-MIT`, `LICENSE-APACHE`, and `NOTICE` files.
Consult the license files shipped with the component or artifact that you use.
