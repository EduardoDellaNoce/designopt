# DesignOpt Python workspace

Start with the [example navigation guide](examples/README.md) for guided tutorials,
mathematical examples, and physical applications, or try the
[complete solve-and-check example](docs/index.md#solve-and-check-a-design).


This directory contains DesignOpt, a Python library for solution space optimization (SSO).
The implementation uses Python conventions and sample-major arrays: one design per row and one variable per column.
Release qualification completes the required local checks.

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

Each component owns its source, tests, metadata, changelog, wheel, and source archive.
A wheel is an installable Python distribution archive.
Components and the umbrella can have separate versions and releases.
Import-linter checks their dependency boundaries: the rules stating which modules may import other modules.

`examples/` is a development member. `docs/` is workspace
tooling and is not published.

## Installation and availability

CPython, the standard Python implementation, at version 3.12, 3.13, or 3.14 is required. This checkout defines the intended
package names; publication and registry ownership must be verified by the
release owner. A registry or package index stores distributions for installation.
After the packages have been published to your index:

```shell
python -m pip install designopt        # all components, X-Ray, workbook and color extras
python -m pip install designopt-point  # point optimization and its dependencies only
```

For source development, run from `PythonPort`:

```shell
uv sync --locked --all-packages --group dev --group docs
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
`all` extras. The umbrella includes all of them by default; its existing
`designopt[io]`, `designopt[colors]`, and `designopt[all]` spellings remain valid.
Only the surrogate component requires scikit-learn.

Read each version with `importlib.metadata.version("designopt-point")` or `version("designopt")`.
Existing imports remain valid.
The namespace follows Python Enhancement Proposal (PEP) 420 and has no `designopt/__init__.py`.
This lets separate wheels contribute `designopt.*` packages without sharing source files.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based: the first index is 0.
- Stochastic APIs, whose results can vary with random sampling, accept an explicit `numpy.random.Generator`. Where the
  argument is optional, omitting it draws a fresh unseeded generator; the only
  documented exception is
  `designopt.surrogate.validation.cross_validate`, whose fold partition falls
  back to `CROSS_VALIDATION_PARTITION_SEED` so reported metrics are reproducible.
- Shared array aliases (`FloatArray`, `BoolArray`, `IntArray`) and coercion
  helpers live in `designopt.core.arrays`; integer arrays use `numpy.int64`.
  An alias gives an array type a reusable name. Coercion converts accepted inputs to the required array type.
- Public APIs use typed dataclasses and protocols.
  A dataclass stores named settings or result fields.
  A protocol specifies required methods and attributes without requiring inheritance from one class.
  This interface-based compatibility is structural typing.
- Missing or unprocessed data remains `None`; it is not converted to zero.
- Names follow Python conventions. `designopt.point.solve` dispatch selects and calls
  a solver by name; see [docs/point-optimization.md](docs/point-optimization.md).

The [standalone contracts](docs/contracts.md) define input and result rules.
They cover response-column validation, inactive requirements, predictor counts, work limits, retained-data limits, and partial completion.
The [destination register](docs/project-destinations.md) records public destinations that the owner must still select.

For example:

```python
from designopt.core.geometry import Box
from designopt.point import Bounds, OptimizationProblem, solve
from designopt.sso import BoxSsoOptions, optimize_box
```

## Internal boundaries

The distributions follow domain boundaries:

- `designopt.core` owns shared protocols and foundations.
- `designopt.point`, `designopt.surrogate`, `designopt.sso`, and
  `designopt.truss` may depend on core but not on one another.
- No library module imports the X-Ray application.
- The application may use SSO and core, but not the unrelated point,
  surrogate, or truss modules.

These are executable rules in `pyproject.toml`, checked by import-linter and by
the local lint stage. Users can install one component or use the umbrella for
the complete family.

## Local verification

The Python workspace performs continuous integration (CI) equivalent checks with local verification scripts.
Prepare the locked environment once:

```shell
uv sync --locked --all-packages --group dev --group docs
```

Run all tests or a focused component suite:

```shell
uv run python run_all_tests.py
uv run python run_all_tests.py packages/designopt-core/tests
```

Create the local equivalents of hosted test artifacts with:

```shell
uv run python run_local_quality_checks.py
```

This enforces the configured combined and branch-coverage floors, or minimum required coverage levels.
Coverage records which lines and decision branches tests execute.
JUnit reports store test outcomes. Extensible Markup Language (XML) and Hypertext Markup Language (HTML) store machine-readable and browser-readable coverage reports.
The generated reports go below `artifacts/`.

Before a release or important handoff, run:

```shell
uv run --locked --all-packages --group dev --group docs python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-candidate-01 --fail-on-skips
```

The composed gate, the complete required check set, first checks release metadata.
The lockfile records exact package versions. The active environment is the interpreter and packages used by the run.
It then runs `uv sync --locked --check --active`.
This command must confirm that the lockfile and active environment match the complete workspace, including the `dev` and `docs` groups.
If the check fails, qualification stops.

The gate runs Ruff, strict mypy, dependency contracts, Python application programming interface (API) policy, repository policy, and documentation checks.
Ruff checks source style and common coding errors. Mypy checks declared Python types.
Dependency contracts specify allowed imports. Bandit checks source for selected security patterns.
It also checks source policy, Bandit results, exact hashed dependencies, isolated installations, and release-tool coverage floors.
Further stages test supported CPython versions, dependency-range edges, paired-size performance, installed behavior, tests, and library coverage.
Wheel and source distribution (sdist) contents are checked recursively against archives built from a clean Git export.
Each stage has a timeout, start and end timestamps, declared outputs, safe environment fields, and a retained log.

The gate retains release-tool coverage XML, performance JSON and HTML, tested archives, and their Secure Hash Algorithm 256-bit (SHA-256) hashes.
It also retains a CycloneDX software bill of materials (SBOM), a structured dependency inventory.
Unsigned provenance records the source, inputs, and steps behind the outputs without a digital signature.
The records follow the in-toto statement format and Supply-chain Levels for Software Artifacts (SLSA) conventions.
All retained evidence stays below the selected artifact root.
Required logs and outputs must be new or changed since the run began.
Their paths are bound to the retained SHA-256 inventory.
Runs with a dirty tree, `--skip-stage`, or focused test paths produce diagnostic reports only.
A dirty tree has uncommitted changes. Diagnostic reports describe limited checks without establishing release qualification.
They cannot qualify a release.
Independent review and attestation remain required.
An attestation records review and publication approval tied to the exact source, packages, and evidence files.
Choose a fresh unused bundle for every run. Verification and attestation must
receive its exact report path:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-candidate-01/pre-release-report.json
```

Execution storage is separate from the retained evidence bundle. Each gate owns
a fresh temporary directory for Nox environments, native-library installations,
build files, test files, and plotting caches, then removes it on success, failure,
or cancellation. The stage commands and safe environment fields record those
paths. The default parent is the system temporary directory; use
`--environment-root <short-parent>` to select another local scratch parent.
On Windows, the allocated execution root is limited to 100 characters.
This leaves path space for the current dependency wheels' native libraries.
If the path check fails, choose a shorter parent.
Long report paths do not lengthen native-library paths.
Cleanup preserves existing sibling scratch directories and retained reports.

Each version 4 performance probe compares two work sizes.
It records deterministic operation counts, scaling, and an independent reference or invariant with a numeric tolerance.
Deterministic counts repeat for the same inputs. An invariant is a property that every valid result must satisfy.
It also records an output SHA-256 checksum, traced peak memory, and wall time checked against the permitted limits.
Streaming retention measures the change in traced bytes after generator disposal.
Traced bytes come from Python's memory tracker. Wall time is elapsed real time.
Missing evidence or failed correctness checks make the performance stage return a nonzero status.
Excessive scaling, memory, retention, or wall time also fails the stage and prevents release qualification.
Individual Nox sessions, named check groups, remain available, including `isolated`, `package`,
`lint`, `types`, `security`, and `docs`. Run `uv run nox -s security` for the
source-policy, static-analysis, and dependency-advisory checks alone. A clean
advisory scan is time-bounded evidence from the databases available when it
runs, not a claim that the dependency graph is vulnerability-free.

## Compatibility evidence

Package metadata accepts CPython `>=3.12,<3.15`, NumPy `>=1.26,<3`,
Matplotlib `>=3.8,<4`, and scikit-learn `>=1.4,<2` for surrogate models.
SciPy ranges are component-specific: use the owning `pyproject.toml` as the
source of truth, including the point solver's callback requirement. Optional
core extras require OpenPyXL `>=3.1,<4`, defusedxml `>=0.7.1,<1`, and
cmocean `>=4.0.3,<5`. These ranges are compatibility declarations,
not evidence that every combination has been exercised.

The required pre-release matrix runs library and X-Ray behavior in locked Nox
environments on CPython 3.12, 3.13, and 3.14. Python 3.15 and newer are not
supported until metadata and that executed matrix are deliberately extended.
The latest recorded complete audit ran on Windows 10 with CPython 3.13.5; the
new matrix report is the release evidence for the other claimed minors.
Windows is the currently qualified operating system (OS).
Linux and macOS may work, but remain unclaimed until separate complete reports are retained. The gate also
runs representative behavior with lowest direct dependency resolution on
Python 3.12 and highest compatible resolution on Python 3.14. Those two edge
lanes plus the locked matrix are the claimed dependency evidence; they do not
prove every intermediate transitive combination, including dependencies required by other dependencies.

## Versions and releases

Every component, the X-Ray application, and the metadata-only umbrella has an
independent version, changelog, wheel, and source archive. Release a changed
component; release consumers or the umbrella when their implementation or
compatible dependency selection changes. Prepare an owning component locally:

```shell
uv run python prepare_release.py designopt-point 0.1.1.dev0 --dry-run
uv run python prepare_release.py designopt-point 0.1.1.dev0
```

Use `designopt-xray` instead when preparing the app. The helper updates only
the selected distribution's version and release notes and updates
`CITATION.cff` for a `designopt` release. It rejects downgrades, validates a
candidate lock in an isolated copy before replacing checkout files, requires clean source
for real final-release preparation, and atomically installs the prevalidated
metadata and `uv.lock`. It never builds, tags, pushes, or publishes.

This point-version increase remains within the umbrella's `>=0.1.0.dev0,<0.2` selection.
A release at `0.2` or above also requires updating and qualifying every affected
consumer range, including the umbrella, before preparing its lock and artifacts.
For first-run issues, see the [setup and workflow troubleshooting guide](docs/examples/tutorials.md#if-the-first-run-fails).

After qualification from clean source, `publish_qualified_artifacts.py` verifies the report and declared stage outputs.
It also checks output freshness, the SBOM, provenance, stage evidence, and retained hashes.
By default, it performs verification only.
Publication requires `--publish` and a structured attestation bound to the exact release bytes.
The attestation requires an independent reviewer and a separate publication owner.
The tool uploads the qualified bytes directly without rebuilding them.

See [the architecture guide](docs/architecture.md) and
[the distribution and release guide](docs/releasing.md) for details.

The library, the application, and the examples are licensed under MIT OR
Apache-2.0. Each component carries its own `LICENSE-MIT`, `LICENSE-APACHE`,
and `NOTICE` files. Consult the license files shipped with the component or
artifact you use.
