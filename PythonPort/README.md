# DesignOpt Python workspace

Start with the [example navigation guide](examples/README.md) for guided tutorials,
mathematical examples, and physical applications, or try the
[complete solve-and-check example](docs/index.md#solve-and-check-a-design).


This directory contains DesignOpt, a Python library for solution space optimization (SSO).
The implementation uses Python conventions and sample-major arrays: one design per row and one variable per column.
Release qualification completes the required local checks.
The tests check each behavior with independently justified expectations.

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

`examples/` is a development member.
`tooling/` and `docs/` support development and are not published as library modules.

## Installation and availability

Use a CPython version accepted by the selected distribution's `requires-python` metadata.
CPython is the standard Python implementation. This checkout defines the intended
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

Run all quality assurance (QA) checks locally.
The workspace uses no hosted continuous integration (CI) service.
Prepare the locked environment from `PythonPort`:

```shell
uv sync --locked --all-packages --group dev --group docs
```

Run all behavior tests or a focused component suite:

```shell
uv run python run_all_tests.py
uv run python run_all_tests.py packages/designopt-core/tests
```

The runner discovers tests and checks observable results, errors, and cleanup.
Use analytic solutions, physical expectations, manual calculations, or meaningful invariants for expected values.
Apply numerical tolerances appropriate to the arithmetic.

Before review, run both commands from `PythonPort` against the same source:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips --junit-file artifacts/test-results.xml
```

`run_local_quality_checks.py` runs static checks only. It never calls the behavior test runner.
It runs Ruff, mypy, import-linter, calculated architecture, and repository static checks.
Run static checks first for earlier source diagnostics. Both commands must pass before review.
`--fail-on-skips` rejects missing test prerequisites, including skips during test collection.
The ordinary suite excludes tests marked `slow`; dedicated integration lanes select those scenarios explicitly.
Focused paths establish behavior only for the selected tests.
Ruff checks source style and common coding errors.
Mypy checks declared types; import-linter checks dependency direction contracts.
`tooling/architecture.py` calculates the source graph and rejects cycles.
Routine checks accept uncommitted work.
All three runners and their default tests require neither Git nor Git repository metadata.
They inspect current files directly. Explicit source rules exclude generated output, caches, and environments.
The [filesystem source policy](tooling/repository.py) defines those rules and preserves owned source and test resources.
Candidate file inventories and hashes identify the actual source and archives tested.
Reports stay below ignored `artifacts` folders.
The static report states `scope=static-quality` and `behavior_tests_run=false`.
A static pass establishes no behavior test result. Inspect the separate test outcomes too.
There are no coverage pass/fail rules, central warning counts, or tracked verification totals.

Optional `run_all_tests.py --coverage` measures executed statements and decision paths.
`--coverage-html` and `--coverage-xml` select additional report formats.
These measurements help investigate untested behavior and do not determine qualification.
JUnit XML stores machine-readable test outcomes.
Use `--junit-file PATH` to select its destination.

Build and check a candidate package with:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-candidate-01
```

The default pre-release run snapshots current source, including uncommitted changes.
Package and support lanes use the same private snapshot.
The tested lock is retained at `qualification-inputs/uv.lock` inside the artifact folder.
It checks isolated installations, packaged resources, and a short smoke test of public functions.
It does not repeat the complete ordinary behavior suite or static quality checks.
A wheel is an installable archive; a source distribution (sdist) contains buildable source.
The report retains candidate archives, checksums, stage results, and logs.
Automatic inventories bind the evidence to the candidate actually tested.
Choose a new artifact folder for each retained candidate.

Before publication, require both ordinary tests and static checks to pass, then add the applicable release support lanes:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-release-01 --release-support
```

`--release-support` adds security, documentation, selected Python versions, and dependency-range checks.
Publication requires support-qualified evidence for the tested candidate and separate approval.
A focused or skipped-stage run remains diagnostic.
The [release guide](docs/releasing.md) explains candidate verification and publication approval.

Nox provides dedicated local sessions: `tests`, `lint`, `types`, `base_install`, `isolated`, `package`, and `examples`.
Support sessions include `matrix`, `dependencies-minimum`, `dependencies-latest`, `security`, and `docs`.
Plain `uv run nox` selects the static-only `quality` session. Run `tests` separately for behavior checks.

Component tests check numerical results and explicit evaluation, term-count, and storage limits.
These limits bound requested work independently of machine speed.
Test and check durations remain available for diagnostics.
Qualification has no elapsed-time threshold or calibration baseline.

Pre-release execution files use a fresh temporary tree.
Use `--environment-root <short-parent>` to select another scratch parent when needed.
The runner removes its tree after success, failure, or cancellation.
Reports and tested packages remain under `--artifact-root`.

## Compatibility evidence

Each owning `pyproject.toml` declares its Python and dependency ranges.
Independent distributions can declare different Python ranges.
The workspace lock records one exact development dependency selection.
Metadata is authoritative; repeated prose does not synchronize these ranges.

Dedicated runtime sessions check selected declared CPython versions.
The minimum and latest dependency sessions check representative behavior at selected range edges.
Run the applicable installation and runtime lanes when making release support claims.
Reports identify the actual interpreter, operating system, and dependency versions tested.
These checks do not prove every intermediate transitive dependency combination.
A transitive dependency is required by another dependency.

## Versions and releases

Every component, the X-Ray application, and the metadata-only umbrella has an
independent version, changelog, wheel, and source archive. Release a changed
component; release consumers or the umbrella when their implementation or
compatible dependency selection changes. Prepare an owning component locally:

```shell
uv run python prepare_release.py designopt-point 0.1.1.dev0 --dry-run
uv run python prepare_release.py designopt-point 0.1.1.dev0
```

Use `designopt-xray` instead when preparing the app.
The helper updates the selected distribution's authoritative version and release notes.
It rejects downgrades and validates a candidate lock before replacing checkout files.
Preparation accepts current uncommitted source.
It snapshots consulted metadata and lock bytes before candidate generation.
If those inputs change during candidate work, it rejects the stale plan and preserves concurrent edits.
Handled replacement failures restore the prior metadata and lock bytes.
Candidate packaging generates the citation version from project metadata.
Preparation does not build, tag, push, or publish.

This point-version increase remains within the umbrella's `>=0.1.0.dev0,<0.2` selection.
A release at `0.2` or above also requires updating and qualifying every affected
consumer range, including the umbrella, before preparing its lock and artifacts.
For first-run issues, see the [setup and workflow troubleshooting guide](docs/examples/tutorials.md#if-the-first-run-fails).

After candidate checks, `publish_qualified_artifacts.py` verifies the report and tested stage outputs.
It also checks output freshness, the software bill of materials (SBOM), provenance, stage evidence, and retained hashes.
The SBOM inventories resolved dependencies. Provenance records source, inputs, and build steps.
By default, it performs verification only.
Publication requires `--publish`, successful `--release-support` evidence, and an attestation bound to the exact release bytes.
The attestation requires an independent reviewer and a separate publication owner.
The tool verifies fresh private copies of the approved archives and uploads only those copies.
It does not rebuild them.

See [the architecture guide](docs/architecture.md) and
[the distribution and release guide](docs/releasing.md) for details.

The library, the application, and the examples are licensed under MIT OR
Apache-2.0. Each component carries its own `LICENSE-MIT`, `LICENSE-APACHE`,
and `NOTICE` files. Consult the license files shipped with the component or
artifact you use.
