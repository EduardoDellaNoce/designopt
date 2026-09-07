# DesignOpt Python workspace

Start with the [complete solve-and-check example](docs/index.md#solve-and-check-a-design).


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

## Installation and availability

CPython 3.12, 3.13, or 3.14 is required. The `designopt` and `designopt-xray`
distribution names did not resolve on PyPI when these instructions were last
verified on 2026-08-23. Until a release owner records and verifies a public
release, install from a trusted source checkout rather than using a name-only
`pip install` command.

From `PythonPort`, install the reusable library into the active environment:

```shell
python -m pip install .
python -m pip install ".[io]"       # Excel workbooks: OpenPyXL + hardened XML parsing
python -m pip install ".[colors]"   # cmocean palettes
python -m pip install ".[all]"      # every supported optional dependency
```

scikit-learn is a required library dependency; it is not an extra. To add the
interactive application from the same checkout after installing the library:

```shell
python -m pip install ./apps/designopt-xray
```

The app declares `designopt[io]>=0.1.0.dev0,<0.2`. Installing both local
projects in one environment therefore supplies the library and workbook
support without resolving an unrelated registry project. Install the complete
locked development workspace with:

```shell
uv sync --locked --all-packages --group dev --group docs
```

The name passed to `pip` is a distribution name; the name in an `import`
statement is a Python package name. Distribution names conventionally use
hyphens, while Python imports use identifiers and dots. Thus users install
`designopt-xray` but run `import designopt.xray`.

Read an installed distribution version from packaging metadata, not from a
source-tree `__version__` assumption:

```python
from importlib.metadata import version

library_version = version("designopt")
app_version = version("designopt-xray")
```

There is deliberately no `designopt/__init__.py`. The top level is a PEP 420
namespace so the separately installed X-Ray wheel can add `designopt.xray`
beside the modules supplied by the library wheel.

## Python API conventions

- Design collections have shape `(n_samples, n_dimensions)`.
- Python indices are zero-based.
- Stochastic APIs accept an explicit `numpy.random.Generator`. Where the
  argument is optional, omitting it draws a fresh unseeded generator; the only
  documented exception is
  `designopt.surrogate.validation.cross_validate`, whose fold partition falls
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
uv run --locked --all-packages --group dev --group docs python run_pre_release_checks.py
```

The composed gate checks release metadata, then fails closed unless
`uv sync --locked --check --active` confirms that the current lockfile and the
active interpreter environment match the complete workspace plus the `dev` and
`docs` groups. Ruff, strict mypy,
internal dependency contracts, documentation,
the repository source
policy, Bandit, strict locked-and-hashed dependency auditing, isolated
installs, a focused release-tool coverage ratchet, the CPython/dependency-edge
matrices, fail-closed paired-size performance checks, exact recursively validated wheel/sdist
contents built from a clean Git export, installed behavior, tests, and library
coverage. Stages have explicit timeouts, start/end timestamps, declared
outputs, safe environment fields, and retained logs. The gate retains release
tool coverage XML, performance JSON/HTML, the tested
archives and their SHA-256 hashes, a CycloneDX SBOM, and unsigned in-toto/SLSA-style
provenance below `artifacts/pre-release`. Required logs and outputs must be new
or changed since the run began, and their fresh paths are bound to the retained
SHA-256 inventory. A dirty tree, a run using
`--skip-stage`, or focused test paths is explicitly diagnostic and can never
produce a release-qualified report. Independent review/attestation remains
required.

The performance evidence is not a fixed-size timing smoke test. Each v4 probe
records paired work sizes and deterministic operation counts, scaling, an
independent reference or invariant with a numeric tolerance, an output SHA-256
checksum, traced peak memory, and qualified wall time. Streaming retention is a
measured traced-byte delta after generator disposal. A missing evidence field,
failed correctness check, excessive scaling, memory, retention, or wall time
makes the performance stage nonzero and prevents release qualification.
Individual Nox sessions remain available, including `isolated`, `package`,
`lint`, `types`, `security`, and `docs`. Run `uv run nox -s security` for the
source-policy, static-analysis, and dependency-advisory checks alone. A clean
advisory scan is time-bounded evidence from the databases available when it
runs, not a claim that the dependency graph is vulnerability-free.

## Compatibility evidence

Package metadata accepts exactly CPython 3.12 through 3.14, NumPy 1.26 through 2.x,
SciPy 1.11.4 through 1.x, Matplotlib 3.8 through 3.x, and scikit-learn 1.4
through 1.x. The optional ranges are OpenPyXL 3.1 through 3.x, defusedxml 0.7
through 0.x, and cmocean 4.x. These ranges are compatibility declarations,
not evidence that every combination has been exercised.

The required pre-release matrix runs library and X-Ray behavior in locked Nox
environments on CPython 3.12, 3.13, and 3.14. Python 3.15 and newer are not
supported until metadata and that executed matrix are deliberately extended.
The latest recorded complete audit ran on Windows 10 with CPython 3.13.5; the
new matrix report is the release evidence for the other claimed minors.
Windows is the currently qualified OS policy. Linux and macOS may work, but
remain unclaimed until separate complete reports are retained. The gate also
runs representative behavior with lowest direct dependency resolution on
Python 3.12 and highest compatible resolution on Python 3.14. Those two edge
lanes plus the locked matrix are the claimed dependency evidence; they do not
prove every intermediate transitive combination.

## Versions and releases

All five reusable library modules share the `designopt` version because they
ship in the same artifact. `designopt-xray` has an independent version because
it is a separate distribution. Prepare metadata locally with:

```shell
uv run python prepare_release.py designopt 0.2.0.dev0 --dry-run
uv run python prepare_release.py designopt 0.2.0.dev0
```

Use `designopt-xray` instead when preparing the app. The helper updates only
the selected distribution's version and release notes and updates
`CITATION.cff` for a `designopt` release. It rejects downgrades, validates a
candidate lock in an isolated copy before committing, requires clean source
for real final-release preparation, and atomically installs the prevalidated
metadata and `uv.lock`. It never builds, tags, pushes, or publishes.

After a clean-source qualification, `publish_qualified_artifacts.py` verifies
the report, exact stage-output contract, freshness binding, SBOM, provenance,
stage evidence, and exact retained hashes without
publishing by default. Publication requires an exact-release-bound structured
attestation from an independent reviewer and a distinct publication owner,
plus explicit `--publish`. The tool uploads the qualified bytes directly and
never rebuilds them.

See [the architecture guide](docs/architecture.md) and
[the distribution and release guide](docs/releasing.md) for details.

The library, the application, and the examples are licensed under MIT OR
Apache-2.0. Each component carries its own `LICENSE-MIT`, `LICENSE-APACHE`,
and `NOTICE` files. Consult the license files shipped with the component or
artifact you use.
