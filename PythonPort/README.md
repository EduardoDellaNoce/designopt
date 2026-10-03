# DesignOpt Python workspace

Start with the [example navigation guide](examples/README.md) for guided tutorials,
mathematical examples, and physical applications, or try the
[complete solve-and-check example](docs/index.md#solve-and-check-a-design).


This directory holds the idiomatic, sample-major Python implementation of
DesignOpt: one design per row and one variable per column.

The repository is a `uv` workspace with independently installable distributions:

| Distribution | Import namespace | Responsibility |
| --- | --- | --- |
| `designopt` | No code of its own | Umbrella installing the complete family and all extras |
| `designopt-core` | `designopt.core` | Shared contracts, numerics, geometry, plotting, and I/O |
| `designopt-point` | `designopt.point` | Point optimization |
| `designopt-surrogate` | `designopt.surrogate` | Surrogate models and active learning |
| `designopt-sso` | `designopt.sso` | Solution spaces, product families, and reusable X-Ray engine |
| `designopt-truss` | `designopt.truss` | Truss analysis and models |
| `designopt-xray` | `designopt.xray` | Interactive X-Ray application and console command |

Each component owns its source, tests, metadata, changelog, wheel, and source
archive. Components and the umbrella can be versioned and published separately.
Import-linter enforces their dependency boundaries.

`examples/` is a development member. `docs/` is workspace
tooling and is not published.

## Installation and availability

CPython 3.12, 3.13, or 3.14 is required. This checkout defines the intended
package names; publication and registry ownership must be verified by the
release owner. After the packages have been published to your index:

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

Read versions independently with `importlib.metadata.version("designopt-point")`
or `version("designopt")`. Existing imports stay unchanged. There is no
`designopt/__init__.py`: the PEP 420 namespace lets separately installed wheels
contribute their own `designopt.*` packages without sharing source files.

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

The [standalone contracts](docs/contracts.md) define channel validation,
inactive requirements, predictor counts, work/retention budgets, partial
completion, and qualification. Public destinations remain owner TODOs in
the [destination register](docs/project-destinations.md).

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

The Python workspace uses local verification scripts rather than hosted CI.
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

This enforces the configured combined and branch-coverage floors and writes
JUnit, XML coverage, and HTML coverage artifacts below `artifacts/`.

Before a release or important handoff, run:

```shell
uv run --locked --all-packages --group dev --group docs python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-candidate-01 --fail-on-skips
```

The composed gate checks release metadata, then fails closed unless
`uv sync --locked --check --active` confirms that the current lockfile and the
active interpreter environment match the complete workspace plus the `dev` and
`docs` groups. Ruff, strict mypy,
internal dependency contracts, Python-only API/repository policy, documentation,
the repository source
policy, Bandit, strict locked-and-hashed dependency auditing, isolated
installs, a focused release-tool coverage ratchet, the CPython/dependency-edge
matrices, fail-closed paired-size performance checks, exact recursively validated wheel/sdist
contents built from a clean Git export, installed behavior, tests, and library
coverage. Stages have explicit timeouts, start/end timestamps, declared
outputs, safe environment fields, and retained logs. The gate retains release
tool coverage XML, performance JSON/HTML, the tested
archives and their SHA-256 hashes, a CycloneDX SBOM, and unsigned in-toto/SLSA-style
provenance below the selected artifact root. Required logs and outputs must be new
or changed since the run began, and their fresh paths are bound to the retained
SHA-256 inventory. A dirty tree, a run using
`--skip-stage`, or focused test paths is explicitly diagnostic and can never
produce a release-qualified report. Independent review/attestation remains
required.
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
Windows limits the allocated execution root to 100 characters to reserve native
loader headroom for the current dependency wheels. Choose a shorter parent when
the guard fails. Deep report paths do not lengthen the native-library paths;
existing scratch siblings and retained reports remain intact.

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
Windows is the currently qualified OS policy. Linux and macOS may work, but
remain unclaimed until separate complete reports are retained. The gate also
runs representative behavior with lowest direct dependency resolution on
Python 3.12 and highest compatible resolution on Python 3.14. Those two edge
lanes plus the locked matrix are the claimed dependency evidence; they do not
prove every intermediate transitive combination.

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
candidate lock in an isolated copy before committing, requires clean source
for real final-release preparation, and atomically installs the prevalidated
metadata and `uv.lock`. It never builds, tags, pushes, or publishes.

This point bump remains within the umbrella's `>=0.1.0.dev0,<0.2` selection.
A release at `0.2` or above also requires updating and qualifying every affected
consumer range, including the umbrella, before preparing its lock and artifacts.
For first-run issues, see the [setup and workflow troubleshooting guide](docs/examples/tutorials.md#if-the-first-run-fails).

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
