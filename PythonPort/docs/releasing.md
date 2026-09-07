# Distribution and releases

## The two release projects

Repository paths, distribution names, and import packages are separate naming
layers:

| Repository path | Distribution name | Python imports |
| --- | --- | --- |
| repository root (`PythonPort/`) | `designopt` | `designopt.core`, `.point`, `.surrogate`, `.sso`, `.truss` |
| `apps/designopt-xray/` | `designopt-xray` | `designopt.xray` |

One Git repository may contain several distributions. In this repository the
reusable modules intentionally form one library distribution. Building
`designopt` creates one wheel containing all five modules, with one version and
one dependency declaration. The modules are architectural boundaries, not
separately installable PyPI projects.

The app is separate because it has an executable entry point and may evolve on
a different schedule. Its distribution name uses a conventional hyphen, while
its valid Python import uses a dot. `pip` does not perform that spelling
conversion automatically; the relationship is explicitly defined by the app's
source layout and `pyproject.toml`.

## Installation and registry status

The library declares NumPy, SciPy, Matplotlib, and scikit-learn as normal
runtime dependencies. Optional dependencies are grouped as extras:

- `designopt[io]` adds OpenPyXL and hardened XML parsing for Excel workbooks.
- `designopt[colors]` adds cmocean palettes.
- `designopt[all]` adds both optional feature groups.

The `designopt` and `designopt-xray` names did not resolve from PyPI when this
documentation was verified on 2026-08-23. The metadata defines intended
distribution names; it does not prove registry ownership or availability.
Until an owner records a successful public release and verifies the retained
hashes from a clean environment, use a trusted source checkout. From
`PythonPort`:

```shell
python -m pip install ".[all]"
python -m pip install ./apps/designopt-xray
```

After registry publication is independently verified, `pip install designopt`,
`pip install "designopt[all]"`, and `pip install designopt-xray` will be the
normal registry commands. Do not present those commands as currently available
before that verification is recorded.

Dependency ranges in published metadata describe versions that should work for
users. They are deliberately broader than the exact development environment.
scikit-learn is one of the four required runtime dependencies, not an optional
backend. Its imports remain local to the features that use it to keep import
costs and module boundaries narrow; a missing scikit-learn installation is a
broken base installation, not a supported reduced-capability configuration.

## Declared and qualified environments

The current compatibility declaration and evidence are deliberately separate:

| Area | Declared by metadata | Current complete qualification evidence |
| --- | --- | --- |
| Python | CPython `>=3.12,<3.15` | Required locked library + X-Ray Nox matrix on 3.12, 3.13, and 3.14 |
| Operating system | Windows qualification policy; no platform classifier | Windows only; Linux and macOS are not claimed |
| Runtime dependencies | NumPy `>=1.26,<3`; SciPy `>=1.11.4,<2`; Matplotlib `>=3.8,<4`; scikit-learn `>=1.4,<2` | locked matrix plus lowest-direct resolution on 3.12 and highest-compatible resolution on 3.14 |
| `io` extra | OpenPyXL `>=3.1,<4`; defusedxml `>=0.7.1,<1` | same locked/minimum/latest edge lanes |
| `colors` extra | cmocean `>=4,<5` | same locked/minimum/latest edge lanes |

The pre-release report is qualified only when all three CPython sessions pass;
3.15+ is unsupported until both metadata and the executed matrix change.
The dependency-edge sessions run representative core, surrogate, SSO, and app
behavior; they do not prove every intermediate transitive combination. A
different OS or any additional dependency policy requires a separate
fail-closed report and explicit policy update.

## Coverage policy

`pyproject.toml` is the source of truth. The current complete-suite gate
requires 78% combined line-plus-branch coverage and a separate 65% branch-only
floor. Risk-module line ratchets additionally require:

- 45% for `src/designopt/core/validation.py`;
- 55% for `src/designopt/core/functions.py`;
- 85% for `src/designopt/core/arrays.py`;
- 70% for `src/designopt/core/geometry/convex_hull.py`;
- 75% for `src/designopt/core/io/run_archive.py`;
- 70% for `src/designopt/core/io/workbooks.py`;
- 70% for `src/designopt/core/resources.py`;
- 65% for `src/designopt/core/plotting/colors.py`;
- 65% for `src/designopt/point/plotting/animation.py`;
- 75% for `src/designopt/sso/_xray_domain.py`;
- 80% for `src/designopt/sso/_xray_export.py`;
- 85% for `src/designopt/sso/_xray_runtime.py`;
- 75% for `src/designopt/sso/_xray_types.py`;
- 78% for `src/designopt/surrogate/gaussian_process.py`;
- 68% for `src/designopt/surrogate/nonlinear_models.py`; and
- 80% for `apps/designopt-xray/src/designopt/xray/_jobs.py`.

`run_all_tests.py --coverage` reads these values directly and fails if a named
module disappears from the report. The prose is guarded by a consistency test
so a policy change cannot leave this page with old numbers.

Root release tools are intentionally outside coverage.py's library-only
`source = ["designopt"]` setting. The required `nox -s release_tools` lane runs
their focused failure, tamper, and evidence tests with branch measurement and a
separately configured 63% combined floor. This independent ratchet prevents
release tooling from hiding behind the library aggregate. Its XML
report is retained as `release-tools-coverage.xml` during qualification.

## `pyproject.toml` and `uv.lock`

`pyproject.toml` is authored and reviewed by maintainers. For a distribution it
declares such things as:

- the globally registered distribution name;
- its current version and supported Python versions;
- required and optional dependencies;
- its build backend and which source files enter the wheel;
- console entry points, where applicable.

The root `pyproject.toml` serves both roles: it contains the published
`designopt` metadata and the development workspace's shared tool configuration.
Release automation may make a narrow version edit, but the file is otherwise
normal project source and should not be generated blindly.

The library wheel contains only `src/designopt` import packages and license
metadata. Its source distribution additionally contains the library tests and
reviewed release metadata (`README`, licenses/notices, changelog, citation,
contribution/security policy, and `pyproject.toml`). The app follows the same
shape for `designopt.xray` and its own tests/metadata. Whole-workspace docs,
examples, another distribution's sources, local results,
and build artifacts are excluded. The package gate enforces explicit
per-distribution allowlists rather than accepting any file the backend happens
to include.

`uv.lock` is generated by `uv lock` or `uv sync`; do not edit it by hand. It
records one exact solution for repeatable development and testing across this
checkout. Commit it so contributors resolve the same environment. It does not
force those exact versions on normal PyPI users; published dependency ranges
come from each distribution's `pyproject.toml`.

The usual dependency change is therefore:

1. edit and review the relevant range in `pyproject.toml`;
2. run `uv lock` to regenerate the exact solution;
3. run the relevant tests;
4. commit both files.

## Version policy

The `designopt` library and `designopt-xray` app are independently versioned.
The five internal library modules are not independently versioned because one
installed wheel cannot give its subpackages separate release identities.

Use canonical PEP 440 versions. Common forms include:

- `1.4.0.dev0` for a development version;
- `1.4.0a1` or `1.4.0b1` for alpha or beta testing;
- `1.4.0rc1` for a release candidate;
- `1.4.0` for a final release;
- `1.4.1` for a compatible fix.

Choosing major, minor, or patch is a maintainer decision, normally guided by
semantic-versioning intent. Python does not infer versions from Git commits.
Each upload must use a version not already published for that distribution,
because PyPI does not permit replacing an existing distribution/version file
with different contents.

A library change requires a new `designopt` version regardless of which
internal module changed. It does not require an app release unless the app's
code or its declared compatible library range also changes. Conversely, an
app-only change can release `designopt-xray` without changing `designopt`.

## Preparing a release locally

Keep pending notes under `## Unreleased` in the selected project's changelog.
From `PythonPort`, preview the exact edits:

```shell
uv run python prepare_release.py designopt 0.2.0 --dry-run
```

When the diff is correct, apply it:

```shell
uv run python prepare_release.py designopt 0.2.0
```

Use `designopt-xray` as the first argument for an app release. The command:

1. validates the distribution, canonical PEP 440 version, and monotonic
   version direction, rejecting downgrades and duplicate release headings;
2. verifies required tools and that every target can be replaced atomically;
3. requires a clean Git tree for a real non-development release preparation;
4. creates an isolated candidate copy, applies the proposed metadata only
   there, runs both `uv lock` and `uv lock --check`, and validates the complete
   candidate before changing the checkout;
5. changes only the selected distribution's version, cuts its dated notes, and
   updates `CITATION.cff` only when the library is selected;
6. replaces validated metadata and lock bytes atomically per file, rolling
   touched files back byte-for-byte on handled replacement failures; and
7. reports that it did not build, tag, push, or publish anything.

Release preparation requires exclusive invocation. It is rollback-safe for
handled failures, but is not a crash-atomic multi-file transaction: interruption
or power loss can leave a partial update. Review the checkout before retrying.

Development versions leave notes under `Unreleased`. `--date YYYY-MM-DD`
overrides the release date. `--skip-lock` is accepted only with `--dry-run` and
is diagnostic rather than release preparation. `--allow-empty-changelog`
requires an intentional empty release. A normal dry run validates the isolated
candidate lock and prints a deterministic SHA-256 evidence line; repeated dry
runs over identical bytes produce identical evidence and do not mutate source.

After preparation, run the complete local gate:

```shell
uv run --locked --all-packages --group dev --group docs python run_pre_release_checks.py
```

The gate validates both projects' metadata, then uses
`uv sync --locked --check --active` to fail closed unless the lockfile and the
active interpreter environment match the complete workspace plus the `dev` and
`docs` groups. Only after that required stage does it run direct source/import
quality, performance, and final-coverage commands. It also checks the external evaluator boundary,
tests the repository source policy, runs Bandit and strict locked/hashed
dependency auditing, enforces focused release-tool coverage, tests isolated
installs, builds both wheels and source distributions from a clean Git export,
checks every recursive archive member against that exact committed source,
enforces the 3.12/3.13/3.14 CPython matrix, minimum/latest dependency-edge
sessions, and bounded algorithmic performance checks, and runs numerical behavior
plus the X-Ray CLI against clean installs of each exact artifact set. Every
stage has a timeout and records start/end timestamps, its declared outputs, a
small allowlist of non-secret environment fields, and its retained log. The
performance stage writes JSON and HTML evidence. Its v4 policy fails closed
unless every numerical probe supplies two increasing work sizes, deterministic estimated
work units, an acceptable time-scaling ratio, reference/tolerance checks,
SHA-256 output checksums, and Python-memory plus wall-time measurements. The
streaming family-enumeration probe additionally measures retained traced bytes
after disposing its generator; no fixed materialization count is accepted as
retention evidence. Large-case wall ceilings are calibrated from the measured
small case and estimated-work ratio, bounded by conservative absolute probe
ceilings whose total retains headroom inside the 300-second stage timeout.
The tested archives are retained under
`artifacts/pre-release/distributions`, and their SHA-256 hashes are recorded in
the report. Required logs and declared outputs must be new or changed from the
transaction's pre-run fingerprint snapshot; the report binds every fresh path
to the retained hash inventory. The same directory contains a lock-derived CycloneDX
`qualification-sbom.cdx.json` and an unsigned in-toto/SLSA-style
`qualification-provenance.intoto.json`. A focused run, dirty source tree, or
any use of `--skip-stage` is diagnostic only; its report cannot be
release-qualified even when every executed command succeeds.

Actual publication is a later manual process: select the already-qualified
archive bytes by their recorded hashes, optionally test those same bytes on
TestPyPI, then upload them to PyPI using a scoped credential or trusted
publisher. Do not rebuild between qualification and upload. The release helper
deliberately performs none of those network or registry operations.

Verify the retained bytes without publishing:

```shell
uv run python publish_qualified_artifacts.py
```

`publish_qualified_artifacts.py` fails closed unless the report is
release-qualified under the current policy, identifies a clean commit, contains
the exact required stage and declared-output manifest, carries a complete
freshness transaction, lists both wheels and both source
distributions, and every archive, log, declared output, SBOM, and provenance
size and SHA-256 digest matches. It also validates CycloneDX structure and
binds the unsigned in-toto statement back to the source commit, `uv.lock`,
stage records, and four archives.

After verification, create a byte-bound template without publishing:

```shell
uv run python publish_qualified_artifacts.py \
  --write-attestation-template artifacts/pre-release/release-attestation.json
```

An independent technical reviewer and a distinct publication owner must fill
their identities, timezone-aware approval timestamps later than qualification,
external review/approval references, decisions, and exact publication target.
The default template denies both decisions. It is valid only for the report,
commit, artifact hashes, and evidence hashes from which it was generated. Once
the two people have reviewed and approved that exact release, the publication
owner may explicitly invoke:

```shell
uv run python publish_qualified_artifacts.py \
  --attestation artifacts/pre-release/release-attestation.json --publish
```

Use a matching `--publish-url URL` both when approving a non-PyPI target and
when invoking publication. The script never rebuilds: `uv publish` receives
only the retained, hash-verified paths. Technical qualification, independent
review, and publication-owner authorization are three distinct decisions.
The unsigned provenance is not a signing identity, and neither qualification
nor template generation authorizes publication automatically.

The local gate records platform/interpreter details, commit identity, dirty
state, stage results, artifact hashes, and a lock-derived SBOM. It is the
auditable substitute for the Python workspace's intentionally absent hosted
CI job. Both language implementations use their dedicated local QA runners; the Python gate
does not qualify or publish the Python distributions, and the local Python
gate cannot enforce branch protection by itself. A release reviewer must reject
dirty-source reports, diagnostic reports, missing/failed/skipped stages, and
artifacts whose hashes differ from the retained report.

For a focused local security check, run `uv run nox -s security`. It composes
`run_security_checks.py`, Bandit over production and release-tool sources, and
a strict `pip-audit --disable-pip --require-hashes` scan of exact third-party
requirements exported from `uv.lock`. A passing advisory scan is time-bounded
evidence of only what the available advisory database knew at execution; it is
not proof that no vulnerability exists.

## PyPI ownership

PyPI names are global and normalized for uniqueness. Publishing `designopt`
controls that project name only; it does not reserve every name beginning with
`designopt-`. Publishing `designopt-xray` likewise controls only that project.
Another account may register an available `designopt-somethingelse` name.

The practical protections are to publish the names actually used, identify
official projects and maintainers clearly, link them to a consistent source
organization, and use PyPI's abuse or trademark process for impersonation.
The consolidated design also reduces exposure: this project needs only two
registry names rather than a name for every internal module.

Registry ownership and the repository's broader publication boundary remain
release-owner decisions. Technical qualification does not authorize publishing
unreviewed repository content. See [Security](security.md) for the private
reporting process and trust boundaries.

## Qualification source and completeness policy

The executed stage specification is authoritative for the runner and publisher.
Qualification rejects skipped tests, including collection skips. On Windows,
the archive link-defense tests require symlink capability; an unavailable
prerequisite fails qualification and remains visible in JUnit. Ordinary local
test runs may retain explicit skips for diagnostics.

Required integration runs select slow scenarios explicitly. Qualification clears
ambient pytest selectors and plugin controls, and retains resolved commands in
stage evidence. A starting commit and lock digest are retained alongside final
identity; dirty starts and any detected identity drift prevent qualification.
The live-checkout checks detect drift at stage boundaries, so maintainers must
still run qualification exclusively without concurrent source edits.

Default runs use a timestamped artifact directory. Pass that report explicitly
to `publish_qualified_artifacts.py --report PATH`; do not reuse a completed bundle.
Stage log paths are relative to the bundle, and JSON reports are replaced
atomically per file. Archive validation compares copied source/data bytes with
the export, excluding backend-generated metadata. Library sdists include only
the self-contained domain tests: after installing `.[all]` plus pytest, run
`python -m pytest tests -o addopts= --collect-only` in the extracted sdist, or
omit `--collect-only` to execute them. Checkout release-tool tests are not shipped.

Source-policy scanning recognizes literal dotted calls; Bandit complements it.
Neither scan proves absence of all vulnerable dynamic behavior. Attestation
checks distinct strings and release hashes; the release owner must authenticate
reviewers and establish independence from the implementation author externally.
