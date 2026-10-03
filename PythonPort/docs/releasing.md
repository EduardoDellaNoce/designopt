# Distribution and releases

## Independent release projects

The root `designopt` project is an umbrella containing metadata only.
An umbrella distribution installs a group of related packages without adding importable code. It installs
`designopt-core[all]`, `designopt-point`, `designopt-surrogate`, `designopt-sso`,
`designopt-truss`, and `designopt-xray`. Libraries are rooted at
`packages/<distribution>/`; X-Ray is rooted at `apps/designopt-xray/`.

Each distribution, an independently installable package, has its own version, changelog, source archive, and wheel.
A source archive contains files used to build the package. A wheel contains the package ready for installation.
Imports remain `designopt.core`, `designopt.point`, and so on. No component
requires the umbrella. Sibling requirements use compatible version ranges,
not synchronized exact versions.

## Installation and registry status

From a standalone Python source checkout, use its own workspace and lock:
The checkout is the local source copy. The workspace groups related projects.
The lock file records exact dependency versions for repeatable installation.

```shell
uv sync --locked --all-packages --group dev --group docs
uv run python run_all_tests.py --fail-on-skips
```

For a narrower source environment, `uv sync --locked --package designopt-point
--no-dev` selects point and its declared dependencies. With pip, explicitly
select the owning local projects together while registry releases are unavailable:

```shell
python -m pip install -e ./packages/designopt-core -e ./packages/designopt-point
```

The [package overview](index.md#package-layout-and-compatibility) explains import
ownership. After publication, `pip install designopt`
installs the complete family, including workbook and palette support and the
X-Ray command. `pip install designopt-point` installs just point and core plus
their runtime dependencies. Core exposes `io`, `colors`, and `all` extras.
An extra is a named set of optional dependencies.
The umbrella retains those extra names for compatibility and includes their
features by default. scikit-learn is required by `designopt-surrogate`.

The shared development lock is separate from the published dependency ranges.
A registry hosts packages for installation by name.
Registry ownership and availability must be checked as part of publication;
a project name in this checkout is not evidence of a public release.

For missing imports, array-shape diagnostics, exhausted budgets and headless
figure exports, use [first-run troubleshooting](troubleshooting.md).

## Declared and qualified environments

Metadata declares supported ranges.
The required qualification lanes provide evidence for those declarations.
A lane is a group of checks. Qualification means that all required checks pass for the release candidate.
The locked matrix repeats checks across the required Python versions using the lock file.
Dependency-edge lanes check the lowest or highest permitted dependency versions.

| Area | Declared by metadata | Required qualification lanes |
| --- | --- | --- |
| Python | CPython `>=3.12,<3.15` | Required locked library + X-Ray Nox matrix on 3.12, 3.13, and 3.14 |
| Operating system | Windows qualification policy; no platform classifier | Windows only; Linux and macOS are not claimed |
| Runtime dependencies | Each owning `pyproject.toml` declares its ranges, including NumPy, SciPy, Matplotlib, and scikit-learn where used | locked matrix plus lowest-direct resolution on 3.12 and highest-compatible resolution on 3.14 |
| Graphics Interchange Format (GIF) export | Core directly declares Pillow `>=10.1,<13`; 10.1 supplies the adaptive palette enum and supports CPython 3.12 | core GIF behavior in the same minimum/latest dependency-edge lanes |
| `io` extra | OpenPyXL `>=3.1,<4`; defusedxml `>=0.7.1,<1` | same locked/minimum/latest edge lanes |
| `colors` extra | cmocean `>=4.0.3,<5` | same locked/minimum/latest edge lanes |

The pre-release report qualifies a release only when all three CPython sessions pass.
CPython 3.15+ remains unsupported until both metadata and the executed matrix change.
The dependency-edge sessions run representative core, surrogate, SSO, and app
behavior; they do not prove every intermediate transitive combination.
A transitive dependency is required by another dependency, rather than directly by the project. A different operating system (OS) or additional dependency policy requires a separate report and explicit policy update.
The report must reject qualification when any required check fails.

## Coverage policy

`pyproject.toml` defines the combined line-plus-branch
floor, the separate branch-only floor, and risk-module line ratchets.
Line coverage measures executed statements. Branch coverage measures executed decision paths.
A floor or ratchet is a required minimum coverage value.
`run_all_tests.py --coverage` reads those values and fails if a configured
module disappears from the report. Inspect `[tool.designopt.coverage]` and
its `module_line_fail_under` table when changing coverage policy; avoid
duplicating the live thresholds in prose.

Root release tools are intentionally outside coverage.py's library-only
`source = ["designopt"]` setting. The required `nox -s release_tools` lane runs
their focused failure, tamper, and evidence tests with branch measurement and a
separately configured combined floor. This independent ratchet prevents
release-tooling regressions from being hidden by aggregate library coverage. Its Extensible Markup Language (XML)
report is retained as `release-tools-coverage.xml` during qualification.

## `pyproject.toml` and `uv.lock`

`pyproject.toml` is authored and reviewed by maintainers. For a distribution it
declares such things as:

- the globally registered distribution name;
- its current version and supported Python versions;
- required and optional dependencies;
- its build backend, the tool that creates package archives, and which source files enter the wheel;
- console entry points, the installed command names and their Python functions, where applicable.

The root `pyproject.toml` serves both roles: it contains the published
`designopt` metadata and the development workspace's shared tool configuration.
Release automation may make a narrow version edit, but the file is otherwise
normal project source and should not be generated blindly.

Each component wheel contains only its `designopt.<component>` subtree and
license metadata. Its source archive adds its own tests, README, changelog,
and build metadata. The umbrella has no import files and includes only release
metadata. The package gate is a required packaging check.
It validates each archive against its owning source
project and tests installations from both wheels and source archives.

Generate `uv.lock` with `uv lock` or `uv sync`.
Do not edit it by hand.
It records one exact dependency solution for repeatable development and testing.
Commit it so contributors resolve the same environment.
Normal Python Package Index (PyPI) installations use each distribution's published ranges from `pyproject.toml`, rather than the development lock.

The usual dependency change is therefore:

1. edit and review the relevant range in `pyproject.toml`;
2. run `uv lock` to regenerate the exact solution;
3. run the relevant tests;
4. commit both files.

## Version policy

All component distributions, the X-Ray app, and the umbrella are independently
versioned. Compatible component updates do not require an umbrella release.

Use canonical versions from Python Enhancement Proposal (PEP) 440.
Canonical versions use its standard spelling and ordering rules. Common forms include:

- `1.4.0.dev0` for a development version;
- `1.4.0a1` or `1.4.0b1` for alpha or beta testing;
- `1.4.0rc1` for a release candidate;
- `1.4.0` for a final release;
- `1.4.1` for a compatible fix.

Choosing major, minor, or patch is a maintainer decision, normally guided by
semantic-versioning intent. Major versions indicate incompatible changes, minor versions add compatible features, and patch versions fix compatible behavior.
Python does not infer versions from Git commits, which record saved source revisions.
Each upload must use a version not already published for that distribution,
because PyPI does not permit replacing an existing distribution/version file
with different contents.

A library change requires a release of its owning distribution. Update and
release a consumer only when its implementation or compatible dependency range
changes. The umbrella's version describes its dependency selection; the root
citation follows that version.

## Preparing a release locally

Keep pending notes under `## Unreleased` in the selected project's changelog.
From `PythonPort`, preview the exact edits:

```shell
uv run python prepare_release.py designopt-point 0.1.1 --dry-run
```

When the diff is correct, apply it:

```shell
uv run python prepare_release.py designopt-point 0.1.1
```

Use `designopt-xray` as the first argument for an app release. The command:

1. validates the distribution, canonical PEP 440 version, and increasing
   version direction, rejecting downgrades and duplicate release headings;
2. verifies required tools and that every target can be replaced atomically;
3. discovers the owning Git root and requires a clean Python product subtree for
   a real non-development release preparation, in combined and standalone trees;
4. creates an isolated candidate copy, applies the proposed metadata only
   there, runs both `uv lock` and `uv lock --check`, and validates the complete
   candidate before changing the checkout;
5. changes only the selected distribution's version, cuts its dated notes, and
   updates `CITATION.cff` only when the umbrella is selected;
6. replaces validated metadata and lock bytes atomically per file, rolling
   touched files back byte-for-byte on handled replacement failures; and
7. reports that it did not build, tag, push, or publish anything.

Atomic replacement makes each file's new bytes visible together.
Preparation owns an exclusive workspace lock during planning, candidate generation, and replacement.
The lock prevents another preparation process from updating the same workspace at that time.
It snapshots consulted metadata and lock bytes before candidate work.
If the plan becomes stale, reject it and preserve concurrent edits.
Existing verified reports, archives, and evidence are protected inputs.
Write attestation templates to fresh unrelated paths and emit their complete bytes atomically.

Release preparation requires exclusive invocation. It is rollback-safe for
handled failures, but is not a crash-atomic multi-file transaction: interruption
or power loss can leave a partial update. Review the checkout before retrying.

Development versions leave notes under `Unreleased`. `--date YYYY-MM-DD`
overrides the release date. `--skip-lock` is accepted only with `--dry-run` and
is diagnostic rather than release preparation. `--allow-empty-changelog`
requires an intentional empty release. A normal dry run validates the isolated candidate lock and prints deterministic Secure Hash Algorithm 256-bit (SHA-256) evidence.
SHA-256 calculates a fingerprint from file bytes. Identical bytes produce the same fingerprint.
Repeated dry runs over identical bytes produce identical evidence without changing source.

After preparation, run the complete local gate, the required release-check sequence:

```shell
uv run --locked --all-packages --group dev --group docs python run_pre_release_checks.py \
  --artifact-root artifacts/pre-release/my-candidate-01 --fail-on-skips
```

Retained evidence and execution storage use separate roots.
The gate allocates a fresh execution tree under the system temporary directory.
It removes the tree on success, failure, or cancellation.
Nox environments, temporary builds, temporary tests, and plotting caches use that tree.
The report records their paths in stage commands and safe environment fields.
To choose another local scratch parent, add `--environment-root <short-parent>`.

On Windows, limit the allocated root to 100 characters to leave space for native-library paths.
The observed longest dynamic-link library (DLL) suffix uses 114 characters; the longest session suffix uses 21.
This leaves 25 characters below the traditional Windows 260-character limit.
If this check fails, choose a shorter parent.
Nested gates inherit the original short parent through the sanitized child environment and allocate fresh sibling directories.
This also applies when Nox changes `TEMP` for a session.
An explicit `--environment-root` overrides the inherited parent.
Reports, logs, and tested artifacts stay under `--artifact-root`.
Scratch cleanup preserves sibling runs and the evidence bundle.

The gate validates the umbrella and every component project's metadata, then uses
`uv sync --locked --check --active` to fail closed unless the lockfile and the
active interpreter environment match the complete workspace plus the `dev` and
`docs` groups. Only after that required stage does it run direct source/import
quality, performance, and final-coverage commands. Ordinary qualification uses
the Python implementation and its controlled Python test data only.
An external evaluator or a neutral result comparison is an optional,
separately selected diagnostic lane, a check group for investigation. The required gate
tests the repository source policy, runs Bandit and strict locked/hashed
dependency auditing, enforces focused release-tool coverage, tests isolated
installs, builds each project's wheel and source distribution from a clean Git export,
checks every recursive archive member against that exact committed source,
enforces the 3.12/3.13/3.14 CPython matrix, minimum/latest dependency-edge
sessions, and bounded algorithmic performance checks, and runs numerical behavior
plus the X-Ray command-line interface (CLI) against clean installs of each exact artifact set. Every
stage has a timeout and records start/end timestamps, its declared outputs, a
small allowlist of non-secret environment fields, and its retained log.
An allowlist names the fields permitted in the report. The
performance stage writes JSON and HTML evidence. Its version 4 policy requires two increasing work sizes for every numerical probe.
Each probe is a controlled performance measurement.
Each probe must provide deterministic estimated work units, an acceptable time-scaling ratio, reference and tolerance checks, and SHA-256 output checksums.
A checksum detects changed output bytes. The time-scaling ratio compares run times as estimated work increases.
Python-memory and wall-time measurements are also required.
Wall time is elapsed real time. Traced bytes measure Python allocations tracked by the memory tracer.
Missing or failed checks prevent qualification. The
streaming family-enumeration probe additionally measures retained traced bytes
after disposing its generator; no fixed materialization count is accepted as
retention evidence. Large-case wall ceilings are calibrated from the measured
small case and estimated-work ratio, bounded by conservative absolute probe
ceilings whose total retains headroom inside the 300-second stage timeout.
The tested archives are retained under
`artifacts/pre-release/my-candidate-01/distributions` for the example invocation,
and their SHA-256 hashes are recorded in
the report. Required logs and declared outputs must be new or changed from the
the transaction's pre-run fingerprint snapshot; the report binds every fresh path
to the retained hash inventory. A snapshot records file fingerprints before execution. The same directory contains a lock-derived CycloneDX software bill of materials (SBOM), `qualification-sbom.cdx.json`.
It also contains unsigned `qualification-provenance.intoto.json` evidence following in-toto and Supply-chain Levels for Software Artifacts (SLSA) conventions.
Provenance records source, inputs, and build steps. In-toto defines a format for this record.
SLSA defines software supply-chain evidence conventions. The SBOM lists dependencies.
A focused run, dirty source tree, or any use of `--skip-stage` produces diagnostic evidence only.
A dirty source tree contains uncommitted changes. Diagnostic evidence supports investigation and cannot approve a release.
Such a report cannot qualify a release even when every executed command succeeds.

Publication is a later manual process.
Select the qualified archive bytes by their recorded hashes.
Optionally, test the same bytes on TestPyPI.
Then upload them to PyPI with a scoped credential or trusted publisher.
Do not rebuild between qualification and upload.
The release helper performs no network or registry operations.

Verify the retained bytes without publishing:

```shell
uv run python publish_qualified_artifacts.py \
  --report artifacts/pre-release/my-candidate-01/pre-release-report.json
```

`publish_qualified_artifacts.py` fails closed, rejecting verification unless every required condition holds.
It accepts a report only when the report is
release-qualified under the current policy, identifies a clean commit, contains
the exact required stage and declared-output manifest, carries a complete
freshness transaction, lists a wheel and source distribution for every project,
and every archive, log, declared output, SBOM, and provenance
size and SHA-256 digest matches. It also validates CycloneDX structure and
binds the unsigned in-toto statement back to the source commit, `uv.lock`,
stage records, and a wheel/source pair for every distribution.
The declared-output manifest is a stored inventory of required output files.

After verification, create a byte-bound template without publishing:

```shell
uv run python publish_qualified_artifacts.py \
  --report artifacts/pre-release/my-candidate-01/pre-release-report.json \
  --write-attestation-template artifacts/pre-release/my-candidate-01/release-attestation.json
```

An independent technical reviewer and a separate publication owner must complete the template.
This release attestation records their decisions and binds them to the exact release bytes.
Record their identities, review and approval references, decisions, and exact publication target.
Record timezone-aware approval timestamps later than qualification.
The default template denies both decisions. It is valid only for the report,
commit, artifact hashes, and evidence hashes from which it was generated. Once
the two people have reviewed and approved that exact release, the publication
owner may explicitly invoke:

```shell
uv run python publish_qualified_artifacts.py \
  --report artifacts/pre-release/my-candidate-01/pre-release-report.json \
  --attestation artifacts/pre-release/my-candidate-01/release-attestation.json --publish
```

Use a matching `--publish-url URL` both when approving a non-PyPI target and
when invoking publication. The script never rebuilds archives.
`uv publish` receives only retained paths whose hashes have been verified. Technical qualification, independent
review, and publication-owner authorization are three distinct decisions.
The unsigned provenance is not a signing identity, and neither qualification
nor template generation authorizes publication automatically.

The local gate records platform/interpreter details, commit identity, dirty
state, stage results, artifact hashes, and a lock-derived SBOM. It is the
auditable substitute for the Python workspace's intentionally absent hosted
continuous integration (CI) job.
Each language implementation uses its dedicated local quality assurance (QA) runner. The
Python gate qualifies Python artifacts; uploading those bytes requires the
separate publication authorization above. A local gate cannot enforce branch
protection by itself. A release reviewer must reject
dirty-source reports, diagnostic reports, missing/failed/skipped stages, and
artifacts whose hashes differ from the retained report.

For a focused local security check, run `uv run nox -s security`. It composes
`run_security_checks.py`, Bandit over production and release-tool sources, and
a strict `pip-audit --disable-pip --require-hashes` scan of exact third-party
requirements exported from `uv.lock`. A passing advisory scan is time-bounded
evidence of only what the available advisory database knew at execution; it is
not proof that no vulnerability exists.

## PyPI ownership

PyPI names are global and normalized for uniqueness.
Normalization compares names using standard letter case and separator rules. Publishing `designopt`
controls that project name only; it does not reserve every name beginning with
`designopt-`. Publishing `designopt-xray` likewise controls only that project.
Another account may register an available `designopt-somethingelse` name.

The practical protections are to publish the names actually used, identify
official projects and maintainers clearly, link them to a consistent source
organization, and use PyPI's abuse or trademark process for impersonation.
Verify ownership of every component distribution name before publishing the
family. The umbrella must resolve to the intended component projects.

Registry ownership and the repository's broader publication boundary remain
release-owner decisions. Technical qualification does not authorize publishing
unreviewed repository content. See [Security](security.md) for the private
reporting process and trust boundaries.

## Qualification source and completeness policy

The executed stage specification is authoritative for the runner and publisher.
Qualification rejects skipped tests, including collection skips. On Windows,
the archive link-defense tests require symlink capability; an unavailable
prerequisite fails qualification and remains visible in JUnit, the structured test-result report format. Ordinary local
test runs may retain explicit skips for diagnostics.

Required integration runs select slow scenarios explicitly. Qualification clears
ambient pytest selectors and plugin controls, and retains resolved commands in
stage evidence. A starting commit and lock digest are retained alongside final
identity; dirty starts and any detected identity drift prevent qualification.
Identity drift means the source revision or lock fingerprint changed during the run.
The live-checkout checks detect drift at stage boundaries, so maintainers must
still run qualification exclusively without concurrent source edits.

Default runs use a timestamped artifact directory. The walkthrough instead
chooses `artifacts/pre-release/my-candidate-01` before qualification and passes
that exact bundle's report to every verifier, template, and publisher command.
Choose a new directory for each invocation.
Do not reuse a completed bundle.
Stage log paths are relative to the bundle, and JSON reports are replaced
atomically per file. Archive validation compares copied source/data bytes with
the export, excluding metadata generated by the build tool. Library source distributions (sdists) include only
the self-contained domain tests: after installing `.[all]` plus pytest, run
`python -m pytest tests -o addopts= --collect-only` in the extracted sdist, or
omit `--collect-only` to execute them. Checkout release-tool tests are not shipped.

Source-policy scanning recognizes literal dotted calls; Bandit complements it.
Neither scan proves absence of all vulnerable dynamic behavior. Attestation checks distinct identity strings and release hashes.
The release owner must separately authenticate reviewers and establish their independence from the implementation author.

## Publishing one component

The qualification gate still checks the whole workspace for compatibility.
Build a single project with `uv build --package designopt-point`. For a public
release, use the retained qualified archives and existing review attestation:

```shell
uv run python publish_qualified_artifacts.py \
  --report artifacts/pre-release/my-candidate-01/pre-release-report.json \
  --distribution designopt-point \
  --attestation artifacts/pre-release/my-candidate-01/release-attestation.json --publish
```

Repeat `--distribution` to select multiple projects. Omitting it selects all
qualified projects. Verification always checks the entire evidence bundle;
selection limits only which complete wheel/source pairs are uploaded. Publish
new dependencies before their consumers. Existing compatible dependency versions
can remain on the index without being re-uploaded.
