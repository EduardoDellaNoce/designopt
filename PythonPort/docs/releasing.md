# Distribution and releases

Run the commands below from the `PythonPort` directory.
They use single-line syntax for PowerShell and common Unix shells.
Paste each command as one line.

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

## Declared and tested environments

Each distribution declares its Python and dependency ranges in its owning `pyproject.toml`.
Independent distributions can declare different Python ranges.
The workspace lock records one exact development environment.
Do not infer tested support from metadata alone.

Dedicated lanes check selected environments:

| Area | Authoritative declaration | Local evidence |
| --- | --- | --- |
| Python | Owning project's `requires-python` | `matrix` and isolated installation sessions on selected declared versions |
| Operating system | Release support claim | Retained runtime and installation results for that operating system |
| Runtime dependencies | Owning project's dependency ranges | Locked environment plus `dependencies-minimum` and `dependencies-latest` sessions |
| Workbook and color extras | Owning project's optional dependencies | Installation and representative behavior with selected extras |

A lane is a selected group of checks.
Run applicable lanes when claiming release support.
Reports identify the interpreters, operating systems, and dependency versions actually tested.
Range-edge checks do not prove every intermediate transitive dependency combination.
A transitive dependency is required by another dependency.

## Behavior tests and optional coverage

`run_all_tests.py` discovers behavior tests and supports focused paths and marker selections.
It streams output while tests run and owns their process lifetime.
By default, it stops a selected suite after 1,800 seconds.
Use `--timeout-seconds <positive-seconds>` to set another operational deadline.
At the deadline, it terminates owned processes and returns exit code `124`.
If descendants survive the main test process, it terminates them and returns exit code `125`.
Descendants include child processes and the processes they create.
A passing test summary alone does not establish completed process cleanup.
The deadline bounds the run; it does not assess algorithm speed or numerical quality.
Tests use controlled inputs and independently justified expectations.
Analytic solutions, physical results, manual calculations, and invariants can establish those expectations.
A tolerance permits arithmetic error appropriate to the calculation.
A complete paired API or test inventory is not required.

Optional `--coverage`, `--coverage-html`, and `--coverage-xml` options measure executed statements and decision paths.
They support investigation of untested behavior.
Coverage does not determine pass or fail and has no maintained floors, ratchets, or exception lists.
Correct results require independent behavior checks; executing a statement alone does not establish its correctness.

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
The wheel metadata check derives optional records from that project's `pyproject.toml`.
Declared console commands, graphical commands, and plugin entry points require
`entry_points.txt`. Declared license patterns determine files under `.dist-info/licenses/`.
If `license-files` is absent, the check uses the Hatch build backend's default patterns.
Adding commands or renaming declared license files requires no checker inventory update.
The check still rejects missing metadata, unexpected members, and changed source bytes.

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
generated candidate citation follows that version.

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
3. creates an isolated candidate copy, applies the proposed metadata only
   there, runs both `uv lock` and `uv lock --check`, and validates the complete
   candidate before changing the checkout;
4. changes the selected distribution's authoritative version and cuts its dated notes;
5. replaces validated metadata and lock bytes atomically per file, rolling
   touched files back byte-for-byte on handled replacement failures; and
6. reports that it did not build, tag, push, or publish anything.

Atomic replacement makes each file's new bytes visible together.
The version edit targets `[project].version` directly.
Dependency and tool versions are separate fields.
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

After preparation, run both static checks and the ordinary behavior suite:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips --junit-file artifacts/test-results.xml
```

The two commands are independent. The quality runner never calls the behavior test runner.
It runs Ruff, mypy, import-linter, calculated architecture, and repository static policy.
Run static checks first to find source problems before the longer behavior suite.
Both commands must pass against the source intended for review or release.
If source changes after a check, repeat the affected checks.
`--fail-on-skips` rejects runtime and collection skips with their reported causes.
It removes ambient test-selection and import-redirection settings.
Every selected test must produce an execution outcome.
Ordinary diagnostic runs retain ambient pytest options for deliberate local selections.
The ordinary suite excludes tests marked `slow`; dedicated integration lanes select those scenarios explicitly.
Focused test paths establish behavior only for those selected tests.
Ruff checks source style and common coding errors.
Mypy checks declared types; import-linter checks intentional dependency directions.
`tooling/architecture.py` calculates current imports and rejects cycles.
`tooling/repository_policy.py` checks static repository requirements.
Source-local explanations justify exceptional analyzer suppressions.
No central warning count or complete dependency-edge registry needs updating for normal additions.

Build and test the current candidate separately:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-candidate-01
```

This default run includes uncommitted source changes in one private snapshot.
Package and support lanes use that same snapshot.
The tested lock is retained under `qualification-inputs/uv.lock` in the artifact folder.
It creates wheels and source distributions, installs them in isolation, and checks resources and runs a short smoke test of public functions.
Package checks compare archive contents with the candidate source.
Automatic candidate inventories and SHA-256 hashes identify the exact files tested.
Qualification discovers source from disk using explicit inclusion and exclusion rules.
Git installation and Git repository metadata are unnecessary for tests, static checks, and candidate qualification.
Generated reports, environments, caches, and prior candidate packages are excluded from copied source.
The candidate inventory includes current additions and omits deleted files.
The filesystem source policy in `tooling/repository.py` defines exclusions and the source content identity.
It preserves authored hidden configuration and archive resources.
Project output folders and environments are excluded outside owned `src` and `tests` trees.
Owned source namespaces named `build`, `env`, or `site` remain included.
Cache and version-control metadata folders remain excluded throughout the tree.
Documentation checks use this same source policy, including authored hidden Markdown files.
Selected links must stay inside the workspace. Directory links are rejected to prevent aliases and cycles.
The pre-release runner does not repeat the complete ordinary suite or static quality checks.
Candidate packaging generates repeated citation version metadata from the authoritative `pyproject.toml` version.
Authored citation explanations remain intact.

For public release support claims, add the applicable support lanes:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-release-01 --release-support
```

`--release-support` adds security, documentation, selected runtimes, and dependency-range checks.
These lanes do not repeat the complete quality suite.
Plain `uv run nox` selects static-only `quality`. Run `tests` separately for behavior checks.
Individual Nox sessions support focused tests, lint, types, isolation, installation, packaging, examples, and support checks.

Each pre-release stage records its result and retained log.
Reports and tested distributions stay under `--artifact-root`.
Choose a new artifact folder for every retained candidate.
The report retains package hashes and generated output records.
Where generated, a CycloneDX software bill of materials (SBOM) lists resolved dependencies.
Unsigned provenance records source, inputs, and build steps for review.
`qualification-source-inventory.json` records selected source paths, byte sizes, and SHA-256 hashes.
The provenance binds that inventory and the candidate source identity to the retained package evidence.
Source changes inside the candidate invalidate qualification.
Live workspace changes are reported separately because stages use the private candidate.
These calculated records identify the tested candidate; they do not require a hand-maintained source inventory.
A focused or skipped-stage report remains diagnostic.
Publication requires successful support evidence for the tested candidate and separate approval.

Execution files use a fresh temporary tree, separate from retained reports.
The runner removes its own tree after success, failure, or cancellation.
Successful results remain provisional while execution storage and ownership locks are cleaned.
During this phase, `completion_pending` is true and the report's overall success flags are false.
After both cleanup steps succeed, the runner atomically replaces the report with final successful evidence.
Readers see complete report bytes because each replacement exposes the whole file together.
If execution-storage or ownership-lock cleanup fails, the report records terminal failure.
That candidate cannot qualify because the complete owned attempt did not finish successfully.
Use `--environment-root <short-parent>` when a shorter local scratch parent is needed.
This is useful on Windows, where long native-library paths can exceed filesystem limits.
Reports, logs, and tested packages remain under `--artifact-root`.
Cleanup preserves other runs and retained evidence.

## Candidate verification and publication

Publication is a later manual process.
Select the qualified archive bytes by their recorded hashes.
Optionally, test the same bytes on TestPyPI.
Then upload them to PyPI with a scoped credential or trusted publisher.
Do not rebuild between qualification and upload.
The release helper performs no network or registry operations.

Verify the retained bytes without publishing:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json
```

`publish_qualified_artifacts.py` verifies completed candidate checks and the tested artifact set.
It rejects an active qualification ownership lock.
An ownership lock marks an attempt that has not finished releasing its resources.
A base candidate report can be verified or used to create an approval template.
The verifier checks archive, log, retained lock, SBOM, and provenance hashes against the report.
It uses the tested `qualification-inputs/uv.lock`, rather than later live-checkout lock bytes.
SBOM names, versions, and package URLs must agree with that retained lock.
A package URL identifies a dependency by ecosystem, name, and version.
The stage specification defines required evidence; stage ordering is not a qualification rule.
Automatic output records identify the files actually created by the run.
They do not require manual inventory updates for normal source additions.

After verification, create a byte-bound template without publishing:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json --write-attestation-template artifacts/pre-release/my-release-01/release-attestation.json
```

An independent technical reviewer and a separate publication owner must complete the template.
This release attestation records their decisions and binds them to the exact release bytes.
Record their identities, review and approval references, decisions, and exact publication target.
Record timezone-aware approval timestamps later than qualification.
The default template denies both decisions. It is valid only for the report,
source content identity, artifact hashes, and evidence hashes from which it was generated. Once
the two people have reviewed and approved that exact release, the publication
owner may explicitly invoke `--publish` after successful `--release-support` checks:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json --attestation artifacts/pre-release/my-release-01/release-attestation.json --publish
```

Use a matching `--publish-url URL` both when approving a non-PyPI target and
when invoking publication. The script never rebuilds archives.
Before uploading, the publisher creates fresh private copies of the retained qualified archives.
It verifies those copies against the approved hashes. `uv publish` receives only those verified copies.
The publisher keeps the private copies until the uploader completes, then removes its private storage.
Retained qualified archives remain review evidence.
Technical qualification, independent review, and publication-owner authorization are three distinct decisions.
The unsigned provenance is not a signing identity, and neither qualification
nor template generation authorizes publication automatically.

The local candidate report records platform and interpreter details, source state,
stage results, and tested artifact hashes. It is the
auditable substitute for the Python workspace's intentionally absent hosted
continuous integration (CI) job.
Each language implementation uses its dedicated local quality assurance (QA) runner. The
Python gate qualifies Python artifacts; uploading those bytes requires the
separate publication authorization above. A local gate cannot enforce branch
protection by itself. A release reviewer must reject
diagnostic reports, missing or failed required support checks, and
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
Qualification rejects skipped tests, including collection skips.
On Windows, archive link-defense fixtures use directory junctions and file hard links.
They do not require symbolic-link privileges.
A junction redirects a directory path. A hard link gives the same file another filesystem name.
These fixtures exercise linked-path defenses through ordinary filesystem operations.
Portable Operating System Interface (POSIX) systems use native symbolic links, which redirect filesystem paths.
The filesystem must support the selected link types.
If fixture creation fails, qualification fails with a diagnostic.
The failure remains visible in JUnit, the structured test-result report format.
Ordinary local test runs may retain explicit skips for diagnostics.

Dedicated integration sessions select slow scenarios explicitly.
The report records resolved commands, source file inventories, and candidate snapshot digests.
Uncommitted work is part of the tested snapshot rather than an automatic failure.
Package and support stages read the same snapshot, so later live edits cannot mix source bytes between those stages.
Retained hashes identify candidate bytes, not historical audit records.

Default runs use a timestamped artifact directory. The walkthrough instead
chooses `artifacts/pre-release/my-release-01` before qualification and passes
that exact bundle's report to every verifier, template, and publisher command.
Choose a new directory for each invocation.
Do not reuse a completed bundle.
Stage log paths are relative to the bundle, and JSON reports are replaced
atomically per file. Archive validation compares copied source/data bytes with
the tested snapshot, excluding metadata generated by the build tool. Library source distributions (sdists) include only
the self-contained domain tests: after installing `.[all]` plus pytest, run
`python -m pytest tests -o addopts= --collect-only` in the extracted sdist, or
omit `--collect-only` to execute them. Checkout release-tool tests are not shipped.

Source-policy scanning recognizes literal dotted calls; Bandit complements it.
Neither scan proves absence of all vulnerable dynamic behavior. Attestation checks distinct identity strings and release hashes.
The release owner must separately authenticate reviewers and establish their independence from the implementation author.

## Publishing one component

Candidate packaging checks the workspace artifact set.
Applicable support lanes check the declared release compatibility.
Build a single project with `uv build --package designopt-point`. For a public
release, use the retained qualified archives and existing review attestation:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json --distribution designopt-point --attestation artifacts/pre-release/my-release-01/release-attestation.json --publish
```

Repeat `--distribution` to select multiple projects. Omitting it selects all
qualified projects. Verification always checks the entire evidence bundle;
selection limits only which complete wheel/source pairs are uploaded. Publish
new dependencies before their consumers. Existing compatible dependency versions
can remain on the index without being re-uploaded.
