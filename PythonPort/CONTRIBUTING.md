# Contributing

Run every command below from the `PythonPort` directory.
Commands use single-line syntax for PowerShell and common Unix shells.

## Components and ownership

The root project is the `designopt` umbrella and the shared development workspace.
Library projects live under `packages/designopt-*/`, and the X-Ray application lives under `apps/designopt-xray/`.
Each component has its own `pyproject.toml`, `src/designopt/<component>/`, `tests/`, licenses, README, and changelog.
Each component wheel owns exactly one import subtree. Its source archive also includes its own tests and release metadata.
Workspace tooling, examples, and generated artifacts stay outside the component archives.

```text
                 +-- point
                 +-- surrogate
core ------------+-- sso -- xray app
                 +-- truss

designopt umbrella installs every component above
```

Arrows point from a dependency toward its consumer.
The [workspace README](README.md#internal-boundaries) states the import rules; import-linter checks them.
`tooling/architecture.py` calculates the current imports and rejects cycles.
Keep each change inside the owning component distribution or application.
Use the public `designopt.*` namespace for cross-module imports.
A namespace is the shared prefix of import names. Separate distributions contribute modules below this prefix.
Do not add `designopt/__init__.py`.
The `designopt` namespace follows Python Enhancement Proposal (PEP) 420 and is shared by library and application wheels.

Place new code by responsibility:

- Shared evaluation and mapping contracts belong in `designopt.core`.
- Benchmark objective functions belong in `designopt.point.benchmarks`; benchmark studies belong in `examples/`.
- Product-family design belongs in `designopt.sso.family`.
- Parametric truss models belong in `designopt.truss.models`.
- X-Ray state, parsing, and computation belong in `designopt.sso.xray`; interactive controls belong in `designopt.xray`.
- No library module imports examples, development tooling, or an app.

X-Ray is an application because its frontend owns a console entry point, application dependencies, and its own release schedule.
An entry point connects an installed command name to its Python function.
The engine in `designopt.sso.xray` performs the calculations, so another frontend can reuse them without copying.

## Code conventions

Public application programming interfaces (APIs) use snake_case, complete type hints, sample-major arrays, and validated dataclasses.
Snake_case separates lowercase words with underscores. Type hints declare intended input and result types.
A dataclass stores named settings or result fields.
Type hints describe these fields. Validation checks their values.
Protocols specify required method interfaces. Structural typing accepts matching interfaces without requiring inheritance from a shared implementation.
Sample-major arrays store one design per row and one variable per column.
Pass an explicit `numpy.random.Generator` to stochastic functions, whose results can vary with random sampling.
Do not change global random state.
Optional dependencies belong behind actionable import errors.
New library source files and example code are MIT OR Apache-2.0.

Apply these engineering rules to new work:

- Return a precisely shaped empty result when the output shape is known without evaluation.
  Still validate dimensions, options, and model state.
  Raise a documented error when the shape or meaning needs at least one row.
- Propagate configuration, callback-contract, and data-validation errors.
  Return nonconvergence as a structured outcome.
  Use a fallback only when the public API selects it explicitly for the stated outcome.
  Do not infer capabilities by catching broad exceptions.
- Distinguish a certified result from a search miss.
  A bounded search that finds nothing proves nothing; never cache it as infeasibility or use it to prune.
  The [SSO README](packages/designopt-sso/README.md) states the shared-design outcomes.
- Keep public records immutable, as the [core README](packages/designopt-core/README.md#records-files-and-plots) states.
  Keep other mutable working state in an explicitly mutable service or session object.
- Resolve archive requests as relative paths inside an explicit root. Do not follow links out of that root.
  Validate and stage a multi-file update as one unit. After a handled failure, restore the prior bytes.
  Never overwrite a collision silently.

## Tests

For each behavior change, add focused tests to the owning package.
Put tests of runnable example workflows in `examples/tests`.
Put cross-component library contract tests in `tests/integration`.
These tests check how public APIs from several components work together.
Use fixtures, controlled inputs and resources prepared for tests, to isolate each test's state.
Register cleanup when allocating resources. This cleanup phase is teardown.
Teardown must restore changed state and release owned resources after success or failure.
Tests control inputs and check observable outputs, errors, or cleanup.
Use analytic results, physical expectations, manual calculations, and meaningful invariants.
Use numerical tolerances appropriate to the arithmetic.
Do not assert source text, fixed totals, private call sequences, or exhaustive public-symbol inventories.
These requirements can fail after behavior-preserving changes without detecting a product defect.
Test numerical behavior and explicit work limits in the owning component.
Work limits bound evaluations or storage independently of machine speed.
Qualification has no elapsed-time threshold or calibration baseline.
Plot tests must use a noninteractive backend and close figures.
A plotting backend is the implementation that renders figures. A noninteractive backend writes output without a window.

## Documentation

Document modules and callables with PEP 257 docstrings in the NumPy style.
A callable is a function or object that can be called.
A docstring is the documentation stored in a Python definition.
Explain each public function, class, method, or property's purpose and contract: its input and result rules.
Describe its behavior first, then the mechanism, assumptions, and limits that explain that behavior. Include
`Parameters`, `Returns` or `Yields`, and verified `Raises` sections whenever
they apply. Record array orientation and shape, units, accepted conventions,
placeholder values, changes outside the returned result, and important algorithm behavior. Add
`Notes`, `Examples`, `References`, and `See Also` when they help a caller use
the API correctly. Nontrivial private helpers and executable example entry
points require the same practical explanations. Verify every documented statement against the
Python implementation.

Each component README explains its method first: equations, a worked example, options grouped by scientific choice,
result signals, and the supported numeric domain. State each contract once and link to it.
The repository policy stage renders every authored Markdown file and checks local links and heading fragments.
A fragment is the `#...` part of a link that selects a heading. It must match the GitHub heading identifier,
including the numeric suffix of a repeated heading.

Record component changes under `## Unreleased` in the owning `packages/<distribution>/CHANGELOG.md`.
Record app changes in `apps/designopt-xray/CHANGELOG.md`.
The root `CHANGELOG.md` records workspace tooling, qualification policy, example, and umbrella changes.
For a contract change, state the old behavior, the new behavior, and the reason.
Call out tightened validation explicitly, even when no compatibility shim is appropriate.

## Local checks

Prepare the locked environment and run focused behavior tests while editing:

```shell
uv sync --locked --all-packages --group dev
uv run python run_all_tests.py packages/designopt-core/tests
```

The lock records exact dependency versions; `uv` installs and runs that environment.
Before review, run both commands against the same source and require both to pass:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips --junit-file artifacts/test-results.xml
```

The static quality command never calls the behavior test runner.
It runs Ruff, mypy, import-linter, the calculated architecture check, and the repository policy check.
Ruff checks source style and common coding errors. Mypy checks declared types.
The repository policy checks build inputs, lazy export listings, and Markdown links.
Run static checks first for earlier source diagnostics.
The static report states `scope=static-quality` and `behavior_tests_run=false`.

`run_all_tests.py` discovers behavior tests and supports focused paths and `--markers` selections.
The ordinary suite excludes tests marked `slow`; dedicated integration lanes select those scenarios explicitly.
Focused tests establish behavior only for their selected scope.
The behavior runner streams output while tests run and owns their process lifetime.
By default, it stops a selected suite after 1,800 seconds.
Use `--timeout-seconds <positive-seconds>` to set another operational deadline.
At the deadline, it terminates owned processes and returns exit code `124`.
If descendants survive the main test process, it terminates them and returns exit code `125`.
Descendants include child processes and the processes they create.
The deadline bounds the run; it does not assess algorithm speed or numerical quality.
With `--fail-on-skips`, the runner removes ambient test-selection and import-redirection settings.
It rejects selected tests without execution outcomes, including collection and runtime skips.
Ordinary diagnostic runs retain ambient pytest options for deliberate local selections.
Optional `--coverage`, `--coverage-html`, and `--coverage-xml` measure executed statements and branches.
Coverage does not determine pass or fail. Do not maintain coverage floors, warning counts, or test totals.
Explain justified local static-analysis exceptions beside the affected code.

All runners inspect files directly and need neither Git nor Git repository metadata. They accept uncommitted work.
The [filesystem source policy](tooling/repository.py) excludes generated output, caches, and environments.
Inspect the generated reports below ignored `artifacts` folders.

Nox provides dedicated local sessions: `quality`, `tests`, `lint`, `types`, `base_install`, `isolated`, `package`, and `examples`.
Support sessions include `matrix`, `dependencies-minimum`, `dependencies-latest`, and `security`.
Plain `uv run nox` selects the static-only `quality` session. Run `tests` separately for behavior checks.

## Dependencies and supported environments

`pyproject.toml` is authored source. For a distribution, it declares the name, version, supported Python versions,
required and optional dependencies, build inputs, and console entry points.
The root `pyproject.toml` also holds the shared tool configuration.
`uv.lock` records one exact dependency solution for development and testing.
Generate it with `uv lock` or `uv sync`; do not edit it by hand.
Installations from an index use the published ranges in each `pyproject.toml`, not the development lock.
To change a dependency:

1. edit and review the range in the owning `pyproject.toml`;
2. run `uv lock` to regenerate the exact solution;
3. run the relevant tests;
4. commit both files.

Independent distributions can declare different Python ranges. Do not infer tested support from metadata alone.
The `matrix` session runs selected declared CPython versions.
The `dependencies-minimum` and `dependencies-latest` sessions run representative behavior at the range edges.
These checks do not prove every intermediate transitive dependency combination.
A transitive dependency is required by another dependency.

## Versions and releases

Every component, the X-Ray application, and the metadata-only umbrella has an independent version, changelog, wheel, and source archive.
A library change requires a release of its owning distribution.
Release a consumer only when its implementation or compatible dependency range changes.
Release the umbrella when its dependency ranges or metadata change.
Sibling requirements use compatible version ranges, such as `>=0.1.0.dev0,<0.2`.
A release at or above an upper range limit requires updating and qualifying every affected consumer range, including the umbrella.

Use canonical PEP 440 versions, such as `1.4.0.dev0`, `1.4.0a1`, `1.4.0rc1`, `1.4.0`, and `1.4.1`.
Choosing major, minor, or patch is a maintainer decision.
Major versions indicate incompatible changes, minor versions add compatible features, and patch versions fix compatible behavior.
A package index does not permit replacing an existing version file with different contents.

### Prepare a release

Keep pending notes under `## Unreleased` in the selected project's changelog. Preview, then apply:

```shell
uv run python prepare_release.py designopt-point 0.1.1 --dry-run
uv run python prepare_release.py designopt-point 0.1.1
```

Use `designopt-xray` as the first argument for an app release. The helper:

1. validates the distribution and a canonical, increasing PEP 440 version, and rejects duplicate release headings;
2. creates an isolated candidate copy, applies the metadata change there, and validates the candidate lock;
3. updates the selected `[project].version` and moves its `Unreleased` notes under a dated heading
   (a development version leaves them under `Unreleased`);
4. replaces each changed file atomically and restores touched files byte for byte after a handled failure;
5. never builds, tags, pushes, or publishes.

An atomic replacement makes a file's new bytes visible together.
Preparation holds an exclusive workspace lock and snapshots consulted metadata and lock bytes.
If those inputs change during candidate work, it rejects the stale plan and preserves the concurrent edits.
It is not crash-atomic across files: an interruption can leave a partial update. Review the checkout before retrying.
`--date YYYY-MM-DD` sets the release date. `--skip-lock` is accepted only with `--dry-run`.
`--allow-empty-changelog` permits an intentional release with an empty `Unreleased` section.
Candidate packaging generates the citation version from the umbrella metadata.

### Qualify a candidate

After the static checks and the behavior suite pass, build and test the candidate packages separately:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-candidate-01
```

The run copies the current source, including uncommitted changes, into one private snapshot.
Package and support stages read that same snapshot.
It builds wheels and source distributions (sdists), installs them in isolation, checks packaged resources,
and runs a short smoke test of public functions. It does not repeat the behavior suite or the static checks.
Archive checks compare package contents with the candidate source.
The report retains stage results and logs, archive hashes, the tested lock at `qualification-inputs/uv.lock`,
a source inventory with SHA-256 hashes, a CycloneDX software bill of materials (SBOM), and unsigned provenance.
A hash is a fingerprint calculated from file bytes. Provenance records source, inputs, and build steps.
Choose a new artifact folder for each candidate. A skipped or failed stage makes the report diagnostic.
Execution files use a fresh temporary tree, removed after success, failure, or cancellation.
Use `--environment-root <short-parent>` when a shorter scratch parent is needed, for example for long Windows paths.
The report becomes final only after that cleanup succeeds.

For a public release, add the support lanes:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-release-01 --release-support
```

`--release-support` adds security, selected Python runtimes, and dependency-range stages.
Library sdists include their own domain tests. In an extracted sdist, install `.[all]` and pytest,
then run `python -m pytest tests -o addopts=`.

### Publish

Publication is a later manual step. The scripts perform no network or registry operation until `--publish`.
Verify the retained candidate bytes first:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json
```

The verifier checks the archives, logs, retained lock, SBOM, and provenance against the report hashes.
It rejects a report whose qualification has not finished releasing its resources.
Then create a release attestation template bound to those exact bytes:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json --write-attestation-template artifacts/pre-release/my-release-01/release-attestation.json
```

An independent technical reviewer and a separate publication owner complete the template.
The template denies both decisions by default. Approval timestamps must follow qualification.
After both approvals, the publication owner uploads with `--publish`:

```shell
uv run python publish_qualified_artifacts.py --report artifacts/pre-release/my-release-01/pre-release-report.json --attestation artifacts/pre-release/my-release-01/release-attestation.json --publish
```

Publication requires successful `--release-support` evidence.
Repeat `--distribution <name>` to upload selected projects; verification still covers the whole report.
Use a matching `--publish-url URL` for an index other than PyPI.
The publisher verifies fresh private copies of the approved archives and uploads only those copies. It never rebuilds.
Publish new dependencies before their consumers.
The attestation checks distinct identity strings and release hashes. It does not authenticate people.
The release owner must establish reviewer identity and independence separately.

Package-index names are global. Publishing `designopt` controls only that name, not every name beginning with `designopt-`.
Verify ownership of every component distribution name before publishing the family.
Project metadata and the citation file do not yet name a public repository, support, or security-reporting address.
The owner must select these destinations before publication. A configured Git remote does not establish them.
