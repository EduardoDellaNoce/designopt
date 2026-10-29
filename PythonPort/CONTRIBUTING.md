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
These rules allow no dependency cycle between distributions.
`tooling/architecture.py` first confirms that import-linter reads the source of this workspace, not another installed checkout.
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
Name the random-generator argument of a stochastic function, whose results can vary with random sampling, `rng`.
A public entry point accepts a `numpy.random.Generator`, a nonnegative integer seed, or `None`, and converts it once with `numpy.random.default_rng`.
An operator or strategy callback that receives the generator of a running method requires a Generator.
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
Document tests, fixtures, and local helpers with the same function standards as source.
Describe fixture inputs, returned or yielded values, and the numerical domain when applicable.
Each test docstring must contain one concise `Regression:` line that identifies the failure it prevents.
Explain why its expected result follows from the chosen inputs in `Notes` when needed.
If no useful behavior needs protection, remove or consolidate the test instead of inventing a rationale.
Use analytic results, physical expectations, manual calculations, and meaningful invariants.
Use numerical tolerances appropriate to the arithmetic.
Do not assert source text, fixed totals, private call sequences, or exhaustive public-symbol inventories.
These requirements can fail after behavior-preserving changes without detecting a product defect.
Test numerical behavior and explicit work limits in the owning component.
Work limits bound evaluations or storage independently of machine speed.
Qualification has no elapsed-time threshold or calibration baseline.
Plot tests must use a noninteractive backend and close figures.
A plotting backend is the implementation that renders figures. A noninteractive backend writes output without a window.
The root `conftest.py` sets `MPLBACKEND=Agg` for every test before any import, replacing an ambient value.
Each component whose tests create pyplot figures has a `tests/conftest.py` with an automatic fixture
that closes the figures that each test opens. The component sdist contains that file, so a standalone test run also closes them.
Add the same file when the tests of another component start to create pyplot figures.
Do not copy figure-cleanup fixtures into test files.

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
A fragment is the `#...` part of a link that selects a heading. It must match the GitLab heading identifier,
including the numeric suffix of a repeated heading, because the repository is hosted on GitLab (gitlab.lrz.de).
GitLab lowercases the heading, removes characters other than letters, digits, underscores, hyphens, and spaces,
replaces each space with a hyphen, and merges repeated hyphens. For example, `Inputs & outputs` becomes `#inputs-outputs`.

Each component owns `packages/<distribution>/CHANGELOG.md`, and the app owns `apps/designopt-xray/CHANGELOG.md`.
The root `CHANGELOG.md` covers the umbrella, the examples, and the workspace tooling.

Before the first release of a distribution, its changelog holds one release summary under `## Unreleased`.
Do not add per-change entries to it. Such an entry compares with an earlier state, and no user had that state.
The summary states what the first release contains: main capabilities, entry points, optional extras, and important limits.
When a change adds, removes, or changes one of these items, update the summary in the same change.

After the first release, record each change under `## Unreleased` in the owning changelog.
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
uv run python run_all_tests.py --fail-on-skips
```

Each run writes its reports to a new folder `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/`, named by its start time and lane.
A run never reuses or mixes the outputs of an earlier run.
The runners print their report paths before the checks start.

The static quality command never calls the behavior test runner.
It runs Ruff, the repository policy check, mypy, the import source check, and import-linter.
Ruff checks source style and common coding errors. Mypy checks declared types.
The repository policy checks build inputs and Markdown links.
The import source check confirms that import-linter reads this workspace.
Run static checks first for earlier source diagnostics.
Each checker runs in its own process tree, described below. Its output appears on the console while it runs
and is also saved in `logs/<check>.log` in the `.artifacts/YYYY-MM-DD-HH-MM-SS_local-quality/` folder.
The static report `local-quality-report.json` in the same folder records each outcome and its duration.
It states `scope=static-quality` and `behavior_tests_run=false`.
Pass a folder as the first argument to choose another report folder.

`run_all_tests.py` discovers behavior tests and supports focused paths and `--markers` selections.
Folder discovery skips generated `RESULTS`, `reports`, and `artifacts` folders in any letter case.
It also keeps pytest's default exclusions, such as hidden folders, build output, and virtual environments.
The ordinary suite excludes tests marked `slow`. Slow tests start fresh processes, for example to import each
public package for the first time or to run a complete example script.
Run them with `uv run nox -s slow` or `uv run python run_all_tests.py --markers slow --fail-on-skips`.
The package checks also run them as the `slow-tests` stage.
Focused tests establish behavior only for their selected scope.
The behavior runner streams output while tests run.
pytest runs in its own process tree: a process and every process that it starts, directly or indirectly.
The runner kills the whole tree when pytest exits, when the deadline expires, and when you cancel the run with Ctrl+C.
Thus no test process outlives the run, including a process whose parent already exited.
On Windows a job object holds the tree. On other systems the tree is a process group.
A process that deliberately leaves its job or process group is outside this cleanup.
By default, the runner stops a selected suite after 1,800 seconds.
Use `--timeout-seconds <positive-seconds>` to set another operational deadline.
At the deadline, it kills the tree and returns exit code `124`.
The deadline bounds the run; it does not assess algorithm speed or numerical quality.
The runner writes the duration of each test file to `test-timing.json` in a new `.artifacts/YYYY-MM-DD-HH-MM-SS_tests/` folder
and prints the ten slowest files. Strict runs also write `junit.xml` there, a JUnit test-outcome report.
Use `--timing-file <path>` and `--junit-file <path>` to choose other files.
A file duration is the sum of the setup, call, and teardown durations that pytest reports for its tests.
A fixture's setup and teardown count toward the test that runs them. Collection and process startup are not included.
The durations describe cost; they set no limit.
To find where the time goes inside the tests, add `--sample-profile <path>`.
A background thread then samples the Python stack of the test process about every 5 ms and writes a JSON profile:
the DesignOpt functions with the most time, the library calls that they make, and the time of each test.
The run prints the ten DesignOpt functions with the most time. While it samples, the interpreter switches threads
every 0.1 ms instead of 5 ms (the requested switch interval), so a waiting sample is usually taken much sooner;
this applies to every thread of the test process. The overhead depends on the workload.
`uv run python -m tooling.sampling_profile <script> <profile.json>` profiles one script, such as an example.
`tooling/sampling_profile.py` describes the method and its limits.
With `--fail-on-skips`, the runner removes ambient test-selection and import-redirection settings.
It rejects selected tests without execution outcomes, including collection and runtime skips.
Ordinary diagnostic runs retain ambient pytest options for deliberate local selections.
Optional `--coverage`, `--coverage-html`, and `--coverage-xml` measure executed statements and branches.
Coverage does not determine pass or fail. Do not maintain coverage floors, warning counts, or test totals.
Explain justified local static-analysis exceptions beside the affected code.

All runners inspect files directly and need neither Git nor Git repository metadata. They accept uncommitted work.
The [filesystem source policy](tooling/repository.py) excludes generated output, caches, and environments.
Inspect the generated reports below ignored `.artifacts` folders.

Nox provides dedicated local sessions: `quality`, `tests`, `slow`, `base_install`, `isolated`, `package`, and `examples`.
Support sessions include `matrix`, `dependencies-minimum`, `dependencies-latest`, and `security`.
Plain `uv run nox` selects the static-only `quality` session. Run `tests` separately for behavior checks.
The `quality`, `tests`, and `slow` sessions call the runners above, so each check has one definition.
The `isolated` and `examples` sessions add only the `test` dependency group, which holds pytest, to the declared dependencies.
A session whose Python interpreter is missing fails; it is not skipped.

### Security checks

`run_security_checks.py` is the one security entry point.
Run `uv run python run_security_checks.py`, or run `uv run nox -s security`, which calls it in a locked environment.
It runs three checks and fails when any of them fails:

- Bandit scans the source of every workspace project, `tooling`, and the root scripts.
  It reports common security problems, such as `eval`, `exec`, unsafe deserialization with `pickle`, `marshal`,
  or `yaml.load`, `subprocess` calls with `shell=True`, and hard-coded passwords.
  The reviewed exclusions are `B101` (`assert` statements), `B404` (importing `subprocess`),
  and `B603` (`subprocess` without a shell). They live in `run_security_checks.py`. Changing them requires security review.
- A credential-name check rejects a nonempty string literal assigned to `api_key`, `apikey`, or `private_key`
  in any letter case. Bandit's hard-coded password rules (`B105`, `B106`, and `B107`) match names that contain
  `password`, `pass`, `pwd`, `token`, or `secret`, so they miss these three names.
- pip-audit checks the exact hashed third-party requirements exported from `uv.lock` against published vulnerability advisories.
  This check needs network access.

With file or folder arguments, the command scans only those paths and skips the dependency audit,
because the lock belongs to the whole workspace.
The scan excludes the example scripts.
`run_pre_release_checks.py --release-support` runs the `security` session and keeps its log.
A pass shows that these rules and the advisory data available at run time found nothing.
It does not prove that the code or its dependencies have no vulnerabilities.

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
The `dependencies-minimum` and `dependencies-latest` sessions run the component behavior tests at the range edges.
For example, the minimum session tests Matplotlib 3.11, the lower edge of the range that the
[README](README.md#installation-and-availability) states.
These sessions build a wheel of every distribution, install the wheels, and run component behavior tests against them.
The tests import the installed wheels, so a module or data file missing from a wheel fails them.
The minimum session passes each declared third-party requirement directly to the installer,
because uv applies its `lowest-direct` resolution only to direct requirements.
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

### Set a version

The workspace has no release-preparation or publication script before its first release.
Keep the release summary or the pending notes under `## Unreleased` in the selected project's changelog.
To set a version, run `uv version --package <distribution> <version> --no-sync`.
It writes `[project].version` in that distribution's `pyproject.toml` and refreshes `uv.lock`.
For a non-development version, move the `Unreleased` summary or notes under a dated `## <version> - <date>` heading.
The metadata stage of the package checks requires canonical PEP 440 versions and a changelog that begins with `## Unreleased`.
Candidate packaging generates the citation version from the umbrella metadata.

### Qualify a candidate

After the static checks and the behavior suite pass, build and test the candidate packages separately:

```shell
uv run python run_pre_release_checks.py
```

The run copies the current source, including uncommitted changes, into one private snapshot.
Package and support stages read that same snapshot, so edits during the run do not change what is checked.
It builds wheels and source distributions (sdists), installs them in isolation,
and runs a short smoke test of public functions. It also runs the slow end-to-end tests (`slow-tests` stage).
It does not repeat the ordinary behavior suite or the static checks.
Each stage runs in its own process tree with a deadline, as the behavior runner does.
Its output appears on the console and is also saved in `logs/<stage>.log`.
A timed-out stage returns exit code `124`, and a command that cannot start returns `127`.
A failed process cleanup is an infrastructure failure of the tooling, not a failure of the candidate; the run then stops.
An incomplete stage log is also an infrastructure failure: a failed log write, or output that does not end within
10 seconds after the stage. A closed console does not stop the copy into the log.
The default artifact folder is a new `.artifacts/YYYY-MM-DD-HH-MM-SS_pre-release/`.
It keeps `pre-release-report.json`, the stage logs, the tested archives in `distributions/`,
and the tested lock at `qualification-inputs/uv.lock`.
The report field `package_checks_passed` is true only when every required stage passed
and `distributions/` holds exactly one wheel and one sdist of each distribution, with the same version.
A skipped stage makes the run a diagnostic run, which cannot pass. A failed stage stops the run.
Execution files use a fresh temporary tree, removed after success, failure, or cancellation.
The final report is written only after that removal. If the removal fails, the report records the failure under
`terminal_failure` and does not pass.
Use `--environment-root <short-parent>` when a shorter scratch parent is needed, for example for long Windows paths.
`--artifact-root <folder>` selects another artifact folder.
The run refuses a folder that already holds `pre-release-report.json`, so an earlier candidate's report or archives
cannot describe the new run.

Before a public release, add the support lanes:

```shell
uv run python run_pre_release_checks.py --release-support
```

`--release-support` adds security, selected Python runtimes, and dependency-range stages.
The runtime and dependency-range stages install wheels built from the candidate and run the component behavior tests.
Library sdists include their own domain tests. In an extracted sdist, install `.[all]` and pytest,
set `MPLBACKEND=Agg`, then run `python -m pytest tests -o addopts=`.
An sdist does not contain the workspace `conftest.py`, which selects that backend.
Its own `tests/conftest.py` closes the figures of each test.

### Publication

No package index is selected yet, so the workspace has no publish step.
Upload only archives from a passing `--release-support` run, and publish new dependencies before their consumers.

Package-index names are global. Publishing `designopt` controls only that name, not every name beginning with `designopt-`.
Verify ownership of every component distribution name before publishing the family.
Project metadata and the citation file do not yet name a public repository, support, or security-reporting address.
The owner must select these destinations before publication. A configured Git remote does not establish them.
