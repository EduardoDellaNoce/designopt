# Contributing

Keep each change inside the owning component distribution or application.
Preserve the dependency graph in `docs/architecture.md`.
Use the public `designopt.*` namespace for cross-module imports.
A namespace is the shared prefix of import names. Separate distributions contribute modules below this prefix.
Do not add `designopt/__init__.py`.
The `designopt` namespace follows Python Enhancement Proposal (PEP) 420 and is shared by library and application wheels.

Public application programming interfaces (APIs) use snake_case, complete type hints, sample-major arrays, and validated dataclasses.
Snake_case separates lowercase words with underscores. Type hints declare intended input and result types.
A dataclass stores named settings or result fields.
Type hints describe these fields. Validation checks their values.
Protocols specify required method interfaces. Structural typing accepts matching interfaces without requiring inheritance from a shared implementation.
Sample-major arrays store one design per row and one variable per column.
Pass an explicit `numpy.random.Generator` to stochastic functions, whose results can vary with random sampling.
Do not change global random state.
For each behavior change, add focused tests to the owning package.
Put tests of runnable example workflows in `examples/tests`.
Put cross-component library contract tests in `tests/integration`.
These tests check how public APIs from several components work together.
See the [architecture ownership rules](docs/architecture.md#ownership-rules) for component boundaries.
Use fixtures, controlled inputs and resources prepared for tests, to isolate each test's state.
Register cleanup when allocating resources. This cleanup phase is teardown.
Teardown must restore changed state and release owned resources after success or failure.

Document modules and callables with PEP 257 docstrings in the NumPy style used
by the API reference. A callable is a function or object that can be called.
A docstring is the documentation stored in a Python definition.
Explain each public function, class, method, or property's purpose and contract: its input and result rules.
Describe its behavior first, then the mechanism, assumptions, and limits that explain that behavior. Include
`Parameters`, `Returns` or `Yields`, and verified `Raises` sections whenever
they apply. Record array orientation and shape, units, accepted conventions,
placeholder values, changes outside the returned result, and important algorithm behavior. Add
`Notes`, `Examples`, `References`, and `See Also` when they help a caller use
the API correctly. Nontrivial private helpers and executable example entry
points require the same practical explanations, even when they are omitted
from the public API reference. Verify every documented statement against the
Python implementation.

Use link fragments that exist in the target's rendered document.
A fragment is the `#...` part that selects a location within a page.
Pages below `docs/`, including generated API pages, use the identifiers rendered by configured MkDocs extensions.
Repository-facing Markdown uses GitHub-style heading identifiers, including suffixes for duplicate headings.
An authored `{#custom}` anchor works in site pages only when a configured extension emits that identifier.
The static check uses the target's rendering rules because heading text alone does not establish a valid fragment.

Run all quality assurance (QA) checks locally from `PythonPort`.
The workspace uses no hosted continuous integration (CI) workflow.
Prepare the locked environment and run focused behavior tests while editing:

```shell
uv sync --locked --all-packages --group dev --group docs
uv run python run_all_tests.py packages/designopt-core/tests
```

The lock records exact dependency versions; `uv` installs and runs that environment.
Static documentation checks need the `docs` dependency group as well as `dev`.
If the Markdown or YAML renderer is unavailable, the static check reports an actionable dependency error.
Tests control inputs and check observable outputs, errors, or cleanup.
Use analytic results, physical expectations, manual calculations, and meaningful invariants.
Use numerical tolerances appropriate to the arithmetic.
Do not assert source text, fixed totals, private call sequences, or exhaustive public-symbol inventories.
These requirements can fail after behavior-preserving changes without detecting a product defect.

Before review, run:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips --junit-file artifacts/test-results.xml
```

Run both commands against the same source and require both to pass before review.
The static quality command never calls the behavior test runner.
It checks source style, types, import contracts, calculated architecture, and static repository policy.
Run static checks first for earlier source diagnostics.
The ordinary suite excludes tests marked `slow`; dedicated integration lanes select those scenarios explicitly.
Focused tests establish behavior only for their selected scope.
The behavior runner streams output while tests run and owns their process lifetime.
By default, it stops a selected suite after 1,800 seconds.
Use `--timeout-seconds <positive-seconds>` to set another operational deadline.
At the deadline, it terminates owned processes and returns exit code `124`.
If descendants survive the main test process, it terminates them and returns exit code `125`.
Descendants include child processes and the processes they create.
A passing test summary alone does not establish completed process cleanup.
The deadline bounds the run; it does not assess algorithm speed or numerical quality.
With `--fail-on-skips`, the runner removes ambient test-selection and import-redirection settings.
It rejects selected tests without execution outcomes, including collection and runtime skips.
Ordinary diagnostic runs retain ambient pytest options for deliberate local selections.
Routine checks accept uncommitted work.
All three runners and default tests inspect files directly without Git or Git repository metadata.
Documented source rules exclude generated output, caches, and environments.
Inspect the generated reports below ignored `artifacts` folders.
Coverage measurement is optional and does not determine pass or fail.
Do not maintain coverage floors, warning counts, or test totals for normal additions.
Explain justified local static-analysis exceptions beside the affected code.

Build and test candidate packages separately:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-candidate-01
```

The default run accepts current uncommitted work.
It builds wheels and source distributions, installs them in isolation, and checks resources and runs a short smoke test of public functions.
It does not repeat the complete ordinary test suite or static quality checks.
Choose a new artifact folder for each retained candidate.
Package and support lanes use one private source snapshot, including current uncommitted changes.
Automatic package inventories and hashes identify the tested files.
A hash is a fingerprint calculated from file bytes.

For publication support claims, add the applicable support lanes:

```shell
uv run python run_pre_release_checks.py --artifact-root artifacts/pre-release/my-release-01 --release-support
```

The option adds security, documentation, selected runtimes, and dependency-range checks.
These dedicated lanes do not repeat the complete quality run.
Plain `uv run nox` selects static-only `quality`. Run `tests` separately for behavior checks.

Test numerical behavior and explicit work limits in the owning component.
Use controlled inputs and independent expected results.
Work limits bound evaluations or storage independently of machine speed.
Qualification has no elapsed-time threshold or calibration baseline.

Pre-release execution files use a fresh temporary tree.
Use `--environment-root <short-parent>` when a shorter scratch parent is needed.
The runner cleans its tree after success, failure, or cancellation.
Successful results remain provisional until execution-storage and ownership-lock cleanup succeed.
Only then does the runner replace the report with final successful evidence.
If cleanup fails, the final report records failure.
Reports, logs, tested distributions, and their hashes remain under `--artifact-root`.

Record component changes under `## Unreleased` in the owning
`packages/<distribution>/CHANGELOG.md`; app changes belong in
`apps/designopt-xray/CHANGELOG.md`.
The root `CHANGELOG.md` records workspace tooling, qualification policy, and example changes.
It also records umbrella metadata and dependency selection.
The umbrella installs component packages and has no numerical code of its own.
Every project is independently versioned and released. Use
`prepare_release.py <distribution> <version> --dry-run` to inspect a proposed
metadata update, then run it without `--dry-run` when ready. The helper updates
metadata and `uv.lock` only after an isolated candidate lock passes.
A preparation lock and byte snapshot reject edits made during candidate
generation. It does not publish, tag, or push. The full policy
and commands are documented in `docs/releasing.md`.

By default, `publish_qualified_artifacts.py` verifies the exact archives and every retained evidence hash.
Publication requires explicit `--publish`, successful `--release-support` evidence, and an attestation bound to the tested bytes.
An attestation records the independent review and publication approval for those exact files.
The attestation requires an independent reviewer and a separate publication owner.
Do not rebuild archives between qualification and upload.
The publisher verifies fresh private copies of the approved archives and uploads only those copies.
It retains the private copies until the uploader completes. The qualified archives remain review evidence.
Pass the exact fresh bundle's `--report <artifact-root>/pre-release-report.json`
to every verification, template, and publication command.

Plot tests must use a noninteractive backend and close figures.
A plotting backend is the implementation that renders figures. A noninteractive backend writes output without a window. Optional
dependencies belong behind actionable import errors. New library source files
and example code are MIT OR Apache-2.0.
