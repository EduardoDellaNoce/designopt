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
Put tests of cross-package workflows in `examples/tests`.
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

The Python workspace uses local verification scripts for continuous integration (CI) equivalent checks. From `PythonPort`, prepare the locked environment
and run the relevant local test script while editing.
The lock records exact dependency versions. `uv` installs and runs that selected environment:

```shell
uv sync --locked --all-packages --group dev --group docs
uv run python run_all_tests.py packages/designopt-core/tests
uv run nox -s security
```

The security session, a configured Nox check group, runs the repository source-policy scan, Bandit over the
shipped Python and release tooling, and a strict `pip-audit` of exact hashed
third-party requirements exported from `uv.lock`. Treat a clean result as
time-bounded evidence, not a claim that the code or dependency graph is
vulnerability-free.

Before requesting review, run `uv run python run_local_quality_checks.py` and
inspect its JUnit and coverage output below `artifacts/`.
JUnit is the test-result report format. Coverage records executed lines and decision branches.
Before a release or
important handoff, choose a fresh evidence bundle:

```shell
uv run python run_pre_release_checks.py \
  --artifact-root artifacts/pre-release/my-candidate-01 --fail-on-skips
```

The composed gate is the complete set of required local release checks.
It checks source, types, dependencies, public API policy, documentation, isolation, installed archives, tests, and coverage.
Installed archives include wheels and source distributions (sdists).
A separate coverage floor, or minimum required coverage, applies to release tools.
Optional external comparison is selected separately and cannot qualify a release.
Skipped stages, focused test paths, and a dirty source tree produce diagnostic reports only.
A dirty source tree has uncommitted changes. A diagnostic report describes a restricted or incomplete check.
Each stage has a timeout, timestamps, declared outputs, safe environment fields, and a retained log.
Qualification retains release-tool coverage as Extensible Markup Language (XML).
It retains performance reports as JavaScript Object Notation (JSON) and Hypertext Markup Language (HTML).
It also retains artifact hashes and unsigned provenance for independent review.
An artifact is a generated report or package. A hash is a checksum computed from its bytes.
Provenance records the source, inputs, and steps that produced the evidence; unsigned records have no digital signature.
It also retains a CycloneDX software bill of materials (SBOM), a structured inventory of software dependencies. Nox sessions remain available for focused isolation checks,
including `uv run nox -s release_tools`.
Plain `uv run nox` selects Python-local sessions. The composed pre-release command
above is the recommended complete local qualification runner.

Each stage owns its parent process and all descendant workers.
If the parent exits while descendants remain, the stage fails and its workers are terminated.
Cancellation and infrastructure exceptions retain a final diagnostic report without requiring SBOM creation.

The composed gate allocates and cleans a fresh execution tree under the system
temporary directory. Select a short local parent with
`--environment-root <short-parent>` when needed, especially on Windows.
Nox environments and transient build/test files use that tree while reports,
logs, tested distributions, and hashes remain under `--artifact-root`.
Concurrent runs use separate execution trees; completed evidence bundles must
still be unique.

Performance JSON and HTML provide release qualification evidence.
Every version 4 probe must pass paired-size operation scaling, correctness reference, tolerance, checksum, traced-memory, and calibrated wall-time checks.
A probe is a controlled performance measurement. Paired sizes show how work increases with problem size.
Traced memory is memory recorded by Python's allocation tracker; wall time is elapsed real time.
The stream probe must also meet a measured retained-byte limit.
If the performance runner returns a nonzero status, treat the release gate as failed. Full-history evidence requires
public retained populations and aligned objectives. Streaming family evidence checks
validity, order, uniqueness and a hand-computed initial prefix; it does not claim
contiguity of every large consumed prefix.

Record component changes under `## Unreleased` in the owning
`packages/<distribution>/CHANGELOG.md`; app changes belong in
`apps/designopt-xray/CHANGELOG.md`. The root `CHANGELOG.md` describes the
metadata-only umbrella's dependency selection. This umbrella installs component packages and has no numerical code of its own. Every project is independently
versioned and released. Use
`prepare_release.py <distribution> <version> --dry-run` to inspect a proposed
metadata update, then run it without `--dry-run` when ready. The helper updates
metadata and `uv.lock` only after an isolated candidate lock passes; final
release preparation also requires clean Python-product source in its owning Git
tree. A preparation lock and byte snapshot reject edits made during candidate
generation. It does not publish, tag, or push. The full policy
and commands are documented in `docs/releasing.md`.

By default, `publish_qualified_artifacts.py` verifies the exact archives and every retained evidence hash.
Publication requires explicit `--publish` and a structured attestation bound to the qualified bytes.
An attestation records the independent review and publication approval for those exact files.
The attestation requires an independent reviewer and a separate publication owner.
Do not rebuild archives between qualification and upload.
Pass the exact fresh bundle's `--report <artifact-root>/pre-release-report.json`
to every verification, template, and publication command.

Plot tests must use a noninteractive backend and close figures.
A plotting backend is the implementation that renders figures. A noninteractive backend writes output without a window. Optional
dependencies belong behind actionable import errors. New library source files
and example code are MIT OR Apache-2.0.
