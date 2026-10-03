# Contributing

Keep each change inside the owning component distribution or application.
Preserve the dependency graph in `docs/architecture.md`.
Use the public `designopt.*` namespace for cross-module imports.
Do not add `designopt/__init__.py`.
The `designopt` namespace follows Python Enhancement Proposal (PEP) 420 and is shared by library and application wheels.

Public application programming interfaces (APIs) use snake_case, complete type hints, sample-major arrays, and validated dataclasses.
Sample-major arrays store one design per row and one variable per column.
Pass an explicit `numpy.random.Generator` to stochastic functions.
Do not change global random state.
For each behavior change, add focused tests to the owning package.
Put tests of cross-package workflows in `examples/tests`.

Document modules and callables with PEP 257 docstrings in the NumPy style used
by the API reference. Explain each public function, class, method, or property's purpose and contract.
Describe its behavior first, then the mechanism, assumptions, and limits that explain that behavior. Include
`Parameters`, `Returns` or `Yields`, and verified `Raises` sections whenever
they apply. Record array orientation and shape, units, accepted conventions,
sentinel values, side effects, and important algorithmic semantics. Add
`Notes`, `Examples`, `References`, and `See Also` when they help a caller use
the API correctly. Nontrivial private helpers and executable example entry
points require the same practical explanations, even when they are omitted
from the public API reference. Verify every documented statement against the
Python implementation.

The Python workspace uses local verification scripts for continuous integration (CI) equivalent checks. From `PythonPort`, prepare the locked environment
and run the relevant local test script while editing:

```shell
uv sync --locked --all-packages --group dev --group docs
uv run python run_all_tests.py packages/designopt-core/tests
uv run nox -s security
```

The security session runs the repository source-policy scan, Bandit over the
shipped Python and release tooling, and a strict `pip-audit` of exact hashed
third-party requirements exported from `uv.lock`. Treat a clean result as
time-bounded evidence, not a claim that the code or dependency graph is
vulnerability-free.

Before requesting review, run `uv run python run_local_quality_checks.py` and
inspect its JUnit and coverage output below `artifacts/`. Before a release or
important handoff, choose a fresh evidence bundle:

```shell
uv run python run_pre_release_checks.py \
  --artifact-root artifacts/pre-release/my-candidate-01 --fail-on-skips
```

The composed gate checks source, types, dependencies, public API policy, documentation, isolation, installed archives, tests, and coverage.
Installed archives include wheels and source distributions (sdists).
A separate coverage floor applies to release tools.
Optional external comparison is selected separately and cannot qualify a release.
Skipped stages, focused test paths, and a dirty source tree produce diagnostic reports only.
Each stage has a timeout, timestamps, declared outputs, safe environment fields, and a retained log.
Qualification retains release-tool coverage as Extensible Markup Language (XML).
It retains performance reports as JavaScript Object Notation (JSON) and Hypertext Markup Language (HTML).
It also retains artifact hashes and unsigned provenance for independent review.
It also retains a CycloneDX software bill of materials (SBOM). Nox sessions remain available for focused isolation checks,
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
The stream probe must also meet a measured retained-byte limit.
If the performance runner returns a nonzero status, treat the release gate as failed. Full-history evidence requires
public retained populations and aligned objectives. Streaming family evidence checks
validity, order, uniqueness and a hand-computed initial prefix; it does not claim
contiguity of every large consumed prefix.

Record component changes under `## Unreleased` in the owning
`packages/<distribution>/CHANGELOG.md`; app changes belong in
`apps/designopt-xray/CHANGELOG.md`. The root `CHANGELOG.md` describes the
metadata-only umbrella's dependency selection. Every project is independently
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
The attestation requires an independent reviewer and a separate publication owner.
Do not rebuild archives between qualification and upload.
Pass the exact fresh bundle's `--report <artifact-root>/pre-release-report.json`
to every verification, template, and publication command.

Plot tests must use a noninteractive backend and close figures. Optional
dependencies belong behind actionable import errors. New library source files
and example code are MIT OR Apache-2.0.
