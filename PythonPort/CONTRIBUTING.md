# Contributing

Keep changes inside the owning component distribution or application and preserve the
dependency graph documented in `docs/architecture.md`. Cross-module imports
must use the public `designopt.*` namespace. Do not add
`designopt/__init__.py`, because `designopt` is a PEP 420 namespace shared by
the library and application wheels.

Public APIs use snake_case, complete type hints, sample-major arrays, and
validated dataclasses. Stochastic functions receive an explicit
`numpy.random.Generator` and must not mutate global random state. Add focused
tests to the owning package for every behavior change; cross-package workflows
belong in `examples/tests`.

Document modules and callables with PEP 257 docstrings in the NumPy style used
by the API reference. A public function, class, method, or property must explain
its purpose and contract rather than merely restate its name. Include
`Parameters`, `Returns` or `Yields`, and verified `Raises` sections whenever
they apply. Record array orientation and shape, units, accepted conventions,
sentinel values, side effects, and important algorithmic semantics. Add
`Notes`, `Examples`, `References`, and `See Also` when they help a caller use
the API correctly. Nontrivial private helpers and executable example entry
points require the same practical explanations, even when they are omitted
from the public API reference. Verify every documented statement against the
Python implementation.

The Python workspace deliberately uses local verification scripts rather than
GitHub Actions or GitLab CI. From `PythonPort`, prepare the locked environment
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

It composes the source, typing, dependency, public API policy, documentation, isolation, installed
wheel/sdist behavior, test, and coverage gates that protect the whole
workspace, including a separate release-tool coverage floor. Optional external
comparison is selected separately and is nonqualifying. Skipped-stage and
focused-path reports are diagnostic only and do
not qualify a release; neither does a dirty source tree. Each stage has a
timeout plus timestamps, declared outputs, safe environment fields, and a
retained log. Qualification retains release-tool coverage XML, performance
JSON/HTML, artifact hashes, a CycloneDX SBOM, and unsigned provenance for
independent review. Nox sessions remain available for focused isolation checks,
including `uv run nox -s release_tools`.
Plain `uv run nox` selects Python-local sessions. The composed pre-release command
above is the recommended complete local qualification runner.

Stages own their full worker scope. A parent that exits while descendants remain
fails the stage and its workers are terminated. Cancellation and infrastructure
exceptions retain a terminal, nonqualifying report without requiring SBOM creation.

The composed gate allocates and cleans a fresh execution tree under the system
temporary directory. Select a short local parent with
`--environment-root <short-parent>` when needed, especially on Windows.
Nox environments and transient build/test files use that tree while reports,
logs, tested distributions, and hashes remain under `--artifact-root`.
Concurrent runs use separate execution trees; completed evidence bundles must
still be unique.

Performance JSON/HTML is qualifying evidence, not an informational benchmark.
Every v4 probe must pass paired-size operation scaling, correctness reference,
tolerance and checksum, traced-memory, and calibrated wall-time checks; the
stream probe must also pass a measured retained-byte ceiling. Treat a nonzero
performance runner result as a failed release gate. Full-history evidence requires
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

`publish_qualified_artifacts.py` verifies the exact archives and every retained
evidence hash and does nothing else by default. Publication requires explicit
`--publish` plus a structured, byte-bound attestation from an independent
reviewer and a distinct publication owner; never rebuild archives between
qualification and upload.
Pass the exact fresh bundle's `--report <artifact-root>/pre-release-report.json`
to every verification, template, and publication command.

Plot tests must use a noninteractive backend and close figures. Optional
dependencies belong behind actionable import errors. New library source files
and example code are MIT OR Apache-2.0.
