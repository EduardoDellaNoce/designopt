# Structure and helpers
- Keep the repository root free of new subdirectories. Unless the user
  explicitly requests a new top-level folder, place new files within an
  existing owning directory.
- Avoid generic helper packages and duplicate utilities. Search first; keep
  broadly reusable validators in one shared place, updating callers and
  tests.
- Treat extraction as production work: every new helper needs the full
  repository-style help/license header and focused independent tests.

# Documentation
- Verify documentation against the implementation instead of shortening it.
- Document new test files and test functions to the same standard as production
  functions.

# Behavior and refactoring
- API design does not need to preserve compatibility with older versions.
  Do not add aliases or shims solely for backward compatibility.
  When an interface changes, update all maintained callers, tests, and
  documentation together so the current version remains internally consistent.
- Preserve behavior and semantic signals while refactoring. Preserve existing
  defaults. If documentation and behavior conflict and the intended contract
  is unclear, ask before changing behavior.
- Console-aware orchestrators may call smaller, silent helpers that can be 
  tested without side effects.
- Give each helper one scoped options structure containing only what it needs;
  do not also pass duplicate standalone options or values. Build invariant
  option structures outside loops.
- Check obvious counterpart paths before finishing a change, especially
  box/component, objective/constraint, and exploration/consolidation flows.

# Tests, figures, and paths
- All project QA and CI-equivalent qualification is executed locally. Do not
  add or restore GitLab CI, GitHub Actions, or another hosted CI workflow for
  this repository. Use the relevant local check lanes, retaining their
  evidence below the ignored `artifacts` directory.
- Add meaningful tests for changed behavior and direct tests for
  extracted helpers. Do not name test functions so they can shadow production
  functions.
- Do not change global plotting defaults. Apply formatting to the specific figure,
  axes, and legend; keep automated figures invisible and clean them up.

# Writing tests: what a test must assert
A test asserts observable behavior of the code under test on inputs the test
controls. If a change with identical behavior would fail the test, the test is
wrong. Full audit with examples: `.agent-doc/test-suite-audit.html`.

Do not write tests that:
- Assert on repository content or process: README/CHANGELOG/docs wording,
  dates, file existence or counts, line-count caps, version strings, licence
  headers, CI config, naming conventions, or `__all__`/property/method lists
  compared with `==`. Lint rules belong in the lint stage, not the test suite.
- Require a hand-edited manifest, allowlist, count, or ratchet to be updated
  for an ordinary addition (a new test, function, option, file, benchmark,
  dependency). Never pin a magic total (`len(...) == 58`).
- Encode architecture as AST/import scanners in the test suite; use the
  import-linter contracts.
- Grep production or runner source text for literal code fragments.
- Assert the fixture the test itself built, echo inputs back, assert a
  constant equals its own literal, or assert a module's name equals the name
  it was imported by. `assert X is X` and `if handle exists then verify` are
  bugs.
- Pin prose: full error/warning/log sentences, legend/title/button text,
  display-format strings, CPython internal identifiers. Assert an owned error
  identifier or a stable token instead.
- Snapshot implementation details: struct field order, private fields or
  helpers, tableau/stencil/evaluation-point order, internal call counts or
  call sequences via patching, exact figure/artist counts, exact RNG draw
  replay, matplotlib private attributes.
- Re-implement the algorithm to compute the expectation (mirror tests). Use a
  hand-computed literal, an analytic solution, or an invariant with tolerance.
- Compare floats exactly or with a machine-epsilon tolerance on computed
  values; use a tolerance justified by the arithmetic.
- Depend on wall-clock time, elapsed `> 0`, or recursion limits.
- Mutate global state without guaranteed restore: `cd`, `np.random.seed`,
  `sys.path.insert`, env vars, matplotlib backend at module scope, writing
  into the live repository tree.
- Silently pass or skip when a dependency is missing. A vacuous branch that
  passes without a check is worse. Skip explicitly with a reason, or inject
  the dependency so the test runs everywhere. Never skip-guard a mandatory
  dependency.
- Run whole pipelines inside unit tests: docs builds, release/package/install
  cycles, performance probes, the full smoke registry, every tutorial as a
  subprocess. Those belong in their dedicated lanes.

Write tests that:
- Name the behavior and assert exactly that; split omnibus tests by concern.
- Use small hand-built fixtures with expected values written as literals.
- Assert invariants and properties (in-box, monotone, feasible, set equality,
  subset of labels present) rather than incidental structure.
- Check presence of required fields/symbols with a subset check, never
  ordered equality.
- Inject collaborators (solver, sampler, logger, clock) as options so no path
  shadowing or global patching is needed.
- Use `pytest.raises` on owned identifiers or parameter names.
- Restore any state they touch via fixtures/`try-finally`.
- Fail loudly when a prerequisite is absent instead of reporting green.
