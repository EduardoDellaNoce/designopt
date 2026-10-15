# Project priorities

- Education and clear understanding are the first priority.
  A reader should understand what a method does and why it works.
  Keep the defining algorithm steps and decisions visible.
- Performance and useful flexibility are the second priority.
  Avoid unnecessary work.
  Expose meaningful scientific choices.
  Use clear, strong defaults.
- Correct mathematics and truthful result signals are required.
  Do not trade these requirements for another priority.
- Prefer solutions that are simple to understand and maintain.
  Do not treat fewer lines, more helpers, or more abstraction as automatic improvements.
  Some repeated control flow is acceptable when it makes distinct algorithms easier to understand.

# Language

Write in plain technical English, leaning toward Simplified Technical English (STE) principles:
- Use short, direct sentences, preferably 20 words or fewer.
- Use active voice and direct commands for instructions. Give one instruction per sentence.
- Use declarative statements for explanations.
- Prefer concrete technical subjects.
- Use simple, precise words. Avoid idioms and vague wording.
- Use consistent terminology. Use the same technical term for the same concept throughout. Keep technical terms that improve precision.
- Define unfamiliar terms at first use in each standalone file or function.
  Expand uncommon abbreviations at first use in each standalone file or function.
- After explaining an unfamiliar mechanism, introduce its technical name so the reader can learn and recognize it.
- Simplify the surrounding language, not the technical content.
- Always explain both behavior and theory.
  Explain behavior first. Describe what happens, the inputs and outputs, and the conditions that affect the result.
  Then explain the theory. Describe why the behavior occurs, including the relevant principles, mechanisms, assumptions, and limitations.
  Connect the theory directly to the behavior it explains.
- Every word should serve a purpose. Do not add words that do not contribute to the core message.
Make every report and question self-contained, with enough context for the user to understand it by itself. Always identify the relevant file and location. Use a file link and a line number or section name.


# Cost of code

- Every file, helper, option, test, comment, and record has a reading cost.
  State what each addition buys in correctness, capability, or understanding.
  Prefer removing or merging a layer to adding one.

# Repository structure

- Add a new folder at the repository root only if the user tells you to add it.
  Put new files in the existing component structure.

# Code structure

- Keep the algorithm and its decisions visible in the public entry point, in reading order.
- Give each helper a meaningful responsibility: computation, validation, state management, or a shared policy.
  Do not add a helper that only forwards a call.
  Use direct construction when it clearly expresses the result.
- Build loop-invariant structures before the loop.
- Validate inputs and callback outputs once, at the public boundary.
- Search for an existing utility before you write one. Do not add generic helper packages.

# Documentation

- Make a README explain the method first: equations, a worked example, options grouped by scientific choice, and result signals.
- State each contract once and refer to it. Keep documentation and code in agreement.
  Do not delete a contract statement to avoid this check.
- Record each user-visible change under `Unreleased` in the CHANGELOG of the changed component.
  Correct entries that a later change supersedes.
- State the supported input and output domain of each numerical method in its documentation.

# Behavior and code changes

- A result signal is truthful when it claims nothing that the run did not establish.
  Signals include statuses, flags, exit reasons, counts, and provenance records.
- During refactoring, preserve mathematical results, result meanings, truthful signals, scientific defaults, and teaching capabilities.
  A scientific default is a default that affects solution quality, such as a sample count, a tolerance, or a search policy.
  Get approval from the user before you change any of these.
  Approval of a structural change does not approve a change to any of these.
- You can change other observable behavior when the change makes the code easier to understand or maintain.
  Examples are guards, internal limits, option spellings, error types for invalid input, and retained diagnostics.
  Record each behavior change in the CHANGELOG, separately from structural changes.
- Preserve useful progress messages and their timing.
  Report progress while work occurs. Do not replay progress only after completion.
- If the documentation and behavior disagree, examine the intended contract.
  If that contract is not clear, get instructions from the user before you change the behavior.
- Compatibility with older DesignOpt versions is not necessary for interfaces.
  Do not add aliases or shims for older DesignOpt interfaces.
  When you change an interface, update all maintained callers, tests, and documentation together.
- Tutorials, examples, plots, and scientific summaries are maintained functionality.
  Preserve their useful explanations and analysis capabilities.
  Their defaults serve the learner. Automated callers pass small budgets and hidden figures.
  Do not remove a learning capability to simplify automation.
  Keep a clear, documented path for interactive learning.
- A performance improvement can change solution quality. State that tradeoff explicitly.
  Do not silently replace a more thorough default with a cheaper search policy.
- Put a resource limit only where input is untrusted or where a documented operational need exists.
  Untrusted input includes workbook and file readers and the X-Ray application.
  Enforce each limit in one layer and test it.
- Inside an algorithm, use its scientific budgets, such as iteration, evaluation, and enumeration budgets.
  Do not add policy objects, work ledgers, or memory estimators to algorithms.
  Document the memory and run-time cost of options that retain histories or snapshots.
  Choose defaults that keep this cost moderate.
  You can remove a limit that has no documented need. Record the removal in the CHANGELOG.
- Before you complete a change, examine the applicable counterpart code paths.
  Where applicable, include the box/component, objective/constraint, and exploration/consolidation paths.

# Decisions and audits

- Preserve agreed mathematical meanings and deliberately selected defaults.
  Do not change the current Python distribution boundaries without a concrete requirement.
- When you audit, first run each public entry point with its default options.
  Report those results before edge cases.
- When you fix a finding, fix its cause in the default route.
  Prefer one fix at the cause over one guard at each symptom.

# Local checks and figures

- Do all project quality assurance and CI-equivalent qualification locally.
  Do not add or restore GitLab CI, GitHub Actions, or other hosted CI workflows for this repository.
  Use the applicable local test lanes for specialized checks.
  Keep the results of these checks in the ignored `artifacts` directory.
- Keep behavior tests, static checks, and package qualification separate.
  Do not make static quality checks run the behavior test suite.
  Ordinary source checks must work without Git metadata.
- Calculate current source inventories and dependency relationships automatically.
  Do not require unrelated manual inventory updates for normal changes.
  Do not add or restore coverage thresholds, exhaustive Python/Rust parity inventories,
  tracked verification totals, or asset-hash ratchets.
- Do not add or restore general performance calibration gates.
  Keep performance measurements scoped to a concrete operation and question.
- Do not show figures from automated tasks. Remove these figures after use.

# Tests

A test must examine observable behavior of the code under test.
The test must control the inputs to that code.
If a code change keeps the same behavior, the test must not fail because of that change.

- Add tests that examine the behavior you change. Preserve tests for numerical behavior.
- Put each test in the test folder of the component that owns the code under test.
  Name test files and tests after the behavior they protect. Never name them after an audit, a review, or a date.
  Put a regression test in the suite of the code it protects.
- Test one concern per test. Test a helper through the public behavior that uses it.
  Add direct tests only when the helper has its own mathematical contract, such as a geometric predicate or a quadrature rule.
- Give each optimizer and sampler a seeded test of result quality against an analytic answer.
- Pass collaborators, such as a solver, sampler, logger, or clock, through existing inputs.
  Do not shadow paths or patch globals.
  Add a test-only option to a public function only for nondeterminism, an external backend, or a licensed product.
  Say so in its help.
- Do not give test functions names that can shadow production functions.
- In test code, comment only on expected values, invariants, and tolerances.
- Use small fixtures that you make manually.
  Take literal expected values from a manual calculation, an analytic solution, or an invariant with a tolerance.
- Compare computed floating-point values with a tolerance that is correct for the arithmetic.
  Do not use exact equality or a machine-epsilon tolerance.
- Assert invariants and properties, such as in-box results, monotonicity, feasibility, and subset relations.
- Restore each global state that a test changes. Use fixtures or `try-finally`.
  This includes the current folder, the path, random streams, warnings, environment variables, figures, and writes into the repository tree.
- If a product or dependency is missing, fail with a message that names it, or inject the dependency.
  Never report success for a missing prerequisite.
- Run release, package, and installation cycles, documentation builds, performance probes, the full smoke registry,
  and tutorial subprocesses in their dedicated lanes, not in unit tests.

Do not assert:
- Repository content or project processes: README, CHANGELOG, or documentation text, dates, file existence or counts,
  line counts, version strings, license headers, CI configuration, or naming conventions. Put these rules in the lint stage.
- Fixed totals, such as `len(...) == 58`, or manual manifest, allowlist, count, or ratchet updates for normal additions.
- Architecture through source or import scanning, or literal code fragments in production or runner source.
  The Python import-linter contracts own architecture.
- Tautologies: copied inputs or fixtures, a constant against the literal that defines it,
  checks guarded by handle existence, or branches that pass without a check.
- An expected value from a second implementation of the algorithm.
- Full fixed text of error, warning, or log messages, or of legends, titles, buttons, or display formats.
  Use a project error identifier or a stable token.
- Ordered lists of fields or symbols. Use a subset check.
- Implementation details: field order, private fields or functions, tableau, stencil, or evaluation-point sequences,
  call counts or call sequences, figure or artist counts, or random-draw sequences.
  Do not change production structure only to fit a test.
- Wall-clock time, elapsed time greater than zero, or recursion limits.

# Python implementation

These rules add to the rules above for `PythonPort`.

- Use the local scripts in `PythonPort/CONTRIBUTING.md`. Check architecture with the import-linter contracts.
- A test oracle is the source of a test's expected value.
  The test name states the behavior. Add a docstring to a test only when its oracle needs an explanation,
  such as an analytic derivation or a tolerance argument.
- Use `pytest.raises` with project exception types or parameter names.
- Do not compare `__all__`, property lists, or method lists with `==`. Do not assert totals such as `len(...) == 58`.
- Do not assert that a module name equals its import name. An assertion such as `assert X is X` is an error.
- Do not assert on CPython internal identifiers or private matplotlib attributes.
- Restore `np.random` state, `sys.path`, environment variables, and the matplotlib backend.
  Do not change them at module scope.
