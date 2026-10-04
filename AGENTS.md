# Language

Write in plain technical English, leaning toward Simplified Technical English (STE) principles:
- Use short, direct sentences, preferably 20 words or fewer.
- Use active voice and direct commands for instructions. Give one instruction per sentence.
- Put conditions before the actions they control.
- Use simple, precise words. Avoid idioms and vague wording.
- Use consistent terminology. Use the same technical term for the same concept throughout. Keep technical terms that improve precision.
- Define unfamiliar terms and expand abbreviations at first use in each standalone file or function.
- Simplify the surrounding language, not the technical content.
- Always explain both behavior and theory.
  Explain behavior first. Describe what happens, the inputs and outputs, and the conditions that affect the result.
  Then explain the theory. Describe why the behavior occurs, including the relevant principles, mechanisms, assumptions, and limitations.
  Connect the theory directly to the behavior it explains.
- Make every report and question self-contained, with enough context for the user to understand it by itself. Additionally, always point to where the current subject of discussion is in the code.


# Repository structure and helper functions

- Do not add new folders at the repository root.
  Add a new folder at the repository root only if the user tells you to add it.
  Put new files in the existing component structure.
- Do not use generic helper packages.
  Do not add utilities that duplicate existing utilities.
  Examine the repository for existing utilities first.
- Apply the production requirements when you move a helper into a file for that helper.
  Include the full help header and license block in each new helper file.
  Use the repository format for the header and license block.
  Add tests that examine each new helper independently.

# Documentation

- Make sure that the documentation agrees with the implementation.
  Do not make the documentation shorter as an alternative to this check.
- Apply the production documentation requirements to new test files and test functions.

# Behavior and code changes

- Compatibility with older versions is not necessary for interfaces.
  Do not add aliases or shims only for backward compatibility.
  When you change an interface, update all maintained callers, tests, and documentation together.
  Make sure that these changes agree with each other in the current version.
- When you change the code structure, keep the same behavior and semantic signals.
  Keep the existing default values.
  If the documentation and behavior disagree, examine the intended contract.
  If that contract is not clear, get instructions from the user before you change the behavior.
- Orchestrators that use the console can call smaller helper functions with no console output.
  You can do tests of these helper functions without side effects.
- Give each helper one options structure that contains only the necessary values.
  Do not also pass the same options or values in additional arguments.
  If an options structure does not change in a loop, make it before the loop.
- Before you complete a change, examine the applicable counterpart code paths.
  Where applicable, include the box/component, objective/constraint, and exploration/consolidation paths.

# Local checks, figures, and paths

- Do all project quality assurance and CI-equivalent qualification locally.
  Do not add or restore GitLab CI, GitHub Actions, or other hosted CI workflows for this repository.
  Use the applicable local test lanes for specialized checks.
  Keep the results of these checks in the ignored `artifacts` directory.
- Add tests that examine the behavior you change.
  When you move a helper into a file for that helper, add tests that examine it directly.
  Do not give test functions names that can shadow production functions.
- Do not change global plotting defaults.
  Apply figure formatting to the applicable figure, axes, and legend.
  Do not show figures from automated tasks.
  Remove these figures after use.

# Test requirements

A test must examine observable behavior of the code under test.
The test must control the inputs to that code.
If a code change keeps the same behavior, the test must not fail because of that change.
For the full audit and examples, refer to `.agent-doc/test-suite-audit.html`.

## Tests that are not permitted

- Do not use test assertions to examine repository content or project processes.
  This rule includes the text in README files, CHANGELOG files, and documentation.
  It also includes dates, file existence, file counts, line-count limits, version strings, license headers, CI configuration, and naming conventions.
  Do not compare `__all__`, property lists, or method lists with `==`.
  Put lint rules in the lint stage.
- For normal additions, do not make manual changes to manifests, allowlists, counts, or ratchets a test requirement.
  Normal additions include tests, functions, options, files, benchmarks, and dependencies.
  Do not assert a fixed total, such as `len(...) == 58`.
- Do not use AST scanners or import scanners in the test suite for architecture checks.
  For Python, use the import-linter contracts.
- Do not examine production source text or runner source text for literal code fragments in tests.
- Do not assert only that a fixture contains what the test put in it.
  Do not use assertions that only copy the inputs.
  Do not assert that a constant equals the literal value that defines it.
  Do not assert that a module name equals its import name.
  Assertions such as `assert X is X` are errors.
  Conditional checks such as `if handle exists then verify` are also errors.
- Do not assert fixed text for full error messages, warning messages, or log messages.
  Do not assert fixed legend text, title text, button text, or display-format strings.
  Do not assert on internal CPython identifiers.
  Use a project error identifier or a stable token.
- Do not use snapshots of implementation details as test requirements.
  These details include the sequence of struct fields, private fields, and private helper functions.
  They also include tableau sequences, stencil sequences, and evaluation-point sequences.
  Do not use patching to assert internal call counts or call sequences.
  Do not assert fixed figure counts or artist counts.
  Do not assert a fixed sequence of random number generator draws.
  Do not assert on private matplotlib attributes.
- Do not write a second implementation of the algorithm to calculate the expected result.
  Use a literal result from a manual calculation, an analytic solution, or an invariant with a tolerance.
- Do not compare floating-point values for exact equality.
  Do not use a machine-epsilon tolerance for computed values.
  Use a tolerance that is correct for the arithmetic.
- Do not use wall-clock time, elapsed time `> 0`, or recursion limits as test requirements.
- Do not change global state without a procedure that always restores it.
  This rule includes the current folder (`cd`).
  It also includes `np.random.seed`, `sys.path.insert`, environment variables, and the matplotlib backend at module scope.
  Restoration is also necessary for writes into the live repository tree.
- If a dependency is missing, do not pass the test without a clear message.
  Do not skip the test without a clear message.
  Do not use a branch that passes without a check of observable behavior.
  If you skip a test, include a message that gives the cause.
  You can also inject the dependency so that you can do the test in all environments.
  Do not skip a test because a mandatory dependency is missing.
- Do not do full pipeline runs in unit tests.
  These pipelines include documentation builds and release, package, and installation cycles.
  They also include performance probes, the full smoke registry, and each tutorial as a subprocess.
  Use the dedicated test lanes for these pipelines.

## Test practices

- Use a test name that identifies the behavior.
  Make assertions about that behavior only.
  Use different tests for different concerns.
- Use small fixtures that you make manually.
  Write the expected values as literals.
- Assert invariants and properties.
  Do not assert incidental structure.
  Examples include in-box results, monotonicity, feasibility, set equality, and subset checks for labels.
- Assert that the necessary fields or symbols exist.
  Use a subset check.
  Do not assert equality of ordered lists.
- Inject collaborators, such as a solver, sampler, logger, or clock, through options.
  Use this method to prevent path shadowing and global patching.
- Use `pytest.raises` with project identifiers or parameter names.
- Restore all state that a test changes.
  Use fixtures or `try-finally` for restoration.
- If a prerequisite is missing, report a clear failure.
  Do not report success.
