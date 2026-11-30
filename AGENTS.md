# Project priorities

- Education and clear understanding are the first priority.
  A reader should understand what a method does and why it works.
  Keep the defining algorithm steps and decisions visible.
- Performance and useful flexibility are the second priority.
  Expose meaningful choices. Use clear defaults that work the best on most cases.
- Correct mathematics and truthful result signals are required.
  Do not trade these requirements for another priority.
  When there is a reasonable tradeoff between accuracy and speed, consider creating an option to allow the faster-but-less-accurate version to be used (with default off).
- Prefer solutions that are simple to understand and maintain.
  Do not treat fewer lines, more helpers, or more abstraction as automatic improvements.
  Some repeated control flow is acceptable when it makes distinct algorithms easier to understand.
  Prefer removing or merging layers to adding new ones when that simplifies understanding. 
- High-level algorithms should have the option to keep diagnostic information. That includes 
  optional data that can be used for later inspection, time taken, history, counts, and others.

# Language

Always write in plain technical English, leaning toward Simplified Technical English (STE) principles:
- Use short, direct sentences, preferably 20 words or fewer.
- Use active voice and direct commands for instructions. Give one instruction per sentence.
  Use commands only for actions that the reader or caller must take.
- Use declarative statements for explanations.
  Describe behavior and theory with declarative statements.
- Prefer concrete technical subjects.
- Use simple, precise words. Avoid idioms and vague wording.
- Use consistent terminology. Use the same technical term for the same concept throughout. Keep technical terms that improve precision.
- Define unfamiliar terms at first use in each standalone file or function.
  Expand uncommon abbreviations at first use in each standalone file or function.
- After explaining an unfamiliar mechanism, introduce its technical name so the reader can learn and recognize it.
- Simplify the surrounding language, not the technical content.
- Explain both behavior and theory.
  Explain behavior first. Describe what happens, the inputs and outputs, and the conditions that affect the result.
  Then explain the theory. Describe why the behavior occurs, including the relevant principles, mechanisms, assumptions, and limitations.
  Connect the theory directly to the behavior it explains.
- State what each addition buys in correctness or capability.

# Documentation

- Whenever changing code, make sure the relevant documentation remains in agreement.
  If they disagree, examine the intended contract.
  If that contract is not clear, get instructions from the user before you change the behavior.
- Every function documentation must have, at minimum: 
  - a quick description of what it does;
  - the input and output domain of its numerical methods, when applicable; 
  - and what its inputs and outputs are (including optional ones);
  Test functions should additionally specify what regression they protect against.
  Follow language-specific guidance on how to do so. 
- Update CHANGELOG for behavior changes and new features or options.

# Tests

Keep tests to a minimum. Their goal is to increase confidence in changing code safely, not to create additional work.
- Tests should be used to verify behavior. Do not create tests that verify implementation details.
  If a code change keeps the same behavior, the test must not fail because of that change.
- Put each test in the test folder of the component that owns the code under test.
  Name test files and tests after the behavior they protect.
- Do not give test functions names that can shadow production functions.
- Restore each global state that a test changes. Use fixtures, `try`/`finally`, or scope guards.
  This includes the current folder, the path, random streams, warnings, environment variables, figures, and writes into the repository tree.
- Use small fixtures whenever possible. Create simple-to-understand tests that cover each one desired behavior.
- If a product or dependency is missing, fail with a message that names it, or inject the dependency.
- Do not show figures from automated tasks. Remove these figures after use.

# Reports

When you consider writing a report (when making a plan, or after an audit, or after long-running work, among others), write that as html inside a subfolder in the `.agent-docs` folder. Make it dark mode friendly, easy to navigate and parse, and comprehensive.
Make sure no folder with the same name is present. The naming scheme for the folder is `YYYY-MM-DD-<three-digit-index>_descriptive-name`, where `<three-digit-index>` is dependent on how many other folders were created in the same day (the first one should be 001, the second 002, and so on). 
If the report references data or files present in `.artifacts`, copy those to the report folder. Reference those copies instead. If you use links to files, use relative links so that they work even if the folder is moved.
Unless the user explicitly says otherwise, do not read files in `.agent-docs` you (or a subagent) did not write yourself.

# Quality Assurance

- Do all project quality assurance and CI-equivalent qualification locally.
  Use the applicable local tests for specialized checks.
  Write a file only if a later step or a report needs it. Otherwise, read the console output.
  Put generated files in a new folder in the ignored `.artifacts` directory, named `YYYY-MM-DD<-HH-MM-SS>_descriptive-name`.
  `.artifacts` is disposable scratch space. Anything in it can be deleted at any time.
  Delete your folder when the task ends. Copy results that matter to the report folder in `.agent-docs`.
- Keep behavior tests, static checks, and package qualification separate.
- Ordinary source checks must work without Git metadata.
- Calculate current source inventories and dependency relationships automatically. 
  Do not require unrelated manual inventory updates for changes.
  Do not add or restore coverage thresholds, exhaustive Python/Rust parity inventories,
  tracked verification totals, or asset-hash ratchets.
  
# Communicating with the user

- Make every report and question self-contained, with enough context for the user to understand it by itself. 
  Include background, what (may be) changed, what was (or can be) gained, and anything else relevant.
  Identify the relevant file(s) and location(s), including relevant lines when available. Use file links and line numbers or section names.
  Tie every reported number to its source file, when available.
- Check each claim when writing a report or asking a question.
- Include representative pictures for visual decisions.
  For comparisons, include pictures of the before and after.
  For issues, include pictures with the current problem highlighted.
- For necessary questions, ask one at a time, always one per message. Describe the problem and suggested options (and recommendation) comprehensively. Use summary lists for reading only.

# General Best Practices

- Preserve useful progress messages and their timing. Report work as it occurs.
- Compatibility with older DesignOpt versions is not necessary for interfaces.
  Do not add aliases or shims for older DesignOpt interfaces.
  When you change an interface, update all maintained callers, tests, and documentation together.
- In examples, tutorials, and similar scripts, keep a clear, documented path for interactive learning.
- A performance improvement can change solution quality. State that tradeoff explicitly.
  Do not silently replace a more thorough default with a cheaper policy.
- Treat result signals as behavior. A change that can alter a status or flag should ensure it remains the same, unless explicitly told otherwise.
- When a numeric test decides a category (rank, membership, convergence), report `+inf` as unavailable. Where relevant, state the supported magnitudes of functions.
- If `help` must excuse a name, an unused input, or a constant field, report it as a code defect. Do not only document it.

# Terminology

- It is "solution spaces" and "physical feasibility" (no hyphen). "Solution-compensation spaces" has the one hyphen.
- A good design meets all performance requirements. "Good" means only this. "Bad" means at least one performance requirement is violated.
- A physically feasible design meets all physical feasibility requirements. A physically infeasible design violates at least one.
- A valid design is both good and physically feasible.
- In solution-compensation spaces, the A-space holds the early-decision variables and the B-space holds the late-decision (compensation) variables. Always name them either A-space and B-space.


# Repository layout

- `designoptpy` holds DesignOptPy, the Python implementation.
  `designoptrs` holds DesignOptRs, the Rust implementation and its Python, Julia, and C++ interfaces.
  Each implementation has its own README, CHANGELOG, LICENSE-MIT, LICENSE-APACHE, NOTICE, and quality checks.
- Name packages after the convention of each ecosystem.
  PyPI distributions carry the implementation marker: `designoptpy`, `designoptpy-core`, and `designoptrs` (the Rust binding).
  The only exception is `designopt` in the `designopt` folder: a metadata-only meta-package that installs both implementations.
  Rust crates do not use an `-rs` suffix (Rust API Guidelines, C-CASE): `designopt-core`, `designopt-sso`, and so on.

# Python-specific Instructions

- Always specify types. Do not use generic `Any` or `object` if it can be avoided.
