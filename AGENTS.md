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
- Define an unfamiliar term once, where the reader first meets it: the README or module docstring that owns the concept.
  When you define a mechanism, give its technical name. Elsewhere, use the term or link to its definition.
- Expand an uncommon abbreviation at first use in each file.
- Simplify the surrounding language, not the technical content.

# Documentation

Documentation exists to be read. Write for a user who reads `help()`, rustdoc, or a README, not the source.
For each paragraph, ask: would a user read this, and does it change what they do or understand? If not, delete it.

- One home per fact. State each fact once per implementation, as close as possible to the code it describes.
  Put a fact that a caller needs on a public item that `help()` or rustdoc shows, not only on a private module.
  Elsewhere, link to it. Do not copy it.
  DesignOptPy and DesignOptRs are documented independently. Repetition between them is acceptable.
- Do not restate what the code shows. Explain why: the purpose, the choice over alternatives, the assumptions, and the limits.
- A function or class docstring has:
  - a one-line summary and, at most, one short paragraph;
  - the inputs, outputs, and errors, with types and numerical domains;
  - a Notes section only for a "why" that the code cannot show.
  Keep the prose (summary, paragraph, and Notes) to one screen. If it is longer, move theory to the module docstring and status meanings to the result type.
  The lists of parameters, attributes, and errors can grow with the number of options. Keep each entry short.
  Follow language-specific guidance on the format.
- Explain the theory of an algorithm once, in its module docstring: the principle, assumptions, and limits.
  Do not put defaults, numbers, or status meanings there. They belong in the option and result docs, next to the code that sets them.
  When you correct a theory explanation, check the copy in the other implementation.
- Describe the meaning of each status and flag once, on the result type. A solver docstring states only what differs.
- Show, do not tell. Prefer a short runnable example to a paragraph of prose.
  An example script holds its explanation in its own module docstring. An examples README is an index.
- A README says why a user should care and what they can do, then shows installation and a minimal example.
  It links to the details. It does not reproduce the API.
- Edit or delete. Do not append. When code changes, rewrite or remove the text that it affects.
  Do not keep caveats that record history. The CHANGELOG and Git hold the history.
- If code and documentation disagree, examine the intended contract.
  If that contract is not clear, ask the user before you change the behavior.
- A test docstring follows the rules of other function docstrings. It adds one line that states the regression that the test protects against.
- Keep one CHANGELOG per implementation. Write one short entry per user-visible change: behavior, feature, or option.
- Put README images in a `media/` folder of each implementation. Generate each image with a checked-in script.
  Keep each image under 2 MB. Git keeps every version of a binary file, so large images grow the repository permanently.
  Link images with relative paths, except in READMEs that PyPI shows. PyPI cannot resolve relative paths,
  so those READMEs use `https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/<path>`.

# Tests

Keep tests to a minimum. Their goal is to increase confidence in changing code safely, not to create additional work.
- Tests should be used to verify behavior.
  If a code change keeps the same behavior of the code under test, the test must not fail because of that change.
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
- Do not set time limits on QA commands, test runs, or waits in tests.
  After a failure, rerun only the failed tests or stage, not the full suite.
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
  Exception: an implementation may ignore an input that a callback protocol or an external framework requires. Its doc says so in one phrase, such as "Not used by this policy."

# Terminology

- As nouns, write "solution spaces" and "physical feasibility" (no hyphen). As compound adjectives, keep the hyphen: "solution-space study". Interface names such as `"physical-feasibility"` keep their spelling. "Solution-compensation spaces" has the one hyphen.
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
