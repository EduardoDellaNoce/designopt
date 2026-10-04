# Security and trust boundaries

Use the source host's private vulnerability-reporting feature when available.
Include affected versions, a minimal reproduction, impact, and proposed
mitigation. Never put exploit details or sensitive data in a public issue. If no private feature or listed security address exists, open a public issue requesting only a private contact channel.
Wait for that channel before sending details.
The project does not claim an unconfigured security mailbox.

## Executable inputs

Optimization, sampling, mapping, and X-Ray evaluator callbacks execute normal
Python code with the current process's permissions. A callback is a caller-supplied function or callable object.
Only load callback modules and saved model files from trusted sources. Pickle, joblib, arbitrary Python
modules, and other executable model formats are outside the package's safe
untrusted-input contract, the rules for safely reading untrusted input.
Pickle and joblib can reconstruct Python objects and execute code during loading.

## Structured-file limits

- The spreadsheet-literal parser never calls `eval` or executes input expressions.
  It limits text, nesting, and produced elements.
- General workbook and batch readers accept `WorkbookReadLimits`, bounding
  bytes, rows, columns, cells, and cell text before creating large in-memory arrays.
- X-Ray applies `XRayResourceLimits` to workbook ZIP archive and Extensible Markup Language (XML) expansion,
  worksheets, variables, quantities, projection pairs, and evaluated samples.
  Theme XML uses `defusedxml` from the `io` extra, a named optional dependency set.
- Comma-separated values (CSV) exports prefix formula-like text so common spreadsheet applications do
  not interpret it as a formula by default.
- Run archives enforce contained paths, reject collisions, and recursively check targets of filesystem links.
  These links include symbolic links and Windows reparse points.
  A per-run cross-process lock allows one process at a time to finalize same-run files.
  A separate lock allows one console-redirection operation at a time within a process.

These controls protect resources and integrity; they do not sandbox executable code.
Before explicitly raising a limit, understand the data and expected work.

## Release evidence

The local pre-release gate is a required release check.
It records source identity, exact generated-file hashes, environment, stage statuses and logs, and unsigned provenance.
A hash is a fingerprint calculated from file bytes. Provenance records where the files came from.
It also records a CycloneDX software bill of materials (SBOM), a dependency inventory. A
report with a missing, failed, skipped, or timed-out required stage, stale required output,
or changed artifact bytes cannot verify those checks.
Current uncommitted changes can enter the tested private source snapshot.
Publication also requires successful `--release-support` checks and independent approval.
The publisher verifies the declared-output contract, the rules for required generated files.
The publisher binds every path claimed fresh to the retained Secure Hash Algorithm 256-bit (SHA-256) inventory.
SHA-256 computes a 256-bit fingerprint for each file so changed bytes can be detected. Unsigned provenance
is evidence for independent review, not an identity guarantee or automatic
authorization to publish.

## Local security gate

Run `uv run nox -s security` from `PythonPort`. Nox organizes checks into named sessions.
The dedicated security session executes
the source-policy scan against discovered distribution `src` directories,
PythonPort `tooling` and PythonPort root scripts. It does not scan
the source-example
scripts. That scan rejects the configured dynamic/deserialization calls,
literal credential-like assignments, and explicit `subprocess(...,
shell=True)`. Bandit checks Python source for common security issues.
It scans distribution sources and the listed release tools.
The dependency audit runs a
strict `pip-audit --disable-pip --require-hashes` scan of exact hashed
third-party requirements exported from `uv.lock`.
Pip-audit compares dependency versions with known vulnerability reports.
The lock file fixes dependency versions and their file hashes. Bandit's reviewed exclusions
(`B101`, `B404`, and `B603`) are explicit in `noxfile.py` and changes to that
set require security review. `run_pre_release_checks.py --release-support`
selects this bounded session with a retained log. A pass is time-bounded evidence from the
rules and advisory data available when it ran, not a guarantee that the code
or dependency graph is free of vulnerabilities. The dependency graph records which packages require other packages.

The custom source scan recognizes literal dotted call spellings; aliases and
runtime-selected targets are outside that scanner's guarantees. Bandit provides
a complementary alias-aware analysis. Release attestations are review records tied to exact file hashes.
They require distinct reviewer and owner labels.
They do not authenticate people or prove independence from the implementation author.
External review must establish those facts, as described in [the release policy](releasing.md).
