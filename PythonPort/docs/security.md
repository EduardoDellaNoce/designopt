# Security and trust boundaries

Use the source host's private vulnerability-reporting feature when available.
Include affected versions, a minimal reproduction, impact, and proposed
mitigation. Never put exploit details or sensitive data in a public issue. If
the host exposes no private feature and the checkout/project metadata lists no
security address, open a public issue containing only a request for a private
contact channel and wait before sending details. The project does not claim an
unconfigured security mailbox.

## Executable inputs

Optimization, sampling, mapping, and X-Ray evaluator callbacks execute normal
Python code with the current process's permissions. Only load callback modules
and model artifacts from trusted sources. Pickle, joblib, arbitrary Python
modules, and other executable model formats are outside the package's safe
untrusted-input contract.

## Structured-file limits

- The inert spreadsheet-literal parser never calls `eval` and bounds text,
  nesting, and produced elements.
- General workbook and batch readers accept `WorkbookReadLimits`, bounding
  bytes, rows, columns, cells, and cell text before broad materialization.
- X-Ray applies `XRayResourceLimits` to workbook ZIP/XML expansion,
  worksheets, variables, quantities, projection pairs, and evaluated samples.
  Theme XML uses `defusedxml` from the `io` extra.
- CSV exports prefix formula-like text so common spreadsheet applications do
  not interpret it as a formula by default.
- Run archives enforce contained paths, reject collisions, check resolved
  symlink/reparse targets recursively, serialize same-run file commits with a
  per-run cross-process lock, and serialize process-wide console redirection.

These are resource and integrity defenses, not sandboxes. Raising a limit for
a large workload should be an explicit decision made only after the data and
expected work are understood.

## Release evidence

The local pre-release gate records the source identity, exact artifact hashes,
environment, stage statuses/logs, CycloneDX SBOM, and unsigned provenance. A
report with a dirty source tree, a missing/failed/skipped/timed-out required
stage, stale required output, or changed artifact bytes is not release-qualified.
The publisher verifies the exact declared-output contract and binds every path
claimed fresh to the retained SHA-256 inventory. Unsigned provenance
is evidence for independent review, not an identity guarantee or automatic
authorization to publish.

## Local security gate

Run `uv run nox -s security` from `PythonPort`. The required session executes
the source-policy scan against discovered distribution `src` directories,
PythonPort `tooling` and `policy`, and PythonPort root scripts. It does not scan
the source-example
scripts. That scan rejects the configured dynamic/deserialization calls,
literal credential-like assignments, and explicit `subprocess(...,
shell=True)`. Bandit scans distribution sources and the listed release tools.
The dependency audit runs a
strict `pip-audit --disable-pip --require-hashes` scan of exact hashed
third-party requirements exported from `uv.lock`. Bandit's reviewed exclusions
(`B101`, `B404`, and `B603`) are explicit in `noxfile.py` and changes to that
set require security review. The same session is a required, bounded
pre-release stage with a retained log. A pass is time-bounded evidence from the
rules and advisory data available when it ran, not a guarantee that the code
or dependency graph is free of vulnerabilities.

The custom source scan recognizes literal dotted call spellings; aliases and
runtime-selected targets are outside that scanner's guarantees. Bandit provides
a complementary alias-aware analysis. Release attestations bind hashes and
require distinct reviewer/owner labels, but do not authenticate people or prove
independence from the implementation author; that remains an external review
responsibility described in [the release policy](releasing.md).
