# Security

## Report a vulnerability

Report suspected vulnerabilities through the source host's private
vulnerability-reporting feature when it is available to you. Include affected
versions, a minimal reproduction, impact, and any proposed mitigation. Do not
put exploit details or sensitive data in a public issue.

If the source host exposes no private reporting feature and no maintainer
security address is listed in the checkout or project metadata, open a public
issue containing only a request for a private contact channel. Wait for that
channel before sharing technical details. Use this route until the project configures and lists a security mailbox.

## Executable inputs

Optimization, sampling, mapping, and X-Ray evaluator callbacks execute normal Python code with the permissions of the current process.
A callback is a supplied function called during an operation.
The X-Ray `--evaluator MODULE:ATTRIBUTE` option imports and runs that module.
Only use callbacks, evaluator modules, and saved model files from sources you trust.
Loading pickle, joblib, arbitrary Python modules, or untrusted model artifacts
is outside the package's safe input contract, the rules for data that can be read without executing supplied code.
Pickle and joblib can reconstruct Python objects and execute code while loading.

## Structured-file limits

- The spreadsheet literal parser accepts only its documented data grammar and never calls `eval`.
  It does not execute Python expressions. Do not replace it with `eval`.
- `designopt.core.InputLimits` bounds file bytes, ZIP archive members and expansion, rows, columns, cells, text length,
  and literal nesting and elements. Workbook readers, the literal parser, and the SSO batch-table reader apply it
  before they create the related data.
- An Excel workbook is a ZIP archive containing Extensible Markup Language (XML) files.
  The `io` extra, an optional dependency group, uses OpenPyXL in read-only mode and defusedxml for workbook-theme XML.
- X-Ray checks archive, worksheet, and expansion limits before reading a workbook.
  `XRayResourceLimits`, `XRayWorkPlan`, and `XRayOptimizationWorkPlan` check planned projection and optimization work
  before the evaluator is called or owned arrays are allocated.
- Comma-separated values (CSV) exports prefix formula-like text so spreadsheet applications do not run it as a formula by default.
- Run archives require source and destination paths contained within their permitted roots.
  They reject path collisions, nested links, and reparse points.
  Reparse points are Windows filesystem references; junctions can redirect folder paths.
  A cross-process lock lets only one process commit file replacements for the same run at a time.
  Redirecting console output also occurs one operation at a time across the process.
  Create archives below a trusted directory with access controls.

These controls reduce accidental or hostile resource exhaustion and protect file integrity.
They do not sandbox executable code: a sandbox would restrict the code's access to the computer.
Treat any larger limit as a trusted-workload decision. Understand the data and expected work before raising one.

## Local security gate

Run `uv run nox -s security` from `PythonPort`. Nox runs configured check groups; a lane is one such group.
The session runs three checks:

- `run_security_checks.py` scans discovered distribution sources, PythonPort `tooling`, and PythonPort root scripts.
  It rejects configured dynamic-execution and deserialization calls, literal credential-like assignments,
  and `subprocess(..., shell=True)`. It recognizes literal dotted call spellings only.
- Bandit checks the same production and release-tool sources for common security patterns and follows aliases.
  Its reviewed exclusions `B101`, `B404`, and `B603` live in `noxfile.py`; changing them requires security review.
- `pip-audit --disable-pip --require-hashes` checks the exact hashed third-party requirements exported from `uv.lock`
  against vulnerability advisories.

The source-example scripts are outside this scan.
`run_pre_release_checks.py --release-support` runs the security session and retains its log.
A pass records evidence from the rules and advisory data available when the checks ran.
It does not guarantee that the code or dependency graph has no vulnerabilities.
[CONTRIBUTING.md](CONTRIBUTING.md#publish) explains the release evidence and approval records.
