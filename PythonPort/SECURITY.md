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
- The X-Ray workbook reader applies `InputLimits` (file, archive, expansion, worksheet, text, and literal limits)
  and the X-Ray sheet-count and theme-size limits before it reads worksheet data.
  These input limits are input-security validation of untrusted files, not resource caps on the work.
  An X-Ray projection request admits at most 2,000,000 total samples (pairs times samples per pair), checked before
  the evaluator is called. `XRayWorkPlan` and `XRayOptimizationWorkPlan` record exact counts of the planned work for
  inspection; no memory, row, panel, raster, or byte limit rejects work, rendering, or exports, and an
  oversized request raises `MemoryError`. The background job stops at its next check after its wall-time deadline.
  A caller sets a larger X-Ray workbook or deadline limit directly; no confirmation text or trusted destination
  applies.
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

`run_security_checks.py` is the one security entry point. Run it from `PythonPort` with
`uv run python run_security_checks.py`, or run `uv run nox -s security`, which calls it in a locked environment.
It runs three checks and fails when any of them fails:

- Bandit scans the source of every workspace project, PythonPort `tooling`, and the PythonPort root scripts.
  It reports common security problems, such as `eval`, `exec`, unsafe deserialization with `pickle`, `marshal`,
  or `yaml.load`, `subprocess` calls with `shell=True`, and hard-coded passwords.
  Its reviewed exclusions are `B101` (`assert` statements), `B404` (importing `subprocess`),
  and `B603` (`subprocess` without a shell). They live in `run_security_checks.py`; changing them requires security review.
- A credential-name check rejects a nonempty string literal assigned to `api_key`, `apikey`, or `private_key`
  in any letter case. Bandit's hard-coded password rules (`B105`, `B106`, and `B107`) match names that contain
  `password`, `pass`, `pwd`, `token`, or `secret`, so they miss these three names.
- `pip-audit --disable-pip --require-hashes` checks the exact hashed third-party requirements exported from `uv.lock`
  against vulnerability advisories. This check needs network access.

With file or folder arguments, the command scans only those paths and skips the dependency audit,
because the lock belongs to the whole workspace.
The source-example scripts are outside this scan.
`run_pre_release_checks.py --release-support` runs the security session and retains its log.
A pass records evidence from the rules and advisory data available when the checks ran.
It does not guarantee that the code or dependency graph has no vulnerabilities.
[CONTRIBUTING.md](CONTRIBUTING.md#qualify-a-candidate) explains the package and release-support checks.
