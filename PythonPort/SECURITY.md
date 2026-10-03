# Security

Report suspected vulnerabilities through the source host's private
vulnerability-reporting feature when it is available to you. Include affected
versions, a minimal reproduction, impact, and any proposed mitigation. Do not
put exploit details or sensitive data in a public issue.

If the source host exposes no private reporting feature and no maintainer
security address is listed in the checkout or project metadata, open a public
issue containing only a request for a private contact channel. Wait for that
channel before sharing technical details. Use this route until the project configures and lists a security mailbox.

The spreadsheet literal parser accepts only its documented data grammar and
does not execute Python expressions. Do not replace it with `eval`.
Loading pickle, joblib, arbitrary Python modules, or untrusted model artifacts
is outside the package's safe input contract.

Optimization and sampling callbacks execute user-provided Python code. Only
use callbacks from sources you trust.

An Excel workbook is a ZIP archive containing Extensible Markup Language (XML) files.
The `io` extra uses OpenPyXL in read-only mode and defusedxml for workbook-theme XML.
Before reading, X-Ray checks archive, worksheet, and expansion limits.
Comma-separated values (CSV) and Excel workbook (XLSX) readers also limit bytes, rows, columns, cells, and text.
These controls reduce accidental or hostile resource exhaustion.
They do not make untrusted evaluator code safe.

X-Ray projection and optimization work is preflighted through
`XRayResourceLimits`, `XRayWorkPlan`, and `XRayOptimizationWorkPlan` before the
evaluator is called or owned arrays are allocated. Spreadsheet literal
parsing has text, nesting, and element budgets and never evaluates source code.
CSV exports neutralize formula-like text before spreadsheet use. Treat any
larger custom resource policy as a trusted-workload decision.

Run archives require source and destination paths contained within their permitted roots.
They reject path collisions, nested links, and reparse points.
A cross-process lock serializes commits for the same run.
Stream redirection is also serialized across the process.
Create archives below a trusted directory with access controls.

Run `uv run nox -s security` from `PythonPort` for the required repository
source-policy, Bandit, and strict `pip-audit --disable-pip --require-hashes`
scan of exact hashed third-party requirements exported from `uv.lock`. The
source policy covers discovered Python distribution sources, PythonPort
`tooling` and `policy`, and PythonPort root scripts. The repository-level
source-example scripts are outside that
default scan. See [the security guide](docs/security.md#local-security-gate) for the
scanner boundaries. Bandit's explicit `B101`, `B404`, and `B603` exclusions live in
`noxfile.py` and require security review when changed. The
pre-release gate retains this bounded stage's log. A pass records evidence from the rules and advisory data available when the checks run.
It does not guarantee that the code or dependency graph has no vulnerabilities.

