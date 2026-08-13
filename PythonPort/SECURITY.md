# Security

Report suspected vulnerabilities privately to the repository owner before
opening a public issue.

The spreadsheet literal parser accepts only its documented data grammar and
does not execute Python expressions. Do not replace it with `eval`.
Loading pickle, joblib, arbitrary Python modules, or untrusted model artifacts
is outside the package's safe input contract.

Optimization and sampling callbacks execute user-provided Python code. Only
use callbacks from sources you trust.

