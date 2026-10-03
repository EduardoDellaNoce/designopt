# Engineering decisions and change governance

This page records the rules for changes to the Python implementation.
Apply them to new work.
A contract states the accepted inputs, outputs, and conditions. Qualification completes the required local release checks.
The [standalone contracts](contracts.md) record selected evaluator, work,
completion, resource and native-boundary meanings. Ordinary Python installation
and qualification are self-contained.

## Accepted decisions

### Search outcomes

Bounded search has three outcomes: `FEASIBLE`, `CERTIFIED_INFEASIBLE`, and
`SEARCH_MISS`. Use an infeasibility cache or prune containing subsets only when a mathematical or exhaustive certificate supports the decision.
A cache stores previous results. Pruning removes searches proved unable to succeed.
The compatibility `feasible` property simplifies successful-result checks.
It does not supply evidence for pruning.

### Empty batches

Operations whose output shape is knowable without evaluation return a
validated, precisely shaped empty result. They still validate dimensions,
options, and model state. Operations whose result shape or semantics cannot be
established without at least one row raise a documented domain error.

### Optimizer failures and fallback

Configuration, callback-contract, and data-validation errors propagate.
A callback is a supplied function. Propagation means the caller receives the error instead of a fallback result.
Nonconvergence is returned as a structured optimizer outcome. Use a fallback only when the public application programming interface (API) explicitly selects it for the stated nonconvergence outcomes.
Do not infer capabilities by catching broad exceptions and selecting a fallback.

### Resource budgets

Expensive public operations expose conservative limits and reject work before
creation of the complete arrays or collections when an exact or safe upper-bound estimate is available.
`ResourceBudgetPolicy` provides the shared vocabulary. Narrow compatibility
policies may adapt it at subsystem boundaries. A `None` unlimited override is
allowed only where explicitly documented and should be treated as trusted-work
configuration, never as an untrusted-input mode. Effective policies and work
estimates belong in retained run evidence.

### Immutable records

A dataclass declares named fields; its frozen setting prevents replacing those fields.
This restriction is shallow immutability: referenced mutable objects can still change.
For supported value fields, frozen public records retain independent, read-only snapshots.
NumPy arrays must own read-only copies of their data.
Recursively snapshot supported nested mappings, sequences, and sets.
Pickle round trips must restore these protections.
Explicitly opaque fields retain caller ownership. Here, opaque means data that the snapshot helper leaves unchanged.
Unsupported objects also retain their identity.
Keep other mutable working state in an explicitly mutable service or transaction object.
The frozen dataclass setting alone does not protect that state.

### Archive paths and commits

Archive requests are relative, non-traversing paths resolved within an
explicit search root. Symlink and junction resolution may not escape that
root. Symbolic links and Windows junctions redirect filesystem paths.
Treat each multi-file archive or release update as one unit of work.
Validate and stage the complete change.
After a handled failure, restore the exact prior bytes.
Replacements are atomic per file: each individual target receives a complete replacement rather than a partial write.
Release preparation requires exclusive invocation and does not guarantee atomic multi-file updates across a crash.
Never overwrite a collision silently.

### Public API and release boundary

Only names intentionally exported through reviewed `__all__` lists are public.
Constants and types are included in the documentation inventory. Current qualification evidence covers Windows only.
Portable Operating System Interface (POSIX) support remains unclaimed until its qualification matrix runs.
A matrix repeats the required checks across declared environments. Publication remains blocked until package-name ownership,
license/NOTICE interpretation, independent reviewer attestation, and
repository-owner approval are recorded in the qualified evidence bundle.
Public destinations have not been selected. The
[destination register](project-destinations.md) preserves the owner's
`TODO_OWNER_PUBLIC_REPOSITORY_URL`, `TODO_OWNER_SUPPORT_URL`, and
`TODO_OWNER_SECURITY_REPORTING_URL` labels. A configured Git remote does not
establish a public source, support or private-reporting destination. Metadata and
citation URLs will be added only after the owner supplies approved destinations.

## Compatibility and deprecation template

Deprecation is an announced transition away from supported behavior. A shim is code that preserves an older interface.
Every intentional contract change records all of the following in its issue,
release note, and public documentation:

1. old behavior and affected public symbols;
2. replacement behavior and rationale;
3. compatibility adapter or warning category, if any;
4. first version carrying the warning;
5. earliest removal version and minimum warning duration;
6. migration example and automated regression;
7. owner and reviewer approval.

Silent reinterpretation of inputs is not a deprecation strategy. Validation
tightening that prevents unsafe or undefined behavior is called out explicitly
even when no compatibility shim is appropriate.

### Pre-1.0 active-learning snapshot decision

The unreleased `0.1.0.dev0` Python package changed
`BayesianUncertaintyIteration.model_before_update` to optional and made
`SnapshotMode.METRICS_ONLY`/`save_models=False` the default. The old behavior
deep-copied every pre-update model and could grow Gaussian-process histories
quadratically. Callers that need that history must pass `save_models=True` or
`ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS)`; checkpoint and
parameter modes are the bounded migration paths. Regression tests cover the
default, compatibility switch, checkpoints, and final-model retention.
Because no stable Python release exists, this is recorded as a pre-1.0
unsafe-default correction rather than a post-release deprecation.
Repository-owner and independent API-reviewer approval remain required in the
release attestation; without both, publication fails closed.

## Review ownership map

| Domain | Required implementation owner | Required independent reviewer |
| --- | --- | --- |
| Numerical/search correctness | numerical maintainer | numerical reviewer |
| State, validation, immutable records | core maintainer | API reviewer |
| Input, archives, XRay, security | security/input maintainer | security reviewer |
| Performance and resource policy | subsystem maintainer | performance reviewer |
| Packaging and release evidence | release maintainer | release reviewer |
| Public API and documentation | documentation maintainer | domain owner |

Named people are repository-governance data and must be supplied by the
repository owner before publication. A release attestation may not use the
same identity for implementation owner and independent reviewer.

## Sustained-maintenance cadence

Before every candidate public release, the release maintainer runs the complete
local qualification manifest, the declared list of required checks, and reviews its security, dependency, performance,
coverage, artifact-content, and installed-behavior evidence. The XRay canary in
`examples/tests/test_xray_session_example.py` must also pass against the committed
`examples/application_examples/data/XRayInputCarCrash.xlsx`; it exercises parsing, projections,
optimization, and the export bundle rather than a synthetic workbook alone.
A canary is a selected end-to-end check that detects a workflow failure.

The domain owners repeat the architecture and algorithmic-performance audit at
least once per calendar quarter, and again after a major dependency upgrade,
public-contract redesign, or cross-package extraction. Retain the audit date, scope, deviations, and accepted budget changes as engineering evidence.
If a quarterly review is missed, block public release until the review is complete.
Do not silently extend the previous evidence period.

The [release guide](releasing.md) is the governing qualification and publication policy.
An attestation records review and approval for exact release files. Hashes are checksums computed from file bytes.
Attestation validates assertions and hashes, not authenticated identity.
