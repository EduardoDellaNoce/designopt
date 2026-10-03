# Standalone Python contracts

The Python product installs and qualifies its distributions with its own code.
Native Python dependencies provide its numerical capabilities.
Optional external result comparisons use a separate evidence lane.

## Arrays, evaluators and unavailable information

Design and response arrays are sample-major: rows represent designs, and columns represent variables or requirements.
Python indices are zero-based.
Normalize accepted orientations once at the public boundary.
For each requested design, each supplied collaborator channel must return one associated response row.
Validate batches before combining them.
Empty batches retain their known output width.
An evaluation channel with no requirements has zero columns and the same sample row count.
Mapping channels use `None` for absence.
A supplied `(n_samples, 0)` matrix is retained and validated.
A `(0, n_outputs)` matrix preserves the known output width of an empty batch.
Numeric mapping adapters consume numeric matrices.
`FunctionalDesignMapping` consumes a sequence of tuples of interpolation functions.
Evaluator and mapping protocols accept the input batch positionally.
This lets structural collaborators use different parameter names without requiring interchangeable keyword names.

An empty per-row `evaluate_samples` call requires an explicit `output_shape`;
without one it raises `ValueError` because no output schema has been observed.
The declared trailing dimensions are preserved; `output_shape=()` represents
a scalar result and produces one output column.

Deficits at or below zero satisfy requirements.
Positive deficits violate requirements.
Negative infinity marks an inactive requirement with no limit and is valid retained evaluation evidence.
Not-a-number (NaN) values and positive infinity are invalid deficits.
For each sample, normalize geometric weights over finite active requirements only.
Every built-in good scorer returns -1 for all-inactive rows and rows with no requirements.
An active zero margin gives a default good score of zero.
Stable violation norms retain absolute weights.

`DeficitConversionPolicy` retains measure limits, normalization factors and
directional weights. `DeficitScoringPolicy` retains ranking weights, good/bad
scorers and their options. Their `convert` and `score` methods use the same
validated public conversion/scoring functions. Satisfaction labels come from
deficits independently of a custom score's sign. Scorer names and option
containers are validated even when a batch or its good/bad subset is empty.
When observed data supplies normalization factors, derive them once from a
chosen reference batch, then reuse the returned factors in an explicit
conversion policy so predictions and evaluations share a score scale.

Unavailable or unprocessed information remains `None`.
Numeric zero is a processed value.
Fixed-shape regression metrics use NaN when adjusted R-squared is unknown or has insufficient observations.
The model or caller supplies `n_predictors`.
Only positive-weight observations contribute to the sample count.
Ordinary R-squared remains available when target variance is defined.
Weighted metrics remove zero-weight observations before arithmetic and scale selection.
They also remove these observations before mean squared logarithmic error (MSLE) and root MSLE (RMSLE) domain checks.
Maximum error remains an unweighted diagnostic over all rows.
These statistical NaNs differ from invalid evaluation NaNs.

Callables are runtime collaborators.
Mapping serialization follows the supplied callable and data's own serialization contract.
Closures, external handles, and arbitrary executable code are not universally portable.
Archive values and provenance explicitly.
A saved function reference does not prove that later imported code has the same behavior.

## Outcomes and algorithm contracts

A feasible witness is a design that passes the required feasibility checks.
Certified infeasibility proves that no such design exists.
A search miss means only that the search found no witness.
Use infeasibility caches or superset pruning only when a certificate supports them.
A certified infeasible intersection makes every containing intersection infeasible.
Convergence does not prove feasibility.
Verify returned bounds, constraints, values, and evaluation evidence together.
If refinement fails, preserve an already verified incumbent design.
Report partial completion and actual completed and skipped work.

Bayesian `success` requires a feasible design meeting the requested objective
threshold. Separate `useful_completion` identifies a finite feasible incumbent,
including iteration-limit and no-new-design completion. A useful result does
not imply threshold success or convergence. Disabling retained history does
not change outcome fields, actual evaluations, iterations or termination reason.
This D32 selection is recorded in the complete checkout's
`docs/history/2026-10-01-audit-decision-addendum.md`; the original decision
register is preserved as a historical snapshot.

Solution-space convergence requires small normalized geometry change plus the
required purity, including changed cuts and equal-volume movement. Bounds or
volume alone are insufficient. Deterministic geometry ties compare canonical
normalized geometry in declared-variable order. Candidate generation replaces
geometry; update is incremental. Full-product viable retention precedes rejected
point removal. Consolidation accepts a box already meeting purity before trimming.
Useful shape samples support construction and are not protected in leanness.

Equality violations use default weight 1 after constraint-channel normalization,
with an explicit weight override. Point sampling rejects supplied outside points
by default; its sweep policy is explicit, with default constraint tolerance `1e-6`.
Compensation starts reject out-of-bounds values and deduplicate by default;
explicit noisy repeats remain distinct work. An empty trusted model range
raises an owned error by default, with a named reject-all alternative.
Exact Armijo threshold equality is accepted. Failed backtracking returns
accepted step zero and retains the last
rejected trial separately. Native solver substitutions can produce different
trajectories while meeting the same observable problem contract.

Gaussian process (GP) predictions use response uncertainty by default.
Latent uncertainty is also available explicitly.
Acquisition evidence identifies the selected uncertainty quantity and its variance or standard-deviation units.
A one-point grid uses its midpoint.
A one-color palette uses the first supplied color.
Single-time ordinary differential equation (ODE) integration returns the initial state without calling the derivative.
It still validates requested auxiliary outputs.
Distance operations estimate pooled scale or covariance once per operation.
Singular data requires a diagnostic or an explicit fallback.

## Work and resource ownership

Evaluation limits count actual evaluator rows, including initialization and
explicit noisy repeats. Solution-space `maximum_function_evaluations` is a hard
run cap in `CommonSsoOptions`; phase caps tighten
exploration/consolidation independently. Active learning
and Bayesian training reuse already evaluated designs by default. Proposal
work, component candidates, retained diagnostics and fitting allocations have
separate limits. Equivalent input forms cannot silently reset an operation
total. Sampling batch limits constrain actual work independently of an objective
stop condition.

Resource policies use overflow-safe estimates before allocating or materializing large collections.
Streaming and chunk processing also enforce limits during execution.
Use `None` for an unlimited override only where the application programming interface (API) documents it.
X-Ray's mandatory absolute caps cannot be disabled.
Worksheet text, literal nesting, and produced-element limits have separate scopes.
Retain effective options, work counts, and termination diagnostics even when large history is disabled.
Identify callback-owned allocations because they are outside the orchestrator's owned-memory estimate.

Public immutable records are owning, read-only snapshots of arrays and nested
data, including after serialization. Mutable sessions/services are explicit.
`snapshot_value` provides this recursive container contract for other consumers.
Ordinary equality compares exact array shapes and contents and nested value
containers for the same concrete record type; it has no numerical tolerance.
Corresponding NaNs compare equal as unavailable markers; finite values still
require exact equality.
Array-bearing value records are unhashable. Fields explicitly declared opaque
retain their collaborator identity and compare by identity. `DesignEvaluation`
and `MappingResult` metadata are borrowed opaque model output; their numeric
arrays remain owned snapshots. Pickling follows the opaque object's native
serialization behavior and restores the owning array snapshots.
Caller-supplied figures, axes, and output destinations remain borrowed.
Register cleanup promptly.
Transfer ownership only after success.
Archive transactions validate and stage the complete requested hierarchy before replacing destinations.
Handled failures preserve previous bytes.
`RunArchive` rejects entry while that same instance is active. After exit the
instance may be reused, and owned handlers, streams and stream locks are
released even when a resource cleanup operation fails.

## Qualification

The library uses its own solver families, zero-based indexing, NumPy arrays,
Matplotlib objects, independently versioned packages, and explicit random generators.
Ordinary installation, tests, documentation and release qualification need only this
checkout and its declared dependencies.

Results distinguish unavailable data, undefined statistics, invalid arithmetic, infeasibility, convergence, useful completion, and incomplete work.
Every complete qualification binds exact source, options, commands, and artifact hashes.
Local technical qualification does not authorize publication or resolve rights or registry ownership.
The [destination register](project-destinations.md) lists public destinations that the owner must still select.

## Small analytic fixture specifications

These Python-owned fixtures run with native Python packages only:

| Controlled input | Expected observable result |
| --- | --- |
| Deficits `[-3,-12,-inf]`, weights `[2,2,200]` | Good label and default score `-6`, invariant to common positive weight scaling. |
| Deficits of shape `(2, 0)` | Two good labels and two scores `-1`. |
| Violations `[6e200,8e200]` | Bad label and norm `1e201`, within floating-point tolerance. |
| A bounded common-design search that finds no witness | `SEARCH_MISS` unless independently certified; no infeasibility cache entry. |
| `ComponentLayout(([0,1],[2]), dimension=3)` | Two disjoint components covering the full design, using zero-based indices. |

```python
import numpy as np
from designopt.core.evaluation import deficit_to_label_score

label, score = deficit_to_label_score([[-3, -12, -np.inf]], [2, 2, 200])
empty_label, empty_score = deficit_to_label_score(np.empty((2, 0)))
bad_label, bad_score = deficit_to_label_score([[6e200, 8e200]])
```

