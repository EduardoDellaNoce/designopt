# Standalone Python contracts

The Python product installs and qualifies its distributions with its own code.
Python dependencies provide its numerical capabilities.
A contract states the accepted inputs, returned results, and conditions that affect behavior.
Qualification completes the required local release checks; a lane is one selected check group.

## Arrays, evaluators and unavailable information

Design and response arrays are sample-major: rows represent designs, and columns represent variables or requirements.
Python indices are zero-based: the first index is 0.
Normalize accepted orientations once at the public boundary.
For each requested design, each supplied function or model channel must return one associated response row.
A channel is one returned group of response columns.
Validate batches before combining them.
Empty batches retain their known output width.
The `designopt-core` README section "Evaluator and mapping results" states the accepted evaluator and mapping result forms.
It also states the shape rule for each returned group, including the `(n_samples, 0)` meaning of an empty vector.
The [core evaluation reference](api/modules/designopt/core/evaluation.md) documents `coerce_evaluation`.
The [core mapping reference](api/modules/designopt/core/mapping.md) documents `coerce_mapping_result`.
A `(0, n_outputs)` matrix preserves the known output width of an empty batch.
Numeric mapping adapters consume numeric matrices.
`FunctionalDesignMapping` consumes a sequence of tuples of interpolation functions.
Evaluator and mapping protocols accept the input batch positionally.
A protocol specifies required methods and attributes.
Structural typing checks compatibility through that interface, without requiring inheritance from a shared implementation.
Positional input passes the batch without naming the parameter.
This lets caller-supplied objects use different parameter names without requiring interchangeable keyword names.

An empty per-row `evaluate_samples` call requires an explicit `output_shape`;
without one it raises `ValueError` because no output layout has been observed.
The declared trailing dimensions are preserved; `output_shape=()` represents
a scalar result and produces one output column.

Deficits at or below zero satisfy requirements.
Positive deficits violate requirements.
Negative infinity marks an automatically satisfied deficit and is valid retained evaluation evidence.
For raw measures, negative infinity satisfies an upper-only requirement; a finite lower limit rejects it.
Positive infinity explicitly rejects a model response in the affected requirement group.
Scoring that group returns a false satisfaction label and positive-infinity score.
Custom scorers do not receive rejected rows. Other scores must remain finite.
`DesignEvaluation.model_rejected` combines positive-infinity rejection from both groups.
`MappingEvaluator` preserves raw positive infinity even when its requirement limits are inactive.
A physical-only rejection can retain a finite separate performance score.
Not-a-number (NaN) responses and deficits are malformed data.
Conversion skips inactive bounds before subtraction, so matching infinities cannot produce NaN.
Nonfinite converted deficits, scores, and solver residuals from ordinary finite inputs remain diagnostic errors.
`finite_solver_residuals` translates signed-infinity deficits into finite solver residuals.
Solver adapters also retain an unweighted rejection inequality and qualify returned designs against raw evidence.
Finite placeholders cannot certify model validity. Surrogate predictions and ordinary objective callbacks remain finite.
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
Conversion normalization factors contain one positive value per response column.
An explicit factor takes precedence. For an automatic factor, try the finite limit span, then absolute upper and lower limits.
If those scales are unusable and `normalize_with_measure=True`, try the observed response range, then absolute mean.
The final fallback is one. This option uses response statistics, not geometric region measure.
Positive scaling changes deficit magnitude without changing its satisfaction sign.

Directional conversion weights apply differently to satisfying margins and violations.
For normalized one-sided deficit `d` and positive weight `w`, return `d / w` when `d <= 0`.
When `d > 0`, return `w * d`.
The converted response deficit is the maximum of its weighted lower- and upper-limit deficits.
Increasing a weight moves a satisfying margin toward zero and increases a violation.
It can change ranking and the controlling limit while preserving satisfaction signs.
These conversion weights are separate from `DeficitScoringPolicy` ranking weights.
Read the [core evaluation reference](api/modules/designopt/core/evaluation.md) for the selected conversion and scoring rules.

When observed data supplies normalization factors, derive them once from a
chosen reference batch, then reuse the returned factors in an explicit
conversion policy so predictions and evaluations share a score scale.

Unavailable or unprocessed information remains `None`.
Numeric zero is a processed value.
Fixed-shape regression metrics use NaN when adjusted R-squared is unknown or has insufficient observations.
R-squared compares prediction error with observed target variation.
Adjusted R-squared also accounts for predictor count.
The model or caller supplies `n_predictors`.
Only positive-weight observations contribute to the sample count.
Ordinary R-squared remains available when target variance is defined.
Weighted metrics remove zero-weight observations before arithmetic and scale selection.
They also remove these observations before mean squared logarithmic error (MSLE) and root MSLE (RMSLE) domain checks.
Maximum error remains an unweighted diagnostic over all rows.
These statistical NaNs differ from invalid evaluation NaNs.

Callables are functions or objects that can be called during execution.
Mapping serialization, the conversion into saved data, follows the supplied callable and data's own saving rules.
Closures retain surrounding variables. External handles reference resources outside the saved values.
These objects and arbitrary executable code are not universally portable.
Archive values and provenance, the record of source, inputs, and versions, explicitly.
A saved function reference does not prove that later imported code has the same behavior.

## Outcomes and algorithm contracts

A feasible witness is a design that passes the required feasibility checks.
Certified infeasibility proves that no such design exists.
A search miss means only that the search found no witness.
Use infeasibility caches or superset pruning only when a certificate supports them.
A cache stores previous results. Pruning removes searches that earlier evidence proves cannot succeed.
A certified infeasible requirement group has no design satisfying all of its requirements.
Adding requirements cannot create a feasible design, so larger requirement groups can be pruned.
Convergence does not prove feasibility.
Verify returned bounds, constraints, values, and evaluation evidence together.
If refinement fails, preserve an already verified incumbent design, the best feasible design recorded so far.
Report partial completion and actual completed and skipped work.
`CommonDesignResult.budget` is the configured iteration or generation limit, including evaluation-row stops.
`evaluations` counts actual score rows; the reason identifies the stopping condition.
Exhaustive family `complete` means that the requested discrete assignment traversal finished.
It does not certify global continuous optimality or that every unresolved common-design group is infeasible.
A bounded witness miss can prevent an assignment's continuous solve.
The default continuous solver is local. Best-result selection requires an eligible finite witness.
Read the [family guide](solution-space-optimization.md#batch-analysis-and-product-families) for search choices and retained outcomes.

Bayesian `success` requires a feasible design meeting the requested objective
threshold. Separate `useful_completion` identifies a finite feasible incumbent,
including iteration-limit and no-new-design completion. A useful result does
not imply threshold success or convergence. Disabling retained history does
not change outcome fields, actual evaluations, iterations or termination reason.
The returned `selected_observation_index` identifies its design, objective, and
constraint evidence in the accumulated observations. Repeated noisy coordinates
remain distinct records. Final qualification reads that row's residuals under
the retained `constraint_tolerance`, preserving source tolerances when no override
is supplied. It does not combine a historical objective with fresh constraint-only
measurements. The retained `objective_threshold` identifies the success target.
This D32 selection is recorded in the complete checkout's
`docs/history/2026-10-01-audit-decision-addendum.md`; the original decision
register is preserved as a historical snapshot.

Solution space phase convergence is disabled by the default fixed-iteration switches.
Set `fixed_exploration_iterations=False` or `fixed_consolidation_iterations=False` to enable the corresponding early-stop criterion.
Exploration requires successful trimming, sufficient purity, and small normalized geometry change.
Component geometry comparisons must be complete. Bounds or volume alone are insufficient for those shape comparisons.
Consolidation uses its configured purity threshold without the exploration geometry-change criterion.
Read the [phase guide](solution-space-optimization.md#phase-stopping-and-growth) for both policies and their selected defaults.
Repeatable geometry tie-breaking compares standardized
normalized geometry in declared-variable order. Candidate generation replaces
geometry; update is incremental. Full-product viable retention precedes rejected
point removal. Consolidation accepts a box already meeting purity before trimming.
Useful shape samples support construction and are not protected in leanness.

Equality violations use default weight 1 after constraint-channel normalization,
with an explicit weight override. Point sampling rejects supplied outside points
by default; its sweep policy is explicit, with default constraint tolerance `1e-6`.
Compensation starts reject out-of-bounds values and deduplicate by default;
explicit noisy repeats remain distinct work. An empty trusted model range
raises a project-defined error by default, with a named reject-all alternative.
Exact Armijo threshold equality is accepted. Failed backtracking returns
accepted step zero with `converged=False` and retains the last
rejected trial separately. That zero step is a no-motion fallback, not a successful sufficient-decrease trial.
Progress plots distinguish this failed-search return from a successful trial without changing the numerical step.
Python solver substitutions can produce different
trajectories while meeting the same observable problem contract.

Gaussian process (GP) predictions use response uncertainty by default.
Latent uncertainty is also available explicitly.
Response uncertainty includes observation noise. Latent uncertainty describes the underlying function without that noise.
Acquisition evidence identifies the selected uncertainty quantity and its variance or standard-deviation units.
Basic active learning defaults to a signed limit-crossing margin with `exploration_factor=0.0`.
For limited outputs, default ranking uses response-boundary distance rather than predictive deviation.
A finite positive factor adds a standard-deviation band; positive infinity requests pure maximum deviation.
The score is not a misclassification probability.
Read the [acquisition guide](surrogates.md#active-learning-and-history) for its formula, unlimited-output behavior, and route choices.
A one-point grid uses its midpoint.
A one-color palette uses the first supplied color.
Single-time ordinary differential equation (ODE) integration returns the initial state without calling the derivative.
It still validates requested auxiliary outputs.
Distance operations estimate pooled scale or covariance once per operation.
Singular data requires a diagnostic or an explicit fallback.

## Work and resource ownership

Evaluation limits count actual evaluator rows, including initialization and
explicit noisy repeats. Solution space `maximum_function_evaluations` is a hard
run cap in `CommonSsoOptions`; phase caps tighten
exploration/consolidation independently. Active learning
and Bayesian training reuse already evaluated designs by default. Proposal
work, component candidates, retained diagnostics and fitting allocations have
separate limits. Equivalent input forms cannot silently reset an operation
total. Sampling batch limits constrain actual work independently of an objective
stop condition.

Resource policies use overflow-safe estimates before creating large arrays or collections.
Streaming produces items as requested. Chunk processing handles limited groups of items.
Both also enforce limits during execution.
Use `None` for an unlimited override only where the application programming interface (API) documents it.
X-Ray's mandatory absolute caps cannot be disabled.
Worksheet text, literal nesting, and produced-element limits have separate scopes.
Retain effective options, work counts, and termination diagnostics even when large history is disabled.
Identify memory allocated inside supplied functions because it is outside the coordinating algorithm's memory estimate.

Public immutable records hold independent read-only copies of arrays and nested data, including after saving and loading.
Immutable values cannot be changed. Mutable sessions/services can be changed and are explicit.
`snapshot_value` provides this recursive container contract for other consumers.
Recursively copying owned containers and their array data is deep copying.
Opaque fields retain their external object references, as described below.
Ordinary equality compares exact array shapes and contents and nested value
containers for the same concrete record type; it has no numerical tolerance.
Corresponding NaNs compare equal as unavailable markers; finite values still
require exact equality.
Array-bearing value records are unhashable: they cannot serve as dictionary keys or set members.
Opaque fields are retained as external objects, rather than copied into the value record.
Opaque means that this implementation does not inspect the object's internal contents.
They retain their supplied object identity and compare by identity. `DesignEvaluation`
and `MappingResult` metadata are borrowed opaque model output; their numeric
arrays remain owned snapshots. Pickling converts objects into saved data using the opaque object's own
saving behavior and restores the independent array snapshots.
Caller-supplied figures, axes, and output destinations remain borrowed.
Borrowed resources stay under the caller's control; the operation closes only resources it creates.
Register cleanup promptly.
Transfer ownership only after success.
Archive transactions validate and prepare the complete requested folder hierarchy before replacing destinations.
A transaction treats these replacements as one recoverable operation.
Handled failures preserve previous bytes.
`RunArchive` rejects entry while that same instance is active. After exit the
instance may be reused, and owned handlers, streams and stream locks are
released even when a resource cleanup operation fails.

## Qualification

The library uses its own solver families, zero-based indexing, NumPy arrays,
Matplotlib objects, independently versioned packages, and explicit random generators.
Ordinary installation, tests, documentation and release qualification need only this
checkout and its declared dependencies.
Tests check behavior with independently justified expectations.

Results distinguish unavailable data, undefined statistics, invalid arithmetic, infeasibility, convergence, useful completion, and incomplete work.
Package qualification records the tested source, environment, commands, and artifact hashes.
An artifact is a generated file. Its hash is a fingerprint calculated from its bytes.
Local technical qualification does not authorize publication or resolve rights or registry ownership.
The [destination register](project-destinations.md) lists public destinations that the owner must still select.

## Small analytic fixture specifications

These fixtures, controlled test inputs with expected results, run with Python packages only:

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

The core behavior suite checks these score cases directly.
It compares results with the stated calculations and numerical invariants.
See `packages/designopt-core/tests` for the controlled inputs and expected outputs.
