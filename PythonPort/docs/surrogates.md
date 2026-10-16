# Surrogate models application programming interface (API)

The `designopt.surrogate` namespace, the shared import-name family, provides regression, classification, active learning, uncertainty validation, and plotting.
Sample-major arrays store one design per row and one variable or response per column.

## Models and capabilities

These model protocols specify required methods and input/result rules.
A surrogate predicts an expensive model's responses from fitted observations.

`PredictionModel` requires `predict`.
`TrainableModel` also requires `fit`.
`UpdatingModel` adds `update`. `SurrogateModel` additionally exposes fitted
`design_samples` and `measures`, as required by active learning and progress
plots. `RetainedPredictionModel` is the narrower contract for sampling and
validation that only read fitted data and predict. `predict_measures` works
with prediction-only models. A model that provides
`predict_selected(design_samples, measure_index)` computes only the selected outputs. Predictions hold
one row per design and one column per response. `select_prediction` accepts
zero-based integer output indices and preserves their requested order and repeats.
`None` or an empty numeric sequence selects every output. A one-dimensional Boolean
mask must contain one entry per output; true entries select columns in their original order.
An all-false mask returns zero columns. Fractional indices are rejected.
Selection preserves named uncertainty metadata. Prediction boundaries reject malformed batches from caller-supplied models
before ranking or evaluation. Fitted wrappers accept `(0, d)` queries
and return known-width empty results without calling their calculation implementation. Complex,
Boolean, and nonnumeric designs and measures raise before float conversion.

Python model families are `LinearSurrogate`, `PolynomialSurrogate`,
`NonlinearSurrogate`, `GaussianProcessSurrogate`, and `CascadeForwardSurrogate`.
`cascade_forward_network_surrogate` returns the Python cascade model;
`stepwise_linear_surrogate` returns a stepwise model. Neither offers the generic
search arguments. The kernel, tree, ensemble, neural-network, and support vector machine (SVM) regression factories return `SklearnRegressorSurrogate` and support `parameter_space`,
`search_method`, and `search_options`. scikit-learn is a required dependency.
The wrapper-owned defaults also affect work and fitted model flexibility.
Randomized parameter search tests up to twenty configurations per output with seed zero.
`search_options` can change that search budget and seed.
The neural-network wrapper defaults to one hidden layer of one hundred units, one thousand training iterations, and seed zero.
The random-forest wrapper defaults to one hundred trees and seed zero.
Larger searches, networks, or iteration limits can increase fitting work; they do not guarantee better held-out predictions.
Read the [sklearn wrapper reference](api/modules/designopt/surrogate/sklearn_models.md) for estimator-specific settings.

`gaussian_process_search_surrogate` selects Python kernel/basis families using
cross-validation and records candidate scores and the selected configuration.
Cross-validation trains on some data groups and checks predictions on held-out groups called folds.
Its `ModelSelectionPolicy` accepts grouped partitions or an explicit splitter,
an original-unit loss callback, and observation/output weights. The default is
the existing deterministic modulo partition and raw mean squared error.
The default assigns rows to folds by their index remainder, so identical row order gives identical groups.

```python
import numpy as np
from designopt.surrogate import LinearSurrogate

x = np.array([[0.0], [1.0], [2.0]])
model = LinearSurrogate().fit(x, 1.0 + 2.0 * x)
model.update([[3.0]], [[7.0]])
assert np.allclose(model.predict([[0.5]]).mean, [[2.0]])
```

Python model prediction uses the configuration retained at the last successful
fit. Changing pending configuration does not change an existing fitted model.
A successful refit installs the replacement fitted state.
Gaussian process (GP) and nonlinear models expose
`fit_failure_action="fallback" | "error"`, with per-output `used_fallback`,
`fit_failures`, and `fit_failure_kinds` diagnostics. Numerical or convergence failures can select fallback.
Invalid configuration and malformed nonlinear responses raise errors. Nonlinear responses must contain one finite value per input
row, shaped `(n,)` or `(n, 1)`. Native GP, nonlinear, and cascade models accept
an optional `optimizer` callable, a function or object invoked like a function, for integration and controlled failure tests.
It must honor the corresponding SciPy optimizer's arguments/result attributes.
The cascade convenience factory also accepts this optimizer and its scoped
`optimizer_options`.

`SklearnRegressorSurrogate.fit` and `train_svm_classifier` accept `sample_weight`
and `FitMetadataPolicy`. Row metadata follows nonfinite-row filtering.
Nonfinite values are not-a-number (NaN) or positive or negative infinity. Regression
updates append matching row metadata; omitted observation weights become unit
weights for that batch. Static controls and metadata keys must remain consistent
across updates. Chained preprocessing and estimator steps form a Pipeline.
Pipeline weights route to the final step by default; an explicit
`sample_weight_parameter` selects another fit keyword. Unsupported backend
metadata raises through the selected implementation, and global sklearn routing is unchanged.

## Classification

`classify_designs` classifies measure matrices against inclusive lower/upper
bounds. `train_svm_classifier` fits a classifier from Boolean or finite binary
0/1 labels; other labels raise. Its returned adapter provides `predict`, a
positive-for-True `decision_function`, and `support_vectors_` in original design
coordinates, including models fitted through a standardizing Pipeline. These
adapters work directly with the public classifier boundary/training-data plots.

The classifier wrapper defaults to a radial basis function (RBF) kernel and `gamma="scale"`.
Two-class fitting uses `class_weight="balanced"`; one-class fitting uses `nu=0.05`.
The RBF kernel gives a smooth, nonlinear decision boundary.
Gamma controls its spatial scale. Class weights change the relative influence of the two training classes.
Nu sets an upper bound on the training-error fraction and a lower bound on the support-vector fraction.
It does not certify prediction reliability.
Read the [classifier reference](api/modules/designopt/surrogate/classification.md) before changing these estimator settings.

`train_svm_active` supports continued training and broadcasts scalar requirement limits over every measured output.
Broadcasting expands compatible length-one or missing array axes, so one scalar limit applies to every response column. It fills the maximum requested batch from
ranked distinct candidates when available. `snapshot_policy` uses the shared
`ActiveLearningSnapshotPolicy`; the default metrics-only policy does not copy live models. `retain_candidates=False` omits candidate arrays and `trace_sink`
receives iteration records as they are produced.
A trace sink is a caller-supplied function or object that accepts records for external storage.

## Active learning and history

`train_active` samples a candidate pool and selects the largest eligible acquisition score.
An acquisition score ranks candidates for the next expensive evaluation.
The default is `gaussian_misclassification_acquisition` with `exploration_factor=0.0`.
This score is a signed limit-crossing margin, not a misclassification probability.

| Exploration factor | Default acquisition behavior |
| --- | --- |
| `0.0`, the default | For limited outputs, rank by distance to the closest response limit. Predictive deviation does not affect ranking. |
| A finite positive value | Add the factor times predictive standard deviation to the limit score. |
| Positive infinity | Select the largest predictive standard deviation across response columns. |

For each limited response, let `d` be its mean's absolute distance to the closest finite limit.
The finite-factor score is `exploration_factor * standard_deviation - d`.
A mean outside the permitted interval uses its distance to the nearer endpoint.
The candidate score is the largest response score.
An output without either finite limit contributes `exploration_factor * standard_deviation`.
At zero, that output contributes zero and can outrank negative scores from limited outputs.
The default acquisition still requires predictive standard deviations, even when their multiplier is zero.

For a limited response, this formula expands an uncertainty band toward a response boundary.
A negative margin means the band has not reached that boundary.
Zero means it touches the boundary. A positive margin means it crosses the boundary.
A larger finite factor gives more weight to uncertain predictions.
Response units and output scales affect the score.
This ranking rule does not certify prediction accuracy or limit satisfaction.
Read the [active-learning reference](api/modules/designopt/surrogate/active_learning.md) for the full acquisition and trainer contracts.

`train_bayesian_uncertainty` uses a caller-supplied `UncertaintyOptimizer`
(default `scipy_uncertainty_optimizer`) to maximize each response's standard
deviation. `BayesianMeasureSelection` records the selection outcome.
`gaussian_misclassification_probability` and its acquisition wrapper are
separate utilities; deterministic predictions use inclusive limit membership.
Python GP public predictions use response uncertainty by default.
Response uncertainty includes observation noise. Latent uncertainty describes the underlying function without that noise. Existing
acquisition samplers, candidate strategies and learning queries call
`predict_latent(design_samples)` when the model provides that method.
Generic predictors receive their ordinary design-only call and supply the
uncertainty defined by their prediction contract, their declared input/result rules.
The method name is the explicit capability; no route inspects a parameter list.

`train_active`, Bayesian training, and top-down training accept
`allow_repeated_evaluations=False` by default to skip exact previously evaluated
rows. Set it to True for deliberate noisy repeats. Basic
`ActiveLearningIteration` records expose `repeated_evaluations`; Bayesian and
top-down iteration records additionally expose skipped-repeat counts. All three
result families now retain actual `evaluated_rows`, `model_fits`, `stop_reason`,
effective options and work evidence independently of trace retention. See the
[learning result records](api/surrogates.md#learning-result-records) for each route's available channels, the groups of retained values.
Returned training data contains finite accepted observations.
`logging_level=None` or `"off"` disables progress logging.

Bayesian training ranks the eligible novel rows in each optimized pool before
choosing its maximum. An already observed maximum therefore does not hide an
available novel candidate. Empty eligible pools produce no expensive evaluation.
Top-down limit and exploration strategies apply the same rule before truncating
candidate pools, including optimizer refinements. Their `CandidateRequest` contains
the evaluation ledger and the workflow's repetition policy. Exact coordinate matches
identify previous evaluations; nearby coordinates remain distinct.
Exploration prefers regional members across the combined sampled and refined pool.
It uses regional fallback only when this pool has no eligible regional member.
Standalone regional samplers still permit repeats by default. Supply `evaluation_ledger`
and set `allow_repeated_evaluations=False` to filter known rows before regional ranking.
An exhausted eligible pool returns an empty sample matrix.
For regional acquisition sampling, a known refinement can use its corresponding novel
start instead. This fallback keeps candidate and prediction batches within the trial cap.
The built-in SciPy and directional acquisition optimizers return
`AcquisitionOptimizationResult`: usable coordinates, objective values when
available, convergence/status evidence, and actual query/iteration counts.
Ordinary nonconvergence keeps finite bounded candidates by default;
`nonconvergence="error"` rejects reported nonconvergence. Configuration and
callback errors propagate in either mode. Coordinate-only caller-supplied optimizers
remain usable and have unreported convergence/work evidence.
Basic acquisition masking and directional normalization use owned writable copies.
Callbacks can return immutable prediction views or read-only direction buffers.
Directional normalization first divides by the largest coordinate magnitude.
This keeps huge and tiny finite scalings on the same bounded search ray.

The shared snapshot policy defaults to `SnapshotMode.METRICS_ONLY`.
`PARAMETERS` invokes a supplied parameter snapshotter, `CHECKPOINTS` copies
models at the requested cadence, the interval between saved rounds, and `FULL_MODELS` copies each pre-update model.
`retain_final=True` includes the actual budget- or progress-limited final round,
even when it is off cadence.
Top-down, Bayesian, and classifier results expose this pre-update record as `final_checkpoint`, including
when `retain_trace=False`. A predictor cap can stop the next proposal before it
completes. Learning then corrects the last retained history record using
one bounded pending checkpoint. The live `trace_sink` still receives one event
per completed round. It does not replay the previous event when finality becomes known.
Read the final checkpoint from the result after learning returns. Metrics-only mode
and `retain_final=False` keep this field unavailable and require no pending model copy.
The field is also `None` when no learning round completes.
With a predictor cap and final retention, parameter/checkpoint modes capture each
completed pre-update state. This adds one state copy per completed round. The
previous pending record is released when the next round completes. Live events
keep their requested snapshot cadence even when returned final history is corrected.
The final post-update model remains in `result.model`. Full model histories can
require quadratic storage; opt into them only when that history is needed.

Learning results expose immutable `effective_options`, which cannot be changed after creation, independently of history
mode, including the effective evaluation/fit/resource controls, repetition
policy, and initial random number generator (RNG) state. `work` reports attempted and completed predictor
rows, proposal/completed rounds, outer fits, and known nested fits. Unreported
nested fitting inside an external implementation remains `None`. Completion logs use the actual completed
round count and a stable termination token.
Basic `train_active` retains one cumulative outer refit per accepted round;
Bayesian training updates its existing model and reports new expensive rows
and completed update fits separately. Each result's `evaluated_rows` counts
only rows actually evaluated in the current operation, including initialization
when performed; resumed observations remain in training data without being
charged again.

`LearningWorkPolicy` caps total predictor rows (including optimizer calls and
SVM retries), proposal rounds, retained training rows, and bytes in trace/snapshot
arrays created by the implementation. Initialization and resumed training data respect retained-row caps;
resumed rows are not charged to the new expensive-evaluation budget. The default
stops after one round without a novel accepted design. `retain_trace=False` with
`trace_sink` streams records while keeping final training data and aggregate
work evidence. The trace byte estimate excludes opaque metadata whose internal storage is unknown,
private state in caller-supplied models, and library workspaces.
Known Python model snapshot growth and configured candidate histories are checked before work;
observable record arrays are
checked again when retained. An unspecified trace byte cap uses the effective
resource policy's allocation ceiling.
Set `maximum_no_progress_rounds` to a positive integer to permit consecutive retries.
Basic learning counts all-known pools as attempted proposals. It records and fits only
accepted-design rounds. A novel selection resets the consecutive no-progress count.
Required iteration and candidate counts are validated before initialization work.
Complete mapping traces are charged after attaching all response channels and measurable
array metadata. A pending final checkpoint also consumes the declared byte allowance.
Final training matrices remain outside this trace and snapshot cap.

## Top-down sampling and plotting

Regional ray samplers permit historical training designs outside the new proposal box.
Selected training starts are projected into that box; retained observations are unchanged.
The default start selector samples training-row indices with replacement, so repeated starts are allowed.
With the default selector, pass `initial_point_selection_options={"replace": False}` to request distinct indices when enough rows exist.
A smaller start pool reduces work and can miss useful boundary candidates.
Read the [sampling reference](api/modules/designopt/surrogate/sampling.md) for ray and optimized-acquisition options.

Top-down acquisition updates run before proposals from round two onward, after budget preflight.
There is no update before round one and no final post-round update.
The mapping wrapper forwards the upcoming one-based iteration number.
An exhausted budget can prevent the next update call.
This timing lets an update use completed evidence to configure the next proposal.
Read the [top-down reference](api/modules/designopt/surrogate/top_down.md) for callback inputs and retained state.

`train_top_down` and `train_top_down_mapping` accept candidate strategies and
validate every selected design's width, finiteness, and box membership before
calling the expensive evaluator. `individual_limit_cadence=None` disables all
limit sampling; infinity disables periodic splits while retaining supplemental
limit sampling on exploration rounds. NaN cadence is invalid.
Omitting `point_candidate_count` in the high-level point-prediction route requests
1000 random candidates. Automatic counts fit both resource caps with twenty percent
estimated-memory headroom. Explicit counts retain strict preflight checks.
The result's effective route options include `candidate_budget` with requested and
effective counts and estimated bytes. Custom implementation workspace is excluded.
Explicit larger pools and acquisition-state overrides remain available, subject
to the selected resource/work policies. The effective candidate setting is
retained in the result. Initial bottom-up channels remain paired with the rows
actually evaluated after duplicate suppression and evaluation-budget truncation.

`plot_top_down_iteration_progress` renders requirement boundaries in both two
and three dimensions. Boundary and progress plotting accept explicit resource
policies to reject large grids/figure histories before allocation. For example:

```python
import matplotlib.pyplot as plt
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate import plot_surrogate_boundary

figure, axes = plt.subplots()
try:
    artists = plot_surrogate_boundary(
        axes, model, 2.0, resource_policy=ResourceBudgetPolicy(maximum_samples=10_000)
    )
finally:
    plt.close(figure)
```

A two-dimensional boundary returns its contour handle when crossed and an
empty tuple otherwise. One-dimensional roots are interpolated, with exact roots
returned once. Plotting functions close figures they create if prediction or
validation fails. Returned figures belong to the caller and should be closed
with `plt.close(figure)` after use.

## Validation and resource contracts

`cross_validate` uses a reproducible default partition seed when no generator is
supplied. `training_weights` and `diagnostic_weights` are independent: vector
training weights follow training rows, covariance training weights follow both
training axes, and diagnostic weights follow held-out/reporting rows. A fold needs at least one positive diagnostic weight.
All diagnostic folds are checked before creating or fitting a model. Zero individual
weights remain valid when each held-out fold has positive diagnostic mass.
`fit_metadata` follows each fold.
`fit_adapter` supports other fitting interfaces while preserving correctly sliced row metadata.
The final fit uses all rows and their aligned fitting inputs. Work controls
check known fold/prediction totals before work. `regression_metrics` normalizes positive
sample weights to sum to one. It uses plain formulas for ordinary engineering magnitudes in double precision.
A metric other than MAPE that is not finite raises `ValueError` that names it.
Metric names alone do not define percentage scales, near-zero denominators, logarithmic domains, or weighted medians.
Read the [regression metric reference](api/modules/designopt/surrogate/metrics.md) for those conventions before comparing reported values.
`find_uncertainty_score` scans score-stratified candidates within
`maximum_evaluations` (default 500). `evaluation_batch_size` (default 64) limits
physical rows per mapping call independently of the total physical-row budget.
Every candidate is evaluated when the pool fits the budget.
The threshold is the maximum absolute predicted score of observed classification errors.
Uncertainty includes that observed boundary (`abs(score) <= threshold`).
No observed errors return `threshold=None` and `status="NoErrorsObserved"`.
Zero evaluated rows return `status="InsufficientEvidence"` with the same unavailable threshold.
Neither status implies that predictions are reliable. Fidelity decisions should use physical evaluation by default.
An empirical policy requires an explicit caller choice and score band.
Results report `tested_rows`, `error_count`, `tested_absolute_score_range`, and the effective evaluation budget.
The score range describes checked designs; it does not certify an interval.
Untested candidate responses remain NaN and recorded indices expose coverage. Neither this scan nor
`validate_uncertainty_threshold` certifies reliability outside evaluated data;
classification errors need not increase or decrease consistently with predicted score.

Both uncertainty validators accept the shared core `DeficitConversionPolicy`
and `DeficitScoringPolicy`. Physical truth can contain signed infinities, but no NaN.
Negative infinity satisfies an upper-only requirement and violates a finite lower limit.
Positive infinity always marks rejected selected truth, including when its limits are disabled.
Predictions and regression-training measures remain finite.
Observed-measure normalization is inferred once and
frozen for prediction and evaluation: standalone validation uses its evaluated
measures, while search uses model training measures. `normalization_reference`
selects a different observed reference explicitly. The result retains the
effective frozen policies. Gaussian interval probabilities use tail symmetry
and stable complements so representable far-tail mass is preserved.

GP prediction limits estimate two cross-covariance work arrays.
Native kernels also include one pairwise Boolean mask in this estimate.
Cross-covariance relates prediction samples to fitted training samples.
The estimate includes logarithmic-distance recovery for extreme coordinates and scales.
It excludes coordinate buffers, custom-kernel temporaries, and total process memory.
Training limits apply to each covariance-sized array, including the recovery buffer.
Built-in Matérn kernels return their finite prior limit for far finite queries.
At sufficiently large distance, the covariance tends to zero. The implementation
avoids multiplying an infinite distance polynomial by a vanished exponential.
Rational-quadratic covariance adds its terms in logarithmic space. This retains
small distance increments for large positive shape values. As the shape tends
to infinity, this kernel approaches the squared-exponential kernel rather than a constant.
When ordinary scaled distances overflow, native kernels subtract coordinates first
and accumulate squared distances in logarithmic space. Coincident coordinates keep
unit self covariance, even with tiny positive scales. Rational-quadratic heavy tails
retain nonzero covariance when the squared distance exceeds the floating-point range.
Plot and Graphics Interchange Format (GIF) estimates also cover documented buffers created by these functions.
Renderers convert drawing objects to images. Encoders write images or animations in the selected file format.
These tools and library workspaces can use additional memory. Lower
resolutions and bounded histories remain useful for large runs.

Core figure export merges Matplotlib `savefig_options` over defaults. Unsupported black-and-white Encapsulated PostScript (EPS) output raises an error.
Renderer, content, layout, and EPS metadata compatibility options do not promise a different rendering implementation.
GIF `delaytime` is seconds and `duration` is milliseconds regardless of numeric
type. Rotation export restores elevation, azimuth, roll, and vertical axis.
Bundled colormaps load from package resources, validate known names, cache
immutable tables and return independent arrays; optional cmocean tables come
from its installed package resources, including its dedicated inverse maps.
