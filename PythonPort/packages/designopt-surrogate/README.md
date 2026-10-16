# designopt-surrogate

This package provides response approximation models, classifiers, validation metrics, plots, and active-learning workflows.
Regression predicts numeric responses. Classification assigns labels, such as whether a design meets its response limits.
Install and version it independently. Import its functions through `designopt.surrogate`.

After publication, install with `python -m pip install designopt-surrogate`.
In the source workspace, use `uv sync --package designopt-surrogate`.
To install all DesignOpt components, including X-Ray and optional workbook and palette support, use `designopt`.
See the [workspace documentation](../../README.md) for development and release procedures.

## Prediction and training

A surrogate predicts response measures from design coordinates using previously evaluated observations.
Training arrays contain one row per design and one column per input coordinate or response measure.
Models preserve the pairing between design rows and response rows.
Prediction returns aligned means and, when supported, standard deviations.
Unavailable uncertainty remains `None`; zero deviation describes a deterministic prediction.

`predict_measures` and `select_prediction` accept zero-based numeric output indices or a Boolean vector.
Numeric indices preserve order and repeated columns. `None` and empty numeric sequences select every output.
A Boolean vector must have one entry per output. An all-false vector returns one row per query and zero columns.
A model that provides `predict_selected(design_samples, measure_index)` computes only the selected outputs.
The GP and scikit-learn adapters provide it. Other models receive `predict(design_samples)`, and `predict_measures` selects the columns.
Gaussian-process and estimator-adapter predictions bypass their backends for zero selected columns or zero query rows.
Empty queries retain the selected output width. Available uncertainty keeps the same empty dimensions; unavailable uncertainty remains `None`.

Built-in model families include linear, polynomial, nonlinear, Gaussian process, and cascade-forward neural-network models.
An estimator is a Python object with fitting and prediction methods.
Wrappers give scikit-learn estimators the shared surrogate interface. This interface translation is the adapter pattern.
Model protocols require specific attributes and methods without requiring inheritance. This is structural typing.
Support-vector classifiers fit boundaries using selected training points called support vectors.
Each family uses the shared prediction interfaces while keeping its own fitting implementation.

Gaussian processes model unknown responses through covariance between observed and queried designs.
Covariance describes how modeled responses vary together around their means.
A covariance kernel calculates this relationship from design coordinates. Its length scales control correlation decay with coordinate separation.
A mean basis supplies functions whose fitted combination describes the response trend.
When covariance factorization or numerical optimization fails, GP training can attempt one reduced fit.
The reduced fit uses the same accepted finite observations, standardization, and mean basis.
It uses a squared-exponential covariance, fixed length scales, and at least `1e-8` diagonal noise variance.
Configured noise above that floor remains effective. `fit_failure_action="error"` disables recovery.
`used_fallback`, `fit_failures`, and `fit_failure_kinds` report whether recovery occurred and why.
Invalid options and unrelated callback errors propagate through direct fitting and model selection.
If reduced fitting also fails, Python's exception context retains the primary failure.
Numerical recovery adds a bounded attempt with a simpler covariance; it does not establish model accuracy.
A GP fit with `n` training rows stores `n`-by-`n` covariance arrays and their Cholesky factor, about `8 * n**2` bytes each.
The factorization takes on the order of `n**3` operations, and every likelihood evaluation repeats it.
The library does not limit `n`. Prediction processes query rows in fixed blocks of about 32 MiB of temporaries.
A total-degree polynomial basis in `d` dimensions has `comb(d + p, p)` terms for degree `p`.
`maximum_terms` (default 100,000) is the enumeration budget for this combinatorial count.
Fitting stores an `n_samples`-by-`n_terms` feature matrix and solves least squares on it.
Cascade-forward networks connect original inputs and earlier hidden outputs directly to each later layer.
Hidden activations are unit outputs after applying their configured activation functions.
Cascade-network training adds a squared-weight penalty to prediction error. This is L2 regularization, also called weight decay.
Gaussian process (GP) training can select covariance settings from observation density after integrating over unknown function values.
That integration is marginalization. The resulting density is the marginal likelihood; its logarithm is the log marginal likelihood.
Density describes probability spread across continuous response values.

Gaussian process (GP) models distinguish latent uncertainty from response uncertainty.
Latent uncertainty describes the underlying response function.
Response uncertainty also includes modeled observation noise.
Built-in acquisition routes call `predict_latent(design_samples)` when the model provides it, and `predict` otherwise.
`GaussianProcessSurrogate.predict_latent` returns `predict(design_samples, uncertainty_kind="latent")`.
An acquisition function assigns each proposed design a score for choosing the next expensive evaluation.

## Active-learning selection, budgets, and retained history

Active learning selects new designs from model predictions before invoking the expensive response evaluator.
Limit routes rank predicted response boundaries with a configurable acquisition score.
The default score for each output is `k*sigma - d`.
Here `k` is the exploration factor, `sigma` is predictive standard deviation, and `d` is nearest-boundary distance.
Distance uses the absolute difference between the predicted mean and its nearest finite response limit.
The design score is the largest output score. An output without finite limits contributes `k*sigma`.
On bounded outputs, the default `k=0` favors means nearest a boundary, including means outside the response limits.
At zero, an unbounded output can dominate negative bounded-output scores and produce tied design rankings.
A positive factor expands an uncertainty band. For bounded outputs, a positive score means this band reaches across the nearest boundary.
Positive infinity selects only the largest predictive deviation. This score is a margin, not a probability.
`gaussian_misclassification_probability` calculates a separate probability score under Gaussian response assumptions.
Exploration routes seek high uncertainty or designs far from known observations within a requested response region.
After evaluation, workflows append accepted observations and update or refit the model.
Known designs are not evaluated again by default.
Explicit repeated-evaluation controls permit additional observations of noisy functions.

Scientific budgets stop a learning run. Each trainer accepts the same four controls:

| Control | Unit | Stop reason |
| --- | --- | --- |
| `iterations` | requested rounds | `iterations_completed` |
| `max_evaluations` | new expensive evaluations, including initialization | `evaluation_budget` |
| `maximum_model_fits` | initial and update fits | `fit_budget` |
| `maximum_no_progress_rounds` (default 1) | consecutive rounds without a new design | `no_novel_designs` |

`no_novel_designs` also reports an initialization that found no novel design.
Top-down training reports `iterations_completed` when the allowance runs out in the last iteration.
A round starts only while one evaluation and one fit remain.
The trainers truncate each proposal batch to the remaining evaluation budget.
For example, rounds of two designs under `max_evaluations=3` evaluate two designs and then one design.
The run spends the budget exactly and never exceeds it.
The same rule decides, before the update, whether a round is the final round.
Budgets limit cost; reaching one does not establish model accuracy or convergence.

Learning results retain effective controls, `evaluated_rows`, `model_fits`, and `completed_rounds`.
`train_active` also reports `proposal_rounds`, because an all-known candidate pool uses a proposal round but completes no round.
The trace is the sequence of completed training-round records.
Set `retain_trace=False` and supply `trace_sink` to pass each completed record to a caller-supplied function without storing it.
Final training data and the round counts remain available.

Retained history costs memory. A trace record stores the selected designs and responses of one round.
Options that store candidate pools multiply this cost.
`save_candidates` in the built-in candidate strategies and `retain_candidates` in `train_svm_active`
store about `8 * number_candidates * (n_dimensions + 1)` bytes per round.
`save_candidate_acquisition` in `train_active` stores only the scores, `8 * candidate_count` bytes per round.

Snapshot policies can preserve pre-update model state. Deep copying recursively copies nested data according to object copying rules.
This keeps saved state separate from the mutable model, whose fitted fields can change during training.
The default snapshot mode keeps metrics only and copies no model.
A full-model snapshot of a Gaussian process with `n` training rows holds an `n`-by-`n` covariance factor, about `8 * n**2` bytes.
`save_models=True` keeps one such copy per round. Checkpoints keep one copy per `cadence` rounds and the final round.
The library does not limit this memory. Choose the snapshot mode, the cadence, and the iteration count to fit the available memory.
Result records prevent field reassignment and protect copied numeric arrays against ordinary writes. These numeric results are immutable.

High-level top-down mapping with point-prediction models requests 1000 candidates per random route when
`point_candidate_count` is omitted. An explicit count, such as one million, replaces the default,
and supplied acquisition state takes precedence. `effective_options.candidate_count` records the count used.

All learning trainers accept `initial_evaluation_ledger`, a matrix of previously
evaluated coordinates. Return `evaluation_ledger` on the result for a later run.
This ledger remains independent of rows retained by fitting. Known rows and batch
duplicates are suppressed before initial and later physical evaluations unless
`allow_repeated_evaluations=True`. Enabling repeats retains every observation.
The ledger contains no responses and cannot fit a model. Sampler-based initialization
tries at most three batches to find a novel row. A partial novel batch is sufficient.
If initialization is exhausted, results contain `model=None`, empty observations,
zero physical rows and fits, and `stop_reason="no_novel_designs"`.
Check model availability before prediction. The supplied-array `train_active` and
`train_top_down` interfaces have no initialization sampler to retry.
Acquisition optimization retains finite bounded candidates separately from convergence information.
Finite coordinates contain neither `NaN` (not a number) nor infinity.
Convergence means the optimizer met its numerical convergence criteria. An iteration limit alone does not establish convergence.
Useful coordinates can exist before convergence.
The selected nonconvergence policy can accept useful candidates after an ordinary iteration limit or raise an error.
The regional optimal samplers default to `nonconvergence="use_candidate"`; choose `"error"` to reject reported nonconvergence.
Coordinate/objective-only callbacks provide no convergence evidence. Their valid bounded candidates remain usable under either policy.
Configuration errors and callback failures still propagate to the caller.
A callback is a caller-supplied function called during the workflow.

A random regional pool of `n` candidates in `d` dimensions stores about `8 * n * (4 * d + 8)` bytes while it is ranked.
Proposal bounds can be narrower than historical training bounds. Line samplers project selected starts without changing observations.
Their default start selector samples with replacement, so ray starts can use repeated training rows.
Set `initial_point_selection_options={"replace": False}` for distinct indices when enough training rows are available.

Top-down acquisition-state updates run before proposals on iterations two onward.
The callback receives the current state and upcoming one-based iteration number, with configured keyword options.
Budget checks occur first and can prevent an update. The workflow makes no final post-round update call.

## Classifier evaluation ledger and retry pools

`train_svm_active` accepts `initial_evaluation_ledger` with coordinates from earlier physical evaluations.
The result's `evaluation_ledger` preserves those coordinates and newly evaluated designs independently of retained classifier data.
Ledger coordinates do not contain responses and cannot provide training labels.
Exact coordinates identify known designs. Nearby coordinates remain distinct.

Before initial evaluation, the trainer removes known designs and duplicates unless `allow_repeated_evaluations=True`.
A partial novel batch is sufficient for initialization.
After three initial proposal batches contain no eligible design, the result has model `None` and `stop_reason="no_novel_designs"`.
No response labels or model fits are fabricated. Check model availability before prediction.
Enabling repeats preserves multiple observations at the same coordinates, including duplicates within an acquisition batch.
Acquisition chooses designs for the next physical evaluation.

The classifier's initial `candidate_count` remains a strict request and is validated before physical evaluation or fitting.
A duplicate retry draws `candidate_count * duplicate_retry_multiplier` candidates.
The retry count appears in the result's effective options.

Classifier truth accepts documented signed-infinity requirement signals while rejecting `NaN` (not a number).
Negative infinity is neutral for an upper-only requirement and fails a finite lower bound.
Positive infinity in selected measures rejects a design even when all bounds are disabled.
`measure_choice` determines which response group supplies labels; the other group and mapping metadata remain available.
Bottom-up mappings return the result forms of the [core result contract](../designopt-core/README.md#evaluator-and-mapping-results).
Regression training also requires finite measures.
The classifier fits finite Boolean labels, so raw infinite response values do not become numerical training targets.

## Observed classification uncertainty

Uncertainty validation returns the maximum absolute predicted score among observed classification errors.
Treat scores on that boundary as uncertain: `abs(score) <= threshold`.
If no error is observed, the threshold is `None` and status is `NoErrorsObserved`.
Unavailable thresholds must not imply trust; use physical evaluation by default.
This result describes observed coverage and does not establish reliability for unsampled designs.
Results report checked rows, error counts, and the checked absolute-score range.

`find_uncertainty_score` limits expensive physical evaluations to 500 rows by default.
The evaluation budget and the candidate count are positive, so the search always checks at least one row.
Its `evaluation_batch_size` defaults to 64 rows per mapping call.
The evaluation budget is separate from cheap candidate prediction and batch storage.
These defaults control cost; they do not guarantee statistical reliability.

Observed and predicted measures use the same conversion and scoring policies.
Calibration truth can contain signed infinities, but it cannot contain NaN.
Negative infinity satisfies an upper-only requirement; a finite lower limit rejects it.
Positive infinity rejects a design even when its limits are disabled.
Predictions and regression-training measures remain finite.
A fixed normalization reference supplies a common divisor to keep their score scales consistent.
Score-stratified searches select evenly spaced positions across candidates ordered by their absolute predicted score.
These searches do not assume errors change in only one direction with score rank.
Unevaluated candidates retain unavailable values instead of implying correct classification.

## Fitting metadata and model selection

Estimator fitting accepts observation weights and `FitMetadataPolicy`.
Metadata is additional fitting data or controls, such as weights and row-specific offsets.
The policy separates fixed fit options from metadata associated with individual rows.
Filtering, appending, and cross-validation preserve the association between each observation and its metadata.

Cross-validation subsets training weights and diagnostic weights independently.
Each validation fold is a group withheld from its training fit, then used to assess predictions.
Repeating fitting and prediction across withheld folds is cross-validation. Each out-of-fold prediction excludes its own fold from training.
Training weights influence fitted predictions; diagnostic weights influence reported validation statistics.
`ModelSelectionPolicy` configures GP validation partitions and scoring.
Defaults preserve deterministic folds and raw unweighted mean squared error (MSE).
Deterministic folds reproduce the same grouping for the same observations and settings.
Grouped partitions keep related observations together, and custom scoring can apply a different loss.
A loss is a scalar measure of prediction error; smaller values receive priority during model selection.

Estimator search defaults to random selection of up to 20 configurations per output with `random_state=0`.
Override `n_iter` and `random_state` through `search_options`. Grid search evaluates every configured combination.
Increasing `n_iter` adds fitting work and can improve selection, but cannot guarantee a better fit.
See the [scikit-learn randomized-search reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html) for sampling details.
The neural-network wrapper supplies one hidden layer of 100 units, at most 1000 training iterations, and `random_state=0`.
Override these through estimator keyword options. Wider layers add capacity and work; larger iteration caps permit more optimization.
Neither change guarantees lower validation error, and an iteration cap alone does not establish convergence.
The ensemble-tree wrapper supplies 100 trees and `random_state=0`. More trees add work and can reduce averaging variability.

The SVM classifier supplies radial basis function (RBF) kernels and `gamma="scale"` for both fitting paths.
RBF similarity decreases with squared coordinate distance; the scale setting uses training variance and input width.
Two-class fitting uses `class_weight="balanced"`, increasing per-row penalties for rarer labels.
See the [scikit-learn SVC reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) for class weighting.
One-class fitting uses `nu=0.05`, controlling training-error and support-vector fractions.
See the [scikit-learn one-class SVM reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html) for these bounds.
These classifier controls affect fitted boundaries; they do not certify accuracy on unseen designs.

## Regression metric behavior

`regression_metrics` excludes zero-weight observations before weighted arithmetic, scale estimation, and logarithmic-domain checks.
Maximum error remains the unweighted maximum across every supplied row.
Normalized positive weights make weighted metrics independent of a common finite weight scale.
The weights must have a finite sum.

Mean absolute percentage error (MAPE) averages absolute residuals divided by absolute observations, then multiplies by 100.
Symmetric mean absolute percentage error (SMAPE) divides by the mean of absolute observed and predicted responses.
It also multiplies by 100, giving a percentage range from zero to 200.
Each denominator has a floor: the floating-point spacing at the largest effective response magnitude.
The floor prevents division by zero. MAPE near zero observations can still be very large.
If all effective observations of an output are zero, the floor is the smallest positive double, and MAPE overflows to `+inf` for any residual of ordinary size.
The weighted median orders absolute residuals and locates half the cumulative positive weight.
At a half-weight boundary within rounding tolerance, it averages the two adjacent residuals.

Mean squared logarithmic error (MSLE) and root mean squared logarithmic error (RMSLE) are undefined for negative effective observations.
They use natural-log residuals `log(1+observed) - log(1+predicted)`.
This transform reduces the influence of large absolute response differences.
Negative effective observations or predictions make these outputs return `NaN` with a warning.
A zero-weight negative observation does not invalidate logarithmic metrics.

`n_predictors=None` means the predictor count is unknown.
Ordinary R-squared remains available, but adjusted R-squared is `NaN` until a model or caller supplies a count.
R-squared compares squared prediction error with observed response variation.
Adjusted R-squared also accounts for the number of predictors used by the model.
Adjusted R-squared uses the positive-weight observation count.
It is also unavailable when that count is at most `n_predictors + 1`.
R-squared is `1 - SS_res/SS_tot`. `SS_res` is the weighted sum of squared residuals.
`SS_tot` is the weighted sum of squared deviations of the observations from their mean.
`SS_tot = 0` when all effective observations are equal; R-squared is then 0/0.
R-squared and explained variance are `NaN` when the range of the effective observations is at most one floating-point spacing at their largest magnitude.
This includes `SS_tot = 0`. At one spacing, the rounding error of the mean is as large as the variation, so `SS_tot` has no correct digits.

The supported numeric domain of `regression_metrics` is ordinary engineering magnitudes in double precision,
for example 1e-6 to 1e6 in the units of each response.
The formulas use their plain form. Variances subtract the mean before squaring, which keeps ordinary accuracy for responses with a large offset.
Magnitudes beyond about 1e154, or response variation below about 1e-154, leave the double-precision range.
A metric other than MAPE that is then not finite raises `ValueError` that names it.
