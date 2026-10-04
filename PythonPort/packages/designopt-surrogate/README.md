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
Cascade-forward networks connect original inputs and earlier hidden outputs directly to each later layer.
Hidden activations are unit outputs after applying their configured activation functions.
Cascade-network training adds a squared-weight penalty to prediction error. This is L2 regularization, also called weight decay.
Gaussian process (GP) training can select covariance settings from observation density after integrating over unknown function values.
That integration is marginalization. The resulting density is the marginal likelihood; its logarithm is the log marginal likelihood.
Density describes probability spread across continuous response values.

Gaussian process (GP) models distinguish latent uncertainty from response uncertainty.
Latent uncertainty describes the underlying response function.
Response uncertainty also includes modeled observation noise.
Built-in acquisition routes request latent uncertainty from predictors that explicitly support that option.
An acquisition function assigns each proposed design a score for choosing the next expensive evaluation.

## Active-learning selection and work limits

Active learning selects new designs from model predictions before invoking the expensive response evaluator.
Limit routes seek uncertain requirement boundaries.
Exploration routes seek high uncertainty or designs far from known observations within a requested response region.
After evaluation, workflows append accepted observations and update or refit the model.
Known designs are not evaluated again by default.
Explicit repeated-evaluation controls permit additional observations of noisy functions.

Learning results retain effective controls and actual completed work counts.
`LearningWorkPolicy` bounds prediction rows, proposal rounds, retained training rows, and stored trace arrays.
These limits apply across the full operation, including retry and acquisition optimizer queries.
The trace is the sequence of completed training-round records.
Set `retain_trace=False` and supply `trace_sink` to pass each completed record to a caller-supplied function.
Final training data and aggregate work remain available.

Snapshot policies can preserve pre-update model state. Deep copying recursively copies nested data according to object copying rules.
This keeps saved state separate from the mutable model, whose fitted fields can change during training.
Result records prevent field reassignment and protect copied numeric arrays against ordinary writes. These numeric results are immutable.

High-level top-down mapping with point-prediction models requests 1000 candidates when
`point_candidate_count` is omitted. Automatic random pools shrink to fit the row cap
and eighty percent of the estimated-memory cap. Explicit counts must fit before
physical initialization. The estimate excludes callback workspace.
`effective_options.route_options["candidate_budget"]` records requested and effective
counts and estimated storage. Narrow sampler-specific caps remain effective.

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
Configuration errors and callback failures still propagate to the caller.
A callback is a caller-supplied function called during the workflow.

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
Duplicate retry pools grow up to the requested multiplier, then stop at the row and estimated-array byte caps.
The byte estimate covers known candidate arrays, not custom sampler or model workspace.
The effective retry count appears in the result's effective options.

Classifier truth accepts documented signed-infinity requirement signals while rejecting `NaN` (not a number).
Negative infinity is neutral for an upper-only requirement and fails a finite lower bound.
Positive infinity in selected measures rejects a design even when all bounds are disabled.
`measure_choice` determines which response group supplies labels; the other group and mapping metadata remain available.
The classifier fits finite Boolean labels, so raw infinite response values do not become numerical training targets.

## Observed classification uncertainty

Uncertainty validation returns the maximum absolute predicted score among observed classification errors.
Treat scores on that boundary as uncertain: `abs(score) <= threshold`.
If no error is observed, the threshold is `None` and status is `NoErrorsObserved`.
If no candidate was evaluated, status is `InsufficientEvidence` and the threshold remains `None`.
Unavailable thresholds must not imply trust; use physical evaluation by default.
This result describes observed coverage and does not establish reliability for unsampled designs.
Results report checked rows, error counts, and the checked absolute-score range.

`find_uncertainty_score` limits expensive physical evaluations to 500 rows by default.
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

## Regression metric behavior

`regression_metrics` excludes zero-weight observations before weighted arithmetic, scale estimation, and logarithmic-domain checks.
Maximum error remains the unweighted maximum across every supplied row.
Normalized positive weights make weighted metrics independent of a common finite weight scale.

Root metrics are calculated separately from squared metrics.
Root mean squared error (RMSE) and residual standard deviation can therefore remain finite when squared values exceed float64 range.
Mean squared logarithmic error (MSLE) and root mean squared logarithmic error (RMSLE) are undefined for negative effective observations.
These metric outputs return `NaN` with a warning.
A zero-weight negative observation does not invalidate logarithmic metrics.

`n_predictors=None` means the predictor count is unknown.
Ordinary R-squared remains available, but adjusted R-squared is `NaN` until a model or caller supplies a count.
R-squared compares squared prediction error with observed response variation.
Adjusted R-squared also accounts for the number of predictors used by the model.
Adjusted R-squared uses the positive-weight observation count.
It is also unavailable when that count is at most `n_predictors + 1`.
