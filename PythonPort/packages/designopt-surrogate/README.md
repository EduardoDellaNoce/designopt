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

High-level top-down mapping with point-prediction models uses 1000 candidates unless explicitly overridden.
Acquisition optimization retains finite bounded candidates separately from convergence information.
Finite coordinates contain neither `NaN` (not a number) nor infinity.
Convergence means the optimizer met its numerical convergence criteria. An iteration limit alone does not establish convergence.
Useful coordinates can exist before convergence.
The selected nonconvergence policy can accept useful candidates after an ordinary iteration limit or raise an error.
Configuration errors and callback failures still propagate to the caller.
A callback is a caller-supplied function called during the workflow.

## Observed classification uncertainty

Uncertainty validation returns the maximum absolute predicted score among observed classification errors.
Treat scores on that boundary as uncertain: `abs(score) <= threshold`.
If no error is observed, the threshold remains infinite.
This result describes observed coverage and does not establish reliability for unsampled designs.

Observed and predicted measures use the same conversion and scoring policies.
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
