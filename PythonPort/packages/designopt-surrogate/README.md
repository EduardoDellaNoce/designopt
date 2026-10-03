# designopt-surrogate

This package provides regression surrogates, classifiers, validation metrics, plots, and active-learning workflows.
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

Native model families include linear, polynomial, nonlinear, Gaussian process, and cascade-forward neural-network models.
Estimator wrappers provide other scikit-learn regression families and support-vector classifiers.
Each family uses the shared prediction interfaces while keeping its own fitting implementation.

Gaussian process (GP) models distinguish latent uncertainty from response uncertainty.
Latent uncertainty describes the underlying response function.
Response uncertainty also includes modeled observation noise.
Built-in acquisition routes request latent uncertainty from predictors that explicitly support that option.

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
Set `retain_trace=False` and supply `trace_sink` to stream completed records without storing iteration history.
Final training data and aggregate work remain available.

High-level top-down mapping with point-prediction models uses 1000 candidates unless explicitly overridden.
Acquisition optimization retains finite bounded candidates separately from convergence information.
The selected nonconvergence policy can accept useful candidates after an ordinary iteration limit or raise an error.
Configuration errors and callback failures still propagate.

## Observed classification uncertainty

Uncertainty validation returns the maximum absolute predicted score among observed classification errors.
Treat scores on that boundary as uncertain: `abs(score) <= threshold`.
If no error is observed, the threshold remains infinite.
This result describes observed coverage and does not establish reliability for unsampled designs.

Observed and predicted measures use the same conversion and scoring policies.
A frozen normalization reference keeps their score scales consistent.
Score-stratified searches evaluate bounded candidate ranks without assuming classification errors vary monotonically.
Unevaluated candidates retain unavailable values instead of implying correct classification.

## Fitting metadata and model selection

Estimator fitting accepts observation weights and `FitMetadataPolicy`.
The policy separates fixed fit options from metadata associated with individual rows.
Filtering, appending, and cross-validation preserve the association between each observation and its metadata.

Cross-validation subsets training weights and diagnostic weights independently.
Training weights influence fitted predictions; diagnostic weights influence reported validation statistics.
`ModelSelectionPolicy` configures GP validation partitions and scoring.
Defaults preserve deterministic folds and raw unweighted mean squared error (MSE).
Grouped partitions keep related observations together, and custom scoring can apply a different loss.

## Regression metric behavior

`regression_metrics` excludes zero-weight observations before weighted arithmetic, scale estimation, and logarithmic-domain checks.
Maximum error remains the unweighted maximum across every supplied row.
Normalized positive weights make weighted metrics independent of a common finite weight scale.

Root metrics are calculated separately from squared metrics.
Root mean squared error (RMSE) and residual standard deviation can therefore remain finite when squared values exceed float64 range.
Mean squared logarithmic error (MSLE) and root mean squared logarithmic error (RMSLE) are undefined for negative effective observations.
These output channels return `NaN` with a warning.
A zero-weight negative observation does not invalidate logarithmic metrics.

`n_predictors=None` means the predictor count is unknown.
Ordinary R-squared remains available, but adjusted R-squared is `NaN` until a model or caller supplies a count.
Adjusted R-squared uses the positive-weight observation count.
It is also unavailable when that count is at most `n_predictors + 1`.
