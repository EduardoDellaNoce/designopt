# designopt-surrogate

Independently installable and versioned `surrogate` component of DesignOpt.
Use the existing `designopt.surrogate` Python imports.

After publication, install with `python -m pip install designopt-surrogate`. From the source
workspace, use `uv sync --package designopt-surrogate`. To install the complete family,
including X-Ray and optional workbook and palette support, use `designopt`.

See the [workspace documentation](../../README.md) for development and release workflows.

Learning results retain effective controls and completed work evidence.
`LearningWorkPolicy` bounds predictor rows, proposal rounds, retained training
rows and trace arrays; `retain_trace=False` supports streaming through
`trace_sink`. Known successful designs are not evaluated again by default.
Point-model top-down mapping uses 1000 candidates unless explicitly overridden.
Acquisition optimization keeps usable bounded candidates separately from
convergence evidence, with an explicit policy for ordinary nonconvergence.

Uncertainty validation reports the maximum absolute predicted score among
observed classification errors, including its boundary as uncertain. No observed
error retains an infinite threshold. This is observed coverage, not a certificate
for unsampled designs. Shared conversion/scoring policies use one frozen observed
normalization reference for prediction and evaluation.

Estimator fitting accepts aligned observation weights and `FitMetadataPolicy`;
cross-validation subsets training weights and reporting weights independently.
`ModelSelectionPolicy` configures native GP partitions and scoring while
preserving deterministic folds and unweighted raw MSE by default.

`regression_metrics` excludes zero-weight observations before weighted
arithmetic, numerical scale selection, and logarithmic-domain checks. Its
maximum error remains the unweighted maximum over all rows. Stable root
metrics remain finite when a squared metric cannot be represented. MSLE and
RMSLE are undefined (`NaN`, with a warning) for outputs with negative effective
observations. `n_predictors=None` means unknown: ordinary R-squared remains
available, while adjusted R-squared is `NaN` until a model or caller supplies
a count. Adjusted R-squared uses the positive-weight sample count and is also
unavailable when that count is at most `n_predictors + 1`.
