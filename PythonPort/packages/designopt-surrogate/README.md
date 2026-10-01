# designopt-surrogate

Independently installable and versioned `surrogate` component of DesignOpt.
Use the existing `designopt.surrogate` Python imports.

After publication, install with `python -m pip install designopt-surrogate`. From the source
workspace, use `uv sync --package designopt-surrogate`. To install the complete family,
including X-Ray and optional workbook and palette support, use `designopt`.

See the [workspace documentation](../../README.md) for development and release workflows.

`regression_metrics` excludes zero-weight observations before weighted
arithmetic, numerical scale selection, and logarithmic-domain checks. Its
maximum error remains the unweighted maximum over all rows. Stable root
metrics remain finite when a squared metric cannot be represented. MSLE and
RMSLE are undefined (`NaN`, with a warning) for outputs with negative effective
observations. `n_predictors=None` means unknown: ordinary R-squared remains
available, while adjusted R-squared is `NaN` until a model or caller supplies
a count. Adjusted R-squared uses the positive-weight sample count and is also
unavailable when that count is at most `n_predictors + 1`.
