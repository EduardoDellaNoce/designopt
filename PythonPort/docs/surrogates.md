# Surrogate models API

The `designopt.surrogate` namespace provides sample-major regression models,
classification, active learning, uncertainty validation, and plotting.

## Models and capabilities

`PredictionModel` requires `predict`; `TrainableModel` also requires `fit`;
`UpdatingModel` adds `update`. `SurrogateModel` additionally exposes fitted
`design_samples` and `measures`, as required by active learning and progress
plots. `predict_measures` works with prediction-only models. Predictions hold
one row per design and one column per response. `select_prediction` accepts
integer output indices, rejecting Boolean and fractional values.

Native families are `LinearSurrogate`, `PolynomialSurrogate`,
`NonlinearSurrogate`, `GaussianProcessSurrogate`, and `CascadeForwardSurrogate`.
`cascade_forward_network_surrogate` returns the native cascade model;
`stepwise_linear_surrogate` returns a stepwise model. Neither offers the generic
search arguments. The kernel, tree, ensemble, neural-network and SVM regression
factories return `SklearnRegressorSurrogate` and support `parameter_space`,
`search_method`, and `search_options`. scikit-learn is a required dependency.
`gaussian_process_search_surrogate` selects native kernel/basis families using
cross-validation and records candidate scores and the selected configuration.

```python
import numpy as np
from designopt.surrogate import LinearSurrogate

x = np.array([[0.0], [1.0], [2.0]])
model = LinearSurrogate().fit(x, 1.0 + 2.0 * x)
model.update([[3.0]], [[7.0]])
assert np.allclose(model.predict([[0.5]]).mean, [[2.0]])
```

Native model prediction uses the configuration retained at the last successful
fit. Changing pending configuration does not change an existing fitted model;
a successful refit commits the replacement. GP and nonlinear models expose
`fit_failure_action="fallback" | "error"`, with per-output `used_fallback`,
`fit_failures`, and `fit_failure_kinds` diagnostics. Numerical or convergence
failures may select fallback; invalid configuration and malformed nonlinear
responses raise. Nonlinear responses must contain one finite value per input
row, shaped `(n,)` or `(n, 1)`. Native GP, nonlinear, and cascade models accept
an optional `optimizer` callable for integration and controlled failure tests.
It must honor the corresponding SciPy optimizer's arguments/result attributes.

## Classification

`classify_designs` classifies measure matrices against inclusive lower/upper
bounds. `train_svm_classifier` fits a classifier from Boolean or finite binary
0/1 labels; other labels raise. Its returned adapter provides `predict`, a
positive-for-True `decision_function`, and `support_vectors_` in original design
coordinates, including models fitted through a standardizing Pipeline. These
adapters work directly with the public classifier boundary/training-data plots.

`train_svm_active` supports continued training and broadcasts scalar requirement
limits over every measured output. It fills the maximum requested batch from
ranked distinct candidates when available. `snapshot_policy` uses the shared
`ActiveLearningSnapshotPolicy`; the default metrics-only policy does not copy
live models. `retain_candidates=False` omits candidate arrays and `trace_sink`
receives iteration records as they are produced.

## Active learning and history

`train_active` selects the most uncertain point from a sampled candidate pool.
`train_bayesian_uncertainty` instead uses an injected `UncertaintyOptimizer`
(default `scipy_uncertainty_optimizer`) to maximize each response's standard
deviation. `BayesianMeasureSelection` records the selection outcome.
`gaussian_misclassification_probability` and its acquisition wrapper are
separate utilities; deterministic predictions use inclusive limit membership.

`train_active`, Bayesian training, and top-down training accept
`allow_repeated_evaluations=True` by default for noisy observations. Set it to
False to skip exact previously evaluated rows; iteration records report repeated
and skipped counts. Returned training data contains finite accepted observations.
`logging_level=None` or `"off"` disables progress logging.

The shared snapshot policy defaults to `SnapshotMode.METRICS_ONLY`.
`PARAMETERS` invokes a supplied parameter snapshotter, `CHECKPOINTS` copies
models at the requested cadence, and `FULL_MODELS` copies each pre-update model.
The final post-update model remains in `result.model`. Full model histories can
require quadratic storage; opt into them only when that history is needed.

## Top-down sampling and plotting

`train_top_down` and `train_top_down_mapping` accept candidate strategies and
validate every selected design's width, finiteness, and box membership before
calling the expensive evaluator. `individual_limit_cadence=None` disables all
limit sampling; infinity disables periodic splits while retaining supplemental
limit sampling on exploration rounds. NaN cadence is invalid.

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
supplied. `regression_metrics` normalizes finite sample weights without overflow.
`find_uncertainty_score` scans score-stratified candidates within
`maximum_evaluations` (default 1000), evaluating all candidates when within that
budget. The threshold is the minimum absolute score of an observed classification
error, or infinity if no error was observed. Untested candidate responses remain
NaN and recorded indices expose coverage. Neither this scan nor
`validate_uncertainty_threshold` certifies reliability outside evaluated data;
classification errors need not be monotone in predicted score.

GP prediction limits estimate the two dominant cross-covariance work arrays,
not total process memory or arbitrary custom-kernel temporaries. Training limits
remain per covariance matrix. Plot and GIF estimates likewise cover documented
owned buffers; renderer/encoder/library allocations can add memory. Lower
resolutions and bounded histories remain useful for large runs.

Core figure export merges native `savefig_options` over defaults. Unsupported
black-and-white EPS raises explicitly. Renderer, content/layout and EPS metadata
compatibility options do not promise a different rendering implementation.
GIF `delaytime` is seconds and `duration` is milliseconds regardless of numeric
type. Rotation export restores elevation, azimuth, roll, and vertical axis.
Bundled colormaps load from package resources, validate known names, cache
immutable tables and return independent arrays; optional cmocean tables come
from its installed package resources, including its dedicated inverse maps.
