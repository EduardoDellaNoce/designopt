# Changelog

## Unreleased

- Behavior change: `GaussianProcessSurrogate` optimizes its hyperparameters from `optimizer_starts=5` starting length scales.
  It keeps the converged result with the lowest negative log marginal likelihood, so each fit runs up to five optimizations.
  One start could stop at a length scale on its lower bound and predict a constant, as in tutorial 03 (validation RMSE 0.31, now 0.014).
  The new `hyperparameters_at_bounds` flag reports a fitted length scale or noise on its bound. Use `optimizer_starts=1` for the previous fit.

- Behavior change: `CascadeForwardSurrogate` keeps finite weights when L-BFGS-B stops at its iteration or evaluation limit.
  It records the stop in the new `fit_failures` and `fit_failure_kinds` fields. Before, any such stop raised.
  This fixes `train_top_down_mapping(model_type="point-prediction")`, which failed with its default model.
  Use `nonconvergence="error"` to raise instead. Other optimizer failures still raise and keep the previous network.

- Explain shared Gaussian-process covariance settings, conditional uncertainty, custom callbacks, nonlinear initialization, and loss choices.
- Document one-sided exploration membership, normalized cutoff fallbacks, and top-down route defaults. Correct Boolean selector help.
  Explain scientific test references and the observed-error calibration envelope.

- Explain acquisition factors through boundary distance and predictive deviation. Correct acquisition-update callback timing.
  State that historical ray-sampling rows may lie outside proposal bounds and replacement-selected starts can repeat.
- Document resource and nonconvergence policies, wrapper-owned scientific defaults, and regression metric conventions.
  Explain analytic test references and forwarded callback options. Preserve models, histories, and search defaults.

- Explain sampling, covariance, metrics, learning work, and validation contracts through behavior and theory.
  Keep numerical methods and defaults unchanged. Isolate model fixtures and use numerical tolerances and stable parameter diagnostics.

- Select novel sampling candidates before truncation. Keep standalone regional sampling defaults and explicit repeated-observation options.
  Accept read-only input arrays by making owned copies when mutation is necessary.
- Stabilize Gaussian-process kernels and sampling directions on extreme finite inputs.
  Validate learning controls and cross-validation work before physical evaluation.
- Account for enriched traces before retaining them. Expose the final off-cadence model checkpoint without replaying iteration callbacks.
  Preserve one live sink event per completed learning iteration.
- Resolve prediction keyword support at the query boundary. Preserve minimal opaque callbacks and propagate callback errors directly.
  Load public surrogate symbols on demand within the existing distribution.
- Admit known boundary-extraction storage and expose classifier plotting resource limits.
  Keep teaching geometry and display choices available.

- Accept historical model and evaluation rows outside a narrowed query box.
  Project sampling starts and regional bounds into the current box; reject newly proposed exterior rows.
- Specialize degree-zero and degree-one polynomial features while preserving feature order and resource limits.
  Retain public classifier responses and remove only duplicate checks.
- Validate real numeric inputs and prediction dimensions across built-in models, estimator wrappers, classifier retries, and uncertainty scans.
  An estimator is a Python object with fitting and prediction methods.
  Support empty wrapper predictions with known output width. Preserve uncertainty metadata.
- Use the largest observed-error score as the uncertainty envelope with frozen conversion and scoring policies.
  The error envelope bounds observed error scores. Fixed conversion and scoring keep observed and predicted scores comparable.
  Preserve small representable Gaussian tail probabilities: probabilities far from the normal distribution's mean.
- Default high-level point-model candidate pools to 1000 designs.
  Filter known Bayesian candidates before selection. Bayesian candidates use a probability model for unknown responses.
  Report acquisition optimizer convergence separately from candidate usefulness.
  Acquisition scores rank proposed designs. Convergence means the optimizer met its stopping criteria.
- Add operation-wide learning work and retention limits. Retain effective options and actual final checkpoints.
  A checkpoint is a saved model-state copy at a selected training round.
  Pass completed records to a caller function and check initial or resumed training sizes before allocation.
- Support aligned estimator fitting metadata and independent cross-validation training and diagnostic weights.
  Metadata is additional fitting data or controls aligned with observations.
  Cross-validation predicts groups withheld from the corresponding training fits.
  Add configurable built-in Gaussian process selection and cascade optimizer controls.
  A Gaussian process models unknown responses through covariance between designs.
  A cascade network connects original inputs and earlier hidden outputs directly to each later layer.
  Move shared saved-model-state, input-validation, and plotting-geometry behavior into focused modules.
- Restore the independently installable distribution with its current implementation and tests.
- Add `designopt.surrogate` as the independently installable surrogate-model package.
- Limit package-root exports to entry points, options, and results.
  Exports are names available directly from the package import.
  Import protocols and iteration records from their defining submodules.
  A Python protocol specifies required methods and attributes without requiring inheritance from a common class.
