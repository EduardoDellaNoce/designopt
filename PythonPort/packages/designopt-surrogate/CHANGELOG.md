# Changelog

## Unreleased

- Behavior change: `designopt-surrogate` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- The learning trainers share their round bookkeeping, and each entry point keeps its own algorithm in reading order.
  `train_active`, `train_bayesian_uncertainty`, `train_top_down`, and `train_svm_active` build `LearningRunOptions`
  with one validating function and read their budgets from it. One rule sets the initial evaluation count, the
  round-start budget stop, the batch truncation, and the final round. One history object stores, streams, and counts
  the round records and keeps `final_checkpoint`. One writer emits the progress records.
  The two optimized regional samplers share their trial-refinement loop. All box samplers share one draw-and-validate step,
  and one validator reads retained training data. Duplicate array copies before record construction are removed.
  Fixed-seed runs of every trainer, candidate strategy, regional sampler, optimizer, and validator give bit-identical
  results, traces, log records, and evaluation order before and after this change.
- Behavior change: `cross_validate` resolves `logging_level` with the rule of the learning trainers.
  `"off"` now disables the fold progress records. Before, it raised `ValueError`. Other invalid levels still raise `ValueError`.
- Behavior change: `train_top_down_mapping` raises `TypeError` when the merged sampling options repeat a keyword
  that the workflow passes to a regional sampler. `rng` already raised. Before, the workflow values silently replaced
  `evaluation_ledger` and `allow_repeated_evaluations` options of a maintained sampler.
- Behavior change: some errors for invalid input have new messages. Their types are unchanged.
  Design-batch errors name the source of the designs, for example "invalid or out-of-bounds designs from sampling function".
  `train_active` reports invalid measures with the `train_top_down` message.
  `train_svm_active` reports "evaluated measure count does not match the supplied limits" also for the initial evaluation.
  Before, NumPy's broadcast message appeared there. `find_uncertainty_score` and the regional samplers report malformed
  retained training data with the trainer messages. The regional samplers validate `evaluation_ledger` and
  `allow_repeated_evaluations` before they sample, so an invalid ledger fails before any line search or optimization.

- The README now holds the surrogate method explanations from the removed `docs/surrogates.md` and
  `docs/api/surrogates.md`: a worked fit-and-predict example, the GP prediction equations, the model capability
  protocols, the learning routes and their result records, the snapshot modes, `final_checkpoint`, cross-validation
  weights, and boundary-plot returns. Statements that differed from the code are corrected: the final round's
  snapshot is decided before its update, so no pending checkpoint corrects the history; `cross_validate` always
  refits on all data; uncertainty validation has no `InsufficientEvidence` status, because the search checks at
  least one row; a one-dimensional `plot_surrogate_boundary` returns an empty marker line when the level is not
  crossed. Statements about removed work policies, byte caps, and `resource_policy` are not carried over.
- Behavior change: `cross_validate` has one partition parameter, `data_validation_partition`, with default 5.
  It takes a balanced fold count or one positive fold label per sample. The duplicate `n_folds` is removed and
  raises `TypeError`. Results are unchanged.
- Behavior change: `GaussianProcessSurrogate(optimize_hyperparameters=...)` raises `ValueError` that names the
  parameter for `"basisfunction"` and `"kernelfunction"`. These names select discrete families, which
  likelihood optimization cannot change; use `basis_candidates` and `kernel_candidates`. Before, they were accepted
  and optimized nothing. The supported values and their meanings are unchanged. The `ValueError` for an invalid
  value now includes its cause.
- Behavior change: `regression_metrics` uses plain formulas, for example R-squared = 1 - SS_res/SS_tot.
  Its supported numeric domain is ordinary engineering magnitudes in double precision.
  The binary-exponent scaling of root moments, the halved differences for overflowing residuals,
  and the overflow-safe weight normalization are removed. Variances still subtract the mean before squaring.
  Outside the domain, a metric other than MAPE that is not finite now raises `ValueError` that names it.
  Before, RMSE and the residual standard deviation stayed finite when MSE overflowed, and residuals beyond
  the double-precision range gave finite weighted metrics. Sample weights whose sum overflows now raise `ValueError`.
  MAPE keeps its spacing floor and can still be `+inf` when all effective observations of an output are zero.
  Results in the domain are unchanged: on 1,000 random datasets with magnitudes 1e-6 to 1e6, the largest
  relative difference is 3.8e-13, except a mean bias error near zero, whose difference is at most 6e-16 times the MAE.
  The mean of a constant column is no longer set to that constant. So a constant residual can now give a
  mean absolute deviation and residual standard deviation of rounding size, such as 1.4e-17 for five residuals of 0.1.
  Before, both were exactly zero.
- Behavior change: `LinearSurrogate.update`, `NonlinearSurrogate.update`, and `SklearnRegressorSurrogate.update` raise
  `ValueError` ("no finite training samples are available") when no new row is finite in every design and measure
  column. Before, they refit the unchanged training data and returned normally, so the update appeared to succeed.
  `PolynomialSurrogate`, `CascadeForwardSurrogate`, and `GaussianProcessSurrogate` already raised this error.
  Update batches with mismatched rows in `NonlinearSurrogate`, or in a fitted `SklearnRegressorSurrogate`, now report
  "training data must be sample-major matrices with matching rows", as the other families do.
  Updates with at least one finite new row are unchanged. Learning workflows pass finite measures and are unchanged.
- Behavior change: Acquisition queries request latent uncertainty only through the optional method
  `predict_latent(design_samples)`. `GaussianProcessSurrogate` provides it, and it equals
  `predict(design_samples, uncertainty_kind="latent")`. Active learning, the acquisition samplers, the candidate
  strategies, and `AcquisitionModel` call `predict_latent` when the model has it, and `predict` otherwise.
  Before, they inspected whether `predict` accepted an `uncertainty_kind` keyword. A custom model with that keyword
  but without `predict_latent` now gets its ordinary `predict` call. A subclass of `GaussianProcessSurrogate`
  that overrides `predict` without the `uncertainty_kind` keyword must also override `predict_latent`.
  The `PredictionModel` protocol is unchanged. Results for built-in models are unchanged.
- Behavior change: `predict_measures` passes the output selection only to the optional method
  `predict_selected(design_samples, measure_index)`. `GaussianProcessSurrogate` and `SklearnRegressorSurrogate`
  provide it, so they still skip backend work for zero selected outputs. Before, `predict_measures` inspected whether
  `predict` accepted a `measure_index` keyword. A custom model with that keyword but without `predict_selected`
  now gets `predict(design_samples)`, and `predict_measures` selects the columns. Results for built-in models are unchanged.
- Behavior change: Learning workflows convert bottom-up mapping results with `designopt.core.coerce_mapping_result`.
  Regression training uses `finite=True`. Classification and calibration truth use `finite=False`.
  This applies the core shape rule. An output group returned as an empty vector becomes an `(n, 0)` matrix.
  Before, it raised `ValueError`. For one design, a vector with `k` entries becomes one row `(1, k)`.
  Before, it became one column `(k, 1)` and raised a row-count error.
  For one design, a scalar becomes `(1, 1)`, and a one-entry tuple is the performance group. Before, both raised `ValueError`.
  A result object that is not array data raises `TypeError`. Boolean and object arrays that NumPy converts to real
  numbers are accepted, as in core. Before, they raised `ValueError`. Results for previously accepted mapping results are unchanged.
- Behavior change: Remove `ResourceBudgetPolicy` governance and the learning work ledger from learning, validation, sampling, and plotting.
  These functions do not read untrusted input. Scientific budgets stay as method options.
  Remove the `resource_policy` parameter from `train_active`, `train_bayesian_uncertainty`, `train_top_down`, `train_top_down_mapping`,
  `train_svm_active`, `find_uncertainty_score`, the six regional samplers, `plot_surrogate_boundary`,
  `plot_classifier_decision_boundary_2d`, `plot_classifier_decision_boundary_3d`, and `plot_top_down_iteration_progress`.
  Remove `work_policy` from the five trainers, `cross_validate`, and `find_uncertainty_score`.
  Remove `LearningWorkPolicy`, `LearningWorkEvidence`, and the `learning_work` module.
  `LearningRunOptions` moves to `learning_boundaries` and stays exported from `designopt.surrogate`.
  Its `resource_policy` and `work_policy` fields become `maximum_no_progress_rounds` and `retain_trace`.
  `maximum_no_progress_rounds` (default 1) and `retain_trace` (default `True`) become keyword options of every trainer.
  The removed caps were 2,000,000 candidate or grid rows, a 512 MiB memory estimate, 512 progress figures,
  and the optional predictor-row, proposal-round, retained-training-row, and retained-byte caps.
  An explicit `resource_policy` also lowered `max_evaluations` to its `maximum_evaluations`. These limits no longer raise `OverflowError`.
  The stop reasons `predictor_row_budget` and `proposal_round_budget` no longer occur. Use `iterations` to limit rounds;
  every round is one proposal round.
  `find_uncertainty_score` no longer reports `InsufficientEvidence`, which only the proposal-round cap produced.
  Its `tested_absolute_score_range` is always a tuple, and the `requested_evaluation_budget` field is removed.
  Learning results replace the `work` record with `completed_rounds`; `ActiveLearningResult` also reports `proposal_rounds`.
  `CrossValidationResult` and `UncertaintyScoreSearchResult` lose `work`, and top-down route options lose `candidate_budget`.
  `cross_validate` keeps fold records unless `save_only_performance_metrics=True`; `find_uncertainty_score` always keeps its batch records.
  The automatic point-model pool is now always 1000 candidates; the caps reduced it only above 13,419 design dimensions.
  The classifier retry pool is now `candidate_count * duplicate_retry_multiplier`; the caps reduced the default only above 2,234 dimensions.
  Candidate strategies receive an `AcquisitionModel` as `request.model` instead of a counting adapter.
  Its `predict` still returns latent uncertainty from models that support `uncertainty_kind`.
  An unavailable-model `train_top_down` result now records its route options in `effective_options`.
  Remove the model memory caps. `GaussianProcessSurrogate` loses `maximum_covariance_matrix_bytes`
  (default 256 MiB, which refused more than 5,792 training rows) and `prediction_working_memory_bytes`.
  Prediction keeps the previous default block of about 32 MiB of temporaries as a fixed size, so predictions are unchanged.
  A different block size changes predictions by up to 7e-11 through linear-algebra rounding, so no other size was chosen.
  `PolynomialSurrogate`, `polynomial_exponents`, and `polynomial_features` lose `maximum_exponent_bytes`/`maximum_bytes`
  (64 MiB), `maximum_feature_matrix_bytes`/`maximum_matrix_bytes` (512 MiB), and `feature_working_memory_bytes`/`working_memory_bytes`.
  Feature tiles keep the previous default of 2,097,152 values as a fixed size. `maximum_terms` (default 100,000) stays.
  It is the enumeration budget for the `comb(d + p, p)` basis terms. `maximum_model_selection_fits` also stays as an enumeration budget.
  Docstrings and the README state the memory cost of traces, candidate pools, model snapshots, GP fits, and polynomial features.
  Fixed-seed default runs of every trainer, validator, and plot give identical results before and after this change.

- Behavior change: All learning trainers decide their final round with one rule.
  Before, top-down training marked a round final under a predictor-row cap only when the requested rows equaled the cap.
  Bayesian and classifier training predicted the rows of the next round instead.
  When neither rule detected finality, each trainer kept a pending copy of the pre-update state.
  It replaced the last trace record after the run, and the live event of that round lacked its snapshot.
  Now each round applies the stop rule of the next round start to its own counts before the update.
  A budget that is not a multiple of the batch size ends with a short batch that spends it exactly.
  The decision is exact, so the live event of the final round carries its snapshot and no pending copies are kept.
  Runs without a predictor-row cap select the same final round as before.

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
- Document nonconvergence policies, wrapper-owned scientific defaults, and regression metric conventions.
  Explain analytic test references and forwarded callback options. Preserve models, histories, and search defaults.

- Explain sampling, covariance, metrics, learning budgets, and validation contracts through behavior and theory.
  Keep numerical methods and defaults unchanged. Isolate model fixtures and use numerical tolerances and stable parameter diagnostics.

- Select novel sampling candidates before truncation. Keep standalone regional sampling defaults and explicit repeated-observation options.
  Accept read-only input arrays by making owned copies when mutation is necessary.
- Stabilize Gaussian-process kernels and sampling directions on extreme finite inputs.
  Validate learning controls before physical evaluation.
- Enrich traces before retaining them. Expose the final off-cadence model checkpoint without replaying iteration callbacks.
  Preserve one live sink event per completed learning iteration.
- Resolve prediction keyword support at the query boundary. Preserve minimal opaque callbacks and propagate callback errors directly.
  Load public surrogate symbols on demand within the existing distribution.
- Keep teaching geometry and display choices available in boundary and classifier plots.

- Accept historical model and evaluation rows outside a narrowed query box.
  Project sampling starts and regional bounds into the current box; reject newly proposed exterior rows.
- Specialize degree-zero and degree-one polynomial features while preserving feature order and the term budget.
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
- Retain effective options and actual final checkpoints.
  A checkpoint is a saved model-state copy at a selected training round.
  Pass completed records to a caller function.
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
