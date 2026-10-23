# Changelog

## Unreleased

- Behavior change (default): `plot_classifier_decision_boundary_3d` defaults to `resolution=41` instead of 25.
  Tradeoff: 4.4 times as many classifier scores and about 2.6 times the extraction time; pass
  `resolution=25` for the old cost. (xray-projection:XRP-05)
- Internal change: the private module `designopt.surrogate.plotting_geometry` is removed; the plots import the
  level-set functions from `designopt.core.plotting.level_sets`. Drawn surfaces do not change.
  (xray-projection:XRP-08)
- Breaking behavior change: `train_svm_classifier` uses class-balanced weights (a uniform class prior), weighted
  standardization, and the kernel scale `sqrt(d)`. A two-class fit
  tunes `C` and the scale by random search (new `hyperparameter_trials=50`, and `rng` with a fixed default seed).
  The search assigns the rows once to `K = min(5, n_rows)` stratified folds by one stratified K-fold rule (shuffle
  the rows of each label with the generator, place the label groups one after the other, and deal the sequence to the
  folds in one continuous modulo-K order). Every trial scores the balanced accuracy of all its out-of-fold predictions
  once (pooled, weighted by `sample_weight`), and the first best trial wins. The objective is the pooled
  class-balanced out-of-fold error. Labels with fewer rows than folds are accepted. The search draws random trials,
  because scikit-learn has no Bayesian optimization (SL-01 resolution). (R2-030, amendment T1-01; an
  interim rule used scikit-learn `StratifiedKFold(min(5, minority count))` and the mean of the per-fold balanced
  accuracies.) `hyperparameter_trials=None` gives the fixed fit. An exactly
  constant design column gets its constant as the center and the scale 1 in every fold and in the final fit. Before
  this rule, the rounding of the weighted mean (for example `6.999999999999999` for the value 7 with six `False` rows
  and one `True` row) could give a scale near `1e-15`, which magnified a query change of 0.1 into a label change.
  A `gamma` in `two_class_options` or `one_class_options` now acts on the standardized designs, in units of the
  column standard deviation; before, it acted in design units. For one design column, multiply an old value by the
  weighted column variance to keep its kernel; for example, a one-class `gamma=1` on rows with sample variance `5/32`
  becomes `gamma=5/32`.
  Tradeoff: about 251 SVC fits per model update instead of one (also with 2 to 4 minority rows, which now use up to 5
  folds), and selected designs change. (surrogate-learning:SL-01)
- Breaking interface change: resuming `train_svm_active` from `initial_model` requires `resume_predicate`, a
  `ClassificationPredicate` with the same channel and limits; a mismatch raises `ValueError`. Before, labels of two
  feasibility rules could mix silently. (surrogate-learning:SL-02)
- Breaking behavior and interface change: an omitted top-down `upper_limits` is unrestricted; before, it
  was zero. Pass `upper_limits=0` for the old target. `train_svm_active` requires both limits. An unscheduled round
  logs a warning. (surrogate-learning:SL-04)
- Breaking behavior change: default candidate pools use the count `default_candidate_count(d)` (1,000,000 up to
  15 variables); before, 1000 or an explicit count. `duplicate_retry_multiplier` is removed, and the retry pool
  follows the memory rule of that count. Tradeoff: finer boundary resolution, but up to 1000 times more predictions per route
  and about 546 MiB per pool; pass a smaller count for a cheaper search. (surrogate-learning:SL-05)
- Breaking behavior and interface change: a top-down round without a novel design no longer stops the run; the run
  ends by `iterations` or `max_evaluations`. Removed: `maximum_no_progress_rounds`, `maximum_model_fits`
  with `LearningStopReason.FIT_BUDGET`, `initial_evaluation_ledger`, and the top-down acquisition-state options and
  sampler argument. Tradeoff: stalled runs do more acquisition work. (surrogate-learning:SL-06)
- Behavior change: `sample_exploration_optimal_acquisition` ranks and reports region membership with the strict rule
  of the other samplers; a request without limits raises `ValueError`. Selections change only at exact equality.
  (surrogate-learning:SL-08)
- Documentation: the internal acquisition optimizers state that each start is one plain bounded local solve.
  (surrogate-learning:SL-09)
- Behavior change: `regression_metrics` computes RMSE, R-squared, explained variance, and the residual standard
  deviation from per-column scaled root mean squares, and divides the positive weights by their largest value before
  their sum. Before, plain sums raised `ValueError` for data near
  `1e-200` or `1e200` (for example "mse is not finite") and for weights whose sum overflows, such as `[1e308, 1e308]`;
  these inputs now return the textbook metrics. `mse` is `rmse**2` and can be `+inf` above an RMSE of about
  `1.34e154`; R-squared and explained variance can be `-inf`. A residual, the maximum error, a centered residual, a
  centered observation, or an SMAPE denominator that is not finite still raises `ValueError` that names it; the
  finiteness checks of the other metrics are removed. Ordinary magnitudes change only at rounding. This reverses the
  plain-sum part of the earlier `regression_metrics` entry in this section. Reason: the range-safe formula returns
  the textbook metrics where plain sums overflow or underflow. (surrogate-learning:SL-10)
- Behavior change: `find_uncertainty_score` checks the ranks `round(linspace(1, n, m))`; before,
  truncation favored smaller scores. Thresholds and `NoErrorsObserved` can change. (surrogate-learning:SL-14)
- New option: `find_uncertainty_score(validation_region=...)` replaces the training-derived sampling box.
  (surrogate-learning:SL-15)
- Breaking change: `gaussian_misclassification_probability` is removed; `gaussian_misclassification_acquisition`
  remains. (surrogate-learning:SL-17)
- Behavior change (default): `ActiveLearningSnapshotPolicy` defaults to `SnapshotMode.FULL_MODELS`, so default
  traces can be plotted. Tradeoff: one deep model copy per model update; pass
  `SnapshotMode.METRICS_ONLY` for long runs. (surrogate-learning:SL-18)
- Behavior change and interface change (no alias): `ActiveLearningSnapshotPolicy` counts its `cadence` in completed
  model updates. The trainers capture a snapshot only in a round that updates the model
  and pass the one-based update number. `retains_iteration(iteration, ...)` is replaced by
  `retains_update(update_number, ...)`. `CHECKPOINTS` and `PARAMETERS` also keep the first update, whose pre-update
  model is the initial model;
  `retain_final` keeps the final update. A record of a round without an update holds no snapshot, and
  `final_checkpoint` is the record of the final model update. Before, the cadence tested the one-based round number,
  `FULL_MODELS` copied an unchanged model into the record of every empty round, `CHECKPOINTS` kept other rounds than
  the cadence whenever rounds were skipped or empty, and with a cadence above 1 no initial model was kept. Reason: each
  retained copy belongs to one model change, and a round without an update copies no unchanged model (R3-05).
  Tradeoff: `FULL_MODELS` uses less memory in runs with empty rounds; `CHECKPOINTS`
  keeps the initial model, the models before updates k, 2k, ..., and the final update (about `k / cadence + 2`
  copies). Rounds without a novel design can end the run after any update, and the trainer cannot know this before the
  update. With `retain_final=True`, the trainers therefore hold the pre-update state of each update that the cadence
  skips as one pending snapshot until the next update. When the run ends, `final_checkpoint` is a copy of the record
  of the final update with that snapshot; the record in `iterations` and the streamed event keep the cadence decision.
  Cost: `CHECKPOINTS` then copies the model at every update and `PARAMETERS` calls its snapshotter at every update,
  with at most one pending copy at a time; pass `retain_final=False` to copy only on the cadence. (An interim rule
  kept the final update only when it was on the cadence or known in advance as final.) Fitted models and selected
  designs do not change. (R2-033, surrogate-learning:SL-18)
- Behavior change: `train_top_down_mapping` and `train_bayesian_uncertainty` check only the selected channel; the
  unused channel may keep signed infinite signals, because the model never uses it. (surrogate-learning:SL-19)
- Behavior change: `train_top_down`, `train_top_down_mapping`, `train_bayesian_uncertainty`, and `train_active` accept
  a selected response of `+inf` or `-inf` as a rejected design. Such a row is evaluated, counted, recorded (the round
  records keep the raw value), and added to the evaluation ledger, and the complete-row filter of the model fit or
  update leaves it out. `_chosen_measure` loses its `require_finite` option,
  and the measure callback check (`_evaluate_measure`) rejects only `NaN`. The result `design_samples` and `measures`
  of `train_top_down` and `train_top_down_mapping` are now read from the model after each update, as
  `train_bayesian_uncertainty` already did, so they no longer contain rows that the model dropped. Before, the first
  infinite selected response raised `ValueError` ("the selected ... measures must be finite for regression
  learning", or "measure_function returned an invalid sample-major measure matrix") and ended the run. Reason: a
  mapping returns signed infinity for a design that it rejects, for example after a failed analysis; the model still
  trains on the other rows. A fit or an update batch without any finite selected row still raises ("no finite
  training samples are available"), so one round whose every design is rejected ends the run (round-2
  resolution: no change to that SR10 rule). `NaN` still raises. (R2-029, surrogate-learning:SL-19,
  surrogate-regression:SR10)
- Behavior change: `LinearSurrogate.fit` accepts a weight matrix within `1e-12` relative Frobenius asymmetry and fits
  its symmetric part; before, a roundoff asymmetry was rejected and only one triangle entered the fit.
  (surrogate-regression:SR02)
- New option and behavior change: `PolynomialSurrogate(maximum_feature_bytes=536870912)` bounds the estimated
  model-owned feature arrays of each fit and each prediction call, `8 * ((2 * n_rows + 3 * d + 2) * (n_terms - 1) +
  n_rows)` bytes. Before, no byte limit applied, and an
  oversized request allocated until NumPy raised `MemoryError`. Now an estimate above the budget raises `ValueError`
  that names `maximum_feature_bytes` before allocation, for example for 100,000 query rows with a 1,000-term basis
  (about 800 MB of features). Tradeoff: a default candidate pool of 1,000,000 rows passes in one prediction call only
  for a basis of at most 34 terms; split larger queries into row batches or raise the budget. The docstring and
  README also state that degree 0 is the constant mean model and that `maximum_terms` counts the intercept. This
  reverses the removal of the 512 MiB feature-matrix cap in the earlier entry in this section. Reason: the owner kept
  the cap, because the row-dependent feature storage, not the term count, exhausts memory.
  (surrogate-regression:SR03)
- Breaking behavior change: the default `GaussianProcessSurrogate` changes: for each output it scores 20 kernel
  and basis pairs (`kernel_candidates`, `basis_candidates`) by 5-fold held-out error, then fits the selected pair by
  maximum marginal likelihood with a fitted signal deviation, generalized least-squares trend, and the noise floor
  `max(1e-3, 0.01 * std(y))`. New options `signal_standard_deviation`, `noise_standard_deviation`,
  `noise_standard_deviation_lower_bound`, and `rng`; `optimizer_starts` defaults to 1 instead of 5. Removed without
  alias: `noise`, `length_scale_bounds`, `noise_bounds`, and `gaussian_process_search_surrogate`. `standardize=True`
  now applies one standardization rule in primary, scoring, and recovery fits: the sample standard
  deviation (divisor `n - 1`), and a column whose deviation is below `sqrt(eps)` stays unchanged. A design in tiny
  units, such as `1e-20`, is therefore no longer rescaled; rescale it before fitting. Before, the
  population deviation and centering of every column; for example, the fixed zero-basis fit on the designs 0 and 2
  predicted 0.529566 at 1 instead of 0.565217. A design mean or deviation outside the float64
  range raises `ValueError`. Other surrogate families keep their scaling. Tradeoff: about 100 times the work of one fit in every `fit` and `update`; predictions change.
  (surrogate-regression:SR04)
- Breaking behavior change: each response column is an independent Gaussian process with its own selection,
  hyperparameters, and factor. Before, one shared covariance let a rough output distort a smooth one. Fitted
  attributes are per output; `fitted_noise` and `ModelSelectionPolicy.output_weights` are removed. Cost grows with the
  output count. (surrogate-regression:SR05)
- Breaking behavior change and new option: Gaussian-process recovery refits only the failed output with
  `fallback_options` (one marginal-likelihood fit), and a failed recovery raises `RuntimeError` naming both failures.
  Before, a fixed unfitted recovery marked every output. (surrogate-regression:SR06)
- Fix and behavior change: for a native kernel, `GaussianProcessSurrogate` gives the optimizer the analytic gradient
  of the negative profiled log marginal likelihood. Before, SciPy used
  forward differences with step `1e-8`. Their error, about 0.2 per entry on 20 rows of the Booth function, was as
  large as the gradient near the maximum. L-BFGS-B then stopped early or failed its line search (`ABNORMAL`), and in
  `benchmarking_surrogate.py` the primary and recovery fits both raised. A start also counts as converged when
  L-BFGS-B ends with an `ABNORMAL` line-search stop at an iterate that improved on its start, because that iterate
  cannot be improved at the available precision; an iteration or evaluation limit still counts as nonconvergence.
  A custom `optimizer` now
  receives `jac` (None for a callable kernel or a gradient-free method). Fitted settings move closer to the
  likelihood maximum, so predictions change slightly. A noiseless response can now reach its noise lower bound, so
  `hyperparameters_at_bounds` reports it. Cost: each likelihood evaluation also forms the inverse covariance, but a
  fit needs fewer evaluations; the 20-row Booth fit needs 37 evaluations instead of 250.
  (surrogate-regression:SR04, S1-04 follow-up)
- Documentation: the `GaussianProcessSurrogate` Notes, the `_fit_single_output` Notes, and the README state the
  shared convergence rule (optimizer success and a line-search stop are converged; an iteration or evaluation limit is
  a recognized nonconvergence failure). (R2-025, surrogate-regression:SR04, SR06)
- Documentation: the `_profile_fit` Notes, the `_design_standardization` Notes, and the README state that
  a rank-deficient whitened basis gets the minimum-norm coefficients (SR01). Fitted values at the training rows do not
  depend on this choice; only extrapolation along an unidentified direction does. (R2-026, surrogate-regression:SR01,
  SR04)
- Documentation: the `_select_output_family` Notes, the `GaussianProcessSurrogate.fit` Raises section, and the README
  state that a nonfinite held-out prediction or selection loss raises `ValueError` outside ordinary magnitudes
  (P1). (R2-027, surrogate-regression:SR04)
- Behavior change: `Prediction` checks its mean before the array-format check and raises `ValueError("prediction mean
  is not finite: the fitted response overflowed float64 or the model has nonfinite coefficients; scale the design
  variables or query closer to the training data")`. `PolynomialSurrogate.fit` and `.predict` compute their monomial
  features with NumPy overflow warnings suppressed and raise `ValueError("polynomial features overflow float64; scale
  the design coordinates before polynomial expansion")` for a nonfinite feature, before the least-squares solve or the
  product; the public `polynomial_features` keeps its documented infinite result. The products of
  `LinearSurrogate.predict`, `PolynomialSurrogate.predict`, and `GaussianProcessSurrogate.predict` run with NumPy
  overflow warnings suppressed, so the owned error is the only signal. Before, the generic "mean must be a finite one-
  or two-dimensional array" message came with a NumPy `RuntimeWarning`, and a polynomial fit at `1e200` raised
  `numpy.linalg.LinAlgError` ("SVD did not converge"), which named the wrong cause. Reason: policy P1 asks for owned
  errors that name the cause and the remedy. The exception class stays `ValueError`. Finite results do not change.
  (R2-077)
- Breaking behavior change: the tree, ensemble, kernel, network, and SVM factories default to
  `parameter_space="auto"`, a 50-trial randomized search over preset hyperparameter spaces; explicit random
  searches also try 50 instead of 20. Tradeoff: about 251 fits per output instead of one, and at least 5 training
  rows; pass `parameter_space=None` for the single untuned fit. (surrogate-regression:SR07)
- Breaking behavior change: `NonlinearSurrogate` with a custom `model_function` and no `initial_parameters` raises
  `ValueError` at construction; before, at `fit`. (surrogate-regression:SR09)
- Breaking behavior change: `stepwise_linear_surrogate(*, p_enter=0.05, p_remove=0.10, upper="interactions")` runs
  stepwise regression by partial F-tests (Efroymson's method). Before, the selector kept half of the
  columns whatever their scores. The selector options are removed. (surrogate-regression:SR11)
- Breaking behavior change: `kernel_surrogate` fits a random-feature kernel model: random Fourier features with a
  linear epsilon-insensitive regression; before, exact kernel ridge regression. Tradeoff: a seeded approximation that
  ignores residuals inside `epsilon`, with cost near `O(n * n_components)` instead of `O(n**3)`.
  (surrogate-regression:SR12)
- Behavior change: the `kernel_surrogate` learner now applies its preprocessing itself. It
  removes zero-weight rows, normalizes the weights, and standardizes with the weighted mean and the weighted sample
  standard deviation (divisor `n - 1` for equal weights). Before, a `StandardScaler` pipeline step used the unweighted
  population deviation, zero-weight rows set the defaults `lambda = 1 / n` and `epsilon = iqr(y) / 13.49`, and a
  common weight factor such as 3 multiplied the effective box constraint by 3. The verified kernel convention is
  unchanged: `exp(-||u - u'||**2 / kernel_scale**2)` on standardized designs, `gamma = 1 / kernel_scale**2`.
  `fitted_models` entries are the learner itself instead of a pipeline. Unweighted predictions change slightly,
  because the kernel scale now acts on designs divided by the sample instead of the population deviation.
  (surrogate-regression:SR12 follow-up)
- Documentation: the stepwise docstrings state the hierarchy rule, the strict entry and removal tests, the
  candidate order, and three numerical rules (zero-weight rows in the residual degrees of freedom, the rank test
  of a candidate, and the handling of a term with an undefined test).
  (surrogate-regression:SR11 follow-up)
- Behavior change (default): `CascadeForwardSurrogate.l2_regularization` defaults to 0.0 instead of `1e-6`, the plain
  unregularized objective. Tradeoff: a slightly higher overfitting risk on noisy data. (surrogate-regression:SR-U03)
- Documentation: the README states that optimizer nonconvergence of `NonlinearSurrogate`, such as the iteration
  limit, is a fitting failure. (surrogate-regression:SR-U04)
- Behavior change: integer controls use the core rule `designopt.core.validation.validate_integer`. A Boolean, a
  float, text, or another non-integer raises `TypeError` instead of `ValueError`. An integer below the minimum raises
  `ValueError`. The rule applies to `GaussianProcessSurrogate` (`maximum_model_selection_fits`, `optimizer_starts`,
  `model_selection_folds`), `PolynomialSurrogate` (`degree`, `maximum_terms`), `polynomial_exponents`
  (`n_dimensions`, `degree`, `maximum_terms`), the acquisition-sampler candidate count `NumberOfCandidates`,
  `batch_trial_size` of the optimal-acquisition samplers, and the sampler `measure_index`. NumPy integers are now
  accepted for `maximum_model_selection_fits`, `optimizer_starts`, `model_selection_folds`, `degree`,
  `maximum_terms`, `n_dimensions`, and `measure_index`; the models store them as built-in `int` values. Before,
  these controls rejected NumPy integers with `ValueError`. The private
  `designopt.surrogate.model_protocols._positive_integer` is removed.
- Typing: `lower_limit` and `upper_limit` of the acquisition samplers are annotated `numpy.typing.ArrayLike | None`
  instead of `object`, as their documentation already stated. Calls are unchanged.
- Interface change (no alias): the package root `designopt.surrogate` imports every listed name when it is imported.
  This is an eager import. The lazy-loading hooks (the module-level `__getattr__` and `__dir__` and the
  `_EXPORT_MODULES` map) are removed. One literal `__all__` lists the root names; strict type checking reads it.
  Plots are no longer root names, and importing the root does not import Matplotlib. Import
  `plot_cross_validation_predictions`, `plot_data_scatter_full`, `plot_surrogate_sections`, and
  `plot_top_down_iteration_progress` from `designopt.surrogate.plotting`; the four `plot_classifier_*` functions from
  `designopt.surrogate.classifier_plotting`; and `plot_surrogate_boundary` from
  `designopt.surrogate.boundary_plotting`. scikit-learn still loads only when a function first needs one of its
  models.
- Import time (fresh processes, median of 9 paired runs on the development machine, where
  `import numpy, scipy.optimize` takes 0.84 s). The comparison root is a lazy (PEP 562) root rebuilt over the current
  modules, so only the root design differs; it is not the exact earlier root. `import designopt.surrogate` takes
  0.94 s, against 0.004 s for the lazy root. The typical import
  `from designopt.surrogate import LinearSurrogate, cross_validate` takes 1.01 s, against 0.95 s. Requesting every
  root name takes 1.00 s, against 1.41 s, because the root no longer loads Matplotlib. Medians of cases that do the
  same work differ by up to about 0.07 s between runs; for example, the typical import contains the root import.
- Interface change (no alias): `CascadeForwardSurrogate.random_state` is renamed `rng`, the random-generator name of
  every DesignOpt package. New option: it accepts a NumPy `Generator` as well as a nonnegative integer seed (default
  0, unchanged weights) or `None`. A wrong type now raises `TypeError`; before, it raised `ValueError`. A negative seed
  now raises `ValueError` at construction instead of at the first fit. The scikit-learn wrappers keep scikit-learn's
  own `random_state` parameter.
- New option: every trainer, sampler, and validator with an `rng` parameter accepts an integer seed as well as a
  `Generator` or `None`, converted by `numpy.random.default_rng`: `train_active`, `train_bayesian_uncertainty`,
  `train_svm_active`, `train_top_down`, `train_top_down_mapping`, `cross_validate`, `find_uncertainty_score`, and the
  six regional samplers `sample_limit_random`, `sample_exploration_random`, `sample_limit_line_search`,
  `sample_exploration_line_search`, `sample_limit_optimal_acquisition`, and `sample_exploration_optimal_acquisition`.
  A supplied Generator gives the same draws as before.
  `cross_validate` keeps its fixed fallback seed `CROSS_VALIDATION_PARTITION_SEED` for `rng=None`.
- Behavior change, superseded by surrogate-learning:SL-06, which removes `maximum_no_progress_rounds`: every trainer
  applies `maximum_no_progress_rounds` in every round, including the last one. A run
  whose last round evaluates no new design and reaches the allowance now reports `no_novel_designs` in
  `train_top_down` and `train_top_down_mapping` too. Before, top-down training reported `iterations_completed` in that
  case, unlike the Bayesian, classifier, and basic trainers. This removes the top-down no-progress exception of the
  last requesting round; that round remains the final round for snapshots.
- Behavior change: `completed_rounds` counts only rounds that evaluated at least one design and updated the model, in
  `train_top_down`, `train_top_down_mapping`, `train_bayesian_uncertainty`, and `train_svm_active`, as
  `train_active` already did. A round that requested designs but evaluated none still keeps its record in the trace,
  but no longer counts. Results with empty rounds therefore report smaller `completed_rounds` values.
- New: `LearningStopReason`, a string enumeration (`StrEnum`) exported from `designopt.surrogate`. Every learning
  result reports `stop_reason` as one of its values. The values equal the previous strings, so comparisons such as
  `result.stop_reason == "evaluation_budget"` still hold.
- New: `elapsed_seconds` on `ActiveLearningResult`, `BayesianUncertaintyResult`, `TopDownActiveLearningResult`, and
  `SvmActiveLearningResult`. It holds the wall-clock time of the whole trainer call, measured with
  `time.perf_counter`, including initialization and, for `train_top_down_mapping`, initial sampling. It is None
  only in a record that a caller builds directly.
- New: `train_top_down` accepts `logging_level` (default `"info"`) and `logger`. It reports the start and the end of
  each round that requests proposals, and the completed rounds with the stop reason at the end, as the Bayesian and
  classifier trainers do. `train_top_down_mapping` forwards its `logging_level` and `logger`; its completion record
  now comes from `train_top_down` with the same message.
- Removal: the `save_models` parameter of `train_top_down`, `train_top_down_mapping`, and
  `train_bayesian_uncertainty`, and the `save_models` field of `TopDownActiveLearningResult` and
  `BayesianUncertaintyOptions`. They duplicated a snapshot mode. Pass
  `snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS)` and read `snapshot_policy.mode` instead.
- Removal: the module `designopt.surrogate.models`, which only re-exported the model families and loaded all of them.
  Import the names from `designopt.surrogate` or from their defining modules: `cascade_models`
  (`CascadeForwardSurrogate`), `gaussian_process` (`GaussianProcessSurrogate` and the `GaussianKernel*` and
  `GaussianBasis*` types; surrogate-regression:SR04 removes `gaussian_process_search_surrogate`), `linear_models`,
  `nonlinear_models`
  (`NonlinearSurrogate`, `NonlinearModelFunction`, `quadratic_response`), `polynomial_models` (`PolynomialSurrogate`,
  `polynomial_exponents`, `polynomial_features`), and `model_protocols` (`FitFailureKind`, `Prediction`,
  `SurrogateModel`, `predict_measures`, `select_prediction`).
- Removal: `cascade_forward_network_surrogate`, which forwarded every argument unchanged. Construct
  `CascadeForwardSurrogate` directly with the same keywords.
- Removal: `uniform_candidate_sampler`. `LimitCandidateStrategy` and `ExplorationCandidateStrategy` now default to
  `uniform_design_box_sampler`, which draws the same pool from the same generator, so seeded results are unchanged.
  The `CandidateSampler` protocol takes its three arguments by position.
- Behavior change: `GaussianProcessSurrogate` accepts only the documented kernel and basis names, spelled exactly.
  The undocumented aliases `"rbf"`, the kernel names such as `"squaredexponential"` and
  `"ardsquaredexponential"`, the basis names `"none"` and `"purequadratic"`, and other case or separator variants
  now raise `ValueError`. Single-scale kernel names silently became per-coordinate (ARD) fits here.
- Behavior change (interface): observation weights have one name, `sample_weight`, as in scikit-learn.
  `LinearSurrogate.fit` and `LinearSurrogate.update`, `regression_metrics`, and the `ModelSelectionPolicy` field
  used `sample_weights` before. `cross_validate` now passes its `training_weights` to every model as
  `sample_weight` instead of inspecting the `fit` signature. A custom model whose `fit` uses another keyword needs a
  `fit_adapter`.
- Behavior change: `GaussianProcessSurrogate` (`optimizer_starts`, `maximum_model_selection_fits`) and
  `PolynomialSurrogate` (`maximum_terms`) accept NumPy integers, because the package now has one positive-integer
  check. Before, these options raised `ValueError` for a NumPy integer, whereas the samplers accepted one.
- Behavior change: `ExplorationCandidateStrategy` uses the package's one region-membership rule. Its selections are
  unchanged. A request with `region_lower` above `region_upper` now raises `ValueError`; before, no design counted as
  a member, and the strategy fell back silently.
- Behavior change: `NonlinearSurrogate` no longer repeats SciPy's own checks of `method`, `tr_solver`, and `loss`.
  An invalid value now raises SciPy's `ValueError` when `fit` runs instead of at construction. The fit still keeps the
  prior parameters and never falls back on it. Unknown option names and invalid tolerances still raise at
  construction, because SciPy accepts them silently.
- Packaging: the scikit-learn imports no longer wrap a missing dependency in a custom `ImportError` message.
  scikit-learn is a required dependency, so a broken installation raises Python's own `ModuleNotFoundError`.
- Behavior change: `train_top_down` and `train_top_down_mapping` skip a round for which the cadences schedule no
  candidate request. Such a round makes no record. Before, it was recorded as an empty round and,
  with the default no-progress allowance of one, stopped the run with `no_novel_designs`. For example, limit sampling
  off with exploration every third round now runs rounds 3 and 6 of 6 instead of stopping after round 1. The last
  round that requests proposals is the final round for snapshots. Seeded runs with unscheduled rounds can therefore
  evaluate more designs. (surrogate-learning:SL-06 later removes the no-progress allowance and the acquisition-state
  options.)
- Behavior change (interface): the six regional samplers (`sample_limit_random`, `sample_exploration_random`,
  `sample_limit_line_search`, `sample_exploration_line_search`, `sample_limit_optimal_acquisition`, and
  `sample_exploration_optimal_acquisition`) return a `CandidateSelection` instead of a design matrix. Read the
  designs from `.designs`. The record carries sampling evidence: region membership and fallback for
  exploration, and the acquisition value and the combined optimizer result for the optimized routes. Fields that a
  sampler does not compute are `None`. `RegionalCandidateStrategy` returns that record unchanged. Before, it replaced
  the evidence with acquisition 0 and `used_region_fallback=False`, also after a fallback.
- Behavior change (interface): `RegionalCandidateStrategy` always passes `evaluation_ledger` and
  `allow_repeated_evaluations` to its sampler and no longer has `with_evaluation_context`. Before, only the six
  maintained functions themselves received the ledger, so a `functools.partial` around one of them lost it, proposed
  known designs, and could stop the run with `no_novel_designs`. Custom regional samplers must accept both keywords.
  They can return a `CandidateSelection` or a bare design matrix, whose evidence is then unavailable.
- Behavior change (interface): `CandidateSelection` moved to `designopt.surrogate.acquisition` and is still exported
  from `designopt.surrogate`. Its `acquisition` is optional (`None` means not computed), and `used_region_fallback`
  is `bool | None` with default `None` (not reported). Built-in strategies still report `False` when they did not fall
  back. `TopDownIteration.acquisition` stores NaN instead of 0 for an evaluated design without an acquisition value.
- Behavior change: Gaussian-process kernel and basis search fits each scoring fold with
  `fit_failure_action="error"`. Before, a fold fit that failed numerically fell back to a squared-exponential kernel,
  and the search stored that kernel's score under the candidate's name, so a failing kernel could be selected. A
  candidate that cannot be fitted now scores infinity. If no candidate can be fitted, the search raises
  `RuntimeError`. The final fit keeps the configured `fit_failure_action`. Selections can change.
  `model_selection_fit_count` includes the scoring fits that failed.
- Fix: `maximum_model_selection_fits` counts only the scoring fits that run plus the final fit. Before, a search with
  fewer than two folds, for example with one training row, was charged one scoring fold per candidate that never ran
  and could be rejected with a sufficient budget.
- Fix: a Gaussian process with a callable kernel copies the returned matrix before it adds noise. Before, a kernel
  that returned a cached array had its diagonal raised on every fit (1, then 1.2, then 1.4 for noise 0.2), and a
  read-only array made the fit fail. The copy costs one extra matrix allocation per callable-kernel evaluation.
- Behavior change: `hyperparameter_search_surrogate` and the scikit-learn factories with `parameter_space` set
  `error_score="raise"` unless `search_options` supplies another value. A candidate setting whose fit fails now stops
  the search with its error. Before, scikit-learn's default (`nan`) only warned and returned a fitted model, which hid
  an invalid setting. Pass `error_score=numpy.nan` to skip failing settings.
- Fix: `scipy_uncertainty_optimizer` and `scipy_internal_acquisition_optimizer` accept a fixed box, whose lower and
  upper bounds are equal. SciPy then returns no iteration count or status, which raised `AttributeError`. The result
  now reports `optimizer_iterations=None` and omits the missing status codes.
- Fix: with repeats allowed, `repeated_evaluations` in top-down and Bayesian records counts only the known designs that
  the round evaluates. Before, it also counted known proposals that the evaluation budget dropped.
- Fix: `NonlinearSurrogate` raises `ValueError` when its optimizer returns a parameter vector whose shape differs from
  the initial parameters, under either `fit_failure_action` and whatever the reported success. Before, the fit
  installed a successful result, lost the prior fit, and prediction failed later. A failed result was treated as
  nonconvergence. A complex or nonnumeric parameter vector now also raises `ValueError` when the optimizer reports failure.
- Behavior change: `scipy_internal_acquisition_optimizer` rejects a constraint with a SciPy method that ignores
  constraints, such as L-BFGS-B. It accepts SLSQP (the default), trust-constr, COBYLA, and COBYQA. The check runs
  before any acquisition call. Before, SciPy only warned and the constraint had no effect.
- Behavior change: `validate_uncertainty_threshold` and `find_uncertainty_score` use and record a `conversion_policy`
  with `reject_positive_infinity=True`. Both already rejected an evaluated `+inf` measure in every column, by
  patching the deficits after the conversion. The recorded policy did not contain that rule, so converting the
  evaluated measures with it did not reproduce the deficits of such rows. Labels, scores, and thresholds are
  unchanged.
- Behavior change: the package requires SciPy 1.12 or later (`scipy>=1.12,<2`) instead of 1.11.4. SciPy 1.12 also passes
  the `intermediate_result` record to `differential_evolution` callbacks, so the point SciPy adapters can record
  backend observations without extra objective calls.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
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
  `maximum_no_progress_rounds` (default 1) and `retain_trace` (default `True`) become keyword options of every trainer
  (surrogate-learning:SL-06 later removes `maximum_no_progress_rounds`).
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
  (surrogate-learning:SL-05 later replaces both pool rules with a count rule bounded by an estimated memory budget.)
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
