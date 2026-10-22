# designopt-surrogate

This package provides response approximation models, classifiers, validation metrics, plots, and active-learning workflows.
Regression predicts numeric responses. Classification assigns labels, such as whether a design meets its response limits.
Install and version it independently. Import its functions through `designopt.surrogate`.

After publication, install with `python -m pip install designopt-surrogate`.
In the source workspace, use `uv sync --package designopt-surrogate`.
To install all DesignOpt components, including X-Ray and optional workbook and palette support, use `designopt`.
See the [workspace documentation](../../README.md) for development and release procedures.

Importing `designopt.surrogate` imports every listed name directly. This is an eager import, and it does not import Matplotlib.
Python imports a package before its submodules, so an import of any `designopt.surrogate` submodule also runs this eager import.
Plots are available only from `designopt.surrogate.plotting`, `designopt.surrogate.classifier_plotting`, and `designopt.surrogate.boundary_plotting`.
scikit-learn is a required dependency. Its modules load when a function first needs one of its models, so a missing installation raises its import error at that call.

## Fit and predict a model

A surrogate predicts response measures from design coordinates using previously evaluated observations.
Training arrays contain one row per design and one column per input coordinate or response measure.
This layout is sample-major. Models preserve the pairing between design rows and response rows.

```python
import numpy as np
from designopt.surrogate import LinearSurrogate

x = np.array([[0.0], [1.0], [2.0]])
model = LinearSurrogate().fit(x, 1.0 + 2.0 * x)
model.update([[3.0]], [[7.0]])
prediction = model.predict([[0.5]])
print(prediction.mean)  # [[2.]]
print(prediction.standard_deviation)  # None
```

`LinearSurrogate` fits `y = b0 + b1*x1 + ... + bd*xd` by least squares.
Least squares chooses the coefficients that minimize the sum of squared residuals.
The three observations lie on `y = 1 + 2x`, so the fit recovers `b0 = 1` and `b1 = 2`.
The prediction at `x = 0.5` is therefore 2.
`update` appends the observation `(3, 7)` and refits. That point lies on the same line, so the coefficients stay the same.
A linear model has no uncertainty estimate, so `standard_deviation` is `None`.

Prediction returns a `Prediction` record with aligned means and, when supported, standard deviations.
Unavailable uncertainty remains `None`; zero deviation describes a deterministic prediction.
Fitting removes rows that contain NaN or infinity, so retained training data are finite.
Complex, Boolean, and nonnumeric designs and measures raise `ValueError` before numeric conversion.
Prediction uses the configuration retained at the last successful fit.
Changing a configuration field does not change the fitted model until the next fit.

Workflows request only the model capabilities that they use.
These capability interfaces are protocols: a class satisfies one by providing its methods, without inheritance.

| Protocol | Required members | Used by |
| --- | --- | --- |
| `PredictionModel` | `predict` | `predict_measures`, `validate_uncertainty_threshold` |
| `TrainableModel` | `predict`, `fit` | `cross_validate` |
| `UpdatingModel` | `predict`, `fit`, `update` | Base of `SurrogateModel` |
| `RetainedPredictionModel` | `predict`, `design_samples`, `measures` | Regional samplers, candidate strategies, `find_uncertainty_score`, `plot_surrogate_boundary` |
| `SurrogateModel` | `predict`, `fit`, `update`, `design_samples`, `measures` | Active-learning trainers, `plot_top_down_iteration_progress` |

## Prediction and training

`predict_measures` and `select_prediction` accept zero-based numeric output indices or a Boolean vector.
Numeric indices preserve order and repeated columns. `None` and empty numeric sequences select every output.
A Boolean vector must have one entry per output. An all-false vector returns one row per query and zero columns.
Fractional indices raise `ValueError`. Selection preserves the named uncertainty kind.
A model that provides `predict_selected(design_samples, measure_index)` computes only the selected outputs.
The GP and scikit-learn adapters provide it. Other models receive `predict(design_samples)`, and `predict_measures` selects the columns.
Gaussian-process and estimator-adapter predictions bypass their backends for zero selected columns or zero query rows.
Empty queries retain the selected output width. Available uncertainty keeps the same empty dimensions; unavailable uncertainty remains `None`.

Built-in model families are `LinearSurrogate`, `PolynomialSurrogate`, `NonlinearSurrogate`, `GaussianProcessSurrogate`, and `CascadeForwardSurrogate`.
An estimator is a Python object with fitting and prediction methods.
`SklearnRegressorSurrogate` gives scikit-learn estimators the shared surrogate interface. This interface translation is the adapter pattern.
It clones one estimator for each response column.
The factories `kernel_surrogate`, `regression_tree_surrogate`, `ensemble_tree_surrogate`, `svm_regression_surrogate`, and `neural_network_surrogate` return it.
They accept `parameter_space`, `search_method`, and `search_options` for grid or randomized parameter search.
`hyperparameter_search_surrogate` wraps any estimator in the same search.
`stepwise_linear_surrogate` also returns `SklearnRegressorSurrogate`, without the search arguments.
Construct the Python cascade-forward network directly with `CascadeForwardSurrogate`.
Its `rng` field (default 0) sets the initial weights; an integer seed gives equal networks for equal data.
Support-vector classifiers fit boundaries using selected training points called support vectors.

Gaussian processes model unknown responses through covariance between observed and queried designs.
Covariance describes how modeled responses vary together around their means.
A covariance kernel `k` calculates this relationship from design coordinates. Its length scales control correlation decay with coordinate separation.
A mean basis `h` supplies functions whose fitted combination describes the response trend.
The built-in kernels are squared exponential, exponential, Matérn 3/2, Matérn 5/2, and rational quadratic; a callable kernel is also accepted.
The bases are zero, constant, linear, and quadratic.
Select them by their exact names: `"squared_exponential"`, `"exponential"`, `"matern32"`, `"matern52"`, `"rational_quadratic"`, and `"zero"`, `"constant"`, `"linear"`, `"quadratic"`.
Other spellings raise `ValueError`. This includes the single-scale name `"squaredexponential"`: it would mean one shared length scale, but every built-in kernel here fits one length scale per coordinate.
In the standardized coordinates used for fitting, the prediction at a design `x` is

```text
mean(x)            = h(x) @ beta + k(x) @ inv(K + s2 * I) @ (y - H @ beta)
latent_variance(x) = k(x, x) - k(x) @ inv(K + s2 * I) @ k(x)
response_variance  = latent_variance(x) + s2
```

Here `K` is the training covariance matrix, `k(x)` holds the covariances to the training designs, and `s2` is the noise variance.
Ordinary least squares fits the trend coefficients `beta` before covariance fitting. Prediction holds them fixed.
The deviations therefore exclude uncertainty from estimating `beta`, the length scales, and the noise.

Latent uncertainty describes the underlying response function.
Response uncertainty also includes modeled observation noise.
`GaussianProcessSurrogate` predictions use response uncertainty by default.
`GaussianProcessSurrogate.predict_latent` returns `predict(design_samples, uncertainty_kind="latent")`.
Built-in acquisition routes call `predict_latent(design_samples)` when the model provides it, and `predict` otherwise.
An acquisition function assigns each proposed design a score for choosing the next expensive evaluation.

Gaussian process (GP) training can select covariance settings from observation density after integrating over unknown function values.
That integration is marginalization. The resulting density is the marginal likelihood; its logarithm is the log marginal likelihood.
Density describes probability spread across continuous response values.
`gaussian_process_search_surrogate` also selects the kernel and basis families by cross-validation.
It records candidate scores in `model_selection_scores` and the selection in `selected_kernel` and `selected_basis`.
The section [Fitting metadata and model selection](#fitting-metadata-and-model-selection) states its partition and loss.

When covariance factorization or numerical optimization fails, GP training can attempt one reduced fit.
The reduced fit uses the same accepted finite observations, standardization, and mean basis.
It uses a squared-exponential covariance, fixed length scales, and at least `1e-8` diagonal noise variance.
Configured noise above that floor remains effective.
`NonlinearSurrogate` instead falls back to an intercept-plus-linear least-squares fit for the failed output.
Only numerical failures or reported optimizer nonconvergence permit either fallback.
`fit_failure_action="error"` disables recovery.
`used_fallback`, `fit_failures`, and `fit_failure_kinds` report whether recovery occurred and why.
Invalid options, malformed responses, and unrelated callback errors propagate through direct fitting and model selection.
If reduced fitting also fails, Python's exception context retains the primary failure.
Numerical recovery adds a bounded attempt with a simpler model; it does not establish model accuracy.
GP, nonlinear, and cascade models accept an optional `optimizer` callable for integration and controlled failure tests.
It must accept the arguments and return the result attributes of the corresponding SciPy optimizer.

A GP fit with `n` training rows stores `n`-by-`n` covariance arrays and their Cholesky factor, about `8 * n**2` bytes each.
The factorization takes on the order of `n**3` operations, and every likelihood evaluation repeats it.
The library does not limit `n`. Prediction processes query rows in fixed blocks of about 32 MiB of temporaries.
A total-degree polynomial basis in `d` dimensions has `comb(d + p, p)` terms for degree `p`.
`maximum_terms` (default 100,000) is the enumeration budget for this combinatorial count.
Fitting stores an `n_samples`-by-`n_terms` feature matrix and solves least squares on it.
Cascade-forward networks connect original inputs and earlier hidden outputs directly to each later layer.
Hidden activations are unit outputs after applying their configured activation functions.
Cascade-network training adds a squared-weight penalty to prediction error. This is L2 regularization, also called weight decay.

## Classification

`classify_designs` labels a row `True` when every measure lies inside its inclusive lower and upper limits.
Scalar limits broadcast over every output. A NaN limit marks an unavailable bound.
Negative infinity satisfies an upper-only requirement and violates a finite lower bound.
Positive infinity rejects the row, even when all bounds are disabled.
Measures that contain NaN raise `ValueError`.

`train_svm_classifier` fits a support-vector machine (SVM) from Boolean or finite 0/1 labels. Other labels raise `ValueError`.
With both labels, it fits a two-class classifier.
With one label, it fits a one-class classifier around the observed designs and retains the represented label.
This one-class bootstrap lets active learning start before both labels have been observed.
The returned `SklearnSvmClassifier` provides `predict` and a positive-for-`True` `decision_function`.
Its `support_vectors_` are in original design coordinates, including for a model fitted through a standardizing pipeline.
The classifier boundary and training-data plots accept this adapter directly.

The SVM classifier supplies radial basis function (RBF) kernels and `gamma="scale"` for both fitting paths.
RBF similarity decreases with squared coordinate distance; the scale setting uses training variance and input width.
Two-class fitting uses `class_weight="balanced"`, increasing per-row penalties for rarer labels.
See the [scikit-learn SVC reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) for class weighting.
One-class fitting uses `nu=0.05`, controlling training-error and support-vector fractions.
See the [scikit-learn one-class SVM reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html) for these bounds.
These classifier controls affect fitted boundaries; they do not certify accuracy on unseen designs.

## Active learning

Active learning selects new designs from model predictions before invoking the expensive response evaluator.
After evaluation, workflows append accepted observations and update or refit the model.
Bottom-up mappings return the result forms of the [core result contract](../designopt-core/README.md#evaluator-and-mapping-results).
Mapping routes use `measure_choice` to select the response group that the model learns.
The other group and the mapping metadata remain available in the result.

### Selection rules

Each route selects designs by its own rule and returns its own result record:

| Route | Selection rule | Result record |
| --- | --- | --- |
| `train_active` | Largest eligible acquisition score in a random candidate pool | `ActiveLearningResult` |
| `train_bayesian_uncertainty` | Largest optimized predictive standard deviation, separately for each output | `BayesianUncertaintyResult` |
| `train_top_down`, `train_top_down_mapping` | Limit and exploration candidate strategies | `TopDownActiveLearningResult` |
| `train_svm_active` | Up to `number_new_samples_per_iteration` candidates nearest the classifier decision boundary | `SvmActiveLearningResult` |

Limit routes rank predicted response boundaries with a configurable acquisition score.
The default `gaussian_misclassification_acquisition` scores each output as `k*sigma - d`.
Here `k` is the exploration factor, `sigma` is predictive standard deviation, and `d` is nearest-boundary distance.
Distance uses the absolute difference between the predicted mean and its nearest finite response limit.
The design score is the largest output score. An output without finite limits contributes `k*sigma`.
On bounded outputs, the default `k=0` favors means nearest a boundary, including means outside the response limits.
At zero, an unbounded output can dominate negative bounded-output scores and produce tied design rankings.
A positive factor expands an uncertainty band. For bounded outputs, a positive score means this band reaches across the nearest boundary.
Positive infinity selects only the largest predictive deviation. This score is a margin, not a probability.
The default score still requires predictive standard deviations, even when `k=0`.
Response units and output scales affect the score.
`gaussian_misclassification_probability` calculates a separate probability score under independent Gaussian response assumptions.
Exploration routes seek high uncertainty or designs far from known observations within a requested response region.

`train_bayesian_uncertainty` starts `batch_size` local searches for each output.
The `UncertaintyOptimizer`, by default `scipy_uncertainty_optimizer`, maximizes that output's predictive standard deviation.
`BayesianMeasureSelection` records the starts, optimized designs, scores, selected design, and optimizer result.

The SVM route labels designs with the selected inclusive limits, as `classify_designs` does.
It fits these Boolean labels, so infinite response signals never become numerical training targets.
Its initial `candidate_count` is a strict request, validated before physical evaluation or fitting.
If a round's pool contains no eligible design, a retry draws `candidate_count * duplicate_retry_multiplier` candidates.
The result's effective options record the retry count.

### Known designs and the evaluation ledger

Known designs are not evaluated again by default, because `allow_repeated_evaluations=False`.
Exact coordinates identify known designs. Nearby coordinates remain distinct.
Set `allow_repeated_evaluations=True` to collect repeated observations of noisy functions, including duplicates within one batch.
All trainers accept `initial_evaluation_ledger`, a matrix of previously evaluated coordinates.
The result returns `evaluation_ledger` for a later run, independently of the rows retained by fitting.
The ledger contains no responses, so it cannot fit a model or supply classifier labels.

Bayesian training chooses the maximum among novel optimized rows, so a known maximum cannot hide a novel candidate.
Top-down strategies rank novel rows before they truncate a candidate pool, including optimizer refinements.
`CandidateRequest` passes the evaluation ledger and the repetition policy to each strategy.
An exhausted pool returns an empty selection, and no expensive evaluation occurs.
Standalone regional samplers permit repeats by default.
Pass `evaluation_ledger` and `allow_repeated_evaluations=False` to filter known rows before regional ranking.
Top-down training passes its ledger and repetition policy to every regional sampler, also to a wrapped one such as a `functools.partial`.
A custom regional sampler must therefore accept the keywords `evaluation_ledger` and `allow_repeated_evaluations`.
Top-down training validates the width, finiteness, and box membership of every selected design before evaluation.

Sampler-based initialization tries at most three batches to find a novel row. A partial novel batch is sufficient.
If initialization is exhausted, results contain `model=None`, empty observations,
zero physical rows and fits, and `stop_reason="no_novel_designs"`.
No responses, labels, or model fits are fabricated. Check model availability before prediction.
The supplied-array `train_active` and `train_top_down` interfaces have no initialization sampler to retry.

### Budgets and stop reasons

Scientific budgets stop a learning run. Each trainer accepts the same four controls:

| Control | Unit | Stop reason |
| --- | --- | --- |
| `iterations` | requested rounds | `iterations_completed` |
| `max_evaluations` | new expensive evaluations, including initialization | `evaluation_budget` |
| `maximum_model_fits` | initial and update fits | `fit_budget` |
| `maximum_no_progress_rounds` (default 1) | consecutive rounds without a new design | `no_novel_designs` |

`stop_reason` is a `LearningStopReason`, a string enumeration whose values are the strings in this table.
`no_novel_designs` also reports an initialization that found no novel design.
Every trainer applies the no-progress allowance in every round, including the last one.
A run whose last round evaluates no new design and reaches the allowance therefore reports `no_novel_designs`, not `iterations_completed`.
Top-down training skips a round for which its cadences schedule no candidate request, because no strategy was asked for a design.
Such a round makes no record and does not count as a round without a new design.
A round starts only while one evaluation and one fit remain.
The trainers truncate each proposal batch to the remaining evaluation budget.
For example, rounds of two designs under `max_evaluations=3` evaluate two designs and then one design.
The run spends the budget exactly and never exceeds it.
The same rule decides, before the update, whether a round is the final round.
Budgets limit cost; reaching one does not establish model accuracy or convergence.

Learning results retain `evaluated_rows`, `model_fits`, `completed_rounds`, `stop_reason`, and `elapsed_seconds`.
`evaluated_rows` counts only rows evaluated in the current call, including initialization. Resumed observations are not charged again.
`completed_rounds` counts the rounds that evaluated at least one design and updated the model, in every trainer.
A round that requested designs but evaluated none keeps its record in the trace, where it shows what was requested, but it does not count.
`train_active` also reports `proposal_rounds`, because an all-known candidate pool uses a proposal round but completes no round.
`elapsed_seconds` is the wall-clock time of the whole call, including initialization, measured with `time.perf_counter`.
`effective_options` is an immutable `LearningRunOptions` record.
It holds the effective budgets, candidate count, repetition policy, trace retention, initial random-generator state, and route options.
Every trainer, regional sampler, and validator with an `rng` parameter accepts a NumPy `Generator`, an integer seed, or `None`, converted by `numpy.random.default_rng`.
The strategy callbacks that a trainer calls with its own generator require a Generator: `uniform_box_sampler`, `uniform_design_box_sampler`, `random_initial_point_selector`, `uniform_direction_sampler`, `scipy_uncertainty_optimizer`, and `scipy_internal_acquisition_optimizer`.
A Generator is used directly and advances; an integer seed creates a new seeded generator; `None` draws fresh operating-system entropy.
These records stay available independently of the history mode, so a short retained history does not hide the actual work.
The Bayesian, classifier, and top-down trainers report the start and the end of each round and, at the end, the completed rounds and the stop reason.
`logging_level=None` or `"off"` disables progress logging.

### Retained history and snapshots

The trace is the sequence of training-round records.
The Bayesian, classifier, and top-down trainers also record a round that evaluated nothing; `train_active` records only rounds that evaluated a design.
Set `retain_trace=False` and supply `trace_sink` to pass each record to a caller-supplied function without storing it.
Final training data and the round counts remain available.

Retained history costs memory. A trace record stores the selected designs and responses of one round.
Options that store candidate pools multiply this cost.
`save_candidates` in the built-in candidate strategies and `retain_candidates` in `train_svm_active`
store about `8 * number_candidates * (n_dimensions + 1)` bytes per round.
`save_candidate_acquisition` in `train_active` stores only the scores, `8 * candidate_count` bytes per round.

`ActiveLearningSnapshotPolicy` selects which pre-update model state each round record keeps:

| `SnapshotMode` | Retained state |
| --- | --- |
| `METRICS_ONLY` (default) | No model state |
| `PARAMETERS` | The result of the supplied `parameter_snapshotter`, every `cadence` rounds |
| `CHECKPOINTS` | A deep copy of the model, every `cadence` rounds |
| `FULL_MODELS` | A deep copy of the model in every round |

Deep copying recursively copies nested data, so later model updates cannot change the saved state.
With `retain_final=True`, the default, parameter and checkpoint modes also keep the actual final round when it is off cadence.
Trainers decide finality before each update, so the live `trace_sink` event of the final round already carries its snapshot.
Bayesian, top-down, and classifier results expose that pre-update record as `final_checkpoint`, also when `retain_trace=False`.
It is `None` in metrics-only mode, with `retain_final=False`, or when no round runs.
A final round that evaluated nothing still keeps its checkpoint, although it does not count in `completed_rounds`.
The final post-update model is always `result.model`.
A full-model snapshot of a Gaussian process with `n` training rows holds an `n`-by-`n` covariance factor, about `8 * n**2` bytes.
`FULL_MODELS` keeps one such copy per round. Checkpoints keep one copy per `cadence` rounds and the final round.
The library does not limit this memory. Choose the snapshot mode, the cadence, and the iteration count to fit the available memory.
Result records prevent field reassignment and protect copied numeric arrays against ordinary writes. These numeric results are immutable.

### Acquisition optimizers and regional samplers

The built-in acquisition optimizers return `AcquisitionOptimizationResult`.
It keeps finite candidate coordinates separately from convergence information.
It reports objective values, `converged`, a `termination_reason` token, and actual query rows and iterations when available.
Convergence means the optimizer met its numerical convergence criteria. An iteration limit alone does not establish convergence.
Useful coordinates can exist before convergence.
The regional optimal samplers and `train_bayesian_uncertainty` default to `nonconvergence="use_candidate"`, which keeps those coordinates.
Choose `"error"` to reject reported nonconvergence.
Coordinate-only callbacks report `converged=None`. Their valid bounded candidates remain usable under either policy.
Configuration errors and callback failures still propagate to the caller.
On a fixed box, whose lower and upper bounds are equal, SciPy skips the optimization and reports no iteration count or status.
The SciPy optimizers then return the only design with `optimizer_iterations=None`.
With a constraint, `scipy_internal_acquisition_optimizer` accepts only SLSQP (the default), trust-constr, COBYLA, or COBYQA.
Other SciPy methods ignore constraints with only a warning, so the optimizer rejects them before any acquisition call.
The directional line optimizer divides each direction by its largest coordinate magnitude before its norm.
This keeps huge and tiny finite directions on the same bounded search ray.

The six regional samplers return a `CandidateSelection`: zero or one selected design and the evidence of its selection.
Exploration samplers report `is_in_requested_region` and `used_region_fallback`. A fallback design lies outside the requested region.
The optimal-acquisition samplers report the acquisition value of the selected design and an `optimizer_result` that combines every trial optimization.
Random and line-search samplers rank by distance and report `acquisition=None`.
Limit samplers request no response region, so they report membership and fallback as `None`, which means not reported.
A custom sampler can return a bare design matrix. Its evidence fields are then `None`.
`TopDownIteration.acquisition` stores NaN, not zero, for an evaluated design without an acquisition value.

Exploration routes share one region-membership rule for a predicted response `y`.
Two limits request the closed interval `lower <= y <= upper`, so the boundary belongs to the acceptable interval.
One limit requests the open exterior `y > upper` or `y < lower`, the rejected side of that boundary.
The random and line-search samplers and `ExplorationCandidateStrategy` apply this rule.
The optimal-acquisition exploration sampler is the one exception: it constrains its optimizer with `residual <= 0`, which also accepts a one-sided boundary.
A constrained optimizer needs a closed feasible set; on an open set the best point can lie on the excluded boundary, so no optimum exists.

A random regional pool of `n` candidates in `d` dimensions stores about `8 * n * (4 * d + 8)` bytes while it is ranked.
Proposal bounds can be narrower than historical training bounds. Line samplers project selected starts without changing observations.
Their default start selector samples with replacement, so ray starts can use repeated training rows.
Set `initial_point_selection_options={"replace": False}` for distinct indices when enough training rows are available.
A smaller start pool reduces work and can miss useful boundary candidates.

### Top-down options

High-level top-down mapping with point-prediction models requests 1000 candidates per random route when
`point_candidate_count` is omitted. An explicit count, such as one million, replaces the default,
and supplied acquisition state takes precedence. `effective_options.candidate_count` records the count used.

`individual_limit_cadence` (default 3) sets the interval of rounds that sample each finite limit separately.
Infinity disables these split-limit rounds and keeps combined-limit rounds. `None` disables all limit sampling.
NaN, zero, negative, and fractional cadences raise `ValueError`.
Exploration rounds from `pure_exploration_cadence` supplement limit rounds; infinity or `None` disables them.

Top-down acquisition-state updates run before proposals on iterations two onward.
The callback receives the current state and upcoming one-based iteration number, with configured keyword options.
Budget checks occur first and can prevent an update. The workflow makes no final post-round update call.
This timing lets an update use completed evidence to configure the next proposal.

## Observed classification uncertainty

Uncertainty validation returns the maximum absolute predicted score among observed classification errors.
Treat scores on that boundary as uncertain: `abs(score) <= threshold`.
If no error is observed, the threshold is `None` and status is `NoErrorsObserved`; otherwise status is `ObservedErrors`.
Unavailable thresholds must not imply trust; use physical evaluation by default.
An empirical trust policy requires an explicit caller choice and score band.
This result describes observed coverage and does not establish reliability for unsampled designs.
Results report `tested_rows`, `error_count`, and `tested_absolute_score_range`, the checked absolute-score range.
That range describes checked designs; it does not certify an interval.

`validate_uncertainty_threshold` checks supplied validation designs.
`find_uncertainty_score` draws candidates, sorts them by absolute predicted score, and evaluates evenly spaced ranks.
It limits expensive physical evaluations to `maximum_evaluations=500` rows by default and checks every candidate when the pool fits.
The evaluation budget and the candidate count are positive, so the search always checks at least one row.
Its `evaluation_batch_size` defaults to 64 rows per mapping call.
The evaluation budget is separate from cheap candidate prediction and batch storage.
Unchecked candidates keep NaN evaluated scores and labels, so the result shows its coverage explicitly.
These defaults control cost; they do not guarantee statistical reliability.

Both validators accept the core `DeficitConversionPolicy` and `DeficitScoringPolicy`, and retain the effective policies.
Observed and predicted measures use the same conversion and scoring policies.
Calibration truth can contain signed infinities, but it cannot contain NaN.
Negative infinity satisfies an upper-only requirement; a finite lower limit rejects it.
Positive infinity rejects a design even when its limits are disabled.
Predictions and regression-training measures remain finite.
Observed-measure normalization is inferred once and then frozen, so both score scales share one divisor.
The standalone validator infers it from its evaluated measures; the search uses the model's training measures.
`normalization_reference` selects another observed reference explicitly.
Score-stratified searches select evenly spaced positions across candidates ordered by their absolute predicted score.
These searches do not assume errors change in only one direction with score rank.
Classification errors need not increase or decrease consistently with the predicted score.

## Fitting metadata and model selection

Estimator fitting accepts observation weights and `FitMetadataPolicy`.
Every weighted interface names its observation weights `sample_weight`, as scikit-learn does:
the `fit` and `update` methods of `LinearSurrogate`, `SklearnRegressorSurrogate`, and `train_svm_classifier`,
`regression_metrics`, and the `ModelSelectionPolicy` field.
`LinearSurrogate` also accepts a weight matrix under that name.
Metadata is additional fitting data or controls, such as weights and row-specific offsets.
The policy separates fixed fit options from metadata associated with individual rows.
Filtering, appending, and cross-validation preserve the association between each observation and its metadata.
An update with omitted weights uses unit weights for its new rows, and its metadata keys must match the retained keys.
Pipeline weights route to the final step by default; `sample_weight_parameter` selects another fit keyword.
Unsupported metadata raises through the estimator. Global scikit-learn metadata routing is unchanged.

Each validation fold is a group withheld from its training fit, then used to assess predictions.
Repeating fitting and prediction across withheld folds is cross-validation. Each out-of-fold prediction excludes its own fold from training.
`cross_validate` accepts a balanced fold count or one positive fold label per sample through `data_validation_partition` (default 5).
A fold count shuffles rows; without a supplied generator, it uses `CROSS_VALIDATION_PARTITION_SEED`, so reported metrics are reproducible.
Cross-validation subsets training weights and diagnostic weights independently.
Training weights influence fitted predictions; diagnostic weights influence reported validation statistics.
Each fold passes its training weights to the model's `fit` as `sample_weight`.
A training-weight covariance matrix is subset on both training-row axes.
Every held-out fold needs positive diagnostic weight. The check runs before any model is created or fitted.
`fit_metadata` follows each training fold, and `fit_adapter` supports other fitting interfaces.
Each `CrossValidationFold` retains its data, fitted model, predictions, and metrics; `save_only_performance_metrics=True` omits these records.
The result model is always refitted to all observations.
`logging_level` reports one progress record per fold. `None`, the default, or `"off"` reports none.

`ModelSelectionPolicy` configures GP validation partitions and scoring.
Defaults preserve deterministic folds and raw unweighted mean squared error (MSE).
The default assigns rows to folds by their index remainder, so identical row order gives identical groups.
Grouped partitions keep related observations together, and custom scoring can apply a different loss.
A loss is a scalar measure of prediction error; smaller values receive priority during model selection.
`maximum_model_selection_fits` (default 256) caps the kernel-by-basis-by-fold scoring fits plus the final fit.
Only scoring fits that run count. With fewer than two folds, for example with one training row, no scoring fit runs.
Each scoring fit raises on numerical failure instead of using the squared-exponential fallback.
A fallback would score another kernel under the candidate's name. A candidate that cannot be fitted therefore scores infinity.
If no candidate can be fitted, the search raises `RuntimeError`. The final fit keeps `fit_failure_action`.

Estimator search defaults to random selection of up to 20 configurations per output with `random_state=0`.
Override `n_iter` and `random_state` through `search_options`. Grid search evaluates every configured combination.
`random_state` is the scikit-learn parameter name, so the scikit-learn wrappers keep it; DesignOpt's own parameters use `rng`.
Both searches set `error_score="raise"` unless `search_options` supplies another value.
A candidate setting whose fit fails then stops the search with its error.
scikit-learn's own default (`error_score=nan`) only warns and returns a fitted model, which hides an invalid setting.
Increasing `n_iter` adds fitting work and can improve selection, but cannot guarantee a better fit.
See the [scikit-learn randomized-search reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html) for sampling details.
The neural-network wrapper supplies one hidden layer of 100 units, at most 1000 training iterations, and `random_state=0`.
Override these through estimator keyword options. Wider layers add capacity and work; larger iteration caps permit more optimization.
Neither change guarantees lower validation error, and an iteration cap alone does not establish convergence.
The ensemble-tree wrapper supplies 100 trees and `random_state=0`. More trees add work and can reduce averaging variability.

## Plots

`plot_surrogate_boundary` draws the predicted level set of one output on caller-supplied axes.
It supports one, two, or three free design coordinates. Training extrema define the default plotting box.
With the fitted model from [Fit and predict a model](#fit-and-predict-a-model), the level 2 is crossed at `x = 0.5`:

```python
import matplotlib.pyplot as plt
from designopt.surrogate.boundary_plotting import plot_surrogate_boundary

figure, axes = plt.subplots()
try:
    artists = plot_surrogate_boundary(axes, model, 2.0)
    print(artists[0].get_xdata())  # [0.5]
finally:
    plt.close(figure)
```

One free coordinate returns crossing-marker lines; interpolation locates each crossing, and an exact sampled root appears once.
The marker line is empty when the level is not crossed.
Two free coordinates return the contour set, or an empty tuple when the level lies outside the predicted range.
Three free coordinates return a one-element tuple with the isosurface collection.
The function never closes caller-created figures or axes.
`plot_top_down_iteration_progress` (in `designopt.surrogate.plotting`) draws requirement boundaries for two- and three-dimensional design spaces.
It returns one new figure per measure and iteration that has a fitted model.
Functions that create figures close them if rendering fails. The caller owns and closes returned figures.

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
These statistical `NaN` values mean "undefined"; they differ from invalid `NaN` inputs, which raise errors.

## Supported numeric domain

The supported numeric domain of `regression_metrics` is ordinary engineering magnitudes in double precision,
for example 1e-6 to 1e6 in the units of each response.
The formulas use their plain form. Variances subtract the mean before squaring, which keeps ordinary accuracy for responses with a large offset.
Magnitudes beyond about 1e154, or response variation below about 1e-154, leave the double-precision range.
A metric other than MAPE that is then not finite raises `ValueError` that names it.

The built-in GP kernels also accept far finite queries.
When scaled squared distances overflow, the kernels subtract coordinates first and add squared distances in logarithmic space.
Matérn kernels use their zero-covariance limit when the exponential decay underflows.
Rational-quadratic covariance adds its terms in logarithmic space, which keeps small increments for large shape values.
A far query therefore returns the prior trend and the prior deviation instead of an overflow error.
A kernel matrix that is not finite raises `ValueError`.
