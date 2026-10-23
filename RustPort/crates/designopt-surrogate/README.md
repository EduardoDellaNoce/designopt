# designopt-surrogate

This crate fits native response models and selects new expensive evaluations.
It depends on `designopt-core`, `ndarray` 0.17, and Rust numerical libraries.
It calls no Python or other external runtime.
Each matrix stores one design or response per row. Numerical values use `f64`.

## Fit and predict

```rust
use designopt_surrogate::{LinearSurrogate, PredictionModel, SurrogateModel, TrainableModel};
use ndarray::array;

let mut model = LinearSurrogate::default();
model.fit(array![[0.0], [1.0], [2.0]].view(), array![[1.0], [3.0], [5.0]].view())?;
model.update(array![[3.0]].view(), array![[7.0]].view())?;
let prediction = model.predict(array![[0.5]].view())?;
assert!((prediction.mean[[0, 0]] - 2.0).abs() < 1e-12);
assert!(prediction.standard_deviation.is_none());
# Ok::<(), designopt_surrogate::DesignOptError>(())
```

`PredictionModel` supplies prediction and optional latent prediction.
`TrainableModel` adds fitting. `SurrogateModel` adds retained observations and append-and-refit updates.
The traits support boxed heterogeneous models and mutable callbacks without thread-safety requirements.

`TrainableModel::fit_generalized` accepts a finite square observation weight matrix through the same boxed interfaces.
`LinearSurrogate` uses the matrix directly in each quadratic residual loss `r^T W r`, plus configured ridge regularization.
The matrix has one row and column per raw observation. Finite-row filtering selects both axes.
The retained matrix must be symmetric, positive semidefinite, and nonzero.
The supplied matrix is a weight matrix. Fitting does not invert it as an observation covariance.
Other models reject this method with `InvalidInput` unless they explicitly support matrix weights.
Failed and unsupported replacement fits preserve the previous fitted model.

Fits discard paired rows containing NaN or infinity.
Weights and grouping labels follow the same row mask.
Queries must be finite and match the fitted input width.
Empty queries preserve output width.
Prediction rejects nonfinite means and negative or nonfinite standard deviations.
Unavailable uncertainty is `None`. Available zero deviation represents a deterministic prediction.
Failed replacement fits preserve the preceding successful fit.
Changing public options affects the next fit. It does not change an existing fitted model.

## Native response models

- `LinearSurrogate` fits an optional intercept and linear coefficients using singular value decomposition.
  Rank-deficient fits return minimum-norm coefficients.
  It supports nonnegative sample weights, correlated positive-semidefinite observation weights, and optional ridge regularization.
- `PolynomialSurrogate` enumerates total-degree monomials and solves weighted minimum-norm least squares.
  The term budget limits the combinatorial basis size before allocation.
- `StepwiseLinearSurrogate` selects original linear input features independently for each response output.
  Forward search adds one feature. Backward search removes one feature.
  Both compare the arithmetic mean of held-out fold R-squared scores, then refit selected features on all accepted rows.
- `GaussianProcessSurrogate` fits a fixed mean trend, then conditions a covariance model on its residuals.
  Kernels are squared exponential, exponential, Matérn 3/2, Matérn 5/2, and rational quadratic.
  Mean bases are zero, constant, linear, and quadratic.
- `RadialBasisSurrogate` fits radial interpolation or smoothing with optional polynomial side conditions.
  Kernels are Gaussian, inverse multiquadric, multiquadric, linear, cubic, and thin-plate spline.
  It reports singular interpolation systems instead of claiming a successful fit.
- `NonlinearSurrogate` fits independent scalar response callbacks by damped nonlinear least squares.
  Its default response contains an intercept, linear terms, and independent squares.
  Custom callbacks can provide an analytic Jacobian. Otherwise fitting uses central finite differences.
  Finite parameter bounds can fix or restrict coefficients.
  Numerical failure can trigger one reported intercept-plus-linear recovery fit per failed output.
- `KernelRidgeSurrogate` fits standardized kernel ridge regression with explicit alpha regularization.
  Kernels are linear, radial basis, polynomial, and sigmoid.
  Observation weights retain their absolute scale relative to alpha.
  The squared-function-norm interpretation requires a positive-semidefinite kernel.
  Indefinite sigmoid or polynomial settings retain the algebraic regularized kernel solve only.
- `RegressionTreeSurrogate` fits independent weighted squared-error trees for each output.
  `EnsembleTreeSurrogate` averages independent bootstrap ensembles, with 100 trees by default.
  Split and leaf controls expose depth, minimum sample counts, feature subsets, and impurity improvement.
  Native seeded bootstrap choices do not reproduce scikit-learn's random generator.
- `SupportVectorSurrogate` fits independent epsilon-insensitive support-vector regressors.
  It solves the bounded dual by exact pairwise updates.
  Its stopping tolerance bounds remaining pairwise objective improvement, which differs from LIBSVM's KKT tolerance.
- `NeuralNetworkSurrogate` supports feed-forward and cascade-forward connections.
  `NeuralNetworkSurrogate::cascade_forward` enables the latter explicitly.
  Hidden activations are tanh, logistic, rectified linear, or identity. Output units remain linear.
  Native limited-memory BFGS uses analytic chain-rule gradients and optional training histories.
  BFGS means Broyden-Fletcher-Goldfarb-Shanno.

Gaussian-process response uncertainty includes independent observation noise.
Latent uncertainty describes only the underlying modeled response function.
Use `predict_latent` or `predict_with_uncertainty` to choose explicitly.
These deviations exclude uncertainty in estimated trend coefficients and hyperparameters.
The noise option is a variance in standardized response units.
Response scaling multiplies variances by the squared fitted response scale.

The native Gaussian-process optimizer uses deterministic bounded coordinate pattern search in logarithmic hyperparameters.
It does not reproduce SciPy L-BFGS-B trajectories or claim identical fitted hyperparameters.
Multiple starts increase fitting work and can improve the selected likelihood.
Reduced search budgets can reduce fit quality or cause reported nonconvergence.
Fixed hyperparameters avoid this search entirely.

`with_covariance_optimizer("name", provider)` adds a mutable native covariance-likelihood optimizer.
The provider receives typed logarithmic coordinates, inclusive bounds, each configured start, and a controlled objective.
The driver validates returned coordinates and recomputes every converged candidate's likelihood before selection.
Diagnostics separate actual controlled-objective calls, independent candidate validation, and optional reported work.
Provider errors propagate unchanged, including Numerical errors. Reported nonconvergence follows the configured recovery policy.
Provenance identifies callback optimizer state as nonserializable. Cloned models share its mutable callback handle.
`use_builtin_covariance_optimizer()` restores the existing pattern-search selection for the next fit.
See [GAUSSIAN_OPTIMIZERS.md](GAUSSIAN_OPTIMIZERS.md) for the full contract and a complete bounded grid-search example.

Covariance failure or search nonconvergence permits one recovery attempt when configured.
Recovery retains the observations, standardization, and mean basis.
It uses squared-exponential covariance, fixed initial scales, and noise variance of at least `1e-8`.
Diagnostics record the primary failure and recovery use. Recovery does not establish prediction accuracy.
Invalid options never trigger recovery.

Native GP callbacks replace covariance or mean-basis evaluation through additive builders:
`GaussianProcessSurrogate::new(options).with_covariance("name", callback)?.with_trend("name", trend)?`.
`GaussianCovariance::covariance(left, right, length_scales)` returns a finite matrix with left rows by right rows.
`GaussianTrend::basis(samples)` returns a finite matrix with one row per sample and a fixed ordered set of basis columns.
Closures with these signatures implement the traits. No Python runtime or thread-safety bound is required.
Callbacks receive standardized coordinates when standardization is enabled, and original coordinates otherwise.
Covariance values and observation-noise variance use the fitting response units.
Custom covariance supplies its actual self-covariance diagonal for latent uncertainty; this diagonal need not equal one.
Self covariance must be symmetric with nonnegative diagonal. These checks do not prove positive semidefiniteness.
Malformed shapes, nonfinite entries, asymmetric self covariance, and negative diagonals are input errors without recovery.
Callback input, evaluation, and I/O errors propagate. Numerical covariance errors permit the configured recovery only.
Recovery replaces only covariance and retains the custom mean basis.
`configured_provenance` describes the next fit. `fitted_provenance` describes the last successful fit, including recovery.
Names describe user intent; they do not verify callback identity. Callback code and captured state are not serializable.
Cloning shares callback handles. Use deterministic callbacks; external mutable state and side effects cannot be rolled back.
Changing a callback builder affects the next fit. A failed fit preserves fitted data, callback handles, parameters, and diagnostics.
Empty query batches and empty output selections validate dimensions without invoking callbacks.

Stepwise selection uses `StepwiseLinearOptions` with `StepwiseFeatureCount::{Auto, Count, Fraction}`.
The default selects half the features, rounded down, with five contiguous cross-validation folds and forward search.
`Auto` with a tolerance accepts the first move, then stops before a move whose R-squared gain falls below the tolerance.
A positive forward tolerance demands improvement. A negative backward tolerance permits a bounded score decrease.
Explicit feature counts and fractions continue toward their target even when a move lowers the validation score.
One input feature or a request for all features bypasses selection and fits ordinary linear least squares.
Each selection fold requires at least two validation rows, because one-row R-squared is undefined.
Constant validation responses score one for exact prediction and zero otherwise, matching the finite-score convention.
Detect constants by exact equality among positive-weight responses before calculating target variation.
Zero-weight rows cannot change this decision. Small real response variation remains nonconstant; no epsilon threshold is used.
If nonconstant variation falls below numerical resolution, exclude that candidate with a numerical failure.
Fitting preserves an exact constant positive-weight response instead of perturbing its mean through rounding.
Nonnegative sample weights affect training and validation scores. Every training and validation fold needs positive weight.
Optional shuffling uses a reproducible native seed. Ties select the lowest original feature index.
The iteration cap limits accepted moves per output. The fit budget counts every scalar fold fit and final all-data refit.
An incomplete candidate sweep consumes its actual work but keeps the previous subset, avoiding an index-dependent partial search.
Budget stops can leave an intercept-only forward model or additional backward features; diagnostics state this explicitly.
Optional histories retain candidate subsets, scores, numerical failures, and accepted moves.
Greedy search does not guarantee the best subset. Selection can overfit validation data; assess the final model on separate observations.
This ports per-output raw-feature selection. Polynomial monomial selection is not implemented by this model.

Linear and polynomial ridge fits minimize the absolute weighted squared residual sum plus the squared-coefficient penalty.
They exclude the intercept from the penalty.
Numerical weight normalization rescales the penalty by the same factor, so the objective remains unchanged.
Generalized linear least squares applies the same rule to its positive-semidefinite observation weight matrix.
Kernel ridge and support-vector penalties also retain the absolute observation-weight scale.
Changing all observation weights can therefore change a regularized fit.
Unregularized linear, polynomial, and nonlinear least-squares fits are invariant to a common positive weight factor.

Neural training normalizes observation weights to sum one.
Its objective adds half the L2 weight penalty to half the weighted squared residual sum.
Biases are unpenalized.
Output-layer initialization solves the corresponding regularized linear problem on the initial hidden features.
Network size, random initialization, and local optimization can change predictive accuracy.
An iteration-limited finite network is retained only under its explicit nonconvergence policy.

## Two-ray regional sampling

`sample_limit_line_search` and `sample_exploration_line_search` accept a `CandidateRequest`, `SamplingTarget`, positive ray count,
`LineSearchSamplingOptions`, optional borrowed `RaySamplingCallbacks`, and a mutable random source.
They return `LineSearchSamplingResult`, which contains the existing `CandidateSelection` and independent sampling evidence.
`CandidateSelection` retains its existing fields and semantics.
These samplers need finite predicted means and retained training observations. Predictive uncertainty is optional.

Both methods prefer observed starts in the requested response region. They use all observations if that region has no observation.
They project selected starts into the proposal domain without changing historical observations.
Default selection samples starts with replacement and draws each direction component uniformly from minus one to one.
Directions are normalized after division by their largest absolute component. This preserves finite extreme direction scales.
Mutable `RayStartSelector` and `RayDirectionSampler` collaborators can replace these choices without Send or Sync requirements.
Capture collaborator settings in typed closures. Malformed indices, zero directions, and nonfinite matrices are input errors.

Each method searches both directions from each start. The default probes progressively doubled steps toward the box boundary.
Each direction permits 20 probing iterations, then 20 binary refinements of a detected membership change.
The returned endpoint retains the initial membership state, which can be true or false.
Optional linear or box-boundary probing and positive absolute step tolerance provide explicit alternative search controls.
The recorded stop distinguishes a refinement limit, step tolerance, floating-point resolution, and no sampled state change.
Multiple crossings and narrow regions can fall between probes. No sampled change does not prove constant membership along a ray.

Limit sampling collects the two ray endpoints per start. It filters known and duplicate coordinates before final prediction and ranking.
It divides response-boundary distances by the positive finite limit span, absolute upper limit, absolute lower limit, or one, in that order.
The cutoff expands tenfold from `1e-6` to `1e-1` until an endpoint qualifies.
It then maximizes distance from the nearest training observation under the selected core distance metric.
If the maximum cutoff finds no endpoint, it keeps the closest finite endpoint and records `used_closest_boundary_fallback`.
This fallback can exceed the maximum cutoff. Boundary sampling reports no requested-region membership or acquisition score.

Exploration interpolates one random point across each two-endpoint chord.
Two supplied limits define an inclusive interval. Only an upper limit selects its strict upper exterior.
Only a lower limit selects its strict lower exterior. Boundary points do not belong to a one-sided region.
After novelty filtering, exploration maximizes nearest-training distance among predicted regional candidates.
If none belongs, it selects the largest signed response margin and reports outside-region membership and a regional fallback.
The membership label describes a prediction; a later physical evaluation can disagree.
Finite response subtraction that overflows the selected regional margin returns a numerical error before ranking.
Configured infinite limits can still produce legitimate infinite margins. They do not trigger this arithmetic-overflow error.
An exhausted novel pool returns zero rows and no selected membership labels.

Diagnostics count actual predictor calls and rows across both rays and final candidate classification.
Counts include duplicate ray starts, while final candidate classification excludes suppressed repeats.
Optional ray evidence retains normalized directions, both brackets, and interpolation fractions.
Optional histories retain each queried step, design, membership, and original ray index.
Optional candidate evidence retains the final novel pool, predicted responses, and margins without calling distances acquisition scores.
`LimitLineSearchStrategy` and `ExplorationLineSearchStrategy` implement `CandidateStrategy` and propose at most one design per call.
Their `last_diagnostics` retain successful selection evidence. Exploration also retains `last_membership`.
The default maximin distance uses original design coordinates and Euclidean distance, matching the Python sampler.
Coordinate units and distance choices can change the selected design.

## Regional random-pool sampling

`sample_limit_random` and `sample_exploration_random` use the same request and target as the two-ray samplers.
They accept a positive candidate count, `RegionalPoolOptions`, an optional mutable `BoxSamplingFunction`, and the random source.
`RegionalSamplingResult` keeps the existing selection separate from selected membership and actual sampling diagnostics.

Both routes bound observations from the requested response region, or all observations when none belongs.
They project that bounding box into the proposal domain, then grow it by the configured fraction of domain side lengths.
Growth defaults to `0.1`. The optional sampler receives this resulting box and must return exactly the requested finite bounded rows.
Known and duplicate rows are removed before prediction when repeats are disabled.
The limit route applies the same normalized cutoff, maximin selection, and explicit closest-boundary fallback as the ray route.
The exploration route applies the same inclusive interval and strict one-sided membership rules.
It selects the maximin regional candidate, or explicitly reports the closest-region fallback.

`RegionalPoolStrategy` exposes both routes through `RegionalSamplingMode` and the existing candidate-strategy trait.
Diagnostics retain effective controls and the actual sampling box even when candidate retention is disabled.
Optional pool evidence retains raw proposals, novel candidates, predicted measures, margins, and membership.
An exhausted novel pool performs no predictor query. Counts state actual predictor calls and rows.
The core distance settings support explicit metric scales and covariance information without an implicit metric fallback.

## Multistart optimal-acquisition sampling

`sample_limit_optimal_acquisition` and `sample_exploration_optimal_acquisition` accept the existing request and scalar target,
`OptimalSamplingOptions`, optional `OptimalSamplingCallbacks`, and the caller's mutable random source.
The result keeps selected membership and `OptimalSamplingDiagnostics` separate from the unchanged `CandidateSelection`.
The default optimizes all ten trial starts. Reducing that count reduces search coverage and can change the selected design.

Limit sampling maximizes a selected-output acquisition. The default uses the Gaussian boundary margin and configured exploration factor.
Exploration maximizes pure latent uncertainty under the predicted-region constraint.
It uses closed constraints: both interval endpoints and one-sided boundaries belong to the optimizer's requested region.
Two absent limits explicitly define an empty region for this constrained route, so any useful selection reports a regional fallback.
Random and ray exploration continue to reject two absent limits and use strict one-sided regions.

Native coordinate pattern search honors the constraint directly.
Infeasible starts first reduce positive constraint residuals. Feasible states accept only feasible gain improvements.
An unsuccessful step is halved. Step tolerance means local search completion; it does not establish global optimality.
An infeasible final state reports nonconvergence even if the step tolerance was reached.
The native default differs from SciPy SLSQP and does not claim identical paths or optima.

`BoxSamplingFunction`, `LimitSamplingAcquisition`, and `SamplingAcquisitionOptimizer` replace starts, gains, and local optimization.
The optimizer receives `SamplingAcquisitionProblem` with the actual gain and optional nonpositive constraint callbacks.
Each trial returns `SamplingOptimizationTrial`, whose objective is negative acquisition.
`SamplingOptimizationTrial::coordinates` supplies coordinates and objective without inventing work or convergence evidence.
Unknown convergence remains `None`. `SamplingNonconvergence::Error` rejects explicit nonconvergence only.
All callback and configuration errors propagate under either nonconvergence policy.
Callbacks can capture typed settings without thread-safety bounds. Captured callback code and external state are not serialized or rolled back.

A known refinement falls back to its novel original start, whose gain is then recomputed.
Novelty filtering follows this recovery. Original optimizer trial reports remain unchanged in the diagnostics.
Exploration ranks only feasible eligible results if any exist. Otherwise it selects the largest eligible gain and labels the fallback.
Diagnostics count actual model calls and rows through gain, constraint, final regional classification, and recovered-start scoring.
Separately reported optimizer counts and iterations remain optional. Combined convergence is false if any trial reports failure,
true only when all trials report success, and unavailable otherwise.
`CandidateSelection.optimizer_result` remains unavailable for this route because its fixed Boolean schema cannot express unknown callback convergence.
The complete per-trial evidence is in `OptimalSamplingDiagnostics.trial_results`.
Optional native search histories and candidate pools keep the defining optimizer and selection decisions inspectable.
`OptimalRegionalStrategy` exposes these routes through the existing candidate-strategy trait.

## Validation and selection

`regression_metrics` computes weighted errors, bias, logarithmic errors, and explained variation per output.
Zero-weight observations affect maximum error only.
Undefined constant-response R-squared remains NaN.
Linear and polynomial models supply their declared finite-basis predictor counts for adjusted R-squared.
Adaptive, nonlinear, kernel, tree, and neural models leave that count unavailable.
Their adjusted R-squared therefore remains NaN instead of using input width as a model-complexity estimate.
Negative effective responses make logarithmic metrics unavailable and identify affected outputs.
Ordinary engineering magnitudes are supported. Arithmetic range failures return named errors.

`cross_validate` predicts each accepted observation from a fresh model fitted without its held-out fold.
It reconstructs original row order and fits a final model to all observations.
Default folds are balanced and shuffled with seed zero.
Explicit group labels keep related observations in the same held-out fold.
Scoring weights and training weights are separate choices.
Requesting training weights for an unsupported model returns an error.

`select_model` compares heterogeneous model factories on identical validation partitions.
It minimizes weighted mean squared error in original response units.
Its default partition is deterministic modulo folds.
Observation and output weights remain aligned with original accepted rows.
Numerical candidate failures remain visible. Configuration failures propagate.
A preflight fit budget bounds selection work.

`select_model_with_policy` adds validated explicit training/validation plans and a mutable scalar loss callback.
Grouped folds and weighted mean squared error remain the default through `select_model`.
Explicit plans preserve original observation order and can omit additional rows from fold training.

`cross_validate_with_weights` and `select_model_with_weights` separate fitting weights from diagnostic weights through `ValidationWeightOptions`.
`ValidationTrainingWeights` selects an observation vector or a quadratic residual matrix `W`.
Both forms address raw observation rows. Filtering and fold selection apply to both matrix axes.
Matrix fitting uses `r^T W r` directly through `TrainableModel::fit_generalized`; unsupported models return an explicit error.
The independent diagnostic vector controls reported metrics and default selection loss. Custom scalar loss owns its full formula.
Each validation fold must retain positive diagnostic weight before any model factory or fit runs.
Leave legacy `sample_weights` unset and `fit_with_sample_weights` false in these additive routes.
Matrix-entry and planned-fit bounds limit allocation and fitting work. Results count actual attempted fits, including the final fit.
Explicit plans, custom-loss preflight, and numerical candidate-failure evidence retain their existing contracts.
The ordinary validation and selection routes keep their established defaults.
See [VALIDATION.md](VALIDATION.md) for independent weight roles, matrix semantics, budgets, split rules, and callback failures.

`validate_uncertainty_threshold` compares requirement labels from predictions and observed responses.
It reports the largest absolute predicted score among observed classification errors.
No observed error leaves the threshold `None` with `NoErrorsObserved`.
`find_uncertainty_score` spends a bounded physical-row budget across predicted-score ranks.
Unchecked candidates retain missing observed labels and NaN observed scores.
Both routes use one frozen normalization scale for observations and predictions.
Direct validation uses observed validation responses as its normalization reference.
Score search uses retained training responses as its reference.
These finite-sample error envelopes do not certify unchecked designs.

## Sequential learning

`train_with_initial_sampling` exposes the native three-attempt uniform initialization loop for any candidate strategy, including trait objects.
It accepts the first nonempty novel batch and preserves the existing ledger and scientific-budget rules.
This is the same initialization used by the native top-down and Bayesian trainers; its search allowance is unchanged.
Resumed observations and ledger rows may lie outside narrowed proposal bounds. They must remain finite and match the coordinate width.
New initialization designs and actively proposed rows must still lie inside the current proposal box.

`train_active` evaluates supplied initial designs before candidate selection.
`train_from_observations` starts from already evaluated observations.
`train_top_down` and `train_bayesian_uncertainty` sample initial designs uniformly.

Candidate strategies expose the defining selection rules:

- `RandomAcquisitionStrategy` ranks a random pool with a caller acquisition.
- `LimitCandidateStrategy` ranks Gaussian boundary margins.
- `ExplorationCandidateStrategy` ranks latent uncertainty or normalized nearest-observation distance.
  It can restrict selection to a predicted response region and report region fallback.
- `TopDownCandidateStrategy` combines boundary and exploration proposals.
- `BayesianUncertaintyStrategy` optimizes each output's latent standard deviation from multiple bounded starts.

Top-down boundary and exploration quotas use their own selection rules.
Their selected scores can have different units and are not compared against each other.
The combined record retains selected rows and scores; complete child candidate pools are unavailable in that combined record.
Bayesian learning selects at most one novel optimized maximum per output before applying the configured batch-size cap.

Built-in acquisitions include Gaussian misclassification margins and probabilities, expected improvement,
probability of improvement, confidence bounds, and maximum uncertainty.
Gaussian probability scores assume independent outputs.
The margin acquisition is not a probability.
The complementary error function from [`libm`](https://docs.rs/libm/latest/libm/fn.erfc.html)
preserves small representable Gaussian tail probabilities.

`optimize_acquisition` uses bounded coordinate pattern search.
It reports finite candidates separately from convergence.
An iteration-limited candidate remains usable only under the selected acceptance policy.
A completed local search does not certify a global maximum.

The evaluation ledger records every physical design, including rows later discarded by fitting.
Exact coordinate equality defines repeats. Nearby points remain distinct.
By default, known rows and duplicates within a batch are excluded before ranking and evaluation.
Every selected coordinate is validated before the expensive callback.
The evaluation budget includes initialization. Resumed observations do not consume new evaluations.
Separate limits control model fits, proposal rounds, and consecutive rounds without novel designs.
Optional history and a trace sink retain or stream round evidence.
Optional training snapshots preserve finite observations before each update.

An exhausted initialization returns `model=None`, zero evaluations, and `NoNovelDesigns`.
Evaluations containing no finite response row produce `NoFiniteTrainingData`.
That result retains observations and the ledger without fabricating a new fit.
Raw nonfinite observations can remain in learning results; fitted training data are always finite.

## Configurable learning workflows

`train_learning_workflow` adds source workflow controls while preserving the existing learning functions and defaults.
Choose `LearningWorkflowInitialization::Designs`, `Observations`, `Model`, or `Sample`.
The fitted-model route uses retained observations and spends no initialization evaluations or fits.
Historical observations and ledger rows may lie outside the current proposal box.
New physical designs must remain inside that box.
The sampled route uses a mutable `BoxSamplingFunction` or the core uniform sampler.
It tries up to three batches and accepts the first nonempty novel batch, including a partial batch.
An optional initial sampling box must be a closed subset of the proposal box.

Existing `CandidateStrategy` implementations adapt to `LearningWorkflowStrategy` automatically.
The request model's `predict` uses the original model's latent uncertainty convention.
The runner counts calls and rows through this request-model view.
Physical evaluator calls, physical rows, successful fits, initialization sampling, and proposal rounds have separate counts.
`completed_rounds` counts productive rounds that evaluated observations and updated the model.
Acquisition values missing from individual selections remain `None` in the combined record.
No missing score becomes zero, a probability, or an unavailable numerical value disguised as a measurement.
Conversions from ray, regional-pool, and optimal-sampling results retain their complete native evidence.

`LearningWorkflowOptions` selects fresh replacement fits or append updates.
Fresh fitting calls the supplied fallible factory for each fit.
Append updates call `SurrogateModel::update` on the current model.
An optional typed `LearningModelFitter` receives the fit stage and its paired arrays.
Initialization and replacement stages receive all observations. Append stages receive only the new batch.
Capture observation weights or other collaborator settings explicitly in that fitter.
The configured-batch policy applies the established batch cap.
The all-proposals policy evaluates every novel request result within the physical budget.
The latter can spend more evaluations per round and can change model quality.

`ScheduledTopDownStrategy` issues per-output requests against one pre-round model, ledger, and typed acquisition state.
Its default individual-limit cadence is three. Other enabled rounds request combined lower and upper limits.
Split rounds request finite upper limits before finite lower limits, in output order.
Supplemental exploration requests the closed interval, then each finite strict exterior.
An iteration without a scheduled request makes no record and does not consume the no-progress allowance.
Acquisition-state updates occur before iterations two onward, including skipped iterations, after scientific budget checks.
`LearningWorkflowOptions::top_down()` uses append updates, all proposals, and records of empty requested rounds.
Default selectors keep the 1000-row pool per request.
Limit selection ranks the selected output's Gaussian boundary margin with exploration factor zero.
Exploration ranks its latent deviation, or domain-scaled nearest-training distance for a mean-only model.
Regional members have priority. An exhausted eligible region uses the ordinary exploration ranking and reports fallback.
Mutable `ScheduledRegionalSelector` callbacks can use the native ray, pool, or optimal-acquisition functions instead.

`LearningSnapshotPolicy` selects metrics only, parameter payloads, periodic model checkpoints, or full models every round.
Snapshot cadence uses one-based iteration numbers.
Final retention also captures the last requesting round, an early budget stop, or a final no-progress round.
Capture occurs before physical evaluation and model update, so a streamed final record already contains its snapshot.
Final checkpoints remain available when an empty final round is omitted from history and traces.
That omission changes neither checkpoint timing nor the independent snapshot provider's state.
Parameter and complete-model modes require the matching independent snapshot provider.
The provider returns owned state. It must copy any shared mutable captures that later updates could change.
No universal `Clone`, `Send`, or `Sync` requirement is imposed on models or callbacks.
Complete GP checkpoints can each retain quadratic covariance storage. Choose cadence and history retention accordingly.
Optional training-array snapshots remain available separately; those arrays do not constitute complete model checkpoints.
Immutable `Rc` records share history and the final checkpoint without cloning model internals.
Trace sinks also work when history retention is disabled.

Custom callbacks and their captured state are not serialized or rolled back.
Errors propagate. A failed snapshot provider prevents that round's physical evaluation.
Physical evaluations completed before a later callback failure cannot be undone.
Snapshot providers and fit collaborators must preserve their stated independence and fit-failure contracts.
Generic random streams remain caller-owned; capture their state separately when replay requires it.
The workflow evaluator currently returns finite selected response matrices.
Complete optional response channels and mapping metadata require an explicit application adapter.

## Extended Bayesian, mapping, and classifier workflows

`BayesianWorkflowStrategy` adds full per-output start samplers and batch-optimizer callbacks to the shared runner.
It preserves ten starts per output by default and recomputes latent uncertainty at accepted refined coordinates.
Coordinate-only callbacks retain unknown convergence and work evidence.
The default native backend keeps independent bounded coordinate pattern searches.
`BayesianWorkflowOptions::learning_options()` selects append updates and all proposals within the physical budget.
`grown_initial_sampling_region` exposes domain-scaled initial-box growth and clipping.

`train_mapping_workflow` retains optional full physical channels and generic metadata through `LearningEvaluation<D>`.
An enriched live event combines the original round with its physical evaluation.
Complete channel aggregates stay unavailable when any historical batch lacks the channel.
Present empty channels remain distinct from missing channels.

`train_classifier_workflow` applies all shared snapshot policies through `ClassifierWorkflowModel`.
It preserves raw signed-infinite physical responses and fits exact Boolean labels.
`ClassifierBoundaryStrategy` uses the source 1000-row pool and tenfold duplicate retry default.
It ranks absolute signed margins and records actual sampling and prediction work.
Independent classifier checkpoints need an explicit provider, with no universal Clone or Send bound.
See [LEARNING_WORKFLOWS.md](LEARNING_WORKFLOWS.md) for algorithms, collaborators, evidence semantics, and runnable examples.

## Classification and scope

`classify_designs` applies inclusive response limits with the documented infinity signals.
`LogisticClassifier` is a native weighted logistic model with damped Newton fitting.
A one-label logistic fit returns an explicitly reported constant class.
Its probabilities are model estimates, not accuracy certificates.

`SvmClassifier` supplies native two-class and one-class support-vector classification.
Two-class fitting supports balanced class penalties and sample weights.
One-class fitting learns the occupied design region with the configured nu bound.
Support vectors remain available in original design coordinates.
Decision scores always point toward the true label, including a one-class fit representing false labels.
The solver reports its Karush-Kuhn-Tucker optimality gap, dual objective, equality residual, and convergence.
Its margins are not calibrated probabilities.

`train_classifier_active` fits Boolean requirement labels and ranks novel bounded candidates by absolute decision margin.
`train_svm_active` supplies the native two-class/one-class SVM factory.
Initialization can evaluate supplied designs, sample uniform designs, or resume existing observations.
Signed-infinite physical responses remain raw observations. They become Boolean labels before numerical classifier fitting.
Known designs are filtered before classification and ranking.
An empty initial pool retries at most three uniform batches.
An empty proposal pool retries once with its explicit enlarged candidate count.
Results retain actual physical rows, model fits, completed proposal rounds, candidate pools, and predictor rows.
Separate scientific budgets control evaluations, fits, proposal rounds, and consecutive empty rounds.
Optional histories retain decisions before each update and optional finite training snapshots.
The selection margin indicates proximity to the fitted boundary. It is not a probability of classification error.

This crate currently provides coherent native numerical workflows. It does not claim complete Python-package parity.
Python plotting adapters and arbitrary scikit-learn estimator delegation are outside this native numerical crate.
Native optimization trajectories and seeded random choices can differ from the Python implementations.

## Local qualification

Use the toolchain and shared build directory in `../../PORTING.md`.
Run `cargo test -p designopt-surrogate` from the Rust workspace.
Keep behavior output, static checks, and package qualification in separate artifact logs.
Format only this crate's files while parallel work is active.

## Dense numerical execution

Regularized radial-basis kernel ridge fits can use a checked Cholesky solve instead of singular value decomposition (SVD).
Cholesky factors a positive-definite matrix into a lower triangular factor and its transpose.
The faster route must establish full numerical rank above the existing SVD cutoff and check the solve residual.
Uncertain, singular, unregularized, or unsupported systems retain the SVD route.
The weight scale, regularization, numerical-rank cutoff, and success-only fit commitment remain unchanged.
Private radial training can reuse one symmetric triangle.
The stable fallback keeps the original pair formula and coordinate order.

An ordinary bounded radial system can first use direct squared differences for its training kernel.
The rounded weighted matrix is compared with the ideal Gaussian kernel on the actual stored centers.
That ideal kernel is positive semidefinite.
Adding positive regularization makes its smallest eigenvalue at least alpha.
Entrywise arithmetic bounds include both weight orders and the rounded regularized diagonal.
Their row sums bound the matrix perturbation and give a lower singular-value bound for the original rounded system.
The original rank cutoff, wide admission margin, response-range checks, and original-system residual budget remain authoritative.
This argument assumes round-to-nearest arithmetic and ordinary-library relative errors within eight machine epsilons.
The admitted domain excludes subnormal products, overflow, and uncertified exponent ranges.
This is a platform-qualified assumption, not a universal Rust precision guarantee.
Translated coordinates can qualify without the polynomial witness's origin-dependent limits.
An uncertain comparison retains the stable matrix and its existing certificates or SVD solve.
No approximate system is silently passed to the original SVD fallback.

For stable ordinary systems, the rank certificate compares the rounded weighted matrix with a positive-semidefinite polynomial Gram matrix.
A Gram matrix contains pairwise dot products. Positive polynomial coefficients preserve positive semidefiniteness through entrywise matrix products.
This property is the Schur product theorem. Diagonal row weights preserve the same property.
A bound on the matrix difference then gives a lower singular-value bound.
A wide margin must separate that bound from the original rank cutoff.
A checked approximate inverse provides a second certificate before the original SVD fallback.
The solve residual bounds error relative to the exact rounded regularized system.
That bound does not claim bit equality with the old SVD solution. Tests compare complete fits separately.
Admitted radial predictions can construct kernel values with native matrix products.
Cancellation and extreme-value guards use direct differences or the original stable kernel when required.
The shared kernel used by support-vector models retains its existing arithmetic.

Built-in Gaussian fitting evaluates each symmetric training pair once with independent stable norm lanes.
Every pair keeps its coordinate order and the original half-plus-half averaging.
The objective reads the fitted factor diagonal directly and reuses its existing coefficient solve.
Custom covariance callbacks retain their full matrix calls and evaluation order.
Likelihoods, search decisions, fit diagnostics, and prediction settings do not change.

Built-in squared-exponential Gaussian prediction can process query panels with native matrix products.
It computes posterior variance from `||L^-1 k||^2`, where `L L^T` is the fitted covariance matrix.
This identity needs one triangular solve instead of two. Block updates reduce repeated scalar work.
Covariance rounding must also satisfy variance checks, including for zero training responses.
Mean checks include covariance, matrix-product, trend-addition, and output-rounding errors.
Distinct-query uncertainty intervals must establish their ordering. Ambiguous cases use the original predictor.
Identical queries retain ties only when their computed means and uncertainties also agree exactly.
Small batches, custom covariance or trend callbacks, and numerically sensitive cases retain the original predictor.
This keeps scalar acquisition searches and callback sequences on their existing numerical path.
Covariance uses direct coordinate differences in one uniform mode for the whole call.
Ordinary contiguous inputs reuse reciprocal length scales after one safe-range check.
Strided and extreme inputs use guarded coordinate calculations. The shared numerical budgets remain unchanged.
Covariance and solve storage is bounded by query panels. Scale, factor, and ordering checks use linear working storage.
No prediction phase timer runs inside coordinate loops. High-level workflow timings remain available.

These routes change floating-point formulas within validated numerical tolerances.
They preserve mathematical objectives, search settings, and explicit numerical-error signals.
Numerical tests check fit residuals, predictions, uncertainties, rank, and deterministic selection behavior separately.
