# Native surrogate Python interfaces

This guide describes current source contracts for coordinator integration.
Source descriptions do not establish runtime or performance qualification.
The coordinator owns package exports, contracts, stubs, and shared release notes.
All methods run native algorithms. No Python numerical algorithm is added.
All model and callback arrays are owned copies. Models containing callbacks remain on their creating Python thread.
Python callback failures retain the original exception instance and traceback.
Boolean numeric arrays follow the shared array contract. Boolean, complex, and nonscalar controls are rejected.
Integer controls reject Boolean values. Boolean controls require actual Boolean scalars.
Unknown option keys raise ValueError. Omitted options retain native defaults.

## Additive learning lifecycle controls

The complete new `learning_workflow` module exposes `train_learning_workflow` and `learning_workflow_defaults`.
Register this module after source qualification. Existing learning entry points keep their contracts.
All initialization retries, candidate scheduling, novelty filtering, physical budgets, fitting policies, and counters run natively.
The model argument accepts `Surrogate | CallbackSurrogate`.

Initialization selects exactly one route. `sample` draws uniform initial designs or uses the supplied sampler.
The configurable workflow draws initialization once. An empty distinct result is an input error.
`train_active` also draws its uniform initialization once.
An optional initial region must be a closed subset of the proposal box.
`designs` evaluates supplied in-box designs. `observations` fits supplied finite historical designs and responses.
`model` reuses the fitted model and its retained data with zero initialization fits or evaluations.
Historical rows may lie outside narrowed proposal bounds. New evaluations stay inside the inclusive box.
Initialization rejects extra arrays or regions that its selected route cannot use.

Fresh fits clone the model template and replace its fit using all retained rows.
Append updates preserve the model's native update behavior and receive only the new batch.
Configured batching applies `run.batch_size`; all-proposal batching evaluates every novel proposal within the physical budget.
The native default profile uses fresh fits, configured batching, and independent full-model snapshots.
The snapshot defaults are cadence one and final retention.
Basic fresh fits retain raw refit rows; Bayesian/top-down append routes retain accepted model rows.
The `top-down` profile uses append updates, all proposals, and retained empty requested rounds.
It continues after an empty requested round by default. Basic, Bayesian, and classifier profiles stop there.
Call `learning_workflow_defaults(profile="top-down")` and pass the resulting dictionary to select this profile explicitly.

Snapshots describe the fitted model before each selected round's physical evaluation and update.
Parameters use copied numeric arrays. Checkpoints and full models require independent fitted state.
Bindings provide a default clone/deep-copy route; an explicit snapshot callback can replace that policy.
Snapshot providers own the copying policy for mutable Python models and captured callback state.
The binding does not infer a complete checkpoint from training arrays.
Full-model mode requires cadence one and final retention. Other modes support positive cadence and optional final retention.
Sparse snapshot cadence follows productive update counts and includes update one.
`final_checkpoint` retains the last productive pre-update checkpoint without rewriting streamed records.
Disabled history and unavailable checkpoint evidence remain `None`.
Selected acquisition scores are a list of optional numbers; missing scores remain `None`.
Prediction counts measure actual request-model calls and rows, separately from physical evaluations and fit calls.

Uncertainty and distance strategies preserve their existing native candidate rules.
Scheduled top-down learning issues per-output combined limits, upper-first split limits, and interval/exterior exploration requests.
Its default split cadence is three. Supplemental exploration is disabled by default.
Omitted scheduled pool counts use `default_candidate_count(d)`, which is `min(1_000_000, floor(53_687_091/(3*d+8)))` for positive dimension d.
Omitted two-ray counts use `max(1, floor(default_candidate_count(d) / r))` with `r = 85` for limit and `r = 84` for exploration rays.
That is 11,764 limit rays and 11,904 exploration rays for `d <= 15`, about the predicted rows of one default pool.
General plain strategy records and explicit classifier options retain their stated 1,000-row defaults.
Every request sees the same pre-round model and ledger. Joint novelty and budget filtering happen in the native workflow.
Default limit acquisition requires predictive uncertainty.
Mean-only exploration uses native domain-scaled nearest-training distance.
Immutable `strategy_diagnostics` retains native selection evidence for a round.
Scheduled top-down has no evolving acquisition-state object, settings payload, or updater callback.
Skipped schedules produce no round records. Empty requested rounds can be retained independently.

The initial sampler receives a copied two-row box matrix and requested count.
It returns exactly that count of finite in-box rows. Native novelty filtering can leave a partial batch.
Novelty filtering can shorten this one initialization batch; it does not trigger hidden configurable-workflow draws.
The fitter receives a transactional model copy, copied designs/responses, and an explicit initial/replace/append stage.
It calls native or callback model methods, leaves a fitted model, and returns `None`.
Successful fitting commits that model. A failed callback leaves the previous native model state intact.
Trace callbacks receive copied completed-round records and return `None`.
Original factory, fit, prediction, sampler, snapshot, and trace exceptions retain Python identity and traceback.
Completed physical work and external callback side effects cannot be rolled back.
No collaborator requires `Send` or `Sync`.

These declarations use existing `LearningRunOptions`, `EffectiveLearningRunOptions`, `PredictedRegion`, and sampler diagnostic contracts.

```python
class LearningSnapshotOptions(TypedDict, total=False):
    mode: Literal['metrics-only', 'parameters', 'checkpoints', 'full-models']
    cadence: int
    retain_final: bool

class EffectiveLearningSnapshotOptions(TypedDict):
    mode: Literal['metrics-only', 'parameters', 'checkpoints', 'full-models']
    cadence: int
    retain_final: bool

class LearningWorkflowOptions(TypedDict, total=False):
    run: LearningRunOptions
    fit_policy: Literal['fresh-fit', 'append-update']
    batch_policy: Literal['configured-batch', 'all-proposals']
    snapshot: LearningSnapshotOptions
    retain_empty_rounds: bool
    stop_without_progress: bool
    retain_accepted_training_rows: bool

class EffectiveLearningWorkflowOptions(TypedDict):
    run: EffectiveLearningRunOptions
    fit_policy: Literal['fresh-fit', 'append-update']
    batch_policy: Literal['configured-batch', 'all-proposals']
    snapshot: EffectiveLearningSnapshotOptions
    retain_empty_rounds: bool
    stop_without_progress: bool
    retain_accepted_training_rows: bool

class LearningWorkflowStrategyOptions(TypedDict, total=False):
    candidate_count: int | None
    retain_candidates: bool
    region: PredictedRegion | None
    individual_limit_cadence: Literal['disabled', 'combined-only'] | int
    exploration_cadence: int | None
    exploration_factor: float

class LearningFitStage(TypedDict):
    operation: Literal['initial', 'replace', 'append']
    iteration: int | None

class LearningPredictionWork(TypedDict):
    calls: int
    rows: int

class LearningSamplingEvidence(TypedDict):
    kind: Literal['two_ray', 'regional_pool', 'optimal']
    diagnostics: LineSearchSamplingDiagnostics | RegionalSamplingDiagnostics | OptimalSamplingDiagnostics

class LearningWorkflowSelection(TypedDict):
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    evidence: LearningSamplingEvidence | None

class LearningWorkflowSnapshot(TypedDict):
    kind: Literal['parameters', 'model']
    parameters: FloatArray | None
    model: Surrogate | CallbackSurrogate | None

class LearningWorkflowIteration(TypedDict):
    iteration: int
    selections: list[LearningWorkflowSelection]
    designs: FloatArray
    measures: FloatArray
    acquisition: list[float | None]
    strategy_diagnostics: None
    snapshot: LearningWorkflowSnapshot | None
    training_samples_before_update: FloatArray | None
    training_measures_before_update: FloatArray | None
    prediction_work: LearningPredictionWork
    skipped_repeated_rows: int
    repeated_evaluation_rows: int
    truncated_rows: int
    evaluated_rows: int
    model_fits: int
    elapsed_seconds: float

class LearningWorkflowResult(TypedDict):
    model: Surrogate | CallbackSurrogate | None
    design_samples: FloatArray
    measures: FloatArray
    evaluation_ledger: FloatArray
    history: list[LearningWorkflowIteration] | None
    final_checkpoint: LearningWorkflowIteration | None
    evaluated_rows: int
    evaluator_calls: int
    model_fits: int
    completed_rounds: int
    proposal_rounds: int
    prediction_work: LearningPredictionWork
    initial_sampling_calls: int
    initial_proposed_rows: int
    stop_reason: LearningStopReason
    effective_options: EffectiveLearningWorkflowOptions
    elapsed_seconds: float

class LearningWorkflowCallbacks(TypedDict, total=False):
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[LearningWorkflowIteration], None] | None

def learning_workflow_defaults(profile: Literal['default', 'top-down']='default') -> EffectiveLearningWorkflowOptions:
    ...

def train_learning_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, initial_region: DesignBox | None=None, strategy: Literal['uncertainty', 'distance', 'scheduled_top_down']='uncertainty', limits: ResponseLimits | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: LearningWorkflowStrategyOptions | None=None, callbacks: LearningWorkflowCallbacks | None=None, limit_selector: ScheduledSelector | None=None, exploration_selector: ScheduledSelector | None=None, seed: int=0) -> LearningWorkflowResult:
    ...
```

Shared release-note addition: expose native learning initialization, fit and batch policies, pre-update snapshots, fallible trace hooks,
and per-output scheduled top-down requests. Preserve missing scores, actual prediction counts, original callback errors, and copied arrays.

## Surrogate family additions

### Model defaults, loss functions, and actual work

Gaussian outputs are independent. Defaults compare five kernels and four trends with five modulo folds.
The per-output selection limit is 256 fits, with a final fit reserved.
Set either candidate axis to `None` to fix that family.
Design standardization uses sample deviations; responses remain in original units.
Empty lengths resolve from design sample spread with floor `1e-3`.
Unset signal/noise deviations use `max(1e-3, std(y)/sqrt(2))`.
The noise lower bound is `max(1e-3, 0.01*std(y))`.
Quadratic trends add pure squares without interactions.
Defaults use one optimizer start, seed zero, 1,000 iterations, and `1e-6` step tolerance.
A complete fallback defaults to squared-exponential/constant, data starts, and enabled optimization.
Fallback validates before primary work and does not repeat selection or recurse.
Per-output selected and fitted provenance distinguish recovery from the selected family.
`with_gaussian_selection_loss` can replace original-unit selection MSE using original-order single-output predictions.

Random-feature regression approximates a Gaussian kernel with epsilon-insensitive loss.
It normalizes relative positive row weights, unlike squared-loss kernel ridge's absolute weight/regularization scale.
Default feature count is the next power of two at or above `32*d`, capped at 32,768.
Regularization defaults to `1/active_rows`; epsilon uses active Hazen interquartile range/13.49, or 0.1 for zero spread.
Defaults use 1,000 iterations, tolerance `1e-4`, seed zero, and no retained history.
A finite iteration-limited model remains available with explicit nonconvergence.

`regression-factory` selects tree, ensemble, random-feature kernel, or neural-network settings independently per output.
Automatic defaults use 50 trials and five balanced contiguous folds, then one final refit.
The first lowest equal-fold original-unit unweighted MSE wins.
Default work is `outputs*(50*5+1)` internal estimator fits.
`search="none"` performs one fit per output with explicit estimator settings.
Ordered `candidates` supply complete settings for the chosen family and cannot combine with `search="none"`.
Candidate errors abort replacement and preserve prior state.
Native estimators and ChaCha streams differ from scikit-learn and NumPy.
`search_interval` (default 1) repeats the search only in every `k`-th fit of a sequence of fits.
An append `update` continues the sequence, and so does each replacement fit of a learning loop.
The other fits refit each output's earlier selected setting once and report `reused_selection=True`.
A direct `fit` always searches. Tradeoff: the kept setting can lag behind new data, so the model can be worse.
`workers` (default 1) fits the validation folds of several candidates at the same time on native threads.
The losses, the selection, every count, and the first error do not depend on the worker count.
Set `workers` at one level only. An ensemble candidate with its own `workers` multiplies the thread count.

Polynomial `maximum_feature_bytes` defaults to 536,870,912.
The estimate `8*((2*rows+3*d+2)*(terms-1)+rows)` is checked before enumeration, fit, or prediction allocation.
Predictions of polynomial, radial-basis, and kernel-ridge models run in blocks of at most 16,384 rows.
The budget applies to each prediction block, so large pools stay within it. Blocking changes no predicted value.
Generalized linear weights admit Frobenius roundoff asymmetry and fit the symmetric part.
Custom nonlinear responses require initial parameters at construction.
Cascade-forward omission uses zero L2; explicit penalties and feed-forward defaults stay authoritative.

```python
GaussianOptimizationParameter: TypeAlias = Literal['all', 'auto', 'none', 'off', 'length_scale', 'signal', 'noise', 'shape']

GaussianOptimizationControl: TypeAlias = bool | GaussianOptimizationParameter | Sequence[GaussianOptimizationParameter]

class GaussianFallbackOptions(TypedDict, total=False):
    kernel: GaussianKernel
    basis: GaussianBasis
    length_scales: ArrayLike | None
    signal_standard_deviation: float | None
    noise_standard_deviation: float | None
    noise_standard_deviation_lower_bound: float | None
    rational_quadratic_alpha: float
    optimize_hyperparameters: GaussianOptimizationControl
    optimize_length_scales: bool
    optimize_signal: bool
    optimize_noise: bool
    optimize_shape: bool
    optimizer_starts: int

class GaussianFamilyScore(TypedDict):
    kernel: GaussianComponentProvenance
    basis: GaussianComponentProvenance
    loss: float
    failure: str | None

class GaussianOutputFitDiagnostics(TypedDict):
    selected_kernel: GaussianComponentProvenance
    selected_basis: GaussianComponentProvenance
    fitted_provenance: GaussianProcessProvenance
    model_selection_scores: list[GaussianFamilyScore]
    model_selection_fit_count: int
    used_fallback: bool
    primary_failure: str | None
    primary_failure_kind: Literal['numerical', 'convergence'] | None
    primary_search_termination: GaussianHyperparameterTermination | None
    primary_likelihood_evaluations: int | None
    primary_covariance_optimizer: GaussianCovarianceOptimizerDiagnostics | None
    search_termination: GaussianHyperparameterTermination
    likelihood_evaluations: int
    negative_log_marginal_likelihood: float
    hyperparameters_at_bounds: bool
    objective_history: list[float] | None
    covariance_optimizer: GaussianCovarianceOptimizerDiagnostics | None
    basis_coefficients: FloatArray
    basis_rank: int
    response_sample_standard_deviation: float
    elapsed_seconds: float

class RandomFeatureKernelOptions(TypedDict, total=False):
    kernel_scale: float
    n_components: int | None
    regularization: float | None
    epsilon: float | None
    maximum_iterations: int
    tolerance: float
    seed: int
    retain_history: bool

class RandomFeatureOutputDiagnostics(TypedDict):
    regularization: float
    epsilon: float
    offset: float
    termination: Literal['OptimalityTolerance', 'IterationLimit']
    converged: bool
    iterations: int
    coordinate_updates: int
    maximum_optimality_residual: float
    objective: float
    objective_history: list[float] | None

class RandomFeatureKernelDiagnostics(TypedDict):
    kind: Literal['random-feature-kernel']
    accepted_rows: int
    discarded_rows: int
    positive_weight_rows: int
    n_components: int
    center: FloatArray
    scale: FloatArray
    outputs: list[RandomFeatureOutputDiagnostics]
    elapsed_seconds: float

RegressionFactoryEstimatorOptions: TypeAlias = RegressionTreeOptions | EnsembleTreeOptions | RandomFeatureKernelOptions | NeuralNetworkOptions

class RegressionFactoryOptions(TypedDict, total=False):
    family: Literal['regression-tree', 'ensemble-tree', 'random-feature-kernel', 'neural-network', 'svm']
    search: Literal['auto', 'none']
    estimator_options: RegressionFactoryEstimatorOptions
    candidates: Sequence[RegressionFactoryEstimatorOptions]
    trials: int
    folds: int
    seed: int
    retain_history: bool
    search_interval: int
    workers: int

RegressionFactoryParameters: TypeAlias = RegressionFactoryTreeEvidence | RegressionFactoryEnsembleEvidence | RegressionFactoryKernelEvidence | RegressionFactoryNetworkEvidence

class RegressionFactoryTrial(TypedDict):
    parameters: RegressionFactoryParameters
    mean_squared_error: float

class RegressionFactoryOutputDiagnostics(TypedDict):
    selected_index: int
    selected_parameters: RegressionFactoryParameters
    selected_mean_squared_error: float | None
    candidate_count: int
    validation_fits: int
    final_fits: int
    validation_prediction_rows: int
    trials: list[RegressionFactoryTrial] | None
    reused_selection: bool

class RegressionFactoryDiagnostics(TypedDict):
    kind: Literal['regression-factory']
    accepted_rows: int
    discarded_rows: int
    model_fits: int
    outputs: list[RegressionFactoryOutputDiagnostics]
    elapsed_seconds: float
```

### Scheduled regional selector replacements

The complete `scheduled_selectors` module exposes `ScheduledSelector` configurations for native random pools,
two-ray line search, and optimal acquisition selection.
Use `limit_selector` or `exploration_selector` on `train_learning_workflow` and `train_mapping_workflow`.
These optional replacements require `strategy="scheduled_top_down"`.
Omitting them preserves the existing native default selector.
Both selectors receive the same original pre-round counted native request, target, and scientific ledger.
The native scheduler preserves combined/split/exterior request order and joint novelty handling.

Random configurations retain native regional growth, distance ranking, and tolerance-cutoff fallbacks.
Omitted random candidate and two-ray counts use the dimension rules above.
Positive explicit counts remain authoritative. Two-ray selection preserves native bracketing.
Optimal configurations use native ten-start controls and explicit nonconvergence policy.
Each algorithm returns its complete existing sampler evidence inside the workflow selection record.
All predictor calls and rows remain actual native request counts.
Large optional sampler arrays remain governed by their original retention options.

Callbacks use the existing owned-array sampler, ray, acquisition, and optimizer protocols.
The optimal optimizer may use the existing synchronous generator query protocol.
It yields acquisition or constraint queries and receives copied score vectors.
The borrowed native functions remain on the Rust stack during each selector call.
Python receives no borrowed predictor, closure, or request-model object.
Original sampler, ray, acquisition, optimizer, and model exceptions preserve their identity and traceback.
Unrelated algorithm controls are rejected, including counts or callbacks that the selected algorithm cannot use.

```python
class ScheduledSelector:

    def __new__(cls, method: Literal['random', 'line_search', 'optimal']='random', *, candidate_count: int | None=None, ray_count: int | None=None, options: RegionalPoolOptions | LineSearchSamplingOptions | OptimalSamplingOptions | None=None, sampler: DesignBoxSampler | None=None, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> ScheduledSelector:
        ...

    @property
    def method(self) -> Literal['random', 'line_search', 'optimal']:
        ...
```

The two actual workflow declarations elsewhere in this guide include these new optional keywords.
Shared release-note addition: expose native scheduled regional selector replacements with full random/ray/optimal evidence,
actual counted prediction work, copied callback protocols, and safe synchronous optimizer queries.

### Explicit arbitrary-estimator adapters

The complete `estimator_adapter` module exposes `estimator_surrogate`.
It returns the existing explicit `CallbackSurrogate`, rather than adding a native numerical family.
This bridge accepts arbitrary Python estimator instances through explicit fit and prediction adapters.
It does not inspect method signatures or guess fitting keywords, update behavior, uncertainty, or predictor counts.
The factory supplies an estimator that is distinct from every live accepted or in-flight fit in its shared internal factory.
The fit adapter receives the estimator, copied accepted designs/responses, and optional copied row weights.
It performs fitting and returns `None`.
The prediction adapter receives the estimator, copied finite query designs, and an explicit latent-request Boolean.
It returns a strict native `Prediction`; unknown uncertainty remains `None`.

Native filtering, weighted row association, cross-validation, validation plans, model selection, custom loss,
updates, and learning loops continue through the existing native traits.
Cross-validation `diagnostic_weights` weight the fold and overall metrics only.
`training_weights` send aligned fitting weights to estimator fit adapters.
These independent options apply to `cross_validate` options and model-selection `options.validation`.
Without `training_weights`, fit adapters receive `None`, even when scoring uses diagnostic weights.
An explicit fit adapter must apply supplied fitting weights or raise an unsupported-weight error.
The bridge forwards the vector; it cannot verify an arbitrary estimator's internal use of those values.
The existing validation routes use one vector for scoring and optional fitting.
The additive routes separate training and diagnostic vectors and support direct quadratic training matrices.
See [Independent validation weights](VALIDATION_WEIGHT_INTERFACES.md) for the complete contract and provider responsibilities.
The optional predictor count is explicit caller evidence and uses strict scalar validation.
Factories, fit adapters, and prediction adapters preserve original Python errors and tracebacks.
A failed independent fit retains the previous accepted native model.
The bridge rejects a live accepted or in-flight underlying estimator before a second provider call.
Weak identity claims cover native clones that share this internal factory. They do not retain discarded fold models.
Released or failed candidates can be reused after their last native claim ends. Providers must correctly replace or reset their state.
Independently constructed adapters and external Python aliases have no shared ownership certification.
The check uses identity, never Python equality. No ledger borrow spans Python execution.
Factory, provider, and external alias side effects cannot be prevented or rolled back by these claims.
Factories and adapters stay on the creating Python thread and require no universal thread-safety guarantees.

```python
EstimatorT = TypeVar("EstimatorT")

EstimatorFactory: TypeAlias = Callable[[], EstimatorT]

EstimatorFitAdapter: TypeAlias = Callable[[EstimatorT, FloatArray, FloatArray, FloatArray | None], None]

EstimatorPredictionAdapter: TypeAlias = 'Callable[[EstimatorT, FloatArray, bool], Prediction]'

EstimatorGeneralizedFitAdapter: TypeAlias = Callable[[EstimatorT, FloatArray, FloatArray, FloatArray], None]

def estimator_surrogate(factory: EstimatorFactory[EstimatorT], *, fit: EstimatorFitAdapter[EstimatorT], predict: EstimatorPredictionAdapter[EstimatorT], n_predictors: int | None=None, generalized_fit: EstimatorGeneralizedFitAdapter[EstimatorT] | None=None) -> CallbackSurrogate:
    ...
```

`EstimatorT` is an unconstrained `TypeVar`, so typed estimator-specific adapters retain their own concrete model type.
Shared release-note addition: expose explicit arbitrary Python estimator adapters for native validation,
selection, and learning, with copied numerical arrays, fresh-fit ownership checks, and original Python exceptions.

### Classifier physical learning lifecycle

```python
class ClassificationPredicate:

    def __new__(cls, response: Literal['performance', 'physical_feasibility'], limits: ResponseLimits) -> ClassificationPredicate:
        ...

    def matches(self, other: ClassificationPredicate) -> bool:
        ...

    @property
    def response(self) -> Literal['performance', 'physical_feasibility']:
        ...

    @property
    def limits(self) -> ResponseLimits:
        ...
```


The complete `classifier_learning` module exposes `WorkflowClassifier` and `train_classifier_workflow`.
`WorkflowClassifier` retains a native classifier beside its accepted finite designs and exact Boolean labels.
Its one-column numerical targets contain exact zero and one for shared lifecycle orchestration.
Its `Prediction` means contain signed classifier decisions. Standard deviation stays `None`.
Use `.classify` for native labels and optional family probabilities. Signed margins are not error probabilities.
The `.classifier` getter returns a copied concrete classifier with its own fit diagnostics.

Construct an unfitted retained-label adapter from a `Classifier` configuration.
Use `WorkflowClassifier.from_fitted` with actual Boolean labels to resume an existing classifier without refitting.
Historical designs may lie outside narrowed proposal bounds.
`from_fitted` also requires the original `ClassificationPredicate`, which retains response choice and normalized limits.
Resume validates predicate agreement before any new work.
Fitter callbacks receive the explicit retained-label adapter and exact zero/one target matrix.
They call `.fit` or `.update`, leave a fitted state, and return `None`.
Full-model providers return an independently fitted `WorkflowClassifier`, including its labels and native classifier state.

The native workflow classifies the selected complete physical channel against inclusive response limits.
Signed-infinite physical responses remain in the mapping result. Only finite Boolean-label targets enter fitting.
The native support-vector family can begin with one observed label and later fit both classes.
Boundary selection uses the smallest absolute signed margin among novel candidates.
SVM defaults use 50 stratified trials, equal class priors, fold-local weighted scaling, and search seed zero.
Fixed C/gamma requires `hyperparameter_trials=None`; applicable search fits `min(5,n)*50+1` internal estimators.
SVM `workers` (default 1) runs several search trials at the same time on native threads.
The selected pair, the search score, the counts, and the first error do not depend on the worker count.
A running trial cannot skip folds with the scores of trials that are still running, so it can fit more folds than `estimator_fits` reports.
Minority classes with fewer than two observations bypass search. Each represented class needs positive weight.
Classifier candidate count remains explicitly 1,000 by default.
For count C and dimension d, one retry uses `max(C, min(10*C, 2_000_000, floor(67_108_864/(3*d+8))))`.
Prediction counts include complete original/retry pools, including known rows. Novelty filtering precedes ranking.
All requested-count samplers return exactly the requested finite in-box rows.
Retained diagnostics count actual proposal pools, proposed/novel rows, and classifier queries.
All shared initialization, fit/batch policy, snapshots, enriched/base traces, and physical-channel history contracts apply.
No generic model `Clone`, `Send`, or `Sync` restriction is added. The binding copies concrete native classifier state explicitly.

```python
class WorkflowClassifier:

    def __new__(cls, classifier: Classifier) -> WorkflowClassifier:
        ...

    @staticmethod
    def from_fitted(classifier: Classifier, samples: ArrayLike, labels: ArrayLike, predicate: ClassificationPredicate) -> WorkflowClassifier:
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        ...

    def predict(self, samples: ArrayLike) -> Prediction:
        ...

    def classify(self, samples: ArrayLike) -> ClassificationPrediction:
        ...

    @property
    def classifier(self) -> Classifier:
        ...

    @property
    def labels(self) -> BoolArray | None:
        ...

    @property
    def training_data(self) -> TrainingData | None:
        ...

    @property
    def predicate(self) -> ClassificationPredicate | None:
        ...

class ClassifierBoundaryOptions(TypedDict, total=False):
    candidate_count: int
    retain_candidates: bool

class ClassifierBoundaryDiagnostics(TypedDict):
    candidate_pools: int
    proposed_rows: int
    novel_rows: int
    skipped_known_rows: int
    predictor_calls: int
    predictor_rows: int
    used_retry: bool
    proposals: FloatArray | None
    candidates: FloatArray | None
    signed_decisions: FloatArray | None
    proposal_decisions: FloatArray | None

class ClassifierWorkflowSnapshot(TypedDict):
    kind: Literal['parameters', 'model']
    parameters: FloatArray | None
    model: WorkflowClassifier | None

class ClassifierWorkflowIteration(TypedDict):
    iteration: int
    selections: list[LearningWorkflowSelection]
    designs: FloatArray
    measures: FloatArray
    acquisition: list[float | None]
    strategy_diagnostics: ClassifierBoundaryDiagnostics
    snapshot: ClassifierWorkflowSnapshot | None
    training_samples_before_update: FloatArray | None
    training_measures_before_update: FloatArray | None
    prediction_work: LearningPredictionWork
    skipped_repeated_rows: int
    repeated_evaluation_rows: int
    truncated_rows: int
    evaluated_rows: int
    model_fits: int
    elapsed_seconds: float

class ClassifierWorkflowResult(TypedDict):
    model: WorkflowClassifier | None
    design_samples: FloatArray
    measures: FloatArray
    evaluation_ledger: FloatArray
    history: list[ClassifierWorkflowIteration] | None
    final_checkpoint: ClassifierWorkflowIteration | None
    evaluated_rows: int
    evaluator_calls: int
    model_fits: int
    completed_rounds: int
    proposal_rounds: int
    prediction_work: LearningPredictionWork
    initial_sampling_calls: int
    initial_proposed_rows: int
    stop_reason: LearningStopReason
    effective_options: EffectiveLearningWorkflowOptions
    elapsed_seconds: float

class ClassifierMappingLearningEvent(TypedDict, Generic[MetadataT]):
    round: ClassifierWorkflowIteration
    evaluation: LearningEvaluation[MetadataT] | None

class ClassifierMappingLearningResult(TypedDict, Generic[MetadataT]):
    learning: ClassifierWorkflowResult
    initial_evaluation: LearningEvaluation[MetadataT] | None
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    evaluation_history: list[MappingLearningEvaluationRecord[MetadataT]] | None
    final_checkpoint_evaluation: MappingLearningEvaluationRecord[MetadataT] | None
    predicate: ClassificationPredicate | None

class ClassifierWorkflowCallbacks(TypedDict, total=False):
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[WorkflowClassifier, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[WorkflowClassifier], ArrayLike] | None
    model_snapshotter: Callable[[WorkflowClassifier], WorkflowClassifier] | None
    trace_sink: Callable[[ClassifierWorkflowIteration], None] | None

def train_classifier_workflow(model: Classifier | WorkflowClassifier, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, limits: ResponseLimits, *, response: Literal['performance', 'physical_feasibility']='performance', initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_evaluation: LearningEvaluation[MetadataT] | None=None, initial_region: DesignBox | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: ClassifierBoundaryOptions | None=None, callbacks: ClassifierWorkflowCallbacks | None=None, sampler: DesignBoxSampler | None=None, trace: Callable[[ClassifierMappingLearningEvent[MetadataT]], None] | None=None, seed: int=0) -> ClassifierMappingLearningResult[MetadataT]:
    ...
```

Shared release-note addition: expose native classifier physical learning with retained Boolean labels,
one-class bootstrap, complete lifecycle snapshots/traces, bounded duplicate retry, and signed-margin diagnostics.

### Mapping-aware physical learning

The complete `mapping_learning` module exposes `LearningEvaluation[MetadataT]` and `train_mapping_workflow`.
It runs the native mapping-aware lifecycle with ordinary or scheduled top-down strategies.
The evaluator returns explicit optional performance and physical-feasibility channels, plus opaque metadata.
Physical channels accept signed infinity and reject NaN. Each present group must match the evaluated row count.
`None` means unavailable. A present zero-column matrix stays present.
The selected regression response must have positive stable width and contain no NaN.
Signed-infinite physical observations remain retained; regression fitting selects finite paired rows.
Select a named channel or supply an explicit selector receiving a copied `LearningEvaluation`.
The native runner checks selected target dimensions, non-NaN values, and stable width.

All numerical arrays crossing callbacks or getters are owned copies.
Metadata retains its original Python object identity. No serialization or universal thread-safety requirement is imposed.
Complete aggregate channels remain unavailable if any historical or later batch lacked that channel.
Fitted-model initialization provides selected targets but no complete historical physical channels.
Use the observations route with `initial_evaluation` when complete historical evidence exists.
Historical designs may lie outside narrowed proposal bounds. New evaluations remain in the inclusive domain.

Shared lifecycle callbacks retain their earlier contracts.
An additional enriched `trace` receives the original round evidence beside its complete physical evaluation.
The enriched trace runs before the base trace, including when retained history is disabled.
Empty requested rounds have no fabricated physical evaluation.
Final checkpoints retain their corresponding optional physical evaluation independently of history.
Strategy evidence remains immutable in `strategy_diagnostics`.
Factory, fit, prediction, selector, sampler, snapshot, and trace exceptions preserve Python identity and traceback.

```python
class LearningEvaluation(Generic[MetadataT]):

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[LearningEvaluation[MetadataT]]:
        ...

    def __new__(cls, performance: ArrayLike | None=None, physical_feasibility: ArrayLike | None=None, metadata: MetadataT | None=None) -> LearningEvaluation[MetadataT]:
        ...

    @staticmethod
    def from_response(response: MappingResponse, metadata: MetadataT | None=None) -> LearningEvaluation[MetadataT]:
        ...

    @property
    def performance(self) -> FloatArray | None:
        ...

    @property
    def physical_feasibility(self) -> FloatArray | None:
        ...

    @property
    def metadata(self) -> MetadataT | None:
        ...

class MappingLearningEvaluationRecord(TypedDict, Generic[MetadataT]):
    iteration: int
    evaluation: LearningEvaluation[MetadataT] | None

class MappingLearningEvent(TypedDict, Generic[MetadataT]):
    round: LearningWorkflowIteration
    evaluation: LearningEvaluation[MetadataT] | None

class MappingLearningResult(TypedDict, Generic[MetadataT]):
    learning: LearningWorkflowResult
    initial_evaluation: LearningEvaluation[MetadataT] | None
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    evaluation_history: list[MappingLearningEvaluationRecord[MetadataT]] | None
    final_checkpoint_evaluation: MappingLearningEvaluationRecord[MetadataT] | None
    predicate: ClassificationPredicate | None

class MappingLearningCallbacks(TypedDict, total=False):
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    training_weight_function: TrainingWeightFunction | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[LearningWorkflowIteration], None] | None

def train_mapping_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, *, response: Literal['performance', 'physical_feasibility']='performance', selector: Callable[[LearningEvaluation[MetadataT]], ArrayLike] | None=None, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_evaluation: LearningEvaluation[MetadataT] | None=None, initial_region: DesignBox | None=None, strategy: Literal['uncertainty', 'distance', 'scheduled_top_down']='uncertainty', limits: ResponseLimits | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: LearningWorkflowStrategyOptions | None=None, callbacks: MappingLearningCallbacks | None=None, limit_selector: ScheduledSelector | None=None, exploration_selector: ScheduledSelector | None=None, trace: Callable[[MappingLearningEvent[MetadataT]], None] | None=None, seed: int=0) -> MappingLearningResult[MetadataT]:
    ...
```

`MetadataT` is the existing opaque metadata `TypeVar`. These classes support runtime subscription.
Shared release-note addition: expose mapping-aware learning with complete optional physical channels,
typed metadata identity, explicit finite-target selectors, enriched traces, and original callback exceptions.

### Per-output Bayesian learning lifecycle

The complete `bayesian_learning` module exposes `train_bayesian_workflow` and `grown_initial_sampling_region`.
The native strategy draws ten starts per output by default and refines the complete batch.
The default optimizer uses independent bounded coordinate pattern searches.
This backend differs from SciPy L-BFGS-B and does not certify a global maximum.
Native ranking recomputes latent deviations at returned coordinates and selects one novel maximum per output.
If every refinement is known, that output produces no proposal. It does not substitute sampled starts.
The shared runner handles joint novelty, physical budgets, fitting, snapshots, and actual prediction counts.

Bayesian defaults use append updates, all proposals, and retained empty rounds.
Explicit nested lifecycle options override only their supplied fields.
The proposal start count stays separate from the physical batch cap.
Sampled initialization uses growth 0.1 unless explicitly supplied. The helper grows and clips the region natively.
`initial_region_growth=None` selects that default and permits non-sampled initialization without an ignored control.
Other initialization routes preserve the earlier lifecycle contracts.

The proposal sampler receives an owned `DesignBox` and an exact requested count.
The batch optimizer receives copied starts, a copied box, and effective search controls.
It returns a strict report or a generator yielding query matrices and receiving copied native acquisition vectors.
This protocol keeps the borrowed acquisition on the Rust stack.
The report must return one finite in-box row per start.
Coordinate-only reports preserve unknown convergence, objectives, iterations, and query counts as `None`.
Native per-output state retains actual sampler/optimizer calls separately from reported work.
All lifecycle hooks remain available, including independent model snapshots and copied trace records.

```python
class BayesianWorkflowOptions(TypedDict, total=False):
    starts_per_output: int
    optimizer: AcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_diagnostics: bool

class EffectiveBayesianWorkflowOptions(TypedDict):
    starts_per_output: int
    optimizer: EffectiveAcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_diagnostics: bool

class BayesianOptimizationReport(TypedDict, total=False):
    designs: Required[ArrayLike]
    objective: ArrayLike | None
    converged: bool | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    trials: list[SamplingOptimizationReport] | None

class BayesianOptimizationBatch(TypedDict):
    designs: FloatArray
    objective: FloatArray | None
    converged: bool | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    trials: list[SamplingOptimizationTrial] | None

class BayesianOutputSelection(TypedDict):
    output: int
    effective_options: EffectiveBayesianWorkflowOptions
    starts: FloatArray | None
    optimization: BayesianOptimizationBatch | None
    acquisition: FloatArray | None
    selected_designs: FloatArray
    sampler_calls: int
    optimizer_calls: int
    eligible_refinements: int
    elapsed_seconds: float

class BayesianWorkflowIteration(TypedDict):
    iteration: int
    selections: list[LearningWorkflowSelection]
    designs: FloatArray
    measures: FloatArray
    acquisition: list[float | None]
    strategy_diagnostics: list[BayesianOutputSelection]
    snapshot: LearningWorkflowSnapshot | None
    training_samples_before_update: FloatArray | None
    training_measures_before_update: FloatArray | None
    prediction_work: LearningPredictionWork
    skipped_repeated_rows: int
    repeated_evaluation_rows: int
    truncated_rows: int
    evaluated_rows: int
    model_fits: int
    elapsed_seconds: float

class BayesianWorkflowResult(TypedDict):
    model: Surrogate | CallbackSurrogate | None
    design_samples: FloatArray
    measures: FloatArray
    evaluation_ledger: FloatArray
    history: list[BayesianWorkflowIteration] | None
    final_checkpoint: BayesianWorkflowIteration | None
    evaluated_rows: int
    evaluator_calls: int
    model_fits: int
    completed_rounds: int
    proposal_rounds: int
    prediction_work: LearningPredictionWork
    initial_sampling_calls: int
    initial_proposed_rows: int
    stop_reason: LearningStopReason
    effective_options: EffectiveLearningWorkflowOptions
    elapsed_seconds: float

class BayesianWorkflowCallbacks(TypedDict, total=False):
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[BayesianWorkflowIteration], None] | None

BayesianBatchOptimizer: TypeAlias = 'Callable[[FloatArray, DesignBox, EffectiveAcquisitionOptimizerOptions], BayesianOptimizationReport | Generator[ArrayLike, FloatArray, BayesianOptimizationReport]]'

def grown_initial_sampling_region(bounds: DesignBox, initial_region: DesignBox | None=None, growth: float=0.1) -> DesignBox:
    ...

def train_bayesian_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, initial_region: DesignBox | None=None, initial_region_growth: float | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: BayesianWorkflowOptions | None=None, callbacks: BayesianWorkflowCallbacks | None=None, sampler: DesignBoxSampler | None=None, optimizer: BayesianBatchOptimizer | None=None, seed: int=0) -> BayesianWorkflowResult:
    ...
```

Shared release-note addition: expose per-output Bayesian learning with native ten-start search, replaceable full-batch optimizers,
grown initialization regions, all lifecycle hooks, and separate actual and reported work.

### Safe custom Gaussian covariance optimizers

```python
class GaussianCovarianceGradientQuery(TypedDict, total=False):
    parameters: Required[ArrayLike]
    gradient: bool

class GaussianCovarianceGradientEvaluation(TypedDict):
    value: float
    gradient: FloatArray | None
```


The complete new `gaussian_optimizer` binding module exposes `with_gaussian_covariance_optimizer`.
It returns a cloned Gaussian surrogate configuration and preserves the previous successful fit.
A supplied optimizer configures future covariance fitting. `optimizer=None` restores native multistart BFGS.
The callback runs only when `optimize_hyperparameters` is enabled.
Custom provider state remains shared under native cloning. Callback code and captured state are not serialized.

The provider receives copied controls for one native multistart problem.
Unconstrained natural-log coordinates represent enabled length, rational-quadratic shape, signal, and noise-offset controls.
Noise equals its original-unit lower bound plus the exponential offset.
The provider problem has no log-bound array.
The callback returns a strict solution dictionary or a generator that returns that dictionary.
A generator can yield a log-parameter vector for a scalar likelihood, or a gradient query dictionary.
Gradient queries return a likelihood and optional analytic gradient.
Built-in covariance supports analytic gradients; custom covariance uses numerical optimizer gradients.
This synchronous protocol keeps the borrowed native objective on its Rust stack frame.
No native objective object or borrowed callback escapes to Python.

The native driver checks finite parameter dimensions, counts actual queries, and recomputes accepted likelihood candidates.
Numerical covariance rejection may produce positive infinity from an objective query.
Provider-reported objectives must be finite when supplied.
Converged finite candidates can win. `line-search-stopped` requires independently verified strict improvement over its start.
Other nonconverged candidates cannot win. Missing reports remain unavailable.
Configured fit-failure policy controls complete reduced-family recovery.
Original optimizer or covariance exceptions propagate directly and preserve their Python instance and traceback.
Failed fits preserve the prior successful model. External provider side effects cannot be rolled back.

Every real scalar and reported integer count uses the shared strict helpers.
Boolean and complex scalar reports are rejected. Missing reported work remains `None`.
Actual optimizer/objective calls and validated candidates remain separate from provider-reported work.
Every trial retains its initial parameters, original report, actual objective calls, recomputed objective, and numerical rejection evidence.
Each `GaussianProcessFitDiagnostics.outputs` record retains its own primary and fitted optimizer evidence.
Configured and fitted provenance include `covariance_optimizer`; optional fitted provenance remains `None` before fitting.

The profiled covariance model uses `C = K + sigma_noise^2 I` and its Cholesky factor `C = L L^T`.
The trend matrix `H` and response `y` are whitened by `L^-1` before a minimum-norm least-squares solve.
With fitted trend `beta`, let `r = y-H beta` and `alpha = C^-1 r`.
The negative log likelihood is `0.5*r^T C^-1 r + sum(log(diag(L))) + 0.5*n*log(2*pi)`.
Its covariance derivative is `0.5*trace((C^-1-alpha alpha^T)*dC/dtheta)` where the profiled model is differentiable.
Dependent trend columns retain a minimum-norm fit and numerical rank evidence. Rank changes can affect smoothness.

`maximum_search_iterations` is a positive per-start limit, default 1,000. Providers receive that same requested limit.
`search_step_tolerance` is positive and finite, default `1e-6`.
It bounds the absolute maximum-coordinate likelihood gradient in log parameters.
It also bounds an accepted full-step norm by `tolerance*(1+norm(current_log_parameters))`.
Native BFGS requires strict likelihood decrease and the Armijo inequality.
Backtracked displacement alone cannot establish convergence. The final accepted iterate still receives a gradient check.
A stalled search can request up to 60 trial likelihood calls per iteration.
Uncached representable trials factor covariance and solve the profiled trend. Their runtime cost is unmeasured.

An observed start likelihood is reused for the independent improvement comparison without duplicate start history.
An undecodable returned vector counts candidate validation without adding a likelihood evaluation.
If the provider requested no likelihood, its primary likelihood count remains zero.
Its failure kind is convergence failure; a valid covariance setting with failed factorization remains a numerical failure.
Primary and recovery work remain separate within each output record.

Scalar posterior variance uses `prior-projection`, with tolerance `256*EPSILON*max(abs(prior),abs(projection))`.
Both terms use squared response units. There is no absolute unit floor.
Accepted roundoff-sized negative variance clamps to zero; larger negative or nonfinite variance raises an error.
This subtraction allowance does not certify an ill-conditioned covariance solve.
Family selection needs finite conditional means and does not calculate unused posterior variances.
Public uncertainty prediction still checks variance and can fail when the conditional mean alone is valid.

```python
class GaussianLogCoordinate(TypedDict):
    kind: Literal['length-scale', 'rational-quadratic-shape', 'signal-standard-deviation', 'noise-standard-deviation-offset']
    coordinate: int | None

class GaussianCovarianceProblem(TypedDict):
    initial: FloatArray
    coordinates: list[GaussianLogCoordinate]
    noise_standard_deviation_lower_bound: float
    analytic_gradient: bool
    start_index: int
    start_count: int
    maximum_iterations: int
    step_tolerance: float

class GaussianCovarianceSolution(TypedDict, total=False):
    status: Required[Literal['converged', 'line-search-stopped', 'nonconverged']]
    log_parameters: ArrayLike | None
    reported_objective: float | None
    reported_objective_calls: int | None
    iterations: int | None
    message: str | None

class EffectiveGaussianCovarianceSolution(TypedDict):
    status: Literal['converged', 'line-search-stopped', 'nonconverged']
    log_parameters: FloatArray | None
    reported_objective: float | None
    reported_objective_calls: int | None
    iterations: int | None
    message: str | None

class GaussianCovarianceOptimizerTrial(TypedDict):
    start_index: int
    initial_log_parameters: FloatArray
    solution: EffectiveGaussianCovarianceSolution
    actual_objective_calls: int
    actual_gradient_calls: int
    accepted: bool
    recomputed_objective: float | None
    numerical_rejection: str | None

class GaussianCovarianceOptimizerDiagnostics(TypedDict):
    name: str
    coordinates: list[GaussianLogCoordinate]
    trials: list[GaussianCovarianceOptimizerTrial]
    accepted_start: int | None
    actual_optimizer_calls: int
    actual_objective_calls: int
    actual_gradient_calls: int
    validated_candidates: int

GaussianCallbackOptimizerProvenance = TypedDict('GaussianCallbackOptimizerProvenance', {'native-callback': 'GaussianNativeCallbackName'})

GaussianCovarianceOptimizerProvenance: TypeAlias = Literal['fixed', 'native-bfgs'] | GaussianCallbackOptimizerProvenance

GaussianCovarianceOptimizer: TypeAlias = Callable[[GaussianCovarianceProblem], GaussianCovarianceSolution | Generator[ArrayLike | GaussianCovarianceGradientQuery, float | GaussianCovarianceGradientEvaluation, GaussianCovarianceSolution]]

def with_gaussian_covariance_optimizer(model: Surrogate, optimizer: GaussianCovarianceOptimizer | None=None, *, name: str='python_covariance_optimizer') -> Surrogate:
    ...
```

Shared release-note addition: expose safe custom Gaussian covariance optimizers with native controlled likelihood queries,
independent candidate validation, separate actual/reported work, provider provenance, and original Python callback errors.

### Explicit validation plans and custom selection loss

`ValidationPlan` validates literal training and held-out index sets before fitting.
Indices address accepted finite observations after native paired-row filtering, in original relative order.
Each fold needs nonempty unique training and validation indices. Their sets must be disjoint.
Held-out indices must cover every accepted observation exactly once across the complete plan.
Training sets need not be complements. Native selection preserves their literal order and contents.
The plan is immutable. Its `folds` property returns fresh dictionaries and index lists.

`select_model` accepts this plan as `options["plan"]` and an optional custom loss.
The plan cannot accompany `validation.partition` and must match the accepted observation count.
All candidates reuse the same plan. `model_fits` counts every attempted candidate-fold fit and the final all-data fit.
Complete held-out predictions are reconstructed in accepted input order before custom scoring.
The loss receives copied finite truth and prediction matrices in original response units.
It returns one finite strict real scalar to minimize. Boolean, complex, and nonscalar loss responses are rejected.
Native selection checks the loss on `(truth, truth)` before any fit.
The custom loss owns its weighting; native `output_weights` applies only to the default mean-squared-error loss.
Capture custom weights in the loss closure.
Original model and loss callback failures retain their Python instance and traceback.
Native numerical model failures remain separate candidate score evidence.
Result fields and the selected model class match the existing `ModelSelectionResult` contract.

```python
class ValidationSplit(TypedDict):
    training_indices: Sequence[int]
    validation_indices: Sequence[int]

class ValidationPlan:

    def __new__(cls, observation_count: int, folds: Sequence[ValidationSplit]) -> ValidationPlan:
        ...

    @property
    def observation_count(self) -> int:
        ...

    @property
    def folds(self) -> list[ValidationSplit]:
        ...

ModelSelectionLoss: TypeAlias = Callable[[FloatArray, FloatArray], float]

def select_model(candidates: Sequence[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *, options: ModelSelectionOptions | None=None, loss: ModelSelectionLoss | None=None) -> ModelSelectionResult:
    ...
```

Shared release-note addition: expose explicit native held-out validation plans and custom original-unit scalar model-selection loss.
Preserve literal training sets, accepted-row prediction alignment, exact attempted fit counts, and original callback errors.

`Surrogate.kind` accepts the families listed by the current `SurrogateKind` alias below.
The network base has 10 hidden hyperbolic-tangent units, zero L2, L-BFGS, 1000 iterations, and standardized inputs and outputs, as in DesignOptPy. A comparison on smooth responses favored this base.
Cascade-forward uses `neural-network` with `connections="cascade-forward"`, omitted L2 defaults to zero, and its iteration limit stays 500.
`validation_fraction` (default `0`, a real in `[0, 1)`) holds out that share of the rows for early stopping. Training then
keeps the parameters of the lowest validation loss and stops after `validation_patience` (default `6`) recorded iterates
without a new lowest loss, with termination `"validation-patience"`. The diagnostics report `validation_rows`,
`validation_losses`, `best_validation_iteration`, `best_validation_loss`, and `validation_stopped` (`None` without a
held-out share). Tradeoff: the held-out rows do not train the weights, and the result depends on the random division.
All existing `Surrogate` methods remain available. `fit` and `update` return None.
Finite paired training rows are retained. A failed fit preserves the prior successful native state.
Only Gaussian processes provide predictive standard deviations. Other families return None.
Tree ensemble spread is not a predictive uncertainty estimate.
The native neural optimizer and random generator do not reproduce scikit-learn optimization or random choices.
Support-vector regression uses native pairwise objective improvement, not the Karush-Kuhn-Tucker (KKT) tolerance used by LIBSVM.
Stepwise selection uses hierarchical weighted partial F-tests on raw coordinate terms.
Defaults are `p_enter=0.05`, `p_remove=0.10`, and upper model `interactions`.
Interactions require their main effects. Positive-weight rows and numerical rank determine degrees of freedom.
Selected terms, names, coefficients, fit counts, and optional p-value history replace removed feature-count/CV interfaces.
Stepwise `workers` (default 1) runs the trial fits of one step on native threads. The selection does not depend on it.
A trial fit is one small least-squares solve, so several workers pay only for many rows or many candidate terms.
Stepwise `screening` selects how each step scores its candidate terms. The default `"refit"` fits every trial model
by singular value decomposition (SVD) least squares, as before.
`"projection"` keeps a thin QR basis `Q` of the current weighted design `X`. It scores an addition by the squared
projection of the current residual on the normalized part of the candidate column that is orthogonal to `Q`.
It scores a removal of column `j` by the downdate `beta_j^2 / [(X'X)^-1]_jj`.
Each score costs about `n * t` operations instead of the `n * t^2` of an SVD fit, for `n` rows and `t` terms.
The best scored candidate is then refit by SVD, and the refit p-value decides the move.
An untestable refit passes the decision to the next ranked candidate. This happens when a much larger new column
raises the SVD rank cutoff `EPSILON * max(rows, columns) * largest singular value`, so the rank does not grow.
A candidate whose orthogonal part is at most `sqrt(EPSILON)` times its column norm is nearly dependent and is fit by SVD.
`least_squares_fits` counts the SVD fits. `screening_projections` counts the candidates scored from the basis;
it is 0 with `"refit"`.
Tradeoff: screened p-values differ from refit p-values by rounding. A near tie of two candidates can rank the other
one first, so a selection at `p_enter` or `p_remove` can differ from `"refit"`. Accepted coefficients, ranks,
squared errors, and history p-values still come from SVD fits.
On 500 rows of 20 variables with interactions, a fit took about 1/30 of the `"refit"` time and selected the same terms.
Ensemble `workers` (default 1) builds the trees of each output on native threads. The forest does not depend on it.
With `streams="shared"` (default), one random stream supplies every tree, as before.
Several workers then draw all bootstrap weights first and need `tree.maximum_features=None`; otherwise the fit is a ValueError.
`streams="per-tree"` gives every tree its own stream. It allows feature subsampling on several workers.
Tradeoff: a per-tree forest differs from the shared-stream forest with the same seed, with the same sampling distribution.

```python
SurrogateKind: TypeAlias = Literal['linear', 'polynomial', 'gaussian-process', 'radial-basis', 'kernel-ridge', 'support-vector-regression', 'regression-tree', 'ensemble-tree', 'neural-network', 'nonlinear', 'stepwise-linear', 'random-feature-kernel', 'regression-factory']

RegressionKernel: TypeAlias = Literal['linear', 'radial-basis', 'polynomial', 'sigmoid']

GaussianCovariance: TypeAlias = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]

GaussianTrend: TypeAlias = Callable[[FloatArray], ArrayLike]

NonlinearResponse: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]

NonlinearJacobian: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]

class KernelRidgeOptions(TypedDict, total=False):
    kernel: RegressionKernel
    alpha: float
    gamma: float | None
    degree: int
    coefficient: float
    standardize: bool

class SupportVectorRegressionOptions(TypedDict, total=False):
    kernel: RegressionKernel
    c: float
    epsilon: float
    gamma: float | None
    degree: int
    coefficient: float
    standardize: bool
    maximum_iterations: int
    tolerance: float
    allow_nonconvergence: bool
    retain_history: bool

class RegressionTreeOptions(TypedDict, total=False):
    maximum_depth: int | None
    minimum_samples_split: int
    minimum_samples_leaf: int
    maximum_features: int | None
    minimum_impurity_decrease: float
    seed: int

class EnsembleTreeOptions(TypedDict, total=False):
    trees: int
    bootstrap: bool
    tree: RegressionTreeOptions
    seed: int
    streams: Literal['shared', 'per-tree']
    workers: int

class NeuralNetworkOptions(TypedDict, total=False):
    hidden_layer_sizes: list[int]
    activation: Literal['tanh', 'logistic', 'relu', 'identity']
    connections: Literal['feed-forward', 'cascade-forward']
    standardize_inputs: bool
    standardize_outputs: bool
    l2_regularization: float
    maximum_iterations: int
    gradient_tolerance: float
    loss_tolerance: float
    initial_weight_scale: float
    seed: int
    memory: int
    initialize_output_least_squares: bool
    allow_nonconvergence: bool
    retain_history: bool
    validation_fraction: float
    validation_patience: int

class NonlinearOptions(TypedDict, total=False):
    initial_parameters: list[float]
    parameter_bounds: tuple[list[float], list[float]] | None
    maximum_iterations: int
    gradient_tolerance: float
    step_tolerance: float
    loss_tolerance: float
    initial_damping: float
    difference_step: float
    fit_failure_action: Literal['error', 'fallback']
    retain_history: bool

class StepwiseLinearOptions(TypedDict, total=False):
    p_enter: float
    p_remove: float
    upper: Literal['linear', 'interactions']
    retain_history: bool
    workers: int
    screening: Literal['refit', 'projection']

SurrogateOptions: TypeAlias = 'LinearSurrogateOptions | PolynomialSurrogateOptions | GaussianProcessOptions | RadialBasisOptions | KernelRidgeOptions | SupportVectorRegressionOptions | RegressionTreeOptions | EnsembleTreeOptions | NeuralNetworkOptions | NonlinearOptions | StepwiseLinearOptions | RandomFeatureKernelOptions | RegressionFactoryOptions'

class KernelRidgeFitDiagnostics(TypedDict):
    kind: Literal['kernel-ridge']
    numerical_rank: int

class TreeFitDiagnostics(TypedDict):
    kind: Literal['regression-tree']
    node_counts: list[int]

class EnsembleFitDiagnostics(TypedDict):
    kind: Literal['ensemble-tree']
    trees_per_output: int

class SupportVectorOutputDiagnostics(TypedDict):
    converged: bool
    iterations: int
    maximum_violation: float
    dual_objective: float
    equality_residual: float
    support_vectors: int
    violation_history: list[float] | None

class SupportVectorFitDiagnostics(TypedDict):
    kind: Literal['support-vector-regression']
    outputs: list[SupportVectorOutputDiagnostics]

class NeuralTrainingStep(TypedDict):
    iteration: int
    loss: float
    gradient_norm: float
    step_length: float

class NeuralFitDiagnostics(TypedDict):
    kind: Literal['neural-network']
    converged: bool
    termination: Literal['gradient-tolerance', 'loss-tolerance', 'iteration-limit', 'validation-patience']
    iterations: int
    objective_evaluations: int
    loss: float
    gradient_norm: float
    parameter_count: int
    history: list[NeuralTrainingStep] | None
    elapsed_seconds: float
    validation_rows: list[int] | None
    validation_losses: list[float] | None
    best_validation_iteration: int | None
    best_validation_loss: float | None
    validation_stopped: bool | None

class NonlinearOutputDiagnostics(TypedDict):
    used_fallback: bool
    primary_failure: str | None
    termination: Literal['GradientTolerance', 'StepTolerance', 'LossTolerance', 'LinearFallback']
    iterations: int
    response_evaluations: int
    squared_error: float
    objective_history: list[float] | None

class NonlinearFitDiagnostics(TypedDict):
    kind: Literal['nonlinear']
    outputs: list[NonlinearOutputDiagnostics]
    elapsed_seconds: float | None

class StepwiseTrial(TypedDict):
    action: Literal['Add', 'Remove']
    term: list[int]
    p_value: float

class StepwiseOutputDiagnostics(TypedDict):
    selected_terms: list[list[int]]
    accepted_moves: int
    least_squares_fits: int
    screening_projections: int
    rank: int
    squared_error: float
    history: list[StepwiseTrial] | None

class StepwiseFitDiagnostics(TypedDict):
    kind: Literal['stepwise-linear']
    accepted_rows: int
    discarded_rows: int
    least_squares_fits: int
    screening_projections: int
    outputs: list[StepwiseOutputDiagnostics]
    elapsed_seconds: float

class GaussianNativeCallbackName(TypedDict):
    name: str

GaussianBuiltinCovarianceProvenance = TypedDict('GaussianBuiltinCovarianceProvenance', {'builtin-covariance': Literal['squared_exponential', 'exponential', 'matern32', 'matern52', 'rational_quadratic']})
GaussianBuiltinTrendProvenance = TypedDict('GaussianBuiltinTrendProvenance', {'builtin-trend': Literal['zero', 'constant', 'linear', 'quadratic']})
GaussianCallbackComponentProvenance = TypedDict('GaussianCallbackComponentProvenance', {'native-callback': GaussianNativeCallbackName})
GaussianComponentProvenance: TypeAlias = GaussianBuiltinCovarianceProvenance | GaussianBuiltinTrendProvenance | GaussianCallbackComponentProvenance

class GaussianProcessProvenance(TypedDict):
    covariance: GaussianComponentProvenance
    trend: GaussianComponentProvenance
    callbacks_serializable: bool
    covariance_optimizer: GaussianCovarianceOptimizerProvenance

class GaussianProvenance(TypedDict):
    configured: GaussianProcessProvenance
    fitted: list[GaussianProcessProvenance] | None

GaussianHyperparameterTermination: TypeAlias = Literal['fixed', 'step-tolerance', 'iteration-limit', 'numerical-failure', 'optimizer-converged', 'optimizer-nonconvergence']

class GaussianProcessFitDiagnostics(TypedDict):
    kind: Literal['gaussian-process']
    accepted_rows: int
    discarded_rows: int
    outputs: list[GaussianOutputFitDiagnostics]
    elapsed_seconds: float

# Extend SurrogateFitDiagnostics with every new family above.

class Surrogate:

    def __new__(cls, kind: SurrogateKind='linear', *, options: SurrogateOptions | None=None, covariance: GaussianCovariance | None=None, trend: GaussianTrend | None=None, response: NonlinearResponse | None=None, jacobian: NonlinearJacobian | None=None) -> Surrogate:
        ...

    @property
    def kind(self) -> SurrogateKind:
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        ...

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: Sequence[int] | None=None, uncertainty: bool=True) -> Prediction:
        ...

    def fit_generalized(self, samples: ArrayLike, measures: ArrayLike, weight_matrix: ArrayLike) -> None:
        ...

    @property
    def training_data(self) -> TrainingData | None:
        ...

    @property
    def coefficients(self) -> FloatArray | None:
        ...

    @property
    def exponents(self) -> NDArray[np.uint32] | None:
        ...

    @property
    def fitted_length_scales(self) -> FloatArray | None:
        ...

    @property
    def fitted_signal_standard_deviation(self) -> list[float | None] | None:
        ...

    @property
    def fitted_noise_standard_deviation(self) -> FloatArray | None:
        ...

    @property
    def fitted_noise_standard_deviation_lower_bound(self) -> FloatArray | None:
        ...

    @property
    def fitted_rational_quadratic_alpha(self) -> list[float | None] | None:
        ...

    @property
    def fitted_log_marginal_likelihood(self) -> FloatArray | None:
        ...

    @property
    def diagnostics(self) -> SurrogateFitDiagnostics | None:
        ...

    @property
    def selected_terms(self) -> list[list[list[int]]] | None:
        ...

    @property
    def term_names(self) -> list[list[str]] | None:
        ...

    @property
    def term_coefficients(self) -> list[FloatArray] | None:
        ...

    @property
    def provenance(self) -> GaussianProvenance | None:
        ...
```

Gaussian covariance callbacks receive left/right sample-major matrices and a length-scale vector.
They return a finite matrix with shape `(left_rows, right_rows)`.
Trend callbacks receive a sample-major matrix and return finite basis columns with the same row count.
They must keep the same basis width during fit and prediction. Zero basis columns express zero trend.
Coordinates use native fitted standardization when standardization is enabled.
Every covariance candidate profiles trend coefficients through whitened minimum-norm least squares.
Trend-coefficient uncertainty remains excluded from predictive deviations.
Custom covariance self-diagonals determine prior variance, including nonstationary priors.
During prediction a covariance callback receives one query row per call by default.
The Gaussian option `covariance_callback_rows=b` sends up to `b` query rows per cross call and per prior call.
The prior call returns `b` by `b` values, of which only the diagonal is used. A row-independent callback gives the same predictions.
A callback that depends on the call shape can give other values or errors, so the default stays one row.
The Gaussian option `workers` (a positive integer, default 1) is the largest number of native threads of one fit
and one prediction. Native threads run the kernel and trend candidates of the family search, the optimizer starts,
and the query rows of a built-in covariance. The outputs are merged in the serial order, so every value, score,
counter, history, and error is the same for every count. Only elapsed times change.
A Python covariance, trend, or covariance optimizer keeps the fits on the calling thread.
A Python selection loss always runs on the calling thread, in candidate order. No worker thread holds a Python object.

`predict(..., outputs=[...])` conditions only the requested outputs where the family supports it, also with `latent=True`.
`predict(..., uncertainty=False)` returns means without deviations. A Gaussian process then solves no posterior variance,
raises no variance error, and calls a custom covariance only for cross covariances. The means keep their values.
Configured callbacks have names `python_covariance` and `python_trend` in provenance.
For example, covariance provenance is `{"NativeCallback": {"name": "python_covariance"}}`.
Built-in components use `{"BuiltinCovariance": "SquaredExponential"}` and `{"BuiltinTrend": "Constant"}`.
Callback serialization is unavailable. Fitted provenance remains None before a successful fit.
Complete reduced-family recovery can replace covariance and trend. Fitted provenance reports actual fitted components.
Callback exceptions are evaluation failures. They do not trigger numerical fallback.
Nonlinear callbacks receive parameters first and sample-major designs second.
Responses return one finite value per row. Jacobians return `(rows, parameter_count)`.
A custom nonlinear response requires explicit nonempty initial parameters. A Jacobian requires a response.

## Acquisition and response classification

Response limits use one lower and upper endpoint per output.
NaN endpoints disable that bound. Signed infinities retain native limit restrictions.
Predictions require finite means and nonnegative finite aligned deviations.
Acquisition functions require available deviations and never substitute zeros for missing uncertainty.
`gaussian_straddle_acquisition` is a response-unit margin, not a probability.
Its general exploration factor defaults to zero; optimal limit and scheduled selectors default to 0.5.
The retired Gaussian misclassification-probability function has no alias.
All acquisition scores are maximized, including confidence bounds for minimized responses.
Numerical coordinate-search completion establishes local termination, not global optimality.
`refined_starts=k` (default None, every start) searches only from the `k` best-scored starts; a tie keeps the first start.
The other rows keep their start and start score with termination `not-refined`, and `converged` describes the searched starts.
The Bayesian workflow applies the same rule after one batched start score. Optimal sampling rejects the option.
Tradeoff: a low-scored start can lead to the largest maximum, so the reduced search can miss it.
`optimize_acquisition` also keeps one `trials` record (`SamplingOptimizationTrial`) per start, in start order: the final
row of the start (`design`), its negative final score (`objective`), `converged` (False at the iteration limit, None
for an unrefined start), the snake-case `termination` token (`step_tolerance`, `iteration_limit`, `fixed_domain`, or
`not_refined`), the rows of that start (`reported_query_rows`: one row of the start-scoring call plus its poll rows),
and its `iterations`; `status_codes` is empty and `history` is None. The trial rows sum to `predictor_rows`, and the
trial iterations sum to `optimizer_iterations`, so the combined fields keep their meaning. `terminations` keeps the
kebab-case names, so one record holds both spellings of one termination. The Bayesian uncertainty strategy of
`train_active` merges the records of every output in output-major order, the order of its `designs`.

```python
OptimizationDirection: TypeAlias = Literal['minimize', 'maximize']

BatchAcquisition: TypeAlias = Callable[[FloatArray], ArrayLike]

class AcquisitionOptimizerOptions(TypedDict, total=False):
    maximum_iterations: int
    initial_step: float
    step_tolerance: float
    retain_history: bool
    refined_starts: int | None

class AcquisitionOptimizationResult(TypedDict):
    designs: FloatArray
    acquisition: FloatArray
    converged: bool
    terminations: list[Literal['step-tolerance', 'iteration-limit', 'fixed-domain', 'not-refined']]
    predictor_rows: int
    optimizer_iterations: int
    objective_history: list[list[float]] | None
    trials: list[SamplingOptimizationTrial]

class CandidateSelection(TypedDict):
    designs: FloatArray
    acquisition: FloatArray | None
    candidates: FloatArray | None
    candidate_acquisition: FloatArray | None
    optimizer_result: AcquisitionOptimizationResult | None
    used_region_fallback: bool | None

class ResponseLimits:

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> ResponseLimits:
        ...

    @property
    def lower(self) -> FloatArray:
        ...

    @property
    def upper(self) -> FloatArray:
        ...

def classify_designs(measures: ArrayLike, limits: ResponseLimits) -> BoolArray:
    ...

def gaussian_straddle_acquisition(prediction: Prediction, limits: ResponseLimits, exploration_factor: float=0.0) -> FloatArray:
    ...

def expected_improvement(prediction: Prediction, output: int, best: float, *, exploration: float=0.0, direction: OptimizationDirection='minimize') -> FloatArray:
    ...

def probability_of_improvement(prediction: Prediction, output: int, best: float, *, exploration: float=0.0, direction: OptimizationDirection='minimize') -> FloatArray:
    ...

def confidence_bound(prediction: Prediction, output: int, *, factor: float=1.0, direction: OptimizationDirection='minimize') -> FloatArray:
    ...

def maximum_uncertainty(prediction: Prediction) -> FloatArray:
    ...

def optimize_acquisition(acquisition: BatchAcquisition, bounds: DesignBox, starts: ArrayLike, *, options: AcquisitionOptimizerOptions | None=None) -> AcquisitionOptimizationResult:
    ...
```

## Metrics, cross-validation, and model selection

Metrics return one value per response column. Undefined ratios remain NaN.
Unavailable logarithmic metrics remain NaN. `invalid_log_outputs` identifies their columns.
Percentage errors can be infinite near zero truth values.
Scaled reductions can retain representable roots/relative weights when raw sums overflow.
Mean squared error can be positive infinity; R-squared and explained variance can be negative infinity.
Undefined metrics remain NaN.
Cross-validation removes invalid paired rows once. It aligns group labels and weights with that mask.
Fold indices refer to accepted rows. `accepted_rows` maps accepted rows to the raw inputs.
`refit_all_rows=False` (default True) skips the final all-rows fit: `model` is None and `model_fits` counts the folds only.
The predictions and metrics keep their values. The adjusted R-squared then uses the predictor count of the fold models,
and it is unavailable (NaN) when the fold models report different counts. Model selection rejects `refit_all_rows=False`.
Every candidate factory clones its native template before each fit.
The all-data model and each fold model have separate native model state.
Callback closures share captured Python state. Caller callback side effects cannot roll back.
Selection compares original-unit weighted mean squared error. Ties choose the first candidate.
Native numerical failures exclude candidates with visible evidence. Configuration and callback failures propagate.
The original template remains unchanged.

```python
class RegressionMetrics(TypedDict):
    mae: FloatArray
    mse: FloatArray
    rmse: FloatArray
    mape: FloatArray
    smape: FloatArray
    median_absolute_error: FloatArray
    mean_bias_error: FloatArray
    mean_absolute_deviation: FloatArray
    maximum_error: FloatArray
    msle: FloatArray
    rmsle: FloatArray
    r_squared: FloatArray
    adjusted_r_squared: FloatArray
    explained_variance: FloatArray
    standard_deviation_residuals: FloatArray
    invalid_log_outputs: list[int]

class CrossValidationOptions(TypedDict, total=False):
    folds: int
    partition: list[int] | None
    shuffle: bool
    seed: int
    training_weights: ArrayLike | None
    diagnostic_weights: ArrayLike | None
    retain_folds: bool
    refit_all_rows: bool

class CrossValidationFold(TypedDict):
    training_indices: list[int]
    validation_indices: list[int]
    predictions: Prediction
    metrics: RegressionMetrics | None
    model: Surrogate | CallbackSurrogate

class CrossValidationResult(TypedDict):
    predictions: FloatArray
    true_measures: FloatArray
    fold_index: list[int]
    accepted_rows: list[int]
    metrics: RegressionMetrics
    model: Surrogate | CallbackSurrogate | None
    fold_metrics: list[RegressionMetrics | None]
    folds: list[CrossValidationFold] | None
    model_fits: int
    elapsed_seconds: float

class ModelSelectionOptions(TypedDict, total=False):
    validation: CrossValidationOptions
    output_weights: ArrayLike | None
    plan: ValidationPlan | None

class ModelSelectionScore(TypedDict):
    name: str
    loss: float | None
    numerical_failure: str | None

class ModelSelectionResult(TypedDict):
    model: SelectedSurrogate
    selected_index: int
    scores: list[ModelSelectionScore]
    model_fits: int
    elapsed_seconds: float

class SelectedSurrogate:

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: list[int] | None=None, uncertainty: bool=True) -> Prediction:
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        ...

def regression_metrics(truth: ArrayLike, predicted: ArrayLike, *, weights: ArrayLike | None=None, n_predictors: int | None=None) -> RegressionMetrics:
    ...

def cross_validate(model: Surrogate | CallbackSurrogate, samples: ArrayLike, measures: ArrayLike, *, options: CrossValidationOptions | None=None) -> CrossValidationResult:
    ...

def select_model(candidates: Sequence[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *, options: ModelSelectionOptions | None=None) -> ModelSelectionResult:
    ...
```

## Native sequential learning

Initial designs without measures receive physical evaluations. They consume the evaluation budget.
Initial designs with measures resume observations. They consume no new evaluation budget.
Omitting both draws one uniform batch of `initial_evaluations` designs and evaluates its distinct rows.
The independent evaluation ledger retains all evaluated designs, including invalid numerical observations.
Exact coordinate equality defines duplicates. Nearby designs remain distinct.
Finite historical ledger rows and resumed observations can lie outside narrowed proposal bounds.
New initial designs and new proposals must remain inside the proposal bounds.
Uncertainty, limit, top-down, and Bayesian uncertainty strategies require predictive deviations.
Distance exploration supports models without uncertainty. A custom acquisition chooses its own prediction requirements.
An unavailable fitted model remains None. Disabled histories and snapshots remain None.
Work counts come from the native loops. Histories do not define those counts.
Boundary classifier decisions rank proximity to a fitted decision boundary. They are not error probabilities.
Physical response limits produce Boolean labels even for explicit infinite rejection responses.
`strategy="custom"` invokes `acquisition(prediction, candidates)` with a native latent Prediction and owned candidate matrix.
`exploration_factor` of the limit and top-down strategies defaults to 0, as in Python `train_active` and `gaussian_straddle_acquisition`.
A zero factor ranks boundary proximity alone. A positive factor adds that multiple of the latent deviation.
`strategy="bayesian-uncertainty"` evaluates the novel refined maximum of each output, in output order, within the evaluation budget.
It does not rank deviations across outputs, because the outputs can have different units and scales.
No row cap applies, so it rejects `batch_size`. Its `effective_options["batch_size"]` keeps the unused default of one.
`train_classifier_active` reports `proposal_rounds`: the rounds that passed the evaluation-budget check and drew their
first candidate pool, also a final round without a novel candidate (its retry pool belongs to that round), with or
without a retained history. With `retain_history`, it equals the history length. `completed_rounds` counts the rounds
that evaluated designs and refitted, so `proposal_rounds - completed_rounds` is 0 or 1. `candidate_pools` counts every
drawn pool, retry pools included.
DesignOptPy `train_bayesian_uncertainty` and `train_bayesian_workflow` use the same rule.
No callback receives a borrowed native array. Returned arrays are copied before native use.

```python
ResponseEvaluator: TypeAlias = Callable[[FloatArray], ArrayLike]

LearningAcquisition: TypeAlias = 'Callable[[Prediction, FloatArray], ArrayLike]'

LearningStrategy: TypeAlias = Literal['uncertainty', 'distance', 'limit', 'top-down', 'bayesian-uncertainty', 'custom']

LearningStopReason: TypeAlias = Literal['iterations-completed', 'evaluation-budget', 'no-novel-designs']

class LearningRunOptions(TypedDict, total=False):
    iterations: int
    initial_evaluations: int
    batch_size: int
    max_evaluations: int | None
    allow_repeated_evaluations: bool
    retain_history: bool
    retain_training_snapshots: bool

class PredictedRegion(TypedDict, total=False):
    output: int
    lower: float
    upper: float
    inside: bool
    allow_region_fallback: bool

class ActiveLearningOptions(LearningRunOptions, total=False):
    candidate_count: int
    retain_candidates: bool
    exploration_factor: float
    region: PredictedRegion | None
    limit_count: int
    starts_per_output: int
    optimizer: AcquisitionOptimizerOptions
    use_nonconverged_candidates: bool

class ClassifierActiveLearningOptions(LearningRunOptions, total=False):
    candidate_count: int
    retain_candidates: bool

class EffectiveLearningRunOptions(TypedDict):
    iterations: int
    initial_evaluations: int
    batch_size: int
    max_evaluations: int | None
    allow_repeated_evaluations: bool
    retain_history: bool
    retain_training_snapshots: bool

class EffectiveClassifierLearningOptions(EffectiveLearningRunOptions):
    candidate_count: int
    retain_candidates: bool

class LearningIteration(TypedDict):
    iteration: int
    selection: CandidateSelection
    evaluated_measures: FloatArray
    evaluated_rows: int
    model_fits: int
    training_samples_before_update: FloatArray | None
    training_measures_before_update: FloatArray | None
    elapsed_seconds: float

class ActiveLearningResult(TypedDict):
    model: Surrogate | CallbackSurrogate | None
    design_samples: FloatArray
    measures: FloatArray
    evaluation_ledger: FloatArray
    history: list[LearningIteration] | None
    evaluated_rows: int
    model_fits: int
    completed_rounds: int
    stop_reason: LearningStopReason
    effective_options: EffectiveLearningRunOptions
    elapsed_seconds: float
    proposal_rounds: int

class ClassifierLearningIteration(TypedDict):
    iteration: int
    evaluated_designs: FloatArray
    evaluated_measures: FloatArray
    evaluated_labels: BoolArray
    decision_before_update: FloatArray
    candidates: FloatArray | None
    candidate_decisions: FloatArray | None
    candidate_pools: int
    predictor_rows: int
    skipped_known_candidates: int
    evaluated_rows: int
    model_fits: int
    training_samples_before_update: FloatArray | None
    training_labels_before_update: BoolArray | None
    elapsed_seconds: float

class ClassifierActiveLearningResult(TypedDict):
    model: Classifier | None
    design_samples: FloatArray
    measures: FloatArray
    labels: BoolArray
    evaluation_ledger: FloatArray
    history: list[ClassifierLearningIteration] | None
    evaluated_rows: int
    model_fits: int
    completed_rounds: int
    proposal_rounds: int
    candidate_pools: int
    predictor_rows: int
    stop_reason: LearningStopReason
    effective_options: EffectiveClassifierLearningOptions
    elapsed_seconds: float
    predicate: ClassificationPredicate

def train_active(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator, bounds: DesignBox, *, initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, strategy: LearningStrategy='uncertainty', limits: ResponseLimits | None=None, options: ActiveLearningOptions | None=None, seed: int=0, acquisition: LearningAcquisition | None=None) -> ActiveLearningResult:
    ...

def train_classifier_active(classifier: Classifier, evaluate: ResponseEvaluator, bounds: DesignBox, limits: ResponseLimits, *, initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, options: ClassifierActiveLearningOptions | None=None, seed: int=0) -> ClassifierActiveLearningResult:
    ...
```

### Boundary-band refit

`select_boundary_band(deficits, *, band=0.1, minimum_count=20)` selects the training designs that lie near a
requirement limit, so that a second fit can use only them. `deficits` holds the finite requirement deficits of the
evaluated training designs, one row per design: shape `(n_samples,)` for one requirement, or
`(n_samples, n_requirements)` with at least one column. A deficit at or below zero satisfies its requirement; take
the deficits of the finite training rows from `measure_to_deficit`. The absolute deficit of a row is `|max_j d_ij|`,
the absolute value of its largest deficit. A row is selected when its absolute deficit is at most `band` (an inclusive
band; finite and positive). When fewer than `minimum_count` rows lie in the band (a positive integer), the selection
widens to the `min(minimum_count, n_samples)` rows of smallest absolute deficit. A stable order keeps equal values in
their row order, and the band rows are always among the selected rows. The result is a `BoundaryBandSelection`
dictionary: the requested `band` and `minimum_count`, `absolute_deficit` (one value per row, in `[0, inf)`),
`is_selected` (one Boolean per row), `design_count`, `largest_deficit` (the largest selected absolute deficit; None
without a selected row, which happens only for zero rows), and `is_widened`. Zero rows are valid: the mask is empty,
`design_count` is 0, and `is_widened` is True. Every check runs before any work, in the DesignOptPy order and with
its texts. `band` must be a Python or NumPy integer or float, not a Boolean (`TypeError("band must be a real
number")`), and positive and finite (`ValueError("band must be positive and finite")`). `minimum_count` must be a
Python or NumPy integer, not a Boolean or a float such as `2.0` (`TypeError("minimum_count must be a positive
integer; received float")`), and at least one (`ValueError("minimum_count must be a positive integer; received
0")`). The native count is a `usize`, so a count above `2**64 - 1` on 64-bit platforms raises `OverflowError`, where
DesignOptPy accepts every Python integer. `deficits` must have a real NumPy number type and rank one or two: a
Boolean, complex, text, or object array, or another rank, raises `ValueError("deficits must be a real array of shape
(n_samples,) or (n_samples, n_requirements)")`, so True and False are never read as deficits of one and zero. Zero
columns and NaN or infinite deficits raise `ValueError("deficits must have at least one requirement column")` and
`ValueError("deficits must be finite")`. A signed infinite deficit marks a rejected design or a design without an
active requirement, so it has no distance from a limit.

Theory: a predicted label depends only on the predicted boundaries, where the prediction crosses a limit. A
least-squares fit gives every design the same weight, also the designs far from every limit, so a model that cannot
follow the response everywhere trades boundary accuracy for small residuals far away. A refit on the selected designs
is a weighted least-squares fit with weight one inside the band and zero outside it, a *local fit*: it spends the shape
of the model on the region that decides the labels. With several requirements, a design is good exactly when its
largest deficit is at most zero, so the absolute largest deficit is the normalized distance from the predicted label
change of the worst-case requirement. The minimum count keeps the refit well determined: with too few designs a
least-squares fit can pass through every design, and its shape between them is arbitrary. A wide band admits far
designs again. Every step (absolute value, row maximum, stable sort, maximum) is exact in floating point, so the
outputs are exact functions of the inputs. DesignOptPy `designoptpy.surrogate.select_boundary_band` has the same rule,
keywords, and record fields; its record is a frozen record object, while this function returns a dictionary.

The two-stage recipe: run the first stage with `first = train_active(...)`; convert its training measures with
`deficits, _ = measure_to_deficit(first["measures"], lower_limit=..., upper_limit=...)`; call
`selection = select_boundary_band(deficits)`; then run the second stage with a fresh model of the same kind and
`initial_designs=first["design_samples"][selection["is_selected"]]` and
`initial_measures=first["measures"][selection["is_selected"]]`. The second run fits the fresh model to the selected
rows (resumed observations use no evaluation budget) and continues active learning from it.

```python
class BoundaryBandSelection(TypedDict):
    band: float
    minimum_count: int
    absolute_deficit: FloatArray
    is_selected: BoolArray
    design_count: int
    largest_deficit: float | None
    is_widened: bool

def select_boundary_band(deficits: ArrayLike, *, band: float=0.1, minimum_count: int=20) -> BoundaryBandSelection:
    ...
```

## Shared release-note fragment

- Expose native regression families, hierarchical stepwise terms, random-feature kernel loss, and explicit regression factories.
- Add custom Gaussian covariance/trend and nonlinear response/Jacobian callbacks with owned arrays and preserved Python exceptions.
- Add native acquisition scoring and bounded acquisition optimization with exact termination and work evidence.
- Add weighted regression metrics, held-out cross-validation, heterogeneous model selection, and native active response/classifier learning.
- Add finite-sample uncertainty validation and all six native regional random, two-ray, and optimal samplers.
- Add an explicit CallbackSurrogate factory adapter for native validation, selection, learning, and sampling consumers.
- Preserve unavailable uncertainty, missing model evidence, optional histories, native budgets, and prior successful fits.

These declarations describe supported source surfaces. Coherent runtime qualification remains separate.


## Finite-sample uncertainty validation

`threshold=None` means no checked error was observed. It is not a zero-error guarantee.
Uncertainty-score search samples candidate scores, then evaluates a budgeted subset across score ranks.
Unchecked evaluated scores remain NaN. Unchecked labels remain None.
Rank endpoints round half away from zero. Region-width validation precedes model work; results retain the sampling box.
Conversion and scoring options reuse the public native deficit policies.

```python
UncertaintyValidationStatus: TypeAlias = Literal['observed-errors', 'no-errors-observed']

class FrozenConversionPolicy(TypedDict):
    lower_limit: FloatArray | None
    upper_limit: FloatArray | None
    normalization_factor: FloatArray | None
    weight: FloatArray | None
    weight_lower_limit: FloatArray | None
    weight_upper_limit: FloatArray | None
    normalize_with_measure: bool

class UncertaintyThresholdResult(TypedDict):
    threshold: float | None
    predicted_measures: FloatArray
    evaluated_score: FloatArray
    predicted_score: FloatArray
    evaluated_label: BoolArray
    predicted_label: BoolArray
    is_misclassified: BoolArray
    status: UncertaintyValidationStatus
    tested_rows: int
    error_count: int
    tested_absolute_score_range: tuple[float, float]
    frozen_conversion_policy: FrozenConversionPolicy
    scoring_policy: DeficitScoringOptions

class UncertaintyScoreSearchOptions(TypedDict, total=False):
    candidate_count: int
    evaluation_budget: int | None
    evaluation_batch_size: int
    retain_history: bool
    measure_choice: Literal['performance', 'physical-feasibility']
    deficit_weight: ArrayLike | None

class UncertaintyValidationIteration(TypedDict):
    iteration: int
    checked_indices: list[int]
    evaluated_samples: FloatArray
    evaluated_measures: FloatArray
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    predicted_deficit: FloatArray
    predicted_score: FloatArray
    evaluated_score: FloatArray
    predicted_label: BoolArray
    evaluated_label: BoolArray

class UncertaintyScoreSearchResult(TypedDict):
    threshold: float | None
    status: UncertaintyValidationStatus
    candidate_designs: FloatArray
    predicted_measures: FloatArray
    predicted_score: FloatArray
    predicted_label: BoolArray
    evaluated_score: FloatArray
    evaluated_label: list[bool | None]
    tested_rows: int
    error_count: int
    tested_absolute_score_range: tuple[float, float]
    history: list[UncertaintyValidationIteration] | None
    frozen_conversion_policy: FrozenConversionPolicy
    sampling_box: DesignBox
    nearest_error_score: float | None
    checked_indices: list[int]
    score_strata: FloatArray
    scoring_policy: DeficitScoringOptions
    deficit_weight: FloatArray | None
    custom_score_good: bool
    custom_score_bad: bool
    candidate_count: int
    evaluation_budget: int | None
    evaluation_batch_size: int
    initial_rng_state: ChaChaGeneratorState | None

def validate_uncertainty_threshold(model: Surrogate | CallbackSurrogate, samples: ArrayLike, observed: ArrayLike, *, conversion: DeficitConversionOptions | None=None, scoring: DeficitScoringOptions | None=None) -> UncertaintyThresholdResult:
    ...

def find_uncertainty_score(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator | Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox | None, *, conversion: DeficitConversionOptions | None=None, scoring: DeficitScoringOptions | None=None, options: UncertaintyScoreSearchOptions | None=None, seed: int=0, sampler: UncertaintyCandidateSampler | None=None, score_good: VariantScoreCallback | None=None, score_bad: VariantScoreCallback | None=None) -> UncertaintyScoreSearchResult:
    ...
```

The uncertainty-score search sorts the candidate pool by increasing absolute predicted score and checks the one-based
ranks `round(linspace(1, n, m))`, with `m = min(n, evaluation_budget)` (all `n` without a budget); `checked_indices`
holds them zero-based. `threshold` and `nearest_error_score` are the largest and smallest absolute predicted scores of
an observed error. Each row of `score_strata` is the score range `[smallest, largest]` of the rank range that one check
represents: the ranks nearer to that check than to its neighbors, with a tie to the lower check. The strata partition the
pool, so they say which scores a check stands for; their unchecked candidates stay unverified.
Theory: evenly spaced ranks cover small and large absolute scores symmetrically, without an assumption that the error
changes monotonically with the score. The threshold is an empirical symmetric score band, not a calibrated probability.

`measure_choice` (default `"performance"`) selects the measure group that the search compares with the predictions;
the model must predict that group. `evaluate` returns either that group as a matrix or a `LearningEvaluation` with both
groups (the mapping form); the history then keeps both groups under `performance` and `physical_feasibility`, and the
metadata of the reply stays in Python. `deficit_weight` (None for equal weights, one positive value, or one per
requirement) changes the scores and the sort order, never the labels. `bounds=None` samples the relaxed bounding box of
the training designs labeled good (all training designs when none is good), so the result describes interpolation risk;
an explicit region beyond the training designs probes extrapolation risk. `sampler(bounds, count, seed)` replaces the
uniform candidate draws; the search checks the shape, finiteness, and containment of its rows before any prediction.
`score_good` and `score_bad` `(deficits, weights) -> scores` replace the built-in scores of satisfying and violating rows
(`custom_score_good` and `custom_score_bad` record that). Replay: `initial_rng_state` copies the generator after input
validation; the same seed, inputs, options, and deterministic callbacks repeat the search. Native seeds do not reproduce
NumPy samples, so a DesignOptPy run with the same seed draws other candidates.

## Native regional pool and two-ray sampling

Each standalone sampler selects zero or one design. `requested_count=0` requests no design.
The native request ledger excludes known designs before ranking when repeats are disabled.
All callbacks receive copied inputs. The start-selector result uses strict integer controls.
A selected finite design can remain useful without establishing optimizer convergence or regional membership.
Limit sampling uses an inclusive interval with missing sides unbounded.
Exploration with two supplied sides uses an inclusive interval.
One-sided random and two-ray exploration uses the strict exterior of the supplied limit.
Two-ray search probes both directions. It can miss narrow or earlier crossings.
An omitted `ray_count` uses `max(1, floor(default_candidate_count(d) / 85))` limit rays or the same rule with 84 for exploration.
A default call then predicts about as many rows as one default random pool. Pass a count for another budget.
Each distinct ray start row (the clamped start coordinates, equal bit for bit) is predicted once for both directions. `predictor_calls` and `predictor_rows` count that query once.
The shared start query is the first entry of the positive ray history; the negative history starts with its first probe.
Distance metrics use original design coordinates. Supplied variance and covariance stay fixed.
Random pool growth uses the observed regional box, clipped to the full design domain.

```python
RayStartSelector: TypeAlias = Callable[[int, int], Sequence[int]]

RayDirectionSampler: TypeAlias = Callable[[int, int], ArrayLike]

DesignBoxSampler: TypeAlias = 'Callable[[DesignBox, int], ArrayLike]'

class SamplingDistanceOptions(TypedDict, total=False):
    metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation', 'minkowski', 'seuclidean', 'mahalanobis']
    power: float
    variance: ArrayLike
    inverse_covariance: ArrayLike

class LineSearchSamplingOptions(TypedDict, total=False):
    vector_norm: float
    maximum_line_search_iterations: int
    first_search: Literal['bracketing', 'linear', 'none']
    step_tolerance: float | None
    sample_starts_with_replacement: bool
    direction_bounds: tuple[float, float]
    minimum_tolerance_cutoff: float
    maximum_tolerance_cutoff: float
    distance_metric: SamplingDistanceOptions
    retain_rays: bool
    retain_history: bool
    retain_candidates: bool

class RegionalPoolOptions(TypedDict, total=False):
    region_growth_rate: float
    minimum_tolerance_cutoff: float
    maximum_tolerance_cutoff: float
    distance_metric: SamplingDistanceOptions
    retain_candidates: bool

class SamplingTarget(TypedDict):
    output: int
    lower: float | None
    upper: float | None

class SamplingRayIteration(TypedDict):
    phase: Literal['Initial', 'Probe', 'Refinement']
    ray_indices: list[int]
    steps: FloatArray
    designs: FloatArray
    membership: BoolArray

class SamplingRayResult(TypedDict):
    initial_membership: BoolArray
    same_state_steps: FloatArray
    changed_state_steps: list[float | None]
    box_boundary_steps: FloatArray
    termination: list[Literal['NoSampledChange', 'RefinementLimit', 'StepTolerance', 'FloatingPointResolution']]
    history: list[SamplingRayIteration] | None

class TwoRaySamplingEvidence(TypedDict):
    starts: FloatArray
    directions: FloatArray
    positive: SamplingRayResult
    negative: SamplingRayResult
    chord_fractions: FloatArray | None

class LineSearchSamplingDiagnostics(TypedDict):
    predictor_calls: int
    predictor_rows: int
    proposed_candidates: int
    novel_candidates: int
    eligible_candidates: int
    selected_rows: int
    used_all_training_starts: bool
    boundary_cutoff: float | None
    used_closest_boundary_fallback: bool
    rays: TwoRaySamplingEvidence | None
    candidates: FloatArray | None
    predicted_measures: FloatArray | None
    candidate_margins: FloatArray | None
    candidate_membership: BoolArray | None
    elapsed_seconds: float

class LineSearchSamplingResult(TypedDict):
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    diagnostics: LineSearchSamplingDiagnostics

class EffectiveRegionalPoolOptions(TypedDict):
    region_growth_rate: float
    minimum_tolerance_cutoff: float
    maximum_tolerance_cutoff: float
    distance_metric: SamplingDistanceOptions
    retain_candidates: bool

class RegionalSamplingDiagnostics(TypedDict):
    target: SamplingTarget
    mode: Literal['Limit', 'Exploration']
    effective_options: EffectiveRegionalPoolOptions
    sampling_region: DesignBox
    proposed_candidates: int
    novel_candidates: int
    eligible_candidates: int
    selected_rows: int
    predictor_calls: int
    predictor_rows: int
    used_all_training_region: bool
    boundary_cutoff: float | None
    used_closest_boundary_fallback: bool
    proposals: FloatArray | None
    candidates: FloatArray | None
    predicted_measures: FloatArray | None
    candidate_margins: FloatArray | None
    candidate_membership: BoolArray | None
    elapsed_seconds: float

class RegionalSamplingResult(TypedDict):
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    diagnostics: RegionalSamplingDiagnostics

def sample_limit_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: LineSearchSamplingOptions | None=None, seed: int=0, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None) -> LineSearchSamplingResult:
    ...

def sample_exploration_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: LineSearchSamplingOptions | None=None, seed: int=0, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None) -> LineSearchSamplingResult:
    ...

def sample_limit_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: RegionalPoolOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None) -> RegionalSamplingResult:
    ...

def sample_exploration_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: RegionalPoolOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None) -> RegionalSamplingResult:
    ...
```


## Native optimal regional sampling

The default runs every native trial start. Reducing `trial_count` reduces search coverage and can change solution quality.
The native constrained coordinate pattern search differs from SciPy sequential least squares programming (SLSQP).
Each result retains every trial report, even when novelty filtering rejects its coordinates.
A refinement that repeats a known design or an earlier refinement of the same call falls back to its start when that start is neither known nor a repeat of an earlier start. The native algorithm recomputes its gain.
`combined_converged=None` and missing reported counts remain unknown.
`CandidateSelection.optimizer_result` remains None. The separate diagnostics preserve unknown custom optimizer evidence correctly.
Optimization uses closed constraints. Final classification rechecks strict one-sided regional membership.
A boundary-only endpoint can therefore require an explicit fallback.
Two absent exploration limits are rejected before optimizer work.

Sampler callbacks receive a copied DesignBox and requested count.
Acquisition callbacks receive an owned selected-output latent Prediction, copied ResponseLimits, and exploration factor.
A custom optimizer receives copied start coordinates, a copied DesignBox, and explicit native search controls.
It can return a report directly. It can also return a generator for safely scoped native queries.
The generator yields `{"kind": "acquisition" | "constraint", "samples": rows}`.
The binding sends an owned score vector back. A constraint query requires a constrained problem.
The generator returns its optimizer report. No native borrowed function escapes the synchronous native call.
The wrapper performs no numerical optimization in Python. The user supplies the optional collaborator.
Every numeric/bool field in custom reports and histories uses the shared strict scalar controls.

```python
class OptimalSamplingOptions(TypedDict, total=False):
    trial_count: int
    exploration_factor: float
    optimizer: AcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_candidates: bool

class EffectiveAcquisitionOptimizerOptions(TypedDict):
    maximum_iterations: int
    initial_step: float
    step_tolerance: float
    retain_history: bool

class EffectiveOptimalSamplingOptions(TypedDict):
    trial_count: int
    exploration_factor: float
    optimizer: EffectiveAcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_candidates: bool

class SamplingOptimizationIteration(TypedDict):
    iteration: int
    design: FloatArray
    acquisition: float
    constraint_residual: float | None
    relative_step: float

class SamplingOptimizationReport(TypedDict, total=False):
    design: Required[ArrayLike]
    objective: Required[float]
    converged: bool | None
    termination: str | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    history: list[SamplingOptimizationIteration] | None

class SamplingOptimizationTrial(TypedDict):
    design: FloatArray
    objective: float
    converged: bool | None
    termination: str | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    history: list[SamplingOptimizationIteration] | None

class SamplingOptimizationQuery(TypedDict):
    kind: Literal['acquisition', 'constraint']
    samples: ArrayLike

SamplingAcquisition: TypeAlias = 'Callable[[Prediction, ResponseLimits, float], ArrayLike]'

SamplingOptimizer: TypeAlias = 'Callable[[FloatArray, DesignBox, EffectiveAcquisitionOptimizerOptions], SamplingOptimizationReport | Generator[SamplingOptimizationQuery, FloatArray, SamplingOptimizationReport]]'

class OptimalSamplingDiagnostics(TypedDict):
    target: SamplingTarget
    mode: Literal['Limit', 'Exploration']
    effective_options: EffectiveOptimalSamplingOptions
    predictor_calls: int
    predictor_rows: int
    acquisition_calls: int
    constraint_calls: int
    optimizer_calls: int
    trial_results: list[SamplingOptimizationTrial]
    combined_converged: bool | None
    reported_optimizer_rows: int | None
    reported_optimizer_iterations: int | None
    used_start_fallback: BoolArray
    novel_candidates: int
    regional_candidates: int
    selected_rows: int
    starts: FloatArray | None
    candidates: FloatArray | None
    candidate_acquisition: FloatArray | None
    candidate_membership: BoolArray | None
    elapsed_seconds: float

class OptimalSamplingResult(TypedDict):
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    diagnostics: OptimalSamplingDiagnostics

def sample_limit_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: OptimalSamplingOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> OptimalSamplingResult:
    ...

def sample_exploration_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: OptimalSamplingOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> OptimalSamplingResult:
    ...
```

`Required` comes from `typing`. `Generator` comes from `collections.abc`.
All new standalone samplers keep their separate native diagnostic result records.
Active-learning options reject keys that belong to a different selected strategy.


## Explicit Python fit/predict callback adapter

`CallbackSurrogate` is separate from the named native numerical families.
Each native fit invokes its factory. The result must differ from every live accepted or in-flight model of that template.
The adapter filters paired rows natively, then sends owned designs, responses, and optional weights to Python.
It commits the new model only after Python fitting succeeds. A failed fit preserves the prior accepted native data and model.
A shared weak identity ledger covers native clones of one template, including sibling validation folds.
The adapter reserves the returned model before inspecting its prediction attribute or invoking a fit/provider.
Success commits that same reservation. Failure releases it without changing the accepted fit.
A released, unretained model can be reused. Its provider must correctly replace or reset its state.
Dead claims are pruned without retaining Python models. Identity comparisons never invoke Python equality.
No ledger borrow spans factory, attribute, fit, or provider execution.
Independent adapters do not share a global ledger, even when their Python factories or external model aliases are shared.
Cross-validation and learning invoke the factory for every independent fit.
Claims do not prevent or roll back arbitrary factory, provider, or external alias side effects.
Prediction callbacks receive owned query designs. They must return a native `Prediction` with aligned query rows and fitted output width.
The returned prediction's arrays are copied again before native use. Missing uncertainty retains None.
The callback receives `latent=True` for native latent requests. Its returned uncertainty kind stays unchanged and truthful.
The optional predictor count is explicit caller evidence. The adapter does not infer degrees of freedom from arbitrary Python state.
Factory, fit, and predict exceptions retain their original Python instance and traceback.
No Python callback adapter is added to a numerical crate. Python model methods run only at this explicit binding boundary.
The optional `generalized_fit` provider applies an intact quadratic matrix through the additive validation routes only.
It must validate positive semidefiniteness and nonzero weights, apply `r^T W r` directly, and return `None` after fitting.
Omitting this provider rejects quadratic fitting before the Python model factory runs.
See [Independent validation weights](VALIDATION_WEIGHT_INTERFACES.md) for copied-array, filtering, and result contracts.

```python
class SurrogateCallback(Protocol):

    def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None=None) -> None:
        ...

    def predict(self, samples: FloatArray, *, latent: bool=False) -> Prediction:
        ...

SurrogateCallbackFactory: TypeAlias = Callable[[], SurrogateCallback]

SurrogateTemplate: TypeAlias = 'Surrogate | CallbackSurrogate'

CallbackModelT = TypeVar("CallbackModelT", bound="SurrogateCallback")
GeneralizedSurrogateFit: TypeAlias = Callable[[CallbackModelT, FloatArray, FloatArray, FloatArray], None]

class CallbackSurrogate:

    def __new__(cls, factory: Callable[[], CallbackModelT], *, n_predictors: int | None=None, generalized_fit: GeneralizedSurrogateFit[CallbackModelT] | None=None) -> CallbackSurrogate:
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        ...

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: list[int] | None=None, uncertainty: bool=True) -> Prediction:
        ...

    @property
    def training_data(self) -> TrainingData | None:
        ...

    @property
    def n_predictors(self) -> int | None:
        ...
```

`Protocol` comes from `typing`. Put callback-only imports under TYPE_CHECKING as appropriate.
Use string forward references for runtime `Callable` aliases containing extension classes.
All completed surrogate consumers now accept `Surrogate | CallbackSurrogate`:
`cross_validate`, named `select_model` candidates, `train_active`, both uncertainty-validation functions, and all six regional samplers.
Cross-validation fold/all-data models and response-learning models retain their matching concrete Python class.
`select_model` retains the existing heterogeneous `SelectedSurrogate` result class, including callback exception state.
There is no `callback` SurrogateKind. The adapter uses an explicit class beside named native families.

Shared release-note addition: protect callback models across template clones and reserve candidates before Python fitting work.
Reject accepted or in-flight underlying estimator reuse before its second provider call.
Keep failed and released identities reusable without a strong ownership ledger or a global registry.

## Native numerical execution

Regularized radial kernel ridge can use checked Cholesky fitting and guarded matrix prediction products.
Linear kernels and polynomial kernels with a nonnegative coefficient can also use checked Cholesky fitting.
The sigmoid kernel always uses the SVD. Cholesky and SVD coefficients differ by rounding.
Radial-basis models with a Gaussian or inverse multiquadric basis and no tail also try checked Cholesky fitting.
Their rank decision and errors stay those of the SVD. Systems with a polynomial tail always use the SVD.
Numerical-rank checks and solve residuals control admission. Uncertain cases retain the original SVD or kernel route.
Ordinary radial fitting bounds its rounded matrix against the ideal positive-semidefinite Gaussian kernel.
The original-system rank and residual budgets remain required. Uncertain fits use the original stable system.
This guarded route assumes ordinary-library relative errors within eight machine epsilons in its bounded domain.
Built-in Gaussian fitting reuses symmetric stable kernel work and its existing coefficient solve.
Guarded numerical routes retain the selected optimizer controls and success-only fit commitment.
The shared radial-basis kernel sums squared coordinate differences directly when every square is a normal float.
Subnormal or huge differences keep the stable `hypot` distance.
Gaussian prediction conditions each query row alone with one forward substitution, so a row gets the same bits alone or in a batch.
These routes permit validated floating-point rounding differences. They preserve model options, objectives, and explicit error signals.

## Gaussian candidate callbacks, per-output starts, top-down presets, training weights, and SVM search validation

```python
class GaussianProcessOptions(TypedDict, total=False):
    kernel_candidates: Sequence[GaussianKernel | GaussianCovariance] | None
    basis_candidates: Sequence[GaussianBasis | GaussianTrend] | None
    ...

class NonlinearOptions(TypedDict, total=False):
    initial_parameters: Sequence[float] | Sequence[Sequence[float]]
    ...

TopDownModelType: TypeAlias = Literal['gaussian', 'point-prediction']
TrainingWeightFunction: TypeAlias = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]

class LearningWorkflowStrategyOptions(TypedDict, total=False):
    model_type: TopDownModelType
    ...

class LearningWorkflowCallbacks(TypedDict, total=False):
    training_weight_function: TrainingWeightFunction | None
    ...

class SvmKFoldValidation(TypedDict, total=False):
    method: Literal['k-fold']
    fold_count: int
    repartition: bool

class SvmHoldoutValidation(TypedDict):
    method: Literal['holdout']
    fraction: float
    repartition: NotRequired[bool]

class SvmPartitionValidation(TypedDict):
    method: Literal['partition']
    folds: Sequence[int]

SvmSearchValidation: TypeAlias = SvmKFoldValidation | SvmHoldoutValidation | SvmPartitionValidation

class SvmClassifierOptions(TypedDict, total=False):
    search_validation: SvmSearchValidation
    ...
```

Gaussian candidate callbacks. `kernel_candidates` and `basis_candidates` of the gaussian-process options may mix
built-in names with Python callables of the `covariance` and `trend` forms. Callable entry `k` gets the name
`python_covariance_<k>` or `python_trend_<k>` (its list position), which the family scores, the diagnostics, and the
provenance report. Each output scores every kernel and basis pair by its held-out loss and keeps the first pair with the
lowest loss, also a callable one; the fit, the prediction, and the diagnostics of each output then use its winner.
A callable candidate keeps the family search on the calling thread, and recovery after a numerical failure uses the
built-in fallback kernel and basis. A fixed `covariance` or `trend` together with a callable list of its axis raises
`ValueError`, because each replaces the other.

Per-output starts. `initial_parameters` of the nonlinear options accepts a list of start vectors, one per output in
output order. Each output column is fitted alone with the same response formula; a formula with several local minima can
need a different start for each output, so that each output starts in the basin of its own solution. The vector count
must equal the output count of each fit. A flat list stays one start for every output, and an empty list keeps the
automatic start.

Top-down presets. `strategy_options={"model_type": "gaussian"}` or `"point-prediction"` (scheduled top-down only)
installs the matching default regional selector on each selector slot without a supplied `limit_selector` or
`exploration_selector`, in `train_learning_workflow` and `train_mapping_workflow`. `"gaussian"` uses multistart optimal
acquisition (10 starts; exploration factor 0.5 for limits, pure uncertainty for exploration); `"point-prediction"` uses a
random regional pool with maximin selection, whose size is `candidate_count` (None: the dimension rule of
`default_candidate_count`). An installed preset owns its sampler settings, so `exploration_factor` and
`retain_candidates` do not apply to its slot. The schedule does not change. The caller still supplies the model: the
matching default models are `Surrogate("gaussian-process")` and `Surrogate("neural-network", options={"connections":
"cascade-forward", "l2_regularization": 0.0, "maximum_iterations": 500})`. Theory: optimal acquisition weights the
predictive deviation, so it needs a model that predicts one; a neural network predicts only a mean, so its pool samplers
read only predicted means. A preset is a starting choice. It does not certify the accuracy of the trained model.

Training weights. `callbacks={"training_weight_function": w}` of `train_learning_workflow` and
`train_mapping_workflow` (scheduled top-down, with `limits`) recomputes the observation weights before every fit:
`w(measures, lower_limits, upper_limits)` returns one
weight per fit row. Initial and replacement fits pass their rows; an append stage refits all retained rows followed by the
new batch. The weight of a row with a nonfinite response (a rejected design) becomes zero. The model must support sample
weights: a native family reports its capability, and a Python callback model always does, because its `fit` receives the
filtered weights as `weights` and must apply them. An unweighted model raises `ValueError` before any physical evaluation.
`w` and `fitter` both set observation weights, so supplying both raises `ValueError`. Theory: a good or bad label depends
only on where the predicted response crosses a limit; weights that are large near a limit make the rows near the limit
dominate the fit (a local weighted least-squares fit). Limits: weights cannot repair a model that is too simple near the
limits, and a narrow weight profile leaves fewer effective rows, which can make the fit rank deficient.

SVM search validation. `search_validation` of the SVM classifier options chooses how the hyperparameter search scores
each trial: `{"method": "k-fold", "fold_count": 5, "repartition": False}` (the default; stratified folds),
`{"method": "holdout", "fraction": f}` (stratified holdout, the cheapest: at most `trials + 1` fits, but each score rests
on fewer rows), or `{"method": "partition", "folds": [...]}` (one zero-based fold per training row; no random draw).
`repartition=True` draws a new partition for every trial, which averages out partition luck but needs about twice as many
trials for a reliable choice. Keys of another method raise `ValueError`. A supplied partition fits one training set, so the
native SVM active-learning trainer rejects it before any evaluation.
