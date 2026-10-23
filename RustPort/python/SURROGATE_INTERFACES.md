# Native surrogate Python interfaces

This fragment defines the completed binding contracts for coordinator integration.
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
It makes up to three attempts and accepts the first nonempty novel batch, including a partial batch.
An optional initial region must be a closed subset of the proposal box.
`designs` evaluates supplied in-box designs. `observations` fits supplied finite historical designs and responses.
`model` reuses the fitted model and its retained data with zero initialization fits or evaluations.
Historical rows may lie outside narrowed proposal bounds. New evaluations stay inside the inclusive box.
Initialization rejects extra arrays or regions that its selected route cannot use.

Fresh fits clone the model template and replace its fit using all retained rows.
Append updates preserve the model's native update behavior and receive only the new batch.
Configured batching applies `run.batch_size`; all-proposal batching evaluates every novel proposal within the physical budget.
The native default profile uses fresh fits, configured batching, and metrics-only snapshots.
The `top_down` profile uses append updates, all proposals, and retained empty requested rounds.
Call `learning_workflow_defaults(profile="top_down")` and pass the resulting dictionary to select this profile explicitly.

Snapshots describe the fitted model before each selected round's physical evaluation and update.
Parameters use copied numeric arrays. Checkpoints and full-model snapshots require an independent fitted model from a callback.
Snapshot providers own the copying policy for mutable Python models and captured callback state.
The binding does not infer a complete checkpoint from training arrays.
Full-model mode requires cadence one and final retention. Other modes support positive cadence and optional final retention.
`final_checkpoint` retains the latest selected pre-update checkpoint record.
Disabled history and unavailable checkpoint evidence remain `None`.
Selected acquisition scores are a list of optional numbers; missing scores remain `None`.
Prediction counts measure actual request-model calls and rows, separately from physical evaluations and fit calls.

Uncertainty and distance strategies preserve their existing native candidate rules.
Scheduled top-down learning issues per-output combined limits, upper-first split limits, and interval/exterior exploration requests.
Its default split cadence is three. Exploration is disabled by default. Each default request draws 1000 candidates.
Every request sees the same pre-round model and ledger. Joint novelty and budget filtering happen in the native workflow.
Default limit acquisition requires predictive uncertainty.
Mean-only exploration uses native domain-scaled nearest-training distance.
The numeric acquisition state is copied into each retained round. Its optional updater receives a copied state and one-based iteration.
Updates run before iterations two onward, after budget checks, including iterations without scheduled requests.
Skipped schedules produce no round records. Empty requested rounds can be retained independently.

The initial sampler receives a copied two-row box matrix and requested count.
It returns exactly that count of finite in-box rows. Native novelty filtering can leave a partial batch.
Native novelty retries remain active.
The fitter receives a transactional model copy, copied designs/responses, and an explicit initial/replace/append stage.
It calls native or callback model methods, leaves a fitted model, and returns `None`.
Successful fitting commits that model. A failed callback leaves the previous native model state intact.
Trace callbacks receive copied completed-round records and return `None`.
Original factory, fit, prediction, sampler, snapshot, state-updater, and trace exceptions retain Python identity and traceback.
Completed physical work and external callback side effects cannot be rolled back.
No collaborator requires `Send` or `Sync`.

These declarations use existing `LearningRunOptions`, `EffectiveLearningRunOptions`, `PredictedRegion`, and sampler diagnostic contracts.

```python
class LearningSnapshotOptions(TypedDict, total=False):
    """Select independent pre-update state retention and a positive one-based cadence."""
    mode: Literal["metrics_only", "parameters", "checkpoints", "full_models"]
    cadence: int
    retain_final: bool

class EffectiveLearningSnapshotOptions(TypedDict):
    """Complete native snapshot policy after defaults."""
    mode: Literal["metrics_only", "parameters", "checkpoints", "full_models"]
    cadence: int
    retain_final: bool

class LearningWorkflowOptions(TypedDict, total=False):
    """Independent scientific budgets, model lifecycle, proposal batching, and snapshots."""
    run: LearningRunOptions
    fit_policy: Literal["fresh_fit", "append_update"]
    batch_policy: Literal["configured_batch", "all_proposals"]
    snapshot: LearningSnapshotOptions
    retain_empty_rounds: bool

class EffectiveLearningWorkflowOptions(TypedDict):
    """Complete native lifecycle controls after default resolution."""
    run: EffectiveLearningRunOptions
    fit_policy: Literal["fresh_fit", "append_update"]
    batch_policy: Literal["configured_batch", "all_proposals"]
    snapshot: EffectiveLearningSnapshotOptions
    retain_empty_rounds: bool

class LearningWorkflowStrategyOptions(TypedDict, total=False):
    """Native uncertainty/distance pools or scheduled top-down controls; unrelated keys are rejected."""
    candidate_count: int
    retain_candidates: bool
    region: PredictedRegion | None
    individual_limit_cadence: Literal["disabled", "combined_only"] | int
    exploration_cadence: int | None
    exploration_factor: float
    acquisition_state: ArrayLike | None

class LearningFitStage(TypedDict):
    """Native fit operation and one-based active iteration; initialization iteration is None."""
    operation: Literal["initial", "replace", "append"]
    iteration: int | None

class LearningPredictionWork(TypedDict):
    """Actual request prediction calls and evaluated rows."""
    calls: int
    rows: int

class LearningSamplingEvidence(TypedDict):
    """Complete optional native sampler evidence identified by its generating method."""
    kind: Literal["two_ray", "regional_pool", "optimal"]
    diagnostics: LineSearchSamplingDiagnostics | RegionalSamplingDiagnostics | OptimalSamplingDiagnostics

class LearningWorkflowSelection(TypedDict):
    """One pre-round native request result with optional aligned membership and sampler evidence."""
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    evidence: LearningSamplingEvidence | None

class LearningWorkflowSnapshot(TypedDict):
    """Independent parameters or fitted model; the unused payload is None."""
    kind: Literal["parameters", "model"]
    parameters: FloatArray | None
    model: Surrogate | CallbackSurrogate | None

class LearningWorkflowIteration(TypedDict):
    """One completed requested round with copied pre-update state and cumulative scientific counts."""
    iteration: int
    selections: list[LearningWorkflowSelection]
    designs: FloatArray
    measures: FloatArray
    acquisition: list[float | None]
    acquisition_state: FloatArray | None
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
    """Final live model, observations, optional pre-update records, and actual native scientific work."""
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
    """Synchronous owned-array collaborators; snapshot providers must return independent state."""
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[LearningWorkflowIteration], None] | None
    acquisition_updater: Callable[[FloatArray | None, int], ArrayLike | None] | None

def learning_workflow_defaults(
    profile: Literal["default", "top_down"] = "default",
) -> EffectiveLearningWorkflowOptions: ...
def train_learning_workflow(
    model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *,
    initialization: Literal["sample", "designs", "observations", "model"] = "sample",
    initial_designs: ArrayLike | None = None, initial_measures: ArrayLike | None = None,
    initial_region: DesignBox | None = None,
    strategy: Literal["uncertainty", "distance", "scheduled_top_down"] = "uncertainty",
    limits: ResponseLimits | None = None,
    options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None = None,
    strategy_options: LearningWorkflowStrategyOptions | None = None,
    callbacks: LearningWorkflowCallbacks | None = None,
    limit_selector: ScheduledSelector | None = None, exploration_selector: ScheduledSelector | None = None,
    seed: int = 0,
) -> LearningWorkflowResult: ...
```

Shared release-note addition: expose native learning initialization, fit and batch policies, pre-update snapshots, fallible trace hooks,
and per-output scheduled top-down requests. Preserve missing scores, actual prediction counts, original callback errors, and copied arrays.

## Surrogate family additions

### Scheduled regional selector replacements

The complete `scheduled_selectors` module exposes `ScheduledSelector` configurations for native random pools,
two-ray line search, and optimal acquisition selection.
Use `limit_selector` or `exploration_selector` on `train_learning_workflow` and `train_mapping_workflow`.
These optional replacements require `strategy="scheduled_top_down"`.
Omitting them preserves the existing native default selector.
Both selectors receive the same original pre-round counted native request, target, and scientific ledger.
The native scheduler preserves combined/split/exterior request order and joint novelty handling.

Random configurations retain native regional growth, distance ranking, and tolerance-cutoff fallbacks.
They use 1000 candidates unless supplied.
Two-ray configurations require an explicit ray count and preserve the native bracketing default.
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
    """Owned native regional selector configuration; callback state stays on its creating thread."""
    def __init__(
        self, method: Literal["random", "line_search", "optimal"] = "random", *,
        candidate_count: int | None = None, ray_count: int | None = None,
        options: RegionalPoolOptions | LineSearchSamplingOptions | OptimalSamplingOptions | None = None,
        sampler: DesignBoxSampler | None = None,
        start_selector: RayStartSelector | None = None, direction_sampler: RayDirectionSampler | None = None,
        acquisition: SamplingAcquisition | None = None, optimizer: SamplingOptimizer | None = None,
    ) -> None: ...
    @property
    def method(self) -> Literal["random", "line_search", "optimal"]: ...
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
Cross-validation `sample_weights` weight diagnostics by default.
Set `fit_with_sample_weights=True` to also send aligned training weights to estimator fit adapters.
This independent opt-in applies to `cross_validate` options and model-selection `options.validation`.
With the flag disabled, fit adapters receive `None`, even when scoring uses supplied weights.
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
EstimatorPredictionAdapter: TypeAlias = Callable[[EstimatorT, FloatArray, bool], Prediction]
EstimatorGeneralizedFitAdapter: TypeAlias = Callable[[EstimatorT, FloatArray, FloatArray, FloatArray], None]

def estimator_surrogate(
    factory: EstimatorFactory[EstimatorT], *, fit: EstimatorFitAdapter[EstimatorT],
    predict: EstimatorPredictionAdapter[EstimatorT], n_predictors: int | None = None,
    generalized_fit: EstimatorGeneralizedFitAdapter[EstimatorT] | None = None,
) -> CallbackSurrogate: ...
```

`EstimatorT` is an unconstrained `TypeVar`, so typed estimator-specific adapters retain their own concrete model type.
Shared release-note addition: expose explicit arbitrary Python estimator adapters for native validation,
selection, and learning, with copied numerical arrays, fresh-fit ownership checks, and original Python exceptions.

### Classifier physical learning lifecycle

The complete `classifier_learning` module exposes `WorkflowClassifier` and `train_classifier_workflow`.
`WorkflowClassifier` retains a native classifier beside its accepted finite designs and exact Boolean labels.
Its one-column numerical targets contain exact zero and one for shared lifecycle orchestration.
Its `Prediction` means contain signed classifier decisions. Standard deviation stays `None`.
Use `.classify` for native labels and optional family probabilities. Signed margins are not error probabilities.
The `.classifier` getter returns a copied concrete classifier with its own fit diagnostics.

Construct an unfitted retained-label adapter from a `Classifier` configuration.
Use `WorkflowClassifier.from_fitted` with actual Boolean labels to resume an existing classifier without refitting.
Historical designs may lie outside narrowed proposal bounds. The caller owns their consistency with the fitted classifier.
Fitter callbacks receive the explicit retained-label adapter and exact zero/one target matrix.
They call `.fit` or `.update`, leave a fitted state, and return `None`.
Full-model providers return an independently fitted `WorkflowClassifier`, including its labels and native classifier state.

The native workflow classifies the selected complete physical channel against inclusive response limits.
Signed-infinite physical responses remain in the mapping result. Only finite Boolean-label targets enter fitting.
The native support-vector family can begin with one observed label and later fit both classes.
Boundary selection uses the smallest absolute signed margin among novel candidates.
Its source default draws 1000 candidates and retries once at tenfold size only when the first pool has no novel row.
All requested-count samplers return exactly the requested finite in-box rows.
Retained diagnostics count actual proposal pools, proposed/novel rows, and classifier queries.
All shared initialization, fit/batch policy, snapshots, enriched/base traces, and physical-channel history contracts apply.
No generic model `Clone`, `Send`, or `Sync` restriction is added. The binding copies concrete native classifier state explicitly.

```python
class WorkflowClassifier:
    """Native classifier plus exact retained labels; decision predictions have no standard deviation."""
    def __init__(self, classifier: Classifier) -> None: ...
    @staticmethod
    def from_fitted(classifier: Classifier, samples: ArrayLike, labels: ArrayLike) -> WorkflowClassifier: ...
    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None = None) -> None: ...
    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None = None) -> None: ...
    def predict(self, samples: ArrayLike) -> Prediction: ...
    def classify(self, samples: ArrayLike) -> ClassificationPrediction: ...
    @property
    def classifier(self) -> Classifier: ...
    @property
    def labels(self) -> BoolArray | None: ...
    @property
    def training_data(self) -> TrainingData | None: ...

class ClassifierBoundaryOptions(TypedDict, total=False):
    """Native novel candidate pools and one retry, with source defaults 1000 and tenfold."""
    candidate_count: int
    duplicate_retry_multiplier: int
    retain_candidates: bool

class ClassifierBoundaryDiagnostics(TypedDict):
    """Actual native pool and prediction work with optional signed-margin evidence."""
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

class ClassifierWorkflowSnapshot(TypedDict):
    """Independent parameters or a complete retained-label classifier checkpoint."""
    kind: Literal["parameters", "model"]
    parameters: FloatArray | None
    model: WorkflowClassifier | None

class ClassifierWorkflowIteration(TypedDict):
    """One native requested round; measures contain exact zero/one labels."""
    iteration: int
    selections: list[LearningWorkflowSelection]
    designs: FloatArray
    measures: FloatArray
    acquisition: list[float | None]
    acquisition_state: ClassifierBoundaryDiagnostics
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
    """Final live classifier, exact label observations, native history, and scientific counts."""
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
    """Classifier round plus its optional complete physical evaluation."""
    round: ClassifierWorkflowIteration
    evaluation: LearningEvaluation[MetadataT] | None

class ClassifierMappingLearningResult(TypedDict, Generic[MetadataT]):
    """Native classifier learning plus complete optional physical channel history."""
    learning: ClassifierWorkflowResult
    initial_evaluation: LearningEvaluation[MetadataT] | None
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    evaluation_history: list[MappingLearningEvaluationRecord[MetadataT]] | None
    final_checkpoint_evaluation: MappingLearningEvaluationRecord[MetadataT] | None

class ClassifierWorkflowCallbacks(TypedDict, total=False):
    """Copied retained-label classifier lifecycle collaborators and independent checkpoint providers."""
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[WorkflowClassifier, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[WorkflowClassifier], ArrayLike] | None
    model_snapshotter: Callable[[WorkflowClassifier], WorkflowClassifier] | None
    trace_sink: Callable[[ClassifierWorkflowIteration], None] | None

def train_classifier_workflow(
    model: Classifier | WorkflowClassifier, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, limits: ResponseLimits, *,
    response: Literal["performance", "physical_feasibility"] = "performance",
    initialization: Literal["sample", "designs", "observations", "model"] = "sample",
    initial_designs: ArrayLike | None = None, initial_evaluation: LearningEvaluation[MetadataT] | None = None,
    initial_region: DesignBox | None = None,
    options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None = None,
    strategy_options: ClassifierBoundaryOptions | None = None,
    callbacks: ClassifierWorkflowCallbacks | None = None, sampler: DesignBoxSampler | None = None,
    trace: Callable[[ClassifierMappingLearningEvent[MetadataT]], None] | None = None, seed: int = 0,
) -> ClassifierMappingLearningResult[MetadataT]: ...
```

Shared release-note addition: expose native classifier physical learning with retained Boolean labels,
one-class bootstrap, complete lifecycle snapshots/traces, native tenfold duplicate retry, and signed-margin diagnostics.

### Mapping-aware physical learning

The complete `mapping_learning` module exposes `LearningEvaluation[MetadataT]` and `train_mapping_workflow`.
It runs the native mapping-aware lifecycle with ordinary or scheduled top-down strategies.
The evaluator returns explicit optional performance and physical-feasibility channels, plus opaque metadata.
Physical channels accept signed infinity and reject NaN. Each present group must match the evaluated row count.
`None` means unavailable. A present zero-column matrix stays present.
The selected regression response must be finite and have positive width.
Select a named channel or supply an explicit selector receiving a copied `LearningEvaluation`.
The native runner checks selected target dimensions, finiteness, and stable width.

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
An explicit numeric `acquisition_updater` supports scheduled top-down state updates.
Factory, fit, prediction, selector, sampler, snapshot, updater, and trace exceptions preserve their Python identity and traceback.

```python
class LearningEvaluation(Generic[MetadataT]):
    """Owned optional physical channels and opaque metadata; signed infinity is accepted, NaN is rejected."""
    def __init__(self, performance: ArrayLike | None = None, physical_feasibility: ArrayLike | None = None, metadata: MetadataT | None = None) -> None: ...
    @staticmethod
    def from_response(response: MappingResponse, metadata: MetadataT | None = None) -> LearningEvaluation[MetadataT]: ...
    @property
    def performance(self) -> FloatArray | None: ...
    @property
    def physical_feasibility(self) -> FloatArray | None: ...
    @property
    def metadata(self) -> MetadataT | None: ...

class MappingLearningEvaluationRecord(TypedDict, Generic[MetadataT]):
    """Optional physical evaluation aligned to one requested round."""
    iteration: int
    evaluation: LearningEvaluation[MetadataT] | None

class MappingLearningEvent(TypedDict, Generic[MetadataT]):
    """Copied native round and its complete physical evaluation, before base trace delivery."""
    round: LearningWorkflowIteration
    evaluation: LearningEvaluation[MetadataT] | None

class MappingLearningResult(TypedDict, Generic[MetadataT]):
    """Finite selected-response learning plus complete optional physical channels and metadata history."""
    learning: LearningWorkflowResult
    initial_evaluation: LearningEvaluation[MetadataT] | None
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    evaluation_history: list[MappingLearningEvaluationRecord[MetadataT]] | None
    final_checkpoint_evaluation: MappingLearningEvaluationRecord[MetadataT] | None

class MappingLearningCallbacks(TypedDict, total=False):
    """Shared model lifecycle callbacks; enriched traces and scheduled updaters have separate named arguments."""
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[LearningWorkflowIteration], None] | None

def train_mapping_workflow(
    model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, *,
    response: Literal["performance", "physical_feasibility"] = "performance",
    selector: Callable[[LearningEvaluation[MetadataT]], ArrayLike] | None = None,
    initialization: Literal["sample", "designs", "observations", "model"] = "sample",
    initial_designs: ArrayLike | None = None, initial_evaluation: LearningEvaluation[MetadataT] | None = None,
    initial_region: DesignBox | None = None,
    strategy: Literal["uncertainty", "distance", "scheduled_top_down"] = "uncertainty",
    limits: ResponseLimits | None = None,
    options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None = None,
    strategy_options: LearningWorkflowStrategyOptions | None = None,
    callbacks: MappingLearningCallbacks | None = None,
    limit_selector: ScheduledSelector | None = None, exploration_selector: ScheduledSelector | None = None,
    trace: Callable[[MappingLearningEvent[MetadataT]], None] | None = None,
    acquisition_updater: Callable[[FloatArray | None, int], ArrayLike | None] | None = None,
    seed: int = 0,
) -> MappingLearningResult[MetadataT]: ...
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
    """Per-output starts and native bounded optimizer controls, separate from physical budgets."""
    starts_per_output: int
    optimizer: AcquisitionOptimizerOptions
    nonconvergence: Literal["use_candidate", "error"]
    retain_diagnostics: bool

class EffectiveBayesianWorkflowOptions(TypedDict):
    """Resolved native Bayesian strategy controls."""
    starts_per_output: int
    optimizer: EffectiveAcquisitionOptimizerOptions
    nonconvergence: Literal["use_candidate", "error"]
    retain_diagnostics: bool

class BayesianOptimizationReport(TypedDict, total=False):
    """One refined row per start; optional values describe reported evidence only."""
    designs: Required[ArrayLike]
    objective: ArrayLike | None
    converged: bool | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    trials: list[SamplingOptimizationReport] | None

class BayesianOptimizationBatch(TypedDict):
    """Owned native optimizer report; objective values are negative acquisition values."""
    designs: FloatArray
    objective: FloatArray | None
    converged: bool | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    trials: list[SamplingOptimizationTrial] | None

class BayesianOutputSelection(TypedDict):
    """Recomputed per-output selection, optional retained arrays, and actual collaborator calls."""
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
    """One native requested round with per-output Bayesian state and pre-update snapshots."""
    iteration: int
    selections: list[LearningWorkflowSelection]
    designs: FloatArray
    measures: FloatArray
    acquisition: list[float | None]
    acquisition_state: list[BayesianOutputSelection]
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
    """Native final model, accepted observations, Bayesian rounds, and actual scientific work."""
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
    """Copied lifecycle collaborators; complete model snapshots require an independent fitted model."""
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[BayesianWorkflowIteration], None] | None

BayesianBatchOptimizer: TypeAlias = Callable[
    [FloatArray, DesignBox, EffectiveAcquisitionOptimizerOptions],
    BayesianOptimizationReport | Generator[ArrayLike, FloatArray, BayesianOptimizationReport],
]

def grown_initial_sampling_region(bounds: DesignBox, initial_region: DesignBox | None = None, growth: float = 0.1) -> DesignBox: ...

def train_bayesian_workflow(
    model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *,
    initialization: Literal["sample", "designs", "observations", "model"] = "sample",
    initial_designs: ArrayLike | None = None, initial_measures: ArrayLike | None = None,
    initial_region: DesignBox | None = None, initial_region_growth: float | None = None,
    options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None = None,
    strategy_options: BayesianWorkflowOptions | None = None,
    callbacks: BayesianWorkflowCallbacks | None = None,
    sampler: DesignBoxSampler | None = None, optimizer: BayesianBatchOptimizer | None = None, seed: int = 0,
) -> BayesianWorkflowResult: ...
```

Shared release-note addition: expose per-output Bayesian learning with native ten-start search, replaceable full-batch optimizers,
grown initialization regions, all lifecycle hooks, and separate actual and reported work.

### Safe custom Gaussian covariance optimizers

The complete new `gaussian_optimizer` binding module exposes `with_gaussian_covariance_optimizer`.
It returns a cloned Gaussian surrogate configuration and preserves the previous successful fit.
A supplied optimizer configures future covariance fitting. `optimizer=None` restores native multistart pattern search.
The callback runs only when `optimize_hyperparameters` is enabled.
Custom provider state remains shared under native cloning. Callback code and captured state are not serialized.

The provider receives copied controls for one native multistart problem.
Coordinates contain natural logarithms of enabled positive length scales and optional noise variance.
Bounds have one row per enabled coordinate and two columns, lower then upper.
The callback returns a strict solution dictionary or a generator that returns that dictionary.
A generator yields one real parameter vector at a time and receives the native negative log marginal likelihood scalar.
This synchronous protocol keeps the borrowed native objective on its Rust stack frame.
No native objective object or borrowed callback escapes to Python.

The native driver checks parameter dimensions and finite bounds, counts actual objective queries, and recomputes accepted candidate likelihoods.
Numerical covariance rejection may produce positive infinity from an objective query.
Provider-reported objectives must be finite when supplied.
Converged solutions require valid parameter vectors. Nonconverged solutions may omit parameters.
Ordinary provider nonconvergence follows the configured explicit fit-failure policy.
Original optimizer or covariance exceptions propagate directly and preserve their Python instance and traceback.
Failed fits preserve the prior successful model. External provider side effects cannot be rolled back.

Every real scalar and reported integer count uses the shared strict helpers.
Boolean and complex scalar reports are rejected. Missing reported work remains `None`.
Actual optimizer/objective calls and validated candidates remain separate from provider-reported work.
Every trial retains its initial parameters, original report, actual objective calls, recomputed objective, and numerical rejection evidence.
Optional `GaussianProcessFitDiagnostics.covariance_optimizer` retains successful primary or explicit fallback provider evidence.
Configured and fitted provenance include `covariance_optimizer`; optional fitted provenance remains `None` before fitting.

```python
class GaussianLogCoordinate(TypedDict):
    """Meaning of one native logarithmic covariance parameter; noise has coordinate None."""
    kind: Literal["length_scale", "noise_variance"]
    coordinate: int | None

class GaussianCovarianceProblem(TypedDict):
    """Copied controls for one native bounded negative-log-likelihood start."""
    initial: FloatArray
    log_bounds: FloatArray
    coordinates: list[GaussianLogCoordinate]
    start_index: int
    start_count: int
    maximum_iterations: int
    step_tolerance: float

class GaussianCovarianceSolution(TypedDict, total=False):
    """Explicit provider completion and optional reported evidence; the native driver validates candidates independently."""
    status: Required[Literal["converged", "nonconverged"]]
    log_parameters: ArrayLike | None
    reported_objective: float | None
    reported_objective_calls: int | None
    iterations: int | None
    message: str | None

class EffectiveGaussianCovarianceSolution(TypedDict):
    """Complete provider report after missing optional evidence becomes None."""
    status: Literal["converged", "nonconverged"]
    log_parameters: FloatArray | None
    reported_objective: float | None
    reported_objective_calls: int | None
    iterations: int | None
    message: str | None

class GaussianCovarianceOptimizerTrial(TypedDict):
    """One actual provider invocation and independently recomputed candidate evidence."""
    start_index: int
    initial_log_parameters: FloatArray
    solution: EffectiveGaussianCovarianceSolution
    actual_objective_calls: int
    recomputed_objective: float | None
    numerical_rejection: str | None

class GaussianCovarianceOptimizerDiagnostics(TypedDict):
    """Actual native custom-provider work, reports, bounds, and accepted start."""
    name: str
    coordinates: list[GaussianLogCoordinate]
    log_bounds: FloatArray
    trials: list[GaussianCovarianceOptimizerTrial]
    accepted_start: int | None
    actual_optimizer_calls: int
    actual_objective_calls: int
    validated_candidates: int

class GaussianCallbackOptimizerProvenance(TypedDict):
    """Native serde callback identity without serializing provider code or captured state."""
    NativeCallback: GaussianNativeCallbackName

GaussianCovarianceOptimizerProvenance: TypeAlias = Literal["Fixed", "NativePatternSearch"] | GaussianCallbackOptimizerProvenance
GaussianCovarianceOptimizer: TypeAlias = Callable[
    [GaussianCovarianceProblem],
    GaussianCovarianceSolution | Generator[ArrayLike, float, GaussianCovarianceSolution],
]

def with_gaussian_covariance_optimizer(
    model: Surrogate, optimizer: GaussianCovarianceOptimizer | None = None, *, name: str = "python_covariance_optimizer",
) -> Surrogate: ...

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

`select_model_with_policy` accepts this plan and an optional custom loss without changing `select_model`.
The plan cannot accompany `validation.partition` and must match the accepted observation count.
All candidates reuse the same plan. Native fit budgets include every attempted candidate-fold fit and the final all-data fit.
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
    """Literal zero-based accepted-row training and held-out indices for one fit."""
    training_indices: Sequence[int]
    validation_indices: Sequence[int]

class ValidationPlan:
    """Immutable native held-out coverage and literal non-complement training sets."""
    def __new__(cls, observation_count: int, folds: Sequence[ValidationSplit]) -> ValidationPlan: ...
    @property
    def observation_count(self) -> int: ...
    @property
    def folds(self) -> list[ValidationSplit]: ...

ModelSelectionLoss: TypeAlias = Callable[[FloatArray, FloatArray], float]

def select_model_with_policy(
    candidates: Sequence[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *,
    options: ModelSelectionOptions | None = None, plan: ValidationPlan | None = None,
    loss: ModelSelectionLoss | None = None,
) -> ModelSelectionResult: ...
```

Shared release-note addition: expose explicit native held-out validation plans and custom original-unit scalar model-selection loss.
Preserve literal training sets, accepted-row prediction alignment, exact attempted fit counts, and original callback errors.

`Surrogate.kind` accepts these eleven families. Cascade-forward networks use `neural_network` with `connections="cascade_forward"`.
All existing `Surrogate` methods remain available. `fit` and `update` return None.
Finite paired training rows are retained. A failed fit preserves the prior successful native state.
Only Gaussian processes provide predictive standard deviations. Other families return None.
Tree ensemble spread is not a predictive uncertainty estimate.
The native neural optimizer and random generator do not reproduce scikit-learn optimization or random choices.
Support-vector regression uses native pairwise objective improvement, not the Karush-Kuhn-Tucker (KKT) tolerance used by LIBSVM.
Stepwise selection compares held-out R-squared and refits each selected feature set on all accepted rows.
Selection budgets can stop before the requested feature count. Diagnostics identify that stop.

```python
SurrogateKind: TypeAlias = Literal[
    "linear", "polynomial", "gaussian_process", "radial_basis", "kernel_ridge",
    "support_vector_regression", "regression_tree", "ensemble_tree", "neural_network",
    "nonlinear", "stepwise_linear",
]
RegressionKernel: TypeAlias = Literal["linear", "radial_basis", "polynomial", "sigmoid"]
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
    objective_tolerance: float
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

class NeuralNetworkOptions(TypedDict, total=False):
    hidden_layer_sizes: list[int]
    activation: Literal["tanh", "logistic", "relu", "identity"]
    connections: Literal["feed_forward", "cascade_forward"]
    standardize_inputs: bool
    standardize_outputs: bool
    l2_regularization: float
    maximum_iterations: int
    gradient_tolerance: float
    loss_tolerance: float
    initial_weight_scale: float
    seed: int
    memory: int
    maximum_parameters: int
    initialize_output_least_squares: bool
    allow_nonconvergence: bool
    retain_history: bool

class NonlinearOptions(TypedDict, total=False):
    initial_parameters: list[float]
    parameter_bounds: tuple[list[float], list[float]] | None
    maximum_iterations: int
    gradient_tolerance: float
    step_tolerance: float
    loss_tolerance: float
    initial_damping: float
    difference_step: float
    fit_failure_action: Literal["error", "fallback"]
    retain_history: bool

class StepwiseLinearOptions(TypedDict, total=False):
    number_features: Literal["auto"] | int | float
    direction: Literal["forward", "backward"]
    tolerance: float | None
    folds: int
    shuffle: bool
    seed: int
    standardize: bool
    maximum_iterations: int
    maximum_model_fits: int
    retain_history: bool

SurrogateOptions: TypeAlias = (
    LinearSurrogateOptions | PolynomialSurrogateOptions | GaussianProcessOptions | RadialBasisOptions |
    KernelRidgeOptions | SupportVectorRegressionOptions | RegressionTreeOptions | EnsembleTreeOptions |
    NeuralNetworkOptions | NonlinearOptions | StepwiseLinearOptions
)

class KernelRidgeFitDiagnostics(TypedDict):
    kind: Literal["kernel_ridge"]
    numerical_rank: int

class TreeFitDiagnostics(TypedDict):
    kind: Literal["regression_tree"]
    node_counts: list[int]

class EnsembleFitDiagnostics(TypedDict):
    kind: Literal["ensemble_tree"]
    trees_per_output: int

class SupportVectorOutputDiagnostics(TypedDict):
    converged: bool
    iterations: int
    maximum_pair_improvement: float
    dual_objective: float
    equality_residual: float
    support_vectors: int
    improvement_history: list[float] | None

class SupportVectorFitDiagnostics(TypedDict):
    kind: Literal["support_vector_regression"]
    outputs: list[SupportVectorOutputDiagnostics]

class NeuralTrainingStep(TypedDict):
    iteration: int
    loss: float
    gradient_norm: float
    step_length: float

class NeuralFitDiagnostics(TypedDict):
    kind: Literal["neural_network"]
    converged: bool
    termination: Literal["GradientTolerance", "LossTolerance", "IterationLimit"]
    iterations: int
    objective_evaluations: int
    loss: float
    gradient_norm: float
    parameter_count: int
    history: list[NeuralTrainingStep] | None
    elapsed_seconds: float

class NonlinearOutputDiagnostics(TypedDict):
    used_fallback: bool
    primary_failure: str | None
    termination: Literal["GradientTolerance", "StepTolerance", "LossTolerance", "LinearFallback"]
    iterations: int
    response_evaluations: int
    squared_error: float
    objective_history: list[float] | None

class NonlinearFitDiagnostics(TypedDict):
    kind: Literal["nonlinear"]
    outputs: list[NonlinearOutputDiagnostics]
    elapsed_seconds: float | None

class StepwiseTrial(TypedDict):
    iteration: int
    changed_feature: int
    selected_features: list[int]
    mean_validation_r_squared: float | None
    numerical_failure: str | None
    accepted: bool

class StepwiseOutputDiagnostics(TypedDict):
    selected_features: list[int]
    termination: Literal["AllFeaturesRequested", "TargetReached", "ScoreTolerance", "IterationLimit", "FitBudget", "NoValidCandidates"]
    accepted_moves: int
    candidate_evaluations: int
    numerical_failures: int
    selected_validation_r_squared: float | None
    history: list[StepwiseTrial] | None

class StepwiseFitDiagnostics(TypedDict):
    kind: Literal["stepwise_linear"]
    accepted_rows: int
    discarded_rows: int
    fold_fits: int
    final_fits: int
    validation_prediction_rows: int
    outputs: list[StepwiseOutputDiagnostics]
    elapsed_seconds: float

class GaussianNativeCallbackName(TypedDict):
    name: str

GaussianComponentProvenance: TypeAlias = dict[str, str | GaussianNativeCallbackName]

class GaussianProcessProvenance(TypedDict):
    covariance: GaussianComponentProvenance
    trend: GaussianComponentProvenance
    callbacks_serializable: bool
    covariance_optimizer: GaussianCovarianceOptimizerProvenance

class GaussianProvenance(TypedDict):
    configured: GaussianProcessProvenance
    fitted: GaussianProcessProvenance | None

GaussianHyperparameterTermination: TypeAlias = Literal[
    "fixed", "step_tolerance", "iteration_limit", "numerical_failure",
    "optimizer_converged", "optimizer_nonconvergence",
]

class GaussianProcessFitDiagnostics(TypedDict):
    """Native Gaussian fit evidence; absent primary recovery and optimizer evidence stay None."""
    kind: Literal["gaussian_process"]
    accepted_rows: int
    discarded_rows: int
    used_fallback: bool
    primary_failure: str | None
    primary_search_termination: GaussianHyperparameterTermination | None
    primary_likelihood_evaluations: int | None
    search_termination: GaussianHyperparameterTermination
    likelihood_evaluations: int
    negative_log_marginal_likelihood: float
    hyperparameters_at_bounds: bool
    objective_history: list[float] | None
    covariance_optimizer: GaussianCovarianceOptimizerDiagnostics | None
    elapsed_seconds: float

# Extend SurrogateFitDiagnostics with every new family above.

class Surrogate:
    def __init__(self, kind: SurrogateKind = "linear", *, options: SurrogateOptions | None = None,
                 covariance: GaussianCovariance | None = None, trend: GaussianTrend | None = None,
                 response: NonlinearResponse | None = None, jacobian: NonlinearJacobian | None = None) -> None: ...
    @property
    def selected_features(self) -> list[list[int]] | None: ...
    @property
    def provenance(self) -> GaussianProvenance | None: ...
```

Gaussian covariance callbacks receive left/right sample-major matrices and a length-scale vector.
They return a finite matrix with shape `(left_rows, right_rows)`.
Trend callbacks receive a sample-major matrix and return finite basis columns with the same row count.
They must keep the same basis width during fit and prediction. Zero basis columns express zero trend.
Coordinates use native fitted standardization when standardization is enabled.
Native least squares fits trend coefficients before covariance conditioning. Their uncertainty is excluded.
Custom covariance self-diagonals determine prior variance, including nonstationary priors.
Configured callbacks have names `python_covariance` and `python_trend` in provenance.
For example, covariance provenance is `{"NativeCallback": {"name": "python_covariance"}}`.
Built-in components use `{"BuiltinCovariance": "SquaredExponential"}` and `{"BuiltinTrend": "Constant"}`.
Callback serialization is unavailable. Fitted provenance remains None before a successful fit.
Native fallback can replace a custom covariance. Fitted provenance reports the actual fitted component.
Callback exceptions are evaluation failures. They do not trigger numerical fallback.
Nonlinear callbacks receive parameters first and sample-major designs second.
Responses return one finite value per row. Jacobians return `(rows, parameter_count)`.
A custom nonlinear response requires explicit nonempty initial parameters. A Jacobian requires a response.

## Acquisition and response classification

Response limits use one lower and upper endpoint per output.
NaN endpoints disable that bound. Signed infinities retain native limit restrictions.
Predictions require finite means and nonnegative finite aligned deviations.
Acquisition functions require available deviations and never substitute zeros for missing uncertainty.
Gaussian misclassification probability assumes independent Gaussian response outputs.
Inside mean predictions use the probability that any output leaves its inclusive interval.
Outside mean predictions use the probability that every output enters its interval.
Zero-deviation outputs remain deterministic, including on inclusive boundaries.
All acquisition scores are maximized, including confidence bounds for minimized responses.
Numerical coordinate-search completion establishes local termination, not global optimality.

```python
OptimizationDirection: TypeAlias = Literal["minimize", "maximize"]
BatchAcquisition: TypeAlias = Callable[[FloatArray], ArrayLike]

class AcquisitionOptimizerOptions(TypedDict, total=False):
    maximum_iterations: int
    initial_step: float
    step_tolerance: float
    retain_history: bool

class AcquisitionOptimizationResult(TypedDict):
    designs: FloatArray
    acquisition: FloatArray
    converged: bool
    terminations: list[Literal["step_tolerance", "iteration_limit", "fixed_domain"]]
    predictor_rows: int
    optimizer_iterations: int
    objective_history: list[list[float]] | None

class CandidateSelection(TypedDict):
    designs: FloatArray
    acquisition: FloatArray | None
    candidates: FloatArray | None
    candidate_acquisition: FloatArray | None
    optimizer_result: AcquisitionOptimizationResult | None
    used_region_fallback: bool | None

class ResponseLimits:
    def __init__(self, lower: ArrayLike, upper: ArrayLike) -> None: ...
    @property
    def lower(self) -> FloatArray: ...
    @property
    def upper(self) -> FloatArray: ...

def classify_designs(measures: ArrayLike, limits: ResponseLimits) -> BoolArray: ...
def gaussian_misclassification_acquisition(prediction: Prediction, limits: ResponseLimits, exploration_factor: float = 1.0) -> FloatArray: ...
def gaussian_misclassification_probability(prediction: Prediction, limits: ResponseLimits) -> FloatArray: ...
def expected_improvement(prediction: Prediction, output: int, best: float, *, exploration: float = 0.0, direction: OptimizationDirection = "minimize") -> FloatArray: ...
def probability_of_improvement(prediction: Prediction, output: int, best: float, *, exploration: float = 0.0, direction: OptimizationDirection = "minimize") -> FloatArray: ...
def confidence_bound(prediction: Prediction, output: int, *, factor: float = 1.0, direction: OptimizationDirection = "minimize") -> FloatArray: ...
def maximum_uncertainty(prediction: Prediction) -> FloatArray: ...
def optimize_acquisition(acquisition: BatchAcquisition, bounds: DesignBox, starts: ArrayLike, *, options: AcquisitionOptimizerOptions | None = None) -> AcquisitionOptimizationResult: ...
```

## Metrics, cross-validation, and model selection

Metrics return one value per response column. Undefined ratios remain NaN.
Unavailable logarithmic metrics remain NaN. `invalid_log_outputs` identifies their columns.
Percentage errors can be infinite near zero truth values. Arithmetic range failures raise an error.
Cross-validation removes invalid paired rows once. It aligns group labels and weights with that mask.
Fold indices refer to accepted rows. `accepted_rows` maps accepted rows to the raw inputs.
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
    sample_weights: ArrayLike | None
    fit_with_sample_weights: bool
    retain_folds: bool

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
    model: Surrogate | CallbackSurrogate
    fold_metrics: list[RegressionMetrics | None]
    folds: list[CrossValidationFold] | None
    model_fits: int
    elapsed_seconds: float

class ModelSelectionOptions(TypedDict, total=False):
    validation: CrossValidationOptions
    output_weights: ArrayLike | None
    maximum_model_fits: int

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
    def predict(self, samples: ArrayLike, *, latent: bool = False, outputs: list[int] | None = None) -> Prediction: ...
    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None = None) -> None: ...
    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None = None) -> None: ...

def regression_metrics(truth: ArrayLike, predicted: ArrayLike, *, weights: ArrayLike | None = None, n_predictors: int | None = None) -> RegressionMetrics: ...
def cross_validate(model: Surrogate | CallbackSurrogate, samples: ArrayLike, measures: ArrayLike, *, options: CrossValidationOptions | None = None) -> CrossValidationResult: ...
def select_model(candidates: Sequence[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *, options: ModelSelectionOptions | None = None) -> ModelSelectionResult: ...
```

## Native sequential learning

Initial designs without measures receive physical evaluations. They consume the evaluation budget.
Initial designs with measures resume observations. They consume no new evaluation budget.
Omitting both uses up to three native initial proposal batches and accepts the first nonempty novel batch.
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
No callback receives a borrowed native array. Returned arrays are copied before native use.

```python
ResponseEvaluator: TypeAlias = Callable[[FloatArray], ArrayLike]
LearningAcquisition: TypeAlias = Callable[[Prediction, FloatArray], ArrayLike]
LearningStrategy: TypeAlias = Literal["uncertainty", "distance", "limit", "top_down", "bayesian_uncertainty", "custom"]
LearningStopReason: TypeAlias = Literal["iterations_completed", "evaluation_budget", "fit_budget", "no_novel_designs", "no_finite_training_data"]

class LearningRunOptions(TypedDict, total=False):
    iterations: int
    initial_evaluations: int
    batch_size: int
    max_evaluations: int | None
    maximum_model_fits: int | None
    maximum_no_progress_rounds: int
    allow_repeated_evaluations: bool
    initial_evaluation_ledger: ArrayLike | None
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
    duplicate_retry_multiplier: int
    retain_candidates: bool

class EffectiveLearningRunOptions(TypedDict):
    iterations: int
    initial_evaluations: int
    batch_size: int
    max_evaluations: int | None
    maximum_model_fits: int | None
    maximum_no_progress_rounds: int
    allow_repeated_evaluations: bool
    initial_evaluation_ledger: FloatArray | None
    retain_history: bool
    retain_training_snapshots: bool

class EffectiveClassifierLearningOptions(EffectiveLearningRunOptions):
    candidate_count: int
    duplicate_retry_multiplier: int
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
    candidate_pools: int
    predictor_rows: int
    stop_reason: LearningStopReason
    effective_options: EffectiveClassifierLearningOptions
    elapsed_seconds: float

def train_active(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator, bounds: DesignBox, *, initial_designs: ArrayLike | None = None, initial_measures: ArrayLike | None = None, strategy: LearningStrategy = "uncertainty", limits: ResponseLimits | None = None, options: ActiveLearningOptions | None = None, seed: int = 0, acquisition: LearningAcquisition | None = None) -> ActiveLearningResult: ...
def train_classifier_active(classifier: Classifier, evaluate: ResponseEvaluator, bounds: DesignBox, limits: ResponseLimits, *, initial_designs: ArrayLike | None = None, initial_measures: ArrayLike | None = None, options: ClassifierActiveLearningOptions | None = None, seed: int = 0) -> ClassifierActiveLearningResult: ...
```

## Shared release-note fragment

- Add native Python interfaces for kernel ridge, support-vector regression, trees, forests, neural networks, nonlinear regression, and stepwise feature selection.
- Add custom Gaussian covariance/trend and nonlinear response/Jacobian callbacks with owned arrays and preserved Python exceptions.
- Add native acquisition scoring and bounded acquisition optimization with exact termination and work evidence.
- Add weighted regression metrics, held-out cross-validation, heterogeneous model selection, and native active response/classifier learning.
- Add finite-sample uncertainty validation and all six native regional random, two-ray, and optimal samplers.
- Add an explicit CallbackSurrogate factory adapter for native validation, selection, learning, and sampling consumers.
- Preserve unavailable uncertainty, missing model evidence, optional histories, native budgets, and prior successful fits.

These additions establish supported surfaces. They do not establish complete PythonPort feature parity.


## Finite-sample uncertainty validation

`threshold=None` means no checked error was observed. It is not a zero-error guarantee.
Uncertainty-score search samples candidate scores, then evaluates a budgeted subset across score ranks.
Unchecked evaluated scores remain NaN. Unchecked labels remain None.
Conversion and scoring options reuse the public native deficit policies.

```python
UncertaintyValidationStatus: TypeAlias = Literal["observed_errors", "no_errors_observed"]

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
    evaluation_budget: int
    evaluation_batch_size: int
    retain_history: bool

class UncertaintyValidationIteration(TypedDict):
    checked_indices: list[int]
    evaluated_samples: FloatArray
    evaluated_measures: FloatArray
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

def validate_uncertainty_threshold(model: Surrogate | CallbackSurrogate, samples: ArrayLike, observed: ArrayLike, *, conversion: DeficitConversionOptions | None = None, scoring: DeficitScoringOptions | None = None) -> UncertaintyThresholdResult: ...
def find_uncertainty_score(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator, bounds: DesignBox, *, conversion: DeficitConversionOptions | None = None, scoring: DeficitScoringOptions | None = None, options: UncertaintyScoreSearchOptions | None = None, seed: int = 0) -> UncertaintyScoreSearchResult: ...
```

## Native regional pool and two-ray sampling

Each standalone sampler selects zero or one design. `requested_count=0` requests no design.
The native request ledger excludes known designs before ranking when repeats are disabled.
All callbacks receive copied inputs. The start-selector result uses strict integer controls.
A selected finite design can remain useful without establishing optimizer convergence or regional membership.
Limit sampling uses an inclusive interval with missing sides unbounded.
Exploration with two supplied sides uses an inclusive interval.
One-sided random and two-ray exploration uses the strict exterior of the supplied limit.
Two-ray search probes both directions. It can miss narrow or earlier crossings.
Distance metrics use original design coordinates. Supplied variance and covariance stay fixed.
Random pool growth uses the observed regional box, clipped to the full design domain.

```python
RayStartSelector: TypeAlias = Callable[[int, int], Sequence[int]]
RayDirectionSampler: TypeAlias = Callable[[int, int], ArrayLike]
DesignBoxSampler: TypeAlias = Callable[[DesignBox, int], ArrayLike]

class SamplingDistanceOptions(TypedDict, total=False):
    metric: Literal["euclidean", "squared_euclidean", "manhattan", "chebyshev", "cosine", "correlation", "minkowski", "standardized_euclidean", "mahalanobis"]
    power: float
    variance: ArrayLike
    inverse_covariance: ArrayLike

class LineSearchSamplingOptions(TypedDict, total=False):
    vector_norm: float
    maximum_line_search_iterations: int
    first_search: Literal["bracketing", "linear", "none"]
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
    phase: Literal["Initial", "Probe", "Refinement"]
    ray_indices: list[int]
    steps: FloatArray
    designs: FloatArray
    membership: BoolArray

class SamplingRayResult(TypedDict):
    initial_membership: BoolArray
    same_state_steps: FloatArray
    changed_state_steps: list[float | None]
    box_boundary_steps: FloatArray
    termination: list[Literal["NoSampledChange", "RefinementLimit", "StepTolerance", "FloatingPointResolution"]]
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
    mode: Literal["Limit", "Exploration"]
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

def sample_limit_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int, *, lower: float | None = None, upper: float | None = None, evaluation_ledger: ArrayLike | None = None, allow_repeated_evaluations: bool = False, requested_count: int = 1, options: LineSearchSamplingOptions | None = None, seed: int = 0, start_selector: RayStartSelector | None = None, direction_sampler: RayDirectionSampler | None = None) -> LineSearchSamplingResult: ...

def sample_exploration_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int, *, lower: float | None = None, upper: float | None = None, evaluation_ledger: ArrayLike | None = None, allow_repeated_evaluations: bool = False, requested_count: int = 1, options: LineSearchSamplingOptions | None = None, seed: int = 0, start_selector: RayStartSelector | None = None, direction_sampler: RayDirectionSampler | None = None) -> LineSearchSamplingResult: ...

def sample_limit_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int, *, lower: float | None = None, upper: float | None = None, evaluation_ledger: ArrayLike | None = None, allow_repeated_evaluations: bool = False, requested_count: int = 1, options: RegionalPoolOptions | None = None, seed: int = 0, sampler: DesignBoxSampler | None = None) -> RegionalSamplingResult: ...

def sample_exploration_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int, *, lower: float | None = None, upper: float | None = None, evaluation_ledger: ArrayLike | None = None, allow_repeated_evaluations: bool = False, requested_count: int = 1, options: RegionalPoolOptions | None = None, seed: int = 0, sampler: DesignBoxSampler | None = None) -> RegionalSamplingResult: ...
```


## Native optimal regional sampling

The default runs every native trial start. Reducing `trial_count` reduces search coverage and can change solution quality.
The native constrained coordinate pattern search differs from SciPy sequential least squares programming (SLSQP).
Each result retains every trial report, even when novelty filtering rejects its coordinates.
A refinement that duplicates a known design can fall back to its novel start. The native algorithm recomputes its gain.
`combined_converged=None` and missing reported counts remain unknown.
`CandidateSelection.optimizer_result` remains None. The separate diagnostics preserve unknown custom optimizer evidence correctly.
Optimal exploration uses a closed interval or closed one-sided region.
Two absent bounds define an empty optimal-exploration region and can produce an explicit fallback.
This differs from strict one-sided regional pool and two-ray exploration. The distinction follows the native/source contracts.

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
    nonconvergence: Literal["use_candidate", "error"]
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
    nonconvergence: Literal["use_candidate", "error"]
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
    kind: Literal["acquisition", "constraint"]
    samples: ArrayLike

SamplingAcquisition: TypeAlias = Callable[[Prediction, ResponseLimits, float], ArrayLike]
SamplingOptimizer: TypeAlias = Callable[
    [FloatArray, DesignBox, EffectiveAcquisitionOptimizerOptions],
    SamplingOptimizationReport | Generator[SamplingOptimizationQuery, FloatArray, SamplingOptimizationReport],
]

class OptimalSamplingDiagnostics(TypedDict):
    target: SamplingTarget
    mode: Literal["Limit", "Exploration"]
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

def sample_limit_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None = None, upper: float | None = None, evaluation_ledger: ArrayLike | None = None, allow_repeated_evaluations: bool = False, requested_count: int = 1, options: OptimalSamplingOptions | None = None, seed: int = 0, sampler: DesignBoxSampler | None = None, acquisition: SamplingAcquisition | None = None, optimizer: SamplingOptimizer | None = None) -> OptimalSamplingResult: ...
def sample_exploration_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None = None, upper: float | None = None, evaluation_ledger: ArrayLike | None = None, allow_repeated_evaluations: bool = False, requested_count: int = 1, options: OptimalSamplingOptions | None = None, seed: int = 0, sampler: DesignBoxSampler | None = None, acquisition: SamplingAcquisition | None = None, optimizer: SamplingOptimizer | None = None) -> OptimalSamplingResult: ...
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
    def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None: ...
    def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction: ...

SurrogateCallbackFactory: TypeAlias = Callable[[], SurrogateCallback]
SurrogateTemplate: TypeAlias = Surrogate | CallbackSurrogate
CallbackModelT = TypeVar("CallbackModelT", bound="SurrogateCallback")
GeneralizedSurrogateFit: TypeAlias = Callable[[CallbackModelT, FloatArray, FloatArray, FloatArray], None]

class CallbackSurrogate:
    def __init__(self, factory: Callable[[], CallbackModelT], *, n_predictors: int | None = None,
                 generalized_fit: GeneralizedSurrogateFit[CallbackModelT] | None = None) -> None: ...
    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None = None) -> None: ...
    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None = None) -> None: ...
    def predict(self, samples: ArrayLike, *, latent: bool = False, outputs: list[int] | None = None) -> Prediction: ...
    @property
    def training_data(self) -> TrainingData | None: ...
    @property
    def n_predictors(self) -> int | None: ...
```

`Protocol` comes from `typing`. Put callback-only imports under TYPE_CHECKING as appropriate.
Use string forward references for runtime `Callable` aliases containing extension classes.
All completed surrogate consumers now accept `Surrogate | CallbackSurrogate`:
`cross_validate`, named `select_model` candidates, `train_active`, both uncertainty-validation functions, and all six regional samplers.
Cross-validation fold/all-data models and response-learning models retain their matching concrete Python class.
`select_model` retains the existing heterogeneous `SelectedSurrogate` result class, including callback exception state.
There is no `callback` SurrogateKind. Native family names and defaults stay unchanged.

Shared release-note addition: protect callback models across template clones and reserve candidates before Python fitting work.
Reject accepted or in-flight underlying estimator reuse before its second provider call.
Keep failed and released identities reusable without a strong ownership ledger or a global registry.

## Native numerical execution

Regularized radial kernel ridge can use checked Cholesky fitting and guarded matrix prediction products.
Numerical-rank checks and solve residuals control admission. Uncertain cases retain the original SVD or kernel route.
Ordinary radial fitting bounds its rounded matrix against the ideal positive-semidefinite Gaussian kernel.
The original-system rank and residual budgets remain required. Uncertain fits use the original stable system.
This guarded route assumes ordinary-library relative errors within eight machine epsilons in its bounded domain.
Built-in Gaussian fitting reuses symmetric stable kernel work and its existing coefficient solve.
Custom covariance calls, optimization settings, and success-only commitment remain unchanged.
The shared support-vector kernel remains unchanged.
Larger built-in squared-exponential Gaussian queries can use covariance panels and blocked forward solves.
Scalar queries, custom callbacks, and sensitive uncertainty calculations retain the original predictor.
These routes permit validated floating-point rounding differences. They preserve model options, objectives, and explicit error signals.
