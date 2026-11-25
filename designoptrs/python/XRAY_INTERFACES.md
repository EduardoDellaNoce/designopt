# Native XRay session and job interfaces

These fragments define the Python integration boundary for headless XRay workflows.
The coordinator owns central exports, contracts, stubs, and release notes.
The numerical algorithms, validation, persistence, and rendering run in Rust.
No graphical window opens.

## Registration boundary

The existing `xray.rs` module retains its registered baseline API.
It adds the `XRayDomain` keyword `evaluator_version="1"`.
It also retains complete producing declarations and sampling diagnostics in baseline projection results.

Declare these complete sibling modules in `src/bindings.rs`:

```rust
mod xray_session;
mod xray_jobs;
```

Call their registration functions after the existing `xray::register(module)?` call:

```rust
xray_session::register(module)?;
xray_jobs::register(module)?;
```

Both expose `pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()>`.
No manifest changes are required.
Session registration uses the existing `RunArchive`, `SvgPlot`, and box SSO conversions.

New exports are `XRayInputSnapshot`, `XRaySamplingOutcome`, `XRayJobControl`, `CheckedXRayResult`,
`XRaySession`, `XRayEvaluatorRegistry`, `XRayWorker`, `read_xray_workbook`, and `read_xray_diagnostic_archive`.

## Array and scalar boundaries

Every callback receives owned array copies.
Every evidence getter returns fresh arrays and containers.
Changing those arrays cannot change a native candidate or committed evidence.
Design, measure, and deficit arrays use the shared float64 conversion boundary.
Named `numeric_channels` separately preserve supported Boolean/integer/float32/float64 dtype and exact row-major bytes.
Complex arrays are rejected.
Numeric scalar controls reject Boolean, complex, string, and nonscalar coercions.
Integer controls also reject fractional values.
Boolean controls require actual Boolean scalars.

Samples contain finite design rows and one column per declared variable.
Each evaluator returns `DesignEvaluation` or `XRayEvaluation` with the declared quantity widths.
Both deficit groups have exactly one row per sample.
Zero-column groups are valid.
Deficits and raw measures reject NaN and retain signed infinity.
Positive infinity retains the native model-rejection signal.
Raw measures remain `None` when the evaluator does not provide them.
Primary deficits retain raw normalized margins. Performance activation affects only performance labels, scores, and markers.
All physical deficits remain mandatory; positive infinity remains rejection. Duplicate raw-deficit fields have no aliases.

## Input declarations and clone protocol

An arbitrary synchronous evaluator or custom sampler can implement these exact methods:

```python
def configuration_snapshot(self) -> tuple[Mapping[str, XRayJsonValue], bool]: ...
def clone_configuration(self) -> Self: ...
```

`configuration_snapshot()` returns result-affecting numerical inputs and an explicit completeness claim.
Exclude counters, caches, and timers that cannot change numerical results.
The returned mapping uses JSON-compatible values and string keys.
Nested containers, finite numbers, strings, Booleans, and explicit `None` values are supported.
Array inputs require an explicit JSON representation, such as values, shape, and a relevant data type.
The adapter does not inspect arbitrary model attributes or perform generic deep copying.
Nonfinite declaration numbers, complex values, non-string keys, and cyclic containers are rejected.
Native JSON nesting limits also apply.

The adapter copies declarations under the submitting Python interpreter lock.
The native declaration version is `protocol_version`, which defaults to `"python-configuration-v1"`.
Declaration equality preserves signed zero and ignores mapping insertion order.
Missing or incomplete declarations remain unverifiable.
A matching unverifiable result can be current without proving hidden-state agreement.

When `clone_configuration()` exists, the adapter calls it with zero arguments at submission.
Its result must have the exact same concrete class.
Its declaration must equal the already captured source declaration.
The native computation uses that frozen domain snapshot and the returned collaborator.
The original session keeps its original live observer for commit checks.
A later source change therefore cannot relabel a clone result as current.

Exact class and equal declarations cannot prove isolation.
The collaborator author explicitly claims independent numerical state when providing this method.
Returning the same identity does not strengthen that claim.
Without this method, the collaborator stays shared.
The computation then retains a live observer through the native domain clone.
Native checks detect declared changes during the computation.
Runtime counters excluded from declarations do not invalidate evidence.

Snapshot, clone, evaluator, sampler, and worker factory errors preserve their original Python exception and traceback.
Return parsing errors also propagate directly.
No unsafe borrowed-object bridge or manual `Send`/`Sync` implementation is used.

## Contract dictionaries

Reuse existing `FloatArray`, `ArrayLike`, `BoxSsoOptions`, `BoxOptimizationResult`, `IterationTimings`,
`WorkbookLimits`, `XRayEvaluator`, `XRayWorkPlan`, and `XRayProjection` types.
The following are exact additions or replacements for the stated existing records.

```python
from collections.abc import Callable, Mapping
from typing import Literal, Protocol, TypeAlias, TypedDict, overload
from os import PathLike
from pathlib import Path

XRayJsonValue: TypeAlias = None | bool | int | float | str | list['XRayJsonValue'] | dict[str, 'XRayJsonValue']

XRayJobKind: TypeAlias = Literal['projections', 'optimization', 'relabel']

class XRayResourceLimits(TypedDict, total=False):
    maximum_wall_time_seconds: float

class XRayInputRecord(TypedDict):
    version: str
    inputs: dict[str, XRayJsonValue]
    complete: bool

class XRayPredictionWork(TypedDict):
    rows: int
    batches: int

class XRaySamplingDiagnostics(TypedDict):
    calls: int
    returned_rows: int
    prediction_work: XRayPredictionWork | None

class XRaySamplingPolicy(TypedDict):
    id: str
    version: str
    options: dict[str, XRayJsonValue]

class XRayConfigurationStamp(TypedDict):
    domain_identity: int
    domain_revision: int
    configuration: str
    numerical_configuration: str
    evaluator_inputs: XRayInputRecord | None
    sampler_inputs: XRayInputRecord | None

class XRayConfigurationStatus(TypedDict):
    producing_inputs_available: bool
    inputs_match: bool
    inputs_changed: bool
    provenance_verifiable: bool
    evaluator_inputs_verifiable: bool
    sampler_inputs_verifiable: bool
    results_are_stale: bool

class XRayProgress(TypedDict):
    evaluated_rows: int
    completed_pairs: int
    completed_iterations: int
    elapsed_seconds: float
    sampling: XRaySamplingDiagnostics

class XRayRelabelRecord(TypedDict):
    scope: Literal['labels', 'labels-and-limits']
    seed: int
    model_numerical_configuration: str
    model_elapsed_seconds: float

class XRayReuseSource(TypedDict):
    pairs: list[int]
    seed: int
    numerical_configuration: str

class XRayReuseRecord(TypedDict):
    sources: list[XRayReuseSource]

class XRayProjectionResult(TypedDict, Generic[MetadataT]):
    projections: list[XRayProjection[MetadataT]]
    configuration_json: str
    producing_configuration: XRayConfigurationStamp
    work_plan: XRayWorkPlan
    seed: int
    random_algorithm: str
    evaluation_batches: int
    sampling: XRaySamplingDiagnostics
    elapsed_seconds: float
    relabel: XRayRelabelRecord | None
    reused: XRayReuseRecord | None
    progress: XRayProgress

class XRayProjectionEvidence(TypedDict, Generic[MetadataT]):
    kind: Literal['projections']
    projections: list[XRayProjection[MetadataT]]
    configuration_json: str
    producing_configuration: XRayConfigurationStamp
    work_plan: XRayWorkPlan
    seed: int
    random_algorithm: str
    evaluation_batches: int
    sampling: XRaySamplingDiagnostics
    elapsed_seconds: float
    relabel: XRayRelabelRecord | None
    reused: XRayReuseRecord | None
    progress: XRayProgress | None

class XRayOptimizationWorkPlan(TypedDict):
    exploration_iterations: int
    consolidation_iterations: int
    evaluation_count: int
    largest_batch_size: int

class XRayOptimizationIteration(TypedDict):
    iteration: int
    phase: Literal['exploration', 'consolidation']
    number_samples: int
    number_acceptable: int
    number_useful: int
    number_joint: int
    purity: float
    growth_rate: float | None
    rolled_back: bool
    measure_before: float
    measure_after: float
    timings: IterationTimings

class XRayStoredTrimEvidence(XRayStoredBoxResult):
    kind: Literal['stored-trim']
    progress: XRayProgress | None

class XRayOptimizationEvidence(TypedDict):
    kind: Literal['optimization']
    producing_configuration: XRayConfigurationStamp
    configuration_json: str
    candidate_lower: FloatArray
    candidate_upper: FloatArray
    options: BoxSsoOptions
    seed: int
    random_algorithm: str
    evaluated_rows: int
    evaluation_batches: int
    n_iterations: int
    termination_reason: SsoTerminationReason
    final_measure: float
    elapsed_seconds: float
    iteration_history: list[XRayOptimizationIteration]
    diagnostics: BoxOptimizationResult | None
    progress: XRayProgress | None

XRayResultKind: TypeAlias = Literal['projections', 'optimization', 'stored-trim']
XRayResultEvidence: TypeAlias = XRayProjectionEvidence[MetadataT] | XRayOptimizationEvidence | XRayStoredTrimEvidence

class XRaySelectedSample(TypedDict):
    projection_index: int
    sample_index: int
    values: FloatArray
    performance_deficit: FloatArray
    physical_deficit: FloatArray
    performance_measure: FloatArray | None
    physical_measure: FloatArray | None

XRaySampler: TypeAlias = Callable[['DesignBox', int, int, XRaySamplingPolicy, 'XRayJobControl'], 'XRaySamplingOutcome']

XRayInputProvider: TypeAlias = Callable[[], 'XRayInputSnapshot']

class XRayEvaluator(Protocol[MetadataT]):
    """Return design evaluation or X-Ray channels for finite sample-major rows."""

    def __call__(self, samples: FloatArray, /) -> DesignEvaluation | XRayEvaluation[MetadataT]:
        ...

XRayEvaluatorFactory: TypeAlias = Callable[[], XRayEvaluator[MetadataT]]

XRayInputEvaluatorFactory: TypeAlias = Callable[['XRayInputSnapshot'], XRayEvaluator[MetadataT]]

XRaySamplerFactory: TypeAlias = Callable[[XRaySamplingPolicy], XRaySampler]

XRayInputSamplerFactory: TypeAlias = Callable[[XRaySamplingPolicy, 'XRayInputSnapshot'], XRaySampler]
```

`XRayProjectionResult` remains the baseline free-function result.
Checked holders add a `kind` tag and permit unavailable control progress.
The two projection records differ deliberately at that boundary.
No caller may infer final progress from a missing report.
Read the copied evidence record's `kind` before accessing variant-specific fields.
Projection evidence contains `projections` and `sampling`; optimization evidence contains `evaluated_rows` and `diagnostics`.
Checking the holder's separate `kind` property does not narrow a later evidence dictionary in Python typing.
Check optional progress for `None` before reading its counters.
These checks describe actual native variants and availability; they do not manufacture missing result keys.

`XRayResourceLimits` contains only the cooperative wall-time control, defaulting to 3,600 seconds.
The deadline must be positive, finite, and representable by the native clock.
A projection request admits at most 2,000,000 total samples across all pairs before worker submission.
Configuration remains editable above that request limit.
Unknown limit keys fail before work.
Omitted keys retain native defaults.
Prediction work counts completed predictor rows and calls inside a sampler.
It stays separate from evaluator work.
Missing prediction reports aggregate to `None`, including mixtures of known and unknown reports.
Positive prediction rows require a positive batch count.

## Numeric channel and metadata contracts

`MetadataT` preserves the caller's payload type through evaluations, projections, checked results, sessions, registries, and workers.
The five runtime wrapper classes support type subscription.
`XRayDomain` remains nongeneric. Portable restored payloads retain explicit unavailable declarations.

```python
XRayNumericArray: TypeAlias = NDArray[np.bool_ | np.int8 | np.int16 | np.int32 | np.int64 | np.uint8 | np.uint16 | np.uint32 | np.uint64 | np.float32 | np.float64]

class XRayNumericChannelLayout(TypedDict):
    name: str
    columns: int
    element_bytes: int
    dtype: str

class XRayUnavailableMetadata(TypedDict):
    retained_payload_available: Literal[False]
    portable: XRayJsonValue

class XRayChunkedMetadata(TypedDict, Generic[MetadataT]):
    chunk_lengths: tuple[int, ...]
    batch_metadata: tuple[MetadataT | XRayJsonValue | XRayUnavailableMetadata, ...]

class XRayProjection(TypedDict, Generic[MetadataT]):
    pair: list[int]
    source_indices: list[int] | None
    samples: FloatArray
    performance_deficit: FloatArray
    physical_deficit: FloatArray
    performance_measure: FloatArray | None
    physical_measure: FloatArray | None
    score: FloatArray
    is_good_performance: BoolArray
    is_physically_feasible: BoolArray
    is_acceptable: BoolArray
    is_useful: BoolArray
    model_rejected: BoolArray
    violated_requirement: list[int | None]
    numeric_channels: dict[str, XRayNumericArray]
    evaluator_output: MetadataT | XRayJsonValue | XRayUnavailableMetadata | XRayChunkedMetadata[MetadataT]
    performance_active: BoolArray

class XRayWorkPlan(TypedDict):
    source_mode: Literal['model', 'stored']
    per_pair_counts: list[int]
    pairs: list[list[int]]
    samples_per_pair: int
    sample_count: int
    evaluation_count: int
    figure_count: int
    numeric_channel_layout: list[XRayNumericChannelLayout]
    retained_numeric_bytes: int

class XRaySessionInputLimits(TypedDict, total=False):
    maximum_bytes: int

class XRayEvaluation(Generic[MetadataT]):

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayEvaluation[MetadataT]]:
        ...

    def __new__(cls, evaluation: DesignEvaluation, *, performance_measure: ArrayLike | None=None, physical_measure: ArrayLike | None=None, numeric_channels: dict[str, ArrayLike] | None=None, metadata: MetadataT | None=None) -> XRayEvaluation[MetadataT]:
        ...

    @property
    def evaluation(self) -> DesignEvaluation: ...
    @property
    def performance_measure(self) -> FloatArray | None: ...
    @property
    def physical_measure(self) -> FloatArray | None: ...
```

## Exact public signatures

```python
class XRayDomain:

    def __new__(cls, design_space: DesignBox, solution_box: DesignBox, performance_quantities: list[str], *, physical_quantities: list[str] | None=None, desired_pairs: list[list[int]] | None=None, samples_per_pair: int=3000, batch_size: int=10000, requirement_space: Literal['Omega0', 'Omega1', 'Omega2', 'Omega3']='Omega2', evaluator_id: str='python-callback', evaluator_version: str='1') -> XRayDomain:
        ...

    @staticmethod
    def from_json(configuration: str) -> XRayDomain:
        ...

    @property
    def configuration_json(self) -> str:
        ...

    @property
    def work_plan(self) -> XRayWorkPlan:
        ...

class XRayInputSnapshot:

    def __new__(cls, version: str, inputs: Mapping[str, XRayJsonValue], *, complete: bool) -> XRayInputSnapshot:
        ...

    @property
    def version(self) -> str:
        ...

    @property
    def inputs(self) -> dict[str, XRayJsonValue]:
        ...

    @property
    def complete(self) -> bool:
        ...

class XRaySamplingOutcome:

    def __new__(cls, samples: ArrayLike, *, prediction_work: XRayPredictionWork | None=None) -> XRaySamplingOutcome:
        ...

    @property
    def samples(self) -> FloatArray:
        ...

    @property
    def prediction_work(self) -> XRayPredictionWork | None:
        ...

class XRayJobControl:

    def __new__(cls, maximum_seconds: float) -> XRayJobControl:
        ...

    def cancel(self) -> None:
        ...

    def check(self) -> None:
        ...

    @property
    def progress(self) -> XRayProgress:
        ...

    @property
    def cancellation_requested(self) -> bool:
        ...

    @property
    def maximum_seconds(self) -> float:
        ...

class CheckedXRayResult(Generic[MetadataT]):

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[CheckedXRayResult[MetadataT]]:
        ...

    @property
    def kind(self) -> XRayResultKind:
        ...

    @property
    def evidence(self) -> XRayResultEvidence[MetadataT]:
        ...

    @property
    def candidate_box(self) -> DesignBox | None:
        ...

class XRaySession(Generic[MetadataT]):

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRaySession[MetadataT]]:
        ...

    def __new__(cls, domain: XRayDomain, evaluator: XRayEvaluator[MetadataT] | None=None, *, sampler: XRaySampler | None=None, protocol_version: str='python-configuration-v1') -> XRaySession[MetadataT]:
        ...

    def bind_evaluator(self, evaluator: XRayEvaluator[MetadataT]) -> None:
        ...

    def bind_sampler(self, sampler: XRaySampler | None=None) -> None:
        ...

    @property
    def domain(self) -> XRayDomain:
        ...

    def replace_configuration_json(self, configuration: str) -> None:
        ...

    def set_solution_box(self, bounds: DesignBox) -> None:
        ...

    def set_sampling(self, id: str, *, version: str='1', options: Mapping[str, XRayJsonValue] | None=None) -> None:
        ...

    def set_optimization_options(self, options: BoxSsoOptions) -> None:
        ...

    @property
    def optimization_work_plan(self) -> XRayOptimizationWorkPlan:
        ...

    def compute_projections(self, *, seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        ...

    def compute_optimization(self, *, seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        ...

    def relabel_projections(self, *, scope: Literal['labels', 'labels-and-limits']='labels', seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        ...

    def commit(self, result: CheckedXRayResult[MetadataT]) -> None:
        ...

    @property
    def projection_result(self) -> CheckedXRayResult[MetadataT] | None:
        ...

    @property
    def optimization_result(self) -> CheckedXRayResult[MetadataT] | None:
        ...

    @property
    def projections_configuration_status(self) -> XRayConfigurationStatus:
        ...

    @property
    def optimization_configuration_status(self) -> XRayConfigurationStatus:
        ...

    @property
    def projections_current(self) -> bool:
        ...

    @property
    def optimization_current(self) -> bool:
        ...

    def discard_optimization(self) -> None:
        ...

    def select_nearest(self, projection_index: int, x: float, y: float) -> XRaySelectedSample:
        ...

    @property
    def selected(self) -> XRaySelectedSample | None:
        ...

    def session_json(self) -> bytes:
        ...

    @staticmethod
    def from_session_json(data: bytes, *, limits: XRayResourceLimits | None=None, input_limits: XRaySessionInputLimits | None=None) -> XRaySession[XRayJsonValue]:
        ...

    @staticmethod
    def read_session(path: str | PathLike[str], *, limits: XRayResourceLimits | None=None, input_limits: XRaySessionInputLimits | None=None) -> XRaySession[XRayJsonValue]:
        ...

    def results_csv(self) -> bytes:
        ...

    def results_workbook(self) -> bytes:
        ...

    def export_results_workbook(self, path: str | PathLike[str]) -> None:
        ...

    def projection_svg(self, projection_index: int, *, width: int=720, height: int=540) -> SvgPlot:
        ...

    def projection_style(self) -> ProjectionStyle:
        ...

    def projection_svg_with_style(self, projection_index: int, style: ProjectionStyle, *, options: PlotOptions | None=None) -> SvgPlot:
        ...

    def export_csv(self, path: str | PathLike[str]) -> None:
        ...

    def export_svg(self, path: str | PathLike[str], projection_index: int, *, width: int=720, height: int=540) -> None:
        ...

    def export_session(self, path: str | PathLike[str]) -> None:
        ...

    def export_bundle(self, path: str | PathLike[str]) -> list[Path]:
        ...

    def diagnostic_archive(self) -> RunArchive:
        ...

    def diagnostic_archive_bytes(self, *, compression: Literal['deflated', 'stored']='deflated') -> bytes:
        ...

    def export_diagnostics(self, path: str | PathLike[str], *, compression: Literal['deflated', 'stored']='deflated') -> None:
        ...

    def write_workbook(self, path: str | PathLike[str], *, workbook_limits: WorkbookLimits | None=None) -> None:
        ...

def read_xray_workbook(path: str | PathLike[str], evaluator_id: str, evaluator_version: str, *, limits: XRayResourceLimits | None=None, workbook_limits: WorkbookLimits | None=None) -> XRayDomain:
    ...

def read_xray_diagnostic_archive(path: str | PathLike[str], *, limits: ArchiveLimits | None=None) -> RunArchive:
    ...

class XRayEvaluatorRegistry(Generic[MetadataT]):

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayEvaluatorRegistry[MetadataT]]:
        ...

    def __new__(cls) -> XRayEvaluatorRegistry[MetadataT]:
        ...

    @overload
    def register_evaluator_factory(self, id: str, version: str, factory: XRayEvaluatorFactory[MetadataT], *, inputs: None=None) -> None:
        ...

    @overload
    def register_evaluator_factory(self, id: str, version: str, factory: XRayInputEvaluatorFactory[MetadataT], *, inputs: XRayInputProvider) -> None:
        ...

    @overload
    def register_sampler_factory(self, id: str, version: str, factory: XRaySamplerFactory, *, inputs: None=None) -> None:
        ...

    @overload
    def register_sampler_factory(self, id: str, version: str, factory: XRayInputSamplerFactory, *, inputs: XRayInputProvider) -> None:
        ...

    @property
    def models(self) -> list[tuple[str, str]]:
        ...

    @property
    def sampler_policies(self) -> list[tuple[str, str]]:
        ...

    def bind_session(self, session: XRaySession[MetadataT]) -> None:
        ...

class XRayWorker(Generic[MetadataT]):

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayWorker[MetadataT]]:
        ...

    def __new__(cls) -> XRayWorker[MetadataT]:
        ...

    def start(self, kind: XRayJobKind, session: XRaySession[MetadataT], registry: XRayEvaluatorRegistry[MetadataT], *, seed: int=0) -> None:
        ...

    @property
    def is_busy(self) -> bool:
        ...

    @property
    def kind(self) -> XRayJobKind | None:
        ...

    @property
    def progress(self) -> XRayProgress | None:
        ...

    def cancel(self) -> None:
        ...

    def poll(self) -> CheckedXRayResult[MetadataT] | None:
        ...

    @property
    def completion_progress(self) -> XRayProgress | None:
        ...
```

## Native computation and commit behavior

Synchronous compute methods keep Python callbacks on the submitting thread.
They do not detach the interpreter or require a `Send` model.
Their native job control supplies actual completed progress in the returned holder.
Supplying both `control` and `maximum_seconds` is invalid.
The selected time allowance cannot exceed the domain resource limit.
Seeds are strict unsigned 64-bit integers.

Custom samplers require a custom policy ID.
The reserved `uniform` and `latin-hypercube` IDs always describe native code.
Native uniform accepts empty options.
Native Latin-hypercube accepts the Boolean `scramble` option.
Each sampler call receives an owned mixed projection box, exact count, per-call native-stream seed,
copied sampling policy, and cooperative control.
It returns `XRaySamplingOutcome`, not an unchecked array or dictionary.
The native engine checks exact count, dimension, finite coordinates, and inclusive bounds before evaluator work.
Reproducibility also requires deterministic custom callback behavior and unchanged declared inputs.

`set_optimization_options` starts from native SSO defaults and applies the supplied dictionary.
It does not merge unspecified fields from the previous options.
Projection plans report exact pairs, samples, evaluations, figures, numeric channel layout, and retained bytes.
Optimization plans cap scheduled row bounds independently of iteration limits and retain the largest uncapped batch.
Plans describe library-owned work; they do not enforce removed memory, evaluator-row, output, or per-panel caps.
Optimization candidates retain the actual native box SSO result when available.
Portable JSON does not contain those detailed arrays.

Compute and worker poll return `CheckedXRayResult`.
The holder retains the actual native candidate and producing stamp.
An evidence dictionary cannot be submitted to `commit()`.
Commit compares native identity, numerical revision, numerical settings, and current declared inputs.
It ignores display-only changes through native comparison rules.
Rejected commits preserve all existing evidence.
Optimization commit installs the candidate box and retains its accepted configuration separately.
Previous projections become historical when their numerical inputs no longer match.

`relabel_projections` computes the labels of the retained model projections again.
It calls neither the sampler nor the model.
Scope `labels` admits edits of performance activation, the requirement space, the marker criterion,
and the optimization options. The retained raw deficits stay valid for these edits.
Scope `labels-and-limits` also admits limit edits.
It converts the deficits of a group with changed limits again from the retained raw measures.
Use it only for an evaluator whose raw measures do not depend on the limits.
Any other edit, such as a bound, pair, parameter, or batch size, raises `ValueError`.
The candidate keeps the samples, seed, work plan, sampling diagnostics, and `evaluation_batches` of the model run.
Its `relabel` record names that run; `elapsed_seconds` is the relabel time.
`seed` drives only the Random marker criterion.
Commit the candidate with `commit()`, as any projection candidate.

The `reused` key is `None` unless the native window (or a native caller of `compute_projections_reusing`)
copied projections after an edit of box bounds only. The record then lists, for each earlier model run
that drew copied pairs, the pair indices, its seed, and its numerical configuration. The sampling,
batch, and evaluation counts of such a result count only the pairs that it evaluated. A restored
session keeps the record. The Python binding computes no reusing run itself.

Selection copies a cached full design and cached response channels.
It performs no model evaluation.
The native nearest-point metric normalizes each displayed coordinate by its design interval width.
Click coordinates must be finite and inside those intervals.
Selection and ordinary projection exports require current evidence.
Historical evidence remains inspectable through the result properties.

## Worker ownership and exception behavior

Worker registration is an explicit opt-in to background execution.
Factories construct fresh Python collaborators on the native worker thread.
Do not pass, capture, or return an existing unsendable native `Surrogate` instance.
A factory can construct such a model on its worker and close over it there.
The binding never marks an unsendable model as `Send` or transfers its native storage.

Plain factories declare no independent configuration-copy capability.
Manually attached live session observers remain live, so shared declared changes remain detectable.
Input-aware factories receive exactly the captured `XRayInputSnapshot`.
Construct coefficients from that argument.
Do not clone a later live model or retain mutable source coefficient references.
This author contract separates numerical inputs from runtime counters and caches.
Only selected registry providers participate in submission.
Other registered providers cannot fail an unrelated calculation.

`start()` binds selected registry observers to the original live session.
`bind_session()` performs that binding without starting a job.
Neither operation installs a synchronous evaluator callback.
The registry rejects duplicate IDs, empty IDs/versions, missing selected entries, and version mismatches.
Custom sampler registration also rejects reserved native IDs.

Each job receives its own `Arc<Mutex<Option<PyErr>>>` channel.
Live observer callbacks are rebound to that channel for the copied job domain.
The original session retains its separate observer channel.
Reading one worker cannot consume another worker's callback failure.
`poll()` raises the first original Python exception before translating a native failure.
Successful native results retain native evidence and provenance.

Native `poll_completion()` returns the original job result and an independent completion-time progress report.
The binding places that actual report in a successful worker candidate.
`worker.completion_progress` retains it after `poll()`, including when the job raises its original error.
The report freezes on worker return, so delayed polling cannot change its counts or elapsed time.
An independent native progress error leaves this evidence `None` and cannot replace the original job or Python error.
A successful new start clears the previous completion report.
The separate `worker.progress` property reports actual work while the job remains active or unread.
Retained session result getters use `progress=None`; they do not reconstruct a clock or counts.

Each worker owns at most one active or unread job.
`poll()` does not wait and returns `None` while incomplete or idle.
Inspect `is_busy` to distinguish those states.
`cancel()` requests a cooperative stop.
A cancelled running callback keeps worker ownership until it returns.
Dropping a worker requests cancellation and does not wait for that callback.
There is no hard interrupt for in-process Python or native model code.
No partial candidate is committed after cancellation or a deadline failure.

## Persistence and export limits

The `configuration` and `numerical_configuration` texts of an `XRayConfigurationStamp` hold stored observations
as one digest record instead of their values: `rows`, `design_columns`, `performance_columns`, `physical_columns`,
and `sha256`, the SHA-256 digest of the exact bits of every stored value. The native domain computes the digest once.
A stamp therefore stays small, and an edit of a stored-data domain serializes no stored value.
`configuration_json` of a result and the session JSON still hold every stored value.
A session with stored observations and retained evidence that was saved before stamps held the digest no longer
matches its stamps. Its import fails: a projection record raises `ValueError` as an inconsistent record, and
optimization evidence alone raises `RuntimeError` with the native stale-result message.

Portable session JSON uses native schema version 5. Other schemas are rejected.
Restoration loads bounded data only and creates no executable evaluator or sampler.
Restored declarations are data records, so matching inputs remain unverifiable until a live observer is bound.
Caller resource-limit changes retain historical producing settings instead of relabeling them current.
Portable optimization metrics remain available while detailed arrays stay `None`.
In-memory evaluator metadata retains original batch payloads, chunk lengths, and batch metadata.
Portable serialization keeps declarations and availability. It does not pickle or recreate opaque Python payloads.

Diagnostic archives retain actual live native optimization arrays and explicit missing metadata.
They preserve floating-point bit patterns, including signed infinity and signed zero.
Named numeric channels retain their original supported dtype rather than converting all arrays to float64.
Historical diagnostics remain exportable and carry historical status.
Portable-JSON-only restoration cannot recreate those arrays and diagnostic export then raises `ValueError`.
Diagnostic archives contain no executable model and do not support exact algorithm continuation.

`results_workbook()` returns the XLSX bytes of the results workbook of the current projections.
Sheet `Results` holds a header row and one row per projection row, panel by panel. The columns are `projection`
(the zero-based panel index), `x_variable` and `y_variable`, one design column per variable, `measure_<q>` per quantity
when the projections retain raw performance measures, `deficit_<q>` per quantity, `classification` (`Rejected`,
`PhysicallyInfeasible`, `Valid`, or `Bad`), and the Booleans `is_good_performance`, `is_physically_feasible`,
`is_valid`, and `model_rejected`. Rows continue on `Results 2`, `Results 3`, and so on after 1,048,575 data rows.
The last sheet, `Columns`, describes each results column: `column`, `kind`, `source`, `index`, and `unit`.
A nonfinite number is written as the text `inf`, `-inf`, or `nan`, because an XLSX number cell cannot hold it.
Names and units follow the spreadsheet-safe rule of `results_csv`, so a name such as `=y` never runs as a formula.
The call raises `RuntimeError` without current projections, and `ValueError` for more than 16,384 columns, a name with
a control character, or a text cell above 32,767 characters (the XLSX limits). `export_results_workbook(path)` writes
the same bytes to a new file. A rejected export creates no file, an existing destination raises `OSError`, and a failed
write removes the incomplete file. The cell table and the archive stay in memory, about twice the table size.
The results workbook is an export for reading in a spreadsheet program. It is not a configuration workbook:
`read_xray_workbook` does not read it back.

`projection_style()` returns the projection style of the session configuration as a `ProjectionStyle` mapping (see
`PLOTTING_INTERFACES.md`, "Styled projections"), with every field; an unset override is None. The requirement colors
and labels are the `violation_color` and `violation_text` of the performance quantities, in configuration order. With
the common bad class (`marker_criterion` None), the style has one requirement class, `BAD_COLOR` with the label
"Bad design". The display options replace the layer defaults key by key, in typographic points: `s` becomes the marker
`area`, `linewidths` the `edge_width`, `alpha` the `opacity`, and `facecolors` and `edgecolors` the `color`,
`filled`, and `outline` of a layer. `axes_labels` is None, because the labels depend on the pair.
`projection_svg_with_style(projection_index, style, *, options=None)` draws one current projection with any style,
such as `projection_style()`, an edited copy of it, or `{}` for the default style of `projection_svg`. With
`axes_labels` None, the axes take the labels of the pair's variables; without explicit `x_limits` and `y_limits`, they
span the design-space bounds of the pair. With the common bad class, every violated row draws in the first requirement
class, as the DesignOptPy X-Ray app merges the classes. `projection_svg` and the exports keep their own output.
`projection_style()` raises `ValueError` for invalid display options, for an `edgecolors` without `facecolors` or with
another color (the figure draws each mark in one color), and for a set window-only option: `draggable_lines_color`,
`draggable_line_options`, `patch_relative_width`, `patch_alpha`, or `patch_options`. Reset such an option to draw a
styled projection. The theory: a figure that silently dropped a requested key would differ from the window without a
signal, so a key that the figure cannot draw is an error. `projection_svg_with_style` raises `RuntimeError` without
current projections and `ValueError` for an invalid panel index, style key, or plot option.

CSV, session, SVG, bundle, diagnostic, results-workbook, and workbook exports refuse existing destination paths.
X-Ray has no encoded-output byte cap. Failed bundle cleanup remains active.
Portable JSON readers use `input_limits`, defaulting to 200 MiB before deserialization.
Diagnostic readers use independent `ArchiveLimits`; workbook readers retain `WorkbookLimits`.
The workbook contains the shared five-sheet schema plus its native configuration extension.
Workbook loading requires an explicit evaluator ID and version and never loads executable source code.
`read_xray_workbook` reads XLSX and OpenDocument spreadsheet (ODS) files. A path whose suffix is `.ods` in any letter
case is read as ODS; every other path is read as XLSX. `write_xray_workbook` writes XLSX only.
**Breaking.** The Other Options name `batch_size` is now `maximum_evaluation_batch_size`, the shared option name.
A workbook with a `batch_size` row fails as an unknown name. The configuration field `batch_size` keeps its name.

### Configuration fields set by the workbook

These `XRayConfig` fields reach Python through `configuration_json`, `XRayDomain.from_json`, and the session
configuration methods. They need no binding function. Saved records without a field read back with its default.

- `display`: the display options of the native window, one record per shared style option of the workbook:
  `plot_options_valid`, `plot_options_bad`, and `plot_options_physically_infeasible` (marker keys `marker`, `s`,
  `facecolors`, `edgecolors`, `linewidths`, `alpha`); `plot_options_intervals`, `plot_options_box`, and
  `draggable_line_options` (line keys `color`, `linewidth`, `linestyle`, `alpha`); `axis_labels_options` (`fontsize`,
  `color`); `legend_options` (`fontsize`); `draggable_lines_color`; `patch_relative_width`; `patch_alpha`; and
  `patch_options` (`facecolor`, `edgecolor`, `linewidth`). Each key is `null` by default, which keeps the native style.
  Sizes are in points (1/72 inch). The JSON record rejects unknown keys. The display options change no sample, label,
  count, or result, so they are not numerical inputs and never make evidence stale.
- `performance_deficit_options` and `physical_deficit_options`: the normalization and weights of the conversion of
  raw measures to deficits, with the keys `normalization_factor` (one entry or one per quantity; `null` selects the
  automatic scale; default `[null]`), `weight` (default `[1.0]`), `weight_lower_limit`, and `weight_upper_limit`
  (default `null`: use `weight`). They are numerical inputs. Only the native measures evaluator, stored observations,
  and the limit relabel apply them. A custom evaluator that returns deficits ignores them.
- `marker_criterion`: the rule that picks the one requirement marker of a bad sample with several violations.
  `null` computes exactly as `"worst"`, and the window then draws every bad sample in one common class, "Bad design".
  The numerical configuration writes `null` as `"worst"`, so a switch between them keeps evidence current.
  A workbook cannot set `null`: the writer leaves the row out, and the workbook reads back as `"worst"`.
- `source_workbook`: the identity of the workbook file that the configuration was read from, as `path`, `size_bytes`,
  `modified_utc` (`YYYY-MM-DDTHH:MM:SS.fffffffffZ`, or `null` outside the years 1970 to 9999), and `sha256`.
  It is provenance, not a numerical input, so it never makes evidence stale. Only the workbook file readers set it;
  a configuration built in code has `null`.
All workflows remain headless.

## Owned tests and qualification boundary

`tests/test_xray_sessions.py` protects copied evidence, frozen/shared declarations, native stale commits,
checked sampling, strict controls, portable data, workbook export, and real native optimization diagnostics.
`tests/test_xray_jobs.py` protects worker-thread construction, captured inputs, per-job exception identity,
sampler reports, cooperative cancellation ownership, and submission preflight.
These additions require a newly compiled and installed extension.
Historical devwheel4 results do not qualify these modules.

## Release-note fragment

Added native headless XRay sessions with checked candidates, declared-input currentness, configuration-clone submission,
cached selection, native optimization evidence, bounded persistence, workbook exchange, CSV/SVG/bundle exports, and diagnostic archives.
Added explicit worker factories with captured input declarations, separate per-job Python exception channels,
native job ownership, cooperative cancellation, and optional truthful progress evidence.
Added selectable native/custom projection policies with checked owned sample returns and optional predictor-work reports.

## Stored observations as the exclusive source

`XRaySampleData` owns nonempty aligned observations. Designs are finite matrices.
Direct measure matrices reject NaN and preserve signed infinity as explicit rejection evidence.
Omitted physical measures become an aligned zero-column matrix.
Optional column names are unique. Getters return independent array and list copies.

`aligned(variable_names, quantity_names)` copies columns into declared record order.
Missing, unknown, or repeated names fail. Column positions never silently replace named meaning.

```python
class XRaySampleData:
    def __new__(cls, design_samples: ArrayLike, performance_measures: ArrayLike, *, physical_measures: ArrayLike | None=None, variable_names: Sequence[str] | None=None, quantity_names: Sequence[str] | None=None) -> XRaySampleData: ...
    @property
    def number_rows(self) -> int: ...
    @property
    def design_samples(self) -> FloatArray: ...
    @property
    def performance_measures(self) -> FloatArray: ...
    @property
    def physical_measures(self) -> FloatArray: ...
    @property
    def variable_names(self) -> list[str]: ...
    @property
    def quantity_names(self) -> list[str]: ...
    def aligned(self, variable_names: Sequence[str], quantity_names: Sequence[str]) -> XRaySampleData: ...
```

`XRayDomain.from_stored_data(sample_data)` needs no configuration. The design space is each observed range, extended by 2 percent of the range at each end.
A constant column has the half-width `max(abs(value), 1) / 2`. Omitted quantity limits are infinite, and colors follow the Okabe-Ito palette.
Keywords override the design space, the solution box, the limits, the colors, and the projection pairs.
`XRayDomain.from_samples(sample_data, configuration)` takes the complete native JSON configuration.
The configuration declares names, outer and solution bounds, raw measure limits, and physical requirement widths.
The constructor aligns columns and selects the stored source. It clears the model identity.
`domain.source_mode` returns `"model"` or `"stored"`. The two sources are mutually exclusive.

`domain.stored_evaluation()` converts stored direct measures through the declared requirements.
It returns `XRayEvaluation[None]` and makes no model call.
`compute_xray_projections(domain)` needs no evaluator for a stored source.
Supplying an evaluator in stored mode fails; omitting one in model mode also fails.
`XRaySession.compute_projections()` supports stored domains without evaluator or sampler factories.

Stored panels filter the original rows by hidden-coordinate intervals and declared design bounds.
They retain each original row index in `XRayProjection.source_indices`; model panels return `None` there.
Work plans report `source_mode` and `per_pair_counts`. Stored counts can differ between panels.
Model plans retain an empty `per_pair_counts` list. Stored plans report zero evaluator work.
Deadlines remain cooperative. The retired constant `hard_deadline_enforced` field is absent.

Both the domain and session expose `trim_stored_box(options=None, seed=0, measure=None, ordering=None, trimmer=None)`.
The operation reuses native box trimming on the existing rows and returns `XRayStoredBoxResult`.
The three optional callables replace the built-in strategies with the call protocols of `optimize_box`:
`measure(box, fraction)` returns a finite nonnegative box measure, `ordering(scores)` returns complete local
permutations of the invalid trim rows, and `trimmer(samples, viable, orders, candidate, options)` returns a `TrimResult`.
None keeps the built-in strategy, so a call without them gives the plain trim. When every trim row is valid, `ordering`
and `trimmer` are not called, and `measure` is called once, with `fraction=1.0`, for the valid-row extent. A value
that is not callable raises `TypeError` before any trim work. A custom measure without a custom trimmer needs one
trimming worker, because it runs on the calling thread; otherwise the call raises `ValueError`.
The first exception of a strategy is raised unchanged. Native checks of a trimmer reply raise `ValueError`:
the passes must lie within the pass cap, the box must lie within the valid-row extent, and the measure must be finite
and nonnegative.
It does not mutate the session, call a model, or sample new designs.
Its result describes observed rows only and proves no feasibility between those rows.
Model `compute_optimization()` rejects stored mode and directs callers to this operation.
A worker `start("optimization", ...)` on a stored session runs this trim with the stored defaults. Its result has `kind="stored-trim"`, and `commit` installs its box.
When every row in the valid-row extent is valid, the trimmer does not run and the result reports zero passes.

```python
class XRayStoredBoxResult(TypedDict):
    candidate_box: DesignBox
    initial_box: DesignBox
    number_stored_rows: int
    total_valid_rows: int
    number_valid_rows: int
    number_other_rows: int
    trimming_complete: bool
    trimming_passes: int
    final_measure: float
    selected_measure: float
    options: BoxSsoOptions
```

Natively, a stored panel holds only its source row indices into one shared evaluation of every stored row.
The `XRayProjection` dictionary still holds the rows of the panel as arrays: the binding copies them.
Session schema version 5 retains the source and row provenance. It writes the observations once, in the
session configuration, the deficits and labels of every stored row once, and the source indices of each panel.
The source mode does not turn stored observations into callable predictions or a graphical interface.

### Inspect retained X-Ray evaluations

`XRayEvaluation.evaluation` returns an independent normalized deficit evaluation.
`performance_measure` and `physical_measure` return copied raw measures, or `None` when unavailable.
An available physical group with no requirements remains a zero-column array.
These getters inspect retained data. They make no evaluator call and do not change the stored observation source.
