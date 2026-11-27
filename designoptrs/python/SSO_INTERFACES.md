# Native region and solution-space interfaces

This file supplies coordinator integration fragments. The extension owns the numerical work.
The Python facade supplies names and static types. It must not reimplement numerical algorithms.

All numeric scalar controls use the strict binding helpers. They reject Boolean and complex numeric values.
Integer counts reject Boolean values. Boolean scalar controls require actual Boolean scalars.
Real numeric arrays accept Boolean arrays as numeric arrays, with float64 conversion.
Membership labels and corner directions require Boolean arrays. Numeric truthiness is not a label contract.
Every callback array and result array owns copied storage. Editing those arrays cannot change native state.
Callback exceptions preserve the original Python exception object and traceback.

Native enum tags use hyphenated names, and requirement spaces are exactly `Omega0` to `Omega3`. Arbitrary strings retain their exact contents.
Signed infinity keeps its numerical meaning. Unrequested or unavailable optional evidence stays None.
No result adds a global success flag. Native termination, geometry status, and search completion remain distinct.

## Region and component signatures

```python
class CandidateRegion:
    @staticmethod
    def box_region(domain: DesignBox, candidate: DesignBox | None = None, *, options: BoxRegionOptions | None = None) -> CandidateRegion: ...
    @staticmethod
    def fit_box(domain: DesignBox, samples: ArrayLike, inside: ArrayLike, *, options: BoxRegionOptions | None = None) -> CandidateRegion: ...
    @staticmethod
    def fit_hull(domain: DesignBox, samples: ArrayLike, inside: ArrayLike, *, geometry_work: GeometryWorkPolicy | None = None) -> CandidateRegion: ...
    @staticmethod
    def planar(domain: DesignBox, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]], *, candidate: DesignBox | None = None, variant_score: bool = False) -> CandidateRegion: ...
    @staticmethod
    def corner_removal(domain: DesignBox, cuts: Sequence[tuple[ArrayLike, ArrayLike]], *, candidate: DesignBox | None = None, variant_score: bool = False) -> CandidateRegion: ...
    kind: Literal["bounding-box", "convex-hull", "planar", "corner-removal", "dynamic"]
    bounds: DesignBox
    sampling_box: DesignBox
    membership_box: DesignBox | None
    definition: RegionDefinition | None
    def classify(self, samples: ArrayLike) -> RegionClassification: ...
    def contains(self, samples: ArrayLike) -> BooleanArray: ...
    def expanded(self, rate: float, *, geometry_work: GeometryWorkPolicy | None = None) -> CandidateRegion: ...
    def exact_measure(self, *, geometry_work: GeometryWorkPolicy | None = None) -> float | None: ...
    def geometry_change(self, other: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None = None) -> RegionGeometryEvidence: ...
    def is_subset(self, container: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None = None) -> bool: ...
    def convex_hull_evidence(self, tolerance: float = 1e-9, fixed_variables: ArrayLike | None = None, *, maximum_candidates: int | None = 1000000) -> PlanarHullEvidence: ...

class ComponentLayout:
    def __init__(self, indices: Sequence[Sequence[int]], dimension: int, require_complete: bool = True) -> None: ...
    indices: list[list[int]]
    dimension: int
    n_components: int
    require_complete: bool
    def project_box(self, bounds: DesignBox, component: int) -> DesignBox: ...

def sample_region(region: CandidateRegion, count: int, *, method: Literal["native", "rejection", "hit-and-run"] = "rejection", options: RegionSamplingOptions | HitAndRunOptions | None = None, seed: int = 0) -> RegionSamplingResult: ...
def estimate_region_measure(region: CandidateRegion, *, options: MeasureOptions | None = None, geometry_work: GeometryWorkPolicy | None = None) -> MeasureEstimate: ...
def component_sso_defaults() -> ComponentSsoOptions: ...
def component_phase_iterations(*, options: ComponentSsoOptions | None = None) -> tuple[int, int]: ...
def initialize_component_regions(initial: DesignBox, domain: DesignBox, layout: ComponentLayout, kinds: Sequence[str] | None = None, *, geometry_work: GeometryWorkPolicy | None = None) -> list[CandidateRegion]: ...
def optimize_components(evaluator: Callable[[FloatArray], DesignEvaluation], initial_regions: Sequence[CandidateRegion], domain: DesignBox, layout: ComponentLayout, *, options: ComponentSsoOptions | None = None, seed: int = 0, progress: Callable[[ComponentIterationRecord], bool] | None = None, trimmer: ComponentWholeTrimmer | None = None, cut_ranker: ComponentCutRanker | None = None, component_ranker: ComponentCutRanker | None = None, pass_ranker: ComponentPassRanker | None = None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None = None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation]], object] | None = None) -> ComponentOptimizationResult: ...
def optimize_components_from_box(evaluator: Callable[[FloatArray], DesignEvaluation], initial: DesignBox, domain: DesignBox, layout: ComponentLayout, *, kinds: Sequence[Literal["bounding-box", "convex-hull", "planar", "corner-removal"]] | None = None, options: ComponentSsoOptions | None = None, seed: int = 0, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation]], object] | None = None) -> ComponentOptimizationResult: ...
def trim_components(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, *, options: ComponentTrimmingOptions | None = None, seed: int = 0) -> ComponentTrimResult: ...
def sample_individual_feasible(regions: Sequence[CandidateRegion], layout: ComponentLayout, count: int, *, options: RegionSamplingOptions | None = None, seed: int = 0, sample_design_space: bool = False, maximum_evaluations_per_component: int | None = None, require_complete_component_partition: bool = True, sampler: Callable[[DesignBox, int, int], ArrayLike] | None = None) -> RegionSamplingResult: ...
def sample_all_feasible(regions: Sequence[CandidateRegion], layout: ComponentLayout, count: int, *, options: RegionSamplingOptions | None = None, sample_design_space: bool = False, seed: int = 0, sampler: Callable[[DesignBox, int, int], ArrayLike] | None = None) -> RegionSamplingResult: ...
def sample_component_shapes(regions: Sequence[CandidateRegion], layout: ComponentLayout, *, shape_type: Literal["simple", "advanced"] = "advanced", options: RegionSamplingOptions | None = None, seed: int = 0) -> RegionSamplingResult: ...
```

Region domains need finite positive widths. Seed boxes may contain fixed coordinates.
`optimize_components_from_box` starts from a numeric DesignBox seed and one region kind per component.
It checks the effective growth options before converting the seed into regions. A zero-width seed needs positive effective growth.
The seed defines no earlier solution space, so the first accepted batch makes no geometry comparison and cannot converge.
optimize_components accepts explicit region sequences. Those inputs have no numeric seed check.
A hull needs full-dimensional inside evidence. Degenerate evidence raises RuntimeError with geometry_status.
`HullRegionOptions(fast_trial_membership=True)` lets component trimming rank hull proposals from a guarded or a single-fit shortcut instead of the full update.
It is off by default, because a skipped fit can fail without a record. See "Component trial-work counters" below.
`BoxRegionOptions(keep_defining_rows_only=True)` and `HullRegionOptions(keep_defining_rows_only=True)` keep only the evidence
rows that define the box or hull record after each full update: the face or vertex rows, the coordinate extrema of the inside
rows, the box shape rows, and for a hull the rows that place its classification planes. The update itself keeps its geometry
and membership, and the evidence no longer grows with the iteration count. Default false keeps every row.
Tradeoff: later updates see fewer earlier rows, so later regions, measures, and statuses can differ (solution quality),
and `definition` holds fewer rows. Hull growth already keeps only the grown vertex rows.
`BoxRegionOptions(sampling_box_slack=s)` and `HullRegionOptions(sampling_box_slack=s)` (default `0`, a real in `[0, 1]`)
widen the proposal box from the fitted geometry toward the nearest outside evidence; `s = 1` reaches it. The slack
changes proposals, not membership: `classify`, `membership_box`, the measure, trimming, and geometry comparisons stay
those of the fitted geometry. Tradeoff: samplers can propose designs that the evidence labeled outside, so the
acceptance rate of rejection sampling falls. `MeasureOptions(evaluation_batch_size=k)` classifies the Monte Carlo rows in
calls of at most `k` rows (None, one call); for the native regions the estimate does not change, and the estimate echoes
`k`. `GeometryWorkPolicy(linear_program_tolerance=t)` (default `1e-9`, a real in `[1e-10, 1e-3]`) is the feasibility
tolerance of the convex-comparison programs.
Planar cuts retain `(point - anchor) dot (inward_normal / normalization) >= 0`, with native roundoff allowance.
Corner cuts remove a point only when every directed anchor inequality is strict.

Rejection sampling returns independent uniform region samples. Hit-and-run uses an exact-chord Markov chain.
Finite burn-in and thinning do not prove mixing or independence. Work caps return partial rows and truthful termination.
A zero Monte Carlo measure estimate does not prove an empty region. Its standard error is an estimate.

The native phase planner resolves optional iteration counts. None/None resolves to 20/20 without row budgets.
The binding calls phase_iterations(). It does not duplicate phase resolution.
Source phase and growth policies remain defaults. Native alternatives are explicit options.
Restricted trimming searches can select smaller regions. Count ranking avoids optional trial measure work.
Shape and padding rows are auxiliary geometric evidence. They do not become model evaluations.

## Exact dictionary fields

Options are partial overrides. Use total=False for their TypedDict declarations.
Defaults dictionaries contain every option. Results contain every listed field, with explicit None where annotated.
The exception is `workers`, a positive thread count for native work. It is an input only: defaults and results omit it,
because no result depends on it. `PlanarTrimmingOptions.workers` (default 1) builds the planar proposals of one target
on that many threads, one normal per work item. A target with fewer than 8192 row-normal pairs stays serial.
`ComponentTrimmingOptions.workers` (default 1) runs the hull trials of one target in component trimming and leanness
on that many threads. It applies to convex hulls without a `cut_ranker` and without `fast_trial_membership`.
The worker threads never call Python. Proposals, cuts, masks, regions, counts, statuses, and errors are the same
for every count; only elapsed times change.
CountSchedule input also accepts an integer or a repeat-last integer sequence.
Its effective output is `{"fixed": int}` or `{"values": list[int]}`.

```python
from typing import Literal, NotRequired, TypedDict
from collections.abc import Callable, Sequence
from numpy.typing import ArrayLike, NDArray
import numpy as np

FloatArray = NDArray[np.float64]
BooleanArray = NDArray[np.bool_]
CountSchedule = int | Sequence[int] | dict[Literal["fixed"], int] | dict[Literal["values"], list[int]]

class RegionDefinition(TypedDict):
    samples: FloatArray
    is_inside: BooleanArray
    is_shape: BooleanArray

class RegionClassification(TypedDict):
    is_inside: BooleanArray
    score: FloatArray

class GeometryWorkPolicy(TypedDict, total=False):
    maximum_facets: int | None
    maximum_cells: int | None
    maximum_linear_programs: int | None
    maximum_linear_program_iterations: int
    precision_digits: int
    maximum_combinations: int | None
    planar_vertex_method: Literal["enumeration", "incremental"]
    linear_program_tolerance: float

class RegionSamplingOptions(TypedDict, total=False):
    maximum_evaluations: int | None
    maximum_batches: int | None
    maximum_refill_batch_size: int | None
    adaptive_batch_size: bool
    maximum_padding: int
    retain_history: bool

class HitAndRunOptions(TypedDict, total=False):
    burn_in: int
    thinning: int
    maximum_direction_attempts: int
    maximum_seed_proposals: int
    initial_point: FloatArray | None
    maximum_proposals: int | None
    maximum_transitions: int | None
    retain_history: bool

class RegionSamplingRecord(TypedDict):
    accepted: int
    proposals: int
    batches: int

class RegionSamplingResult(TypedDict):
    samples: FloatArray
    padding_samples: FloatArray
    requested: int
    attempted_count: int
    batches: int
    direction_draws: int
    termination: Literal["complete", "proposal-limit", "batch-limit", "no-seed", "direction-limit"]
    history: list[RegionSamplingRecord] | None
    elapsed_seconds: float

class MeasureOptions(TypedDict, total=False):
    number_samples: int | None
    seed: int
    maximum_membership_rows: int | None
    prefer_exact: bool
    refresh: bool
    confidence_level: float
    evaluation_batch_size: int | None

class MeasureEstimate(TypedDict):
    value: float | None
    sample_count: int
    evaluations: int
    seed: int
    standard_error: float | None
    exact: bool
    inside_count: int | None
    confidence_level: float
    fraction_interval: tuple[float, float] | None
    measure_interval: tuple[float, float] | None
    cache_hit: bool
    evaluation_batch_size: int | None

class PlanarTrimmingOptions(TypedDict, total=False):
    reference_designs: Literal["all", "keep", "boundary", "center"]
    trimming_slack: float
    consider_only_keep_in_slack: bool
    normalize_variables: bool
    tolerance: float | None
    maximum_candidates: int | None
    workers: int

class CornerTrimmingOptions(TypedDict, total=False):
    corners_to_test: Literal["all", "away"]
    trimming_slack: float
    consider_only_keep_in_slack: bool
    normalize_variables: bool
    maximum_candidates: int | None

class DesignLabels(TypedDict):
    score: FloatArray
    is_good_performance: BooleanArray
    is_physically_feasible: BooleanArray
    is_acceptable: BooleanArray
    is_useful: BooleanArray

class RandomProvenance(TypedDict):
    algorithm: str
    seed: int

class ComponentTrimmingOptions(TypedDict, total=False):
    ranking: Literal["sample-counts", "viable-then-measure"]
    passes: Literal["single", "full", "reduced"]
    order: Literal["score-ascending", "score-descending", "score-ascending-then-descending", "random"]
    maximum_passes: int | None
    planar: PlanarTrimmingOptions
    corner: CornerTrimmingOptions
    geometry_work: GeometryWorkPolicy
    measure: MeasureOptions
    retain_diagnostics: bool
    workers: int
    defer_leanness_updates: bool
    leanness_order: Literal["score-ascending", "score-descending", "random"]

class ComponentSsoOptions(TypedDict, total=False):
    sample_schedule: CountSchedule | None
    exploration_samples: CountSchedule | None
    consolidation_samples: CountSchedule | None
    minimum_padding_schedule: CountSchedule | None
    maximum_padding_schedule: CountSchedule | None
    maximum_exploration_evaluations: int | None
    maximum_consolidation_evaluations: int | None
    fixed_exploration_iterations: bool
    fixed_consolidation_iterations: bool
    consolidation_purity: float
    exploration_purity: float
    exploration_geometry_tolerance: float
    save_geometry_change: bool
    do_not_adapt_on_full_purity: bool
    minimum_purity_for_adaptation: float
    maximum_purity_for_adaptation: float
    minimum_growth_factor: float
    maximum_growth_factor: float
    growth_adaptation: Literal["linear", "volume", "volume-conservative"]
    minimum_growth_exponent: float
    apply_leanness: Literal["always", "end-only", "never"]
    use_padding: bool
    minimum_padding: int
    maximum_padding: int | None
    shape_exploration: Literal["simple", "advanced"] | None
    shape_consolidation: Literal["simple", "advanced"] | None
    shape_samples_useful_exploration: bool
    shape_samples_useful_consolidation: bool
    reuse_previous_samples: bool
    maximum_reused_samples: int | None
    retain_padding_samples: bool
    retain_shape_samples: bool
    retain_trimming_samples: bool
    requirement_space: Literal["Omega0", "Omega1", "Omega2", "Omega3"]
    number_samples: int
    maximum_iterations: int | None
    maximum_exploration_iterations: int | None
    maximum_consolidation_iterations: int | None
    maximum_function_evaluations: int | None
    growth_rate: float
    adaptive_growth: bool
    minimum_growth_rate: float
    maximum_growth_rate: float
    target_accepted_fraction: float
    minimum_purity_reset: float
    sampling: RegionSamplingOptions
    trimming: ComponentTrimmingOptions
    retain_iterations: bool
    retain_samples: bool
    retain_evaluations: bool
    retain_regions: bool
    retain_trimming: bool
    save_evaluation_metadata: bool
    performance_scoring: DeficitScoringOptions
    performance_weights: ArrayLike | None

class ComponentCutRecord(TypedDict):
    component: int
    target: int
    anchor: int | None
    retained_viable: int
    residual_exclusions: int
    weighted_measure: float | None
    measure_status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    viable_volume: float | None

class ComponentTrimResult(TypedDict):
    timings: TrimmingTimings | None
    candidate_regions: list[CandidateRegion]
    is_inside: BooleanArray
    measure: float | None
    viable_volume: float | None
    retained_viable: int
    residual_exclusions: int
    residual_exclusion_indices: list[int]
    all_requested_exclusions_removed: bool
    stopped_at_pass_cap: bool | None
    passes_completed: int
    candidates_evaluated: int
    search_complete: bool
    status: Literal["complete", "work-limit", "geometry-unavailable", "completion-unavailable"]
    geometry_status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    diagnostics: list[ComponentCutRecord] | None
    unavailable_trials: int
    shortcut_trials: int
    rank_deficient_trials: int

class ComponentTrimData(TypedDict):
    samples: FloatArray
    acceptable: BooleanArray
    useful: BooleanArray
    score: FloatArray
    is_auxiliary: BooleanArray

class ComponentLeannessResult(TypedDict):
    candidate_regions: list[CandidateRegion]
    is_inside: BooleanArray
    protected_rows: int
    residual_removals: int
    candidates_evaluated: int
    cuts_applied: int
    search_complete: bool
    status: Literal["complete", "work-limit", "geometry-unavailable", "completion-unavailable"]
    geometry_status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    measure: float | None
    diagnostics: list[ComponentCutRecord] | None
    elapsed_seconds: float
    unavailable_trials: int
    shortcut_trials: int
    rank_deficient_trials: int
    combined_updates: int
    per_removal_updates: int
    combined_update_fallbacks: int

class ComponentGeometryEvidence(TypedDict):
    change: float | None
    complete: bool
    status: Literal["complete", "work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"]
    metric: Literal["box_endpoints", "convex_hausdorff", "corner_exposed_faces", "empty_set_convention", "provider_defined"]
    planned_linear_programs: int
    linear_programs: int
    linear_program_iterations: int
    geometry_cells: int
    numerical_tolerance: float | None
    native_work_applicable: bool
    provider_metric: str | None
    provider_work: DynamicWorkEvidence | None

class IterationTimings(TypedDict):
    adapt_growth_rate: float | None
    grow: float | None
    generate: float | None
    evaluate: float | None
    label: float | None
    count: float | None
    shape: float | None
    prepare: float | None
    trimming_order: float | None
    trim: float | None
    leanness: float | None
    measure: float | None
    convergence: float | None
    total: float

class FinalizationTimings(TypedDict):
    leanness: float | None
    total: float

class SsoOperationSummary(TypedDict):
    total_evaluations: int
    exploration_evaluations: int
    consolidation_evaluations: int
    exploration_iterations: int
    consolidation_iterations: int
    total_budget_exhausted: bool
    exploration_budget_exhausted: bool
    consolidation_budget_exhausted: bool
    exploration_iterations_exhausted: bool
    consolidation_iterations_exhausted: bool
    purity_satisfied: bool
    converged_exploration: bool
    converged_consolidation: bool
    last_batch_invalid: bool
    trimming_search_incomplete: bool

class ChaChaGeneratorState(TypedDict):
    seed: list[int]
    stream: int
    word_pos: int

class TrimmingTimings(TypedDict):
    propose: float
    rank: float
    apply: float

class ComponentIterationRecord(TypedDict):
    trimming_timings: TrimmingTimings | None
    trimming_strategy_work: ComponentStrategyWork | None
    phase_converged: bool
    geometry_evidence: list[ComponentGeometryEvidence]
    generated_padding: int
    used_padding: int
    shape_samples_count: int
    reused_samples: int
    padding_samples: FloatArray | None
    shape_samples: FloatArray | None
    trimming_data: ComponentTrimData | None
    leanness_search_complete: bool | None
    leanness_candidates: int
    leanness_cuts: int
    leanness_shortcut_trials: int
    leanness_rank_deficient_trials: int
    leanness_combined_updates: int | None
    leanness_per_removal_updates: int | None
    leanness_combined_update_fallbacks: int | None
    leanness: ComponentLeannessResult | None
    iteration: int
    phase: Literal["exploration", "consolidation"]
    number_samples: int
    number_acceptable: int
    number_good: int
    number_physically_feasible: int
    number_useful: int
    number_joint: int
    purity: float
    growth_rate: float | None
    growth_rate_update: GrowthRateUpdate | None
    growth_rate_after_rollback: float | None
    rolled_back: bool
    measures_before: list[MeasureEstimate]
    measures_after: list[MeasureEstimate]
    regions_before: list[CandidateRegion] | None
    regions_after: list[CandidateRegion] | None
    samples: FloatArray | None
    evaluation: DesignEvaluation | None
    evaluation_metadata: object | None
    labels: DesignLabels | None
    trimming: ComponentTrimResult | None
    trimming_status: Literal["complete", "work-limit", "geometry-unavailable", "completion-unavailable"] | None
    trimming_search_complete: bool | None
    residual_exclusions: int | None
    residual_exclusion_indices: list[int] | None
    all_requested_exclusions_removed: bool | None
    trimming_passes: int
    trimming_candidates: int
    trimming_shortcut_trials: int
    trimming_rank_deficient_trials: int
    sampler_proposals: int
    timings: IterationTimings

class ComponentOptimizationResult(TypedDict):
    trimming_strategy_work: list[ComponentStrategyWork]
    final_leanness_status: Literal["complete", "work-limit", "geometry-unavailable", "completion-unavailable"] | None
    final_leanness: ComponentLeannessResult | None
    geometry_linear_programs: int
    geometry_linear_program_iterations: int
    geometry_cells: int
    leanness_candidates: int
    leanness_cuts: int
    leanness_combined_updates: int | None
    leanness_per_removal_updates: int | None
    leanness_combined_update_fallbacks: int | None
    initial_regions: list[CandidateRegion]
    design_space: DesignBox
    component_layout: ComponentLayout
    candidate_regions: list[CandidateRegion]
    options: ComponentSsoOptions
    iterations: list[ComponentIterationRecord]
    n_iterations: int
    evaluated_rows: int
    evaluation_batches: int
    sampler_proposals: int
    termination_reason: SsoTerminationReason
    termination_reasons: list[SsoTerminationReason]
    has_useful_retained_evidence: bool
    geometry_status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    final_measure: float | None
    final_component_measures: list[MeasureEstimate]
    elapsed_seconds: float
    random_provenance: RandomProvenance | None
    provider_geometry_work: list[DynamicWorkEvidence | None]
    effective_options: ComponentSsoOptions
    evaluator_snapshot: object | None
    operation_summary: SsoOperationSummary
    finalization_timings: FinalizationTimings
    initial_rng_state: ChaChaGeneratorState | None

```

Box and component runs report the same fourteen stage names in `timings`; a stage that did not run is `None`,
and a recorded `0.0` is a measured duration. `operation_summary` holds the evaluated rows and batches per phase and the
independent stopping facts, also without history. `finalization_timings` holds the final processing after the phase
loops. `initial_rng_state` is the ChaCha8 key, stream, and word position of the run generator before its first draw.
`effective_options` are the settings that the run executed, with the allocated phase limits.
`DesignEvaluation(..., metadata=obj)` attaches one object to a batch. With `save_evaluation_metadata` (or
`save_evaluation`), each iteration record returns that object, shared and not copied, in `evaluation_metadata`.
`evaluator_snapshot=f` of `optimize_box`, `optimize_components`, and `optimize_components_from_box` calls
`f(evaluator)` once, after the input checks and before the first batch, also when no batch runs. The result key
`evaluator_snapshot` is the returned object itself, not a copy; without `f` it is `None`. An exception of `f`
propagates unchanged and stops the run. Theory: the snapshot records evaluator state (for example a call count or
model parameters) as it was when the run started, so a later change of the evaluator does not change the record.
Trim results and component iteration records report `all_requested_exclusions_removed`: True when
`residual_exclusion_indices` is empty, False when a requested exclusion remains inside the selected geometry, and
`None` in an iteration record whose trimming did not run.
`sample_all_feasible` draws complete designs that every component region accepts at once: joint uniform draws in the
product, at the cost of the product of the component acceptance rates. Each proposed design counts one membership test
per component, and a work limit returns no partial rows. `ComponentLayout(..., require_complete=False)` accepts a
partial layout for the samplers; `sample_individual_feasible` then needs `require_complete_component_partition=False`.

## Integration release note

Added checked native candidate-region construction, classification, expansion, sampling, and measure interfaces.
Added ordered component layouts, native phase planning, component sampling, trimming, and optimization interfaces.
Results retain native work counts, elapsed times, geometry failures, optional diagnostics, and original callback exceptions.
Evidence conversion preserves signed infinity, Boolean and integer dtypes, zero axes, and None.
These additions do not establish complete parity with DesignOptPy.

## Stateful composite evaluators

```python
class NativeEvaluator:
    @staticmethod
    def prediction(performance: Callable[[FloatArray], ArrayLike] | None = None, physical: Callable[[FloatArray], ArrayLike] | None = None, *, performance_default: ArrayLike | None = None, physical_default: ArrayLike | None = None, performance_conversion: DeficitConversionOptions | None = None, physical_conversion: DeficitConversionOptions | None = None, performance_range: PredictionRange | DesignBox | Literal["unrestricted", "reject-all"] | None = None, physical_range: PredictionRange | DesignBox | Literal["unrestricted", "reject-all"] | None = None, retain_diagnostics: bool = False) -> NativeEvaluator: ...
    @staticmethod
    def leaf(callback: Callable[[FloatArray], DesignEvaluation]) -> NativeEvaluator: ...
    @staticmethod
    def multi_fidelity(low: NativeEvaluator, high: NativeEvaluator, decision: Callable[[FloatArray, DesignEvaluation], ArrayLike], *, physical_policy: Literal["verify-all", "trust-low-fidelity"] = "trust-low-fidelity", retain_evaluations: bool = False) -> NativeEvaluator: ...
    @staticmethod
    def compensation(base: NativeEvaluator, a_mask: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, options: CompensationOptions | None = None, precomputed_designs: ArrayLike | None = None, distance: Callable[[FloatArray, FloatArray], float] | None = None, distance_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, scorers: ScorerCallbacks | None = None, start_batch_row_metadata: StartBatchRowMetadata | None = None) -> NativeEvaluator: ...
    def __call__(self, samples: ArrayLike) -> DesignEvaluation: ...
    diagnostics: MultiFidelityDiagnostics | CompensationDiagnostics | FastForwardDiagnostics | None

def compensation_defaults() -> CompensationOptions: ...

# Existing positional arguments and keywords retain their current meaning.
def optimize_box(evaluator: Callable[[FloatArray], DesignEvaluation] | NativeEvaluator, initial: DesignBox, domain: DesignBox, *, options: BoxSsoOptions | None = None, seed: int = 0, progress: Callable[[BoxIteration], bool] | None = None, measure: Callable[[DesignBox, float], float] | None = None, sampler: Callable[[DesignBox, int, int], ArrayLike] | None = None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None = None, growth_adaptation: Callable[[float, float, int, float], float] | None = None, geometry_change: Callable[[DesignBox, DesignBox], float] | None = None, scorers: PerformanceScorerCallbacks | None = None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None = None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None = None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation] | NativeEvaluator], object] | None = None) -> BoxOptimizationResult: ...

class BoxOptimizationResult(TypedDict):
    initial_design: DesignBox
    design_space: DesignBox
    candidate_box: DesignBox
    options: BoxSsoOptions
    iterations: list[BoxIteration]
    n_iterations: int
    evaluated_rows: int
    evaluation_batches: int
    termination_reason: SsoTerminationReason
    termination_reasons: list[SsoTerminationReason]
    has_useful_retained_evidence: bool
    final_measure: float
    domain_measure: float | None
    elapsed_seconds: float
    random_provenance: RandomProvenance | None
    effective_options: BoxSsoOptions
    evaluator_snapshot: object | None
    operation_summary: SsoOperationSummary
    finalization_timings: FinalizationTimings
    initial_rng_state: ChaChaGeneratorState | None
```

NativeEvaluator keeps native state on its creating Python thread. Shared children keep their state across composite calls.
Compensation retains its configured warm-start cache. It does not rebuild the evaluator for each call.
Calling the object returns a DesignEvaluation. `diagnostics` holds row counts and optional retained evidence.
A failed Python callback raises its original exception unchanged.
Row counts are metadata. Budgets of designs in the options are the only caps.

Both box and component results expose all applicable termination facts in native priority order.
termination_reason is the first termination_reasons entry. Sampled completion does not prove global feasibility.
has_useful_retained_evidence reports an accepted useful evaluated witness inside the retained final geometry.
It remains available when iteration history is disabled. An earlier removed witness does not qualify the final geometry.

```python
SsoTerminationReason = Literal[
    "not-run", "no-valid-sample", "consolidation-complete", "exploration-converged",
    "work-limit", "geometry-unavailable", "evaluation-limit", "consolidation-evaluation-limit",
    "exploration-evaluation-limit", "iteration-limit", "stopped",
]
GrowthRateUpdate = Literal[
    "not-adaptive", "reduced-after-rollback", "adapted", "skipped-full-purity",
    "skipped-unavailable-measure", "skipped-no-measured-increase",
]
```

BoxSsoOptions and ComponentSsoOptions accept save_geometry_change, default False.
BoxIteration adds growth_rate_update, growth_rate_after_rollback, and geometry_change, each optional.
BoxIteration also holds number_good, number_physically_feasible, interval_size_before_trim, and interval_size_after_trim.
ComponentIterationRecord adds the two optional growth-rate fields and retains its native geometry_evidence.
Consolidation records keep growth decisions unavailable. Rollback evidence identifies the reduced next growth rate.
The geometry_change callback receives copied prior and current boxes and returns finite nonnegative change.
The native workflow calls it only when the exploration comparison is needed or explicitly saved.
Fixed exploration without save_geometry_change performs no optional comparison.
Callback failure preserves the original Python exception and traceback.

Region measure value and standard_error stay None when the geometric estimate is unavailable.
A pending region does not have a fabricated zero measure.
Native growth and sampling can use a temporary sampling-box size without claiming a measured region volume.
MeasureOptions.number_samples defaults to None. The native region resolves its applicable sample-count default.
refresh defaults to False. confidence_level defaults to 0.95.

The default multi-fidelity physical policy trusts low-fidelity physical deficits on unselected rows, as DesignOptPy does.
The `"verify-all"` policy evaluates every physical row with high fidelity. It costs more rows and can change physical labels.
A low-model positive-infinity rejection forces high-fidelity replacement.
Selection callbacks return Boolean arrays. Numeric truthiness is invalid.

The compensation default uses native sequential quadratic optimization. SciPy SLSQP trajectories can differ.
The selected point is examined evidence, not a certified optimum. A row changes its incumbent only for an evaluated start or a verified refinement.
The valid initial-start shortcut saves work and can change the selected margin.
PhysicalViolationThenPerformance selection can sacrifice performance to reduce physical violation.
Pooled statistical distances prepare parameters from complete participating populations once per operation.
Pseudoinverse covariance drops unresolved directions. Its resulting distance is a seminorm.

Custom sampler signature is `(bounds, count, seed)`. Each call receives a new u64 from the native run generator.
The custom sampler can use this seed for independent reproducible work. It must return exactly the requested finite contained rows.
Custom trimmers receive owned arrays, immutable candidate geometry, and effective native trimming options.
They must return every TrimResult field. Native code checks containment, pass limits, measure, and residual exclusions.
The custom trimmer can capture a custom measure callable if needed; it receives no borrowed native closure.
Growth callbacks return a multiplier from `(clipped_purity, target, dimension, added_volume_fraction)`.
An unavailable added-volume fraction is nonfinite. Native rate and factor bounds still apply.
Scorers receive selected deficit rows and expanded weights. They never change native satisfaction labels.
Good-score rows use NaN for inactive requirements. Infinite rejection rows bypass custom scorers.
A box or component run labels physical rows by deficit signs only and keeps no physical score.
Its options therefore have no `physical_scoring` or `physical_weights` key, and the box `scorers` dictionary
(`PerformanceScorerCallbacks`) has no `physical_good` or `physical_bad` key. Such a key raises `ValueError`.
Compensation evaluators rank physical rows, so their `scorers` dictionary (`ScorerCallbacks`) keeps the physical keys.
Ordering returns complete local zero-based permutations of selected exclusion rows.

```python
class ScorerCallbacks(TypedDict, total=False):
    performance_good: Callable[[FloatArray, FloatArray], ArrayLike] | None
    performance_bad: Callable[[FloatArray, FloatArray], ArrayLike] | None
    physical_good: Callable[[FloatArray, FloatArray], ArrayLike] | None
    physical_bad: Callable[[FloatArray, FloatArray], ArrayLike] | None

class PerformanceScorerCallbacks(TypedDict, total=False):
    performance_good: Callable[[FloatArray, FloatArray], ArrayLike] | None
    performance_bad: Callable[[FloatArray, FloatArray], ArrayLike] | None

class MinkowskiParameters(TypedDict):
    power: float

class MinkowskiMetric(TypedDict):
    minkowski: MinkowskiParameters

class StandardizedParameters(TypedDict):
    variance: FloatArray

class StandardizedMetric(TypedDict):
    seuclidean: StandardizedParameters

class MahalanobisParameters(TypedDict):
    inverse_covariance: FloatArray

class MahalanobisMetric(TypedDict):
    mahalanobis: MahalanobisParameters

DistanceMetric = Literal["euclidean", "sqeuclidean", "cityblock", "chebyshev", "cosine", "correlation"] | MinkowskiMetric | StandardizedMetric | MahalanobisMetric

class SuppliedDistance(TypedDict):
    supplied: DistanceMetric

class PooledDistanceParameters(TypedDict, total=False):
    metric: Literal["seuclidean", "mahalanobis"]

class PooledDistance(TypedDict):
    pooled: PooledDistanceParameters

CompensationDistancePolicy = SuppliedDistance | PooledDistance

class NearestNeighborParameters(TypedDict, total=False):
    starts: int | None
    maximum_starts: int
    normalize: bool

NearestNeighborPath = TypedDict("NearestNeighborPath", {"nearest-neighbor": NearestNeighborParameters})

CompensationPathPolicy = Literal["input-order"] | NearestNeighborPath

class CompensationScoring(TypedDict, total=False):
    performance_weights: FloatArray | None
    physical_weights: FloatArray | None
    performance_policy: DeficitScoringOptions
    physical_policy: DeficitScoringOptions

class CompensationRetention(TypedDict, total=False):
    path: bool
    designs: bool
    scores: bool
    searches: bool
    evaluations: bool
    base_evaluations: bool

class CompensationOptions(TypedDict, total=False):
    initial_design: FloatArray | None
    additional_starts: list[FloatArray]
    use_closest: bool
    use_current: bool
    use_given_initial: bool
    use_center: bool
    use_additional: bool
    do_not_optimize_if_initial_is_valid: bool
    batch_start_evaluation: bool
    maximum_optimizations: int | None
    maximum_closest: int | None
    append_new_closest: bool
    include_invalid_in_closest: bool
    maximum_cached_designs: int | None
    normalize_witness_dimensions: bool
    noisy_repeats: bool
    accept_full_space_samples: bool
    requirement_widths: tuple[int, int] | None
    scoring: CompensationScoring
    selection_policy: Literal["performance-score", "physical-violation-then-performance"]
    path: CompensationPathPolicy
    distance: CompensationDistancePolicy
    component_index: list[list[int]] | None
    retention: CompensationRetention

class MultiFidelityDiagnostics(TypedDict):
    low_rows: int
    high_rows: int
    elapsed_seconds: float
    completed: bool
    physical_policy: Literal["verify-all", "trust-low-fidelity"]
    performance_selected: BooleanArray | None
    high_evaluated: BooleanArray | None
    low_evaluation: DesignEvaluation | None
    high_evaluation: DesignEvaluation | None

class CompensationSearchResult(TypedDict):
    design: FloatArray
    termination: Literal["satisfied", "mesh_tolerance", "sweep_limit", "fixed_coordinates", "custom_returned", "native_constrained"]
    iterations: int

class CompensationSolverEvidence(TypedDict):
    status: str
    solver_status: str
    converged: bool
    feasible: bool | None
    final_checked: bool
    objective_calls: int
    constraint_calls: int
    iterations: int
    stationarity: float | None
    complementarity: float | None
    elapsed_seconds: float
    message: str

class CompensationBaseEvaluationRecord(TypedDict):
    """Keeps an owned optimizer-verification design, its raw deficit matrices, and its base evaluation metadata.

    The record contains completed model observations. It adds no model call. ``evaluation_metadata`` is the
    metadata of the verified base evaluation (a shared Python object, or a native evaluator record), or None.
    """
    design: FloatArray
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    evaluation_metadata: object | None

class CompensationSampleDiagnostics(TypedDict):
    number_of_evaluations: int
    termination: Literal["valid-start", "valid-refinement", "refinement-limit", "starts-exhausted"] | None
    attempted_starts: int
    attempted_refinements: int
    skipped_starts: int
    skipped_refinements: int
    status: Literal["not-processed", "complete", "incomplete"]
    b_space_selected: FloatArray | None
    performance_score: float | None
    search_outputs: list[CompensationSearchResult] | None
    solver_evidence: list[CompensationSolverEvidence | None] | None
    selected_evaluation: DesignEvaluation | None
    base_evaluation_records_optimization: list[CompensationBaseEvaluationRecord] | None

class CompensationDiagnostics(TypedDict):
    number_of_evaluations: int
    elapsed_seconds: float
    completed: bool
    selection_policy: Literal["performance-score", "physical-violation-then-performance"]
    distance_policy: CompensationDistancePolicy
    path_metric: DistanceMetric | None
    closest_metric: DistanceMetric | None
    custom_distance: bool
    samples: list[CompensationSampleDiagnostics]
    a_space_path_order: list[int] | None
    a_space_path_distance: list[float] | None

```

A custom compensation distance has two forms. Supply at most one of them.
`distance(first, second)` receives two A-space vectors and returns one real distance.
`distance_batch(query, candidates)` receives one A-space vector and a matrix with one candidate per row.
It returns one real distance per candidate row.
Native code makes one batch request per nearest-neighbor path step and one per A-space row for nearby starts.
With `n` rows and one path start, the pair form receives `n(n-1)/2` path calls; the batch form receives `n - 1`.
Both forms give the same distances, paths, and starts. Every returned value must be finite and nonnegative.

## Prediction, region proposals, and component leanness additions

Training-derived PredictionRange retains both design dimension and response width.
When no training row satisfies the requirements, explicit reject-all policy retains None bounds and the complete training schema.
Native prediction evaluation checks that schema. An empty trusted subset does not disable response-width validation.

```python
class PredictionRange:
    @staticmethod
    def from_bounds(lower: ArrayLike, upper: ArrayLike) -> PredictionRange: ...
    kind: Literal["unrestricted", "training-box", "trusted-box", "training-data", "reject-all"]
    bounds: DesignBox | None
    lower: FloatArray | None
    upper: FloatArray | None
    design_dimension: int | None
    response_width: int | None
```

```python
def prediction_range_from_training(samples: ArrayLike, measures: ArrayLike, *, conversion: DeficitConversionOptions | None = None, empty_policy: Literal["error", "reject-all"] = "error") -> PredictionRange: ...
def score_threshold_decision(samples: ArrayLike, low_evaluation: DesignEvaluation, *, performance: ScoreThreshold | None = None, physical: ScoreThreshold | None = None) -> BooleanArray: ...

class ScoreThreshold(TypedDict, total=False):
    interval: tuple[float, float] | None
    weights: FloatArray | None
    scoring: DeficitScoringOptions
    calibration: Literal["unspecified", "observed-errors", "no-errors-conservative", "no-errors-empirical", "insufficient-evidence"]

class FastForwardDiagnostics(TypedDict):
    performance_measure: FloatArray
    physical_feasibility_measure: FloatArray
    performance_prediction_range_valid: BooleanArray | None
    physical_prediction_range_valid: BooleanArray | None
    elapsed_seconds: float

def region_trimming_candidates(samples: ArrayLike, target: int, keep: ArrayLike, *, kind: Literal["planar", "corner-removal"] = "planar", options: PlanarTrimmingOptions | CornerTrimmingOptions | None = None, geometry_work: GeometryWorkPolicy | None = None) -> list[TrimmingProposal]: ...
def make_components_lean(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, is_auxiliary: ArrayLike, *, options: ComponentTrimmingOptions | None = None) -> ComponentLeannessResult: ...

class DynamicWorkEvidence(TypedDict):
    geometry_cells: int | None
    candidates: int | None
    callback_calls: int | None
    elapsed_seconds: float | None
    membership_evaluations: int | None

class RegionGeometryEvidence(TypedDict):
    change: float | None
    complete: bool
    status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    metric: Literal["box_endpoints", "convex_hausdorff", "corner_exposed_faces", "empty_set_convention", "provider_defined"]
    planned_linear_programs: int
    linear_programs: int
    linear_program_iterations: int
    geometry_cells: int
    numerical_tolerance: float | None
    native_work_applicable: bool
    provider_metric: str | None
    provider_work: DynamicWorkEvidence | None

class PlanarCutData(TypedDict):
    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray

class CornerCutData(TypedDict):
    anchor: FloatArray
    direction: BooleanArray

class PlanarCutTag(TypedDict):
    planar: PlanarCutData

class CornerCutTag(TypedDict):
    corner: CornerCutData

class TrimmingProposal(TypedDict):
    removal: BooleanArray
    cut: PlanarCutTag | CornerCutTag
```

Prediction callbacks return sample-major raw response measures. Native conversion supplies deficits.
Diagnostics retain those measures. Skipped prediction rows contain positive infinity.
Absent prediction groups keep their range-valid mask None. No removed raw-deficit diagnostic alias is provided.
Omitted prediction groups repeat explicit deficit defaults. Omitted defaults declare zero requirements.
A predictor and a default cannot both define one group. Conversion/range options require a predictor.
Batch-dependent normalization is invalid for prediction evaluators because changing batches must not redefine requirement scales.
Training boxes are empirical trust regions. They do not certify prediction accuracy.
PredictionRange.from_bounds accepts equal nonempty endpoint vectors without NaN.
Infinite endpoints permit explicit extrapolation. A reversed interval defines an empty trusted range.
The lower and upper getters return independent endpoint copies, including infinite or reversed endpoints.
bounds returns a DesignBox only when the endpoints form a finite ordered box.
Outside-range rows retain positive-infinity rejection and trigger detailed replacement in native multi-fidelity adapters.

Compensation normalizes witness dimensions by default. Set normalize_witness_dimensions=False to disable that choice.
maximum_cached_designs defaults to None. Omitted cache limits remain unlimited.

Geometry comparisons preserve actual reconstruction, linear-program, and pivot counts.
They return unavailable change as None. Corner exposed-face comparison is a representation surrogate, not a Hausdorff metric.
Planar and corner proposals retain actual sample removal masks. Preferred labels do not guarantee preferred-row preservation.
Component leanness protects only supplied evaluated acceptable/useful evidence, independent of auxiliary rows.

## Family and batch signatures

Assignments use canonical restricted-growth labels. `order="restricted-growth"` selects that traversal explicitly.
`enumerate_assignment_schemes(n_variants, order=..., evaluation_budget=None)` returns the same partitions as
`assignment_schemes` with a budget of entered search states. It reports `schemes` (a prefix when the budget stops it),
`complete`, `stop_reason`, and the exact `visited_states`. Three variants enter 12 states by groups and 8 in
restricted-growth order; a budget of zero with zero variants gives no assignment.
Lazy traversal avoids collecting a Bell-sized space. Collectors retain checked integer ranges without retired item-cap arguments.
An empty variant set has one empty partition.
The default grouping method is `clique-auto`.
High-level common/family solves default to native sequential quadratic programming.
Standalone `ContinuousSearchOptions` retains differential evolution as its general default.
Explicit global exploration can spend more work and change selected assignments or solution quality.

`family_options["assignment_streams"]` selects the random generator of each assignment solve.
The default `"shared"` gives all solves the one generator of `seed`, in traversal order.
A solve that draws random numbers therefore changes the draws of every later solve.
`{"per-assignment": {"seed": s}}` gives requested entry `k` (zero-based, as `processed_assignments` counts) its own
ChaCha8 stream number `k` of the seed `s`. The draws of one solve then depend only on its position in the request order.
This is a random-stream option: seeded results of differential evolution, custom optimizers, and component group
searches differ from the results of the shared stream. Sequential quadratic programming and coordinate polling draw
nothing, so their results do not change. The genetic assignment search keeps drawing its selection and mutation from
the generator of `seed`. Family diagnostics report `linear_program_reuses`: repeated searches of one subset that reused
its stored linear-program evidence instead of solving the program again.

`family_options["reuse_evaluated_costs"]` (default `True`) lets the start and proposal checks of each assignment
solve take the cost of their design from the costs that the same solve already evaluated at the same design bits.
The solver usually evaluates the cost at both designs, so the checks usually call `cost` no more. The feasibility
test of a check (bounds, membership, and the physical residuals) still calls its callbacks again. Each check still
counts in `continuous["maximum_evaluations"]`, so the evaluations and the termination do not change.
Result signal: `diagnostics["objective_evaluations"]` and the calls of `cost` drop by up to two per assignment solve.
The reuse assumes a deterministic cost. Pass `False` for a cost that can return another value at the same design;
each check then calls `cost` again, so the checks are fully independent of the solver observations.

The following declarations describe the current native family and batch interfaces.
Generic option parameters preserve each caller's keyword-value type; they do not accept untyped payloads.

```python
from typing import Generic, Protocol, TypeAlias, TypeVar
from collections.abc import Callable, Generator, Sequence
from os import PathLike

MembershipOptionT = TypeVar('MembershipOptionT')
CommonOptimizerOptionT = TypeVar('CommonOptimizerOptionT')
ConstraintOptionT = TypeVar('ConstraintOptionT')
FamilyConstraintOptionT = TypeVar('FamilyConstraintOptionT')
FamilyOptimizerOptionT = TypeVar('FamilyOptimizerOptionT')
_KeywordOptionT_contra = TypeVar('_KeywordOptionT_contra', contravariant=True)

class AssignmentScheme:

    def __new__(cls, groups: Sequence[int]) -> AssignmentScheme:
        ...

    @staticmethod
    def canonicalize(labels: Sequence[int]) -> AssignmentScheme:
        ...

    @property
    def groups(self) -> list[int]:
        ...

    @property
    def number_of_groups(self) -> int:
        ...

    @property
    def memberships(self) -> list[list[int]]:
        ...

class AssignmentIterator:

    def __iter__(self) -> AssignmentIterator:
        ...

    def __next__(self) -> AssignmentScheme:
        ...

def iter_assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups', allowed_patterns: Sequence[Sequence[bool]] | None=None) -> AssignmentIterator:
    """Use checked native inputs and return copied evidence for iter_assignment_schemes."""
    ...

def assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups') -> list[AssignmentScheme]:
    ...

def group_intervals(intervals: Sequence[Sequence[float]]) -> BoxGrouping:
    ...

def group_boxes(boxes: Sequence[DesignBox], component_indices: Sequence[Sequence[int]] | None=None) -> list[BoxGrouping]:
    ...

def common_bounds(regions: Sequence[CandidateRegion]) -> DesignBox | None:
    ...

def find_common_design(regions: Sequence[CandidateRegion], *, options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> CommonDesignResult:
    ...

def group_regions(regions: Sequence[CandidateRegion], *, method: Literal['clique-auto', 'clique-repeat-search', 'clique-depth-level', 'clique-pure-backtracking', 'random']='clique-auto', common_options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, options: GroupingOptions | RandomGroupingOptions | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, finder: CommonDesignFinder | None=None, sampler: PopulationSampler | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> GroupingResult:
    ...

def validate_component_commonality(regions: Sequence[CandidateRegion], patterns: Sequence[Sequence[bool]] | None=None, *, common_options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, options: GroupingOptions | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> CommonalityValidationResult:
    ...

def optimize_product_family(cost: Callable[[FloatArray, AssignmentScheme], float], *, boxes: Sequence[DesignBox] | None=None, coordinates: Sequence[int] | None=None, regions: Sequence[CandidateRegion] | None=None, assignments: Sequence[AssignmentScheme | Sequence[int]] | None=None, options: FamilyOptimizationOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, family_constraint: Callable[[FloatArray, AssignmentScheme], ArrayLike | tuple[ArrayLike, ArrayLike]] | FamilyCompleteConstraint[FamilyConstraintOptionT] | None=None, family_constraint_options: dict[str, FamilyConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, prepared_assignments: Sequence[PreparedFamilyAssignment] | None=None, optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[FamilyOptimizerOptionT] | None=None, optimizer_options: dict[str, FamilyOptimizerOptionT] | None=None, common_optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None, metaheuristic: FamilyMetaheuristic | FamilyMetaheuristicWithOptions[MetaheuristicOptionT] | None=None, metaheuristic_options: dict[str, MetaheuristicOptionT] | None=None) -> FamilyOptimizationResult:
    ...

def optimize_product_family_runs(cost: Callable[[FloatArray, AssignmentScheme], float], *, seeds: Sequence[int], boxes: Sequence[DesignBox] | None=None, coordinates: Sequence[int] | None=None, regions: Sequence[CandidateRegion] | None=None, options: FamilyOptimizationOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, family_constraint: Callable[[FloatArray, AssignmentScheme], ArrayLike | tuple[ArrayLike, ArrayLike]] | FamilyCompleteConstraint[FamilyConstraintOptionT] | None=None, family_constraint_options: dict[str, FamilyConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, prepared_assignments: Sequence[PreparedFamilyAssignment] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> list[FamilyOptimizationResult]:
    ...

def run_box_batch(evaluator: Callable[[FloatArray], DesignEvaluation], initial: DesignBox, domain: DesignBox, cases: Sequence[BoxBatchCase], *, seed: int=0, retain_optimization_results: bool=True, case_limits: BatchCaseLimits | None=None) -> list[BoxBatchRun]:
    ...

def run_component_batch(evaluator: Callable[[FloatArray], DesignEvaluation], initial_regions: Sequence[CandidateRegion], domain: DesignBox, layout: ComponentLayout, cases: Sequence[ComponentBatchCase], *, seed: int=0, retain_optimization_results: bool=True, case_limits: BatchCaseLimits | None=None) -> list[ComponentBatchRun]:
    ...

def descriptive_statistics(values: Sequence[float | None]) -> DescriptiveStatistics:
    ...

def paired_difference_statistics(pairs: Sequence[tuple[float | None, float | None]]) -> DescriptiveStatistics:
    ...

def read_box_batch_cases(path: str | PathLike[str], *, fixed_options: BoxSsoOptions | None=None, sheet: str | None=None, delimiter: str | None=None) -> list[BoxBatchCase]:
    ...

def read_component_batch_cases(path: str | PathLike[str], *, fixed_options: ComponentSsoOptions | None=None, sheet: str | None=None, delimiter: str | None=None) -> list[ComponentBatchCase]:
    ...

def write_batch_cases(path: str | PathLike[str], cases: Sequence[LiteralBatchCase], *, sheet: str | None=None) -> None:
    ...

class GeneticAssignmentSearch(TypedDict):
    genetic: AssignmentGeneticOptions

class ContinuousSearchOptions(TypedDict, total=False):
    method: Literal['sequential-quadratic-programming', 'differential-evolution', 'coordinate-poll']
    maximum_iterations: int
    maximum_evaluations: int | None
    population_per_dimension: int
    mutation_factor: float
    crossover_probability: float
    initial_step: float
    minimum_step: float
    step_contraction: float
    stop_when_feasible: bool
    retain_history: bool

class LinearInequalities(TypedDict):
    matrix: ArrayLike
    rhs: ArrayLike

class LinearEqualities(TypedDict):
    matrix: ArrayLike
    rhs: ArrayLike

class PolyhedralEvidence(TypedDict):
    outcome: Literal["interior", "empty", "undecided", "not-applicable"]
    point: FloatArray | None
    is_applicable: bool
    row_count: int
    equality_count: int
    active_rows: int
    program_solves: int
    solver_status: OptimizationStatus | None
    largest_normalized_residual: float | None
    certificate_residual: float | None
    core: list[int] | None
    minimax_point: FloatArray | None

class CommonDesignOptions(TypedDict, Generic[MembershipOptionT, CommonOptimizerOptionT], total=False):
    known_designs: Sequence[ArrayLike]
    check_existing_samples: bool
    use_variant_score: bool
    feasibility_tolerance: float
    search: ContinuousSearchOptions
    initial_design: ArrayLike | None
    stop_when_existing_feasible: bool
    check_score_optimization: bool
    existing_sample_ranking: SampleRanking
    score_function: Callable[[FloatArray], ArrayLike] | None
    score_optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None
    membership_residual_function: Callable[[FloatArray, list[CandidateRegion]], ArrayLike] | FamilyMembershipResidual[MembershipOptionT] | None
    membership_residual_options: dict[str, MembershipOptionT] | None
    score_optimizer_options: dict[str, CommonOptimizerOptionT] | None
    check_with_linear_program: bool
    physical_linear_inequalities: LinearInequalities | None
    linear_inequalities: LinearInequalities | None
    linear_equalities: LinearEqualities | None
    variant_score_policy: DeficitScoringOptions
    variant_score_weights: ArrayLike | None

class GroupingOptions(TypedDict, total=False):
    retain_history: bool
    evaluation_budget: int | None
    auto_repeat_search_maximum_variants: int
    auto_depth_level_maximum_variants: int

class RandomGroupingOptions(TypedDict, total=False):
    number_samples: int
    maximum_sampling_attempts: int
    work: GroupingOptions
    sample_ranking: SampleRanking
    feasibility_tolerance: float

class AssignmentGeneticOptions(TypedDict, total=False):
    population_size: int
    generations: int
    crossover_fraction: float
    mutation_probability: float | None
    tournament_size: int
    elite_count: int
    stall_generations: int | None
    function_tolerance: float

class PerAssignmentStreamOptions(TypedDict):
    seed: int

PerAssignmentStreams = TypedDict('PerAssignmentStreams', {'per-assignment': PerAssignmentStreamOptions})
AssignmentStreams: TypeAlias = Literal['shared'] | PerAssignmentStreams

class FamilyOptimizationOptions(TypedDict, Generic[MembershipOptionT, CommonOptimizerOptionT], total=False):
    assignment_search: FamilyAssignmentSearch
    evaluation_budget: int | None
    continuous: ContinuousSearchOptions
    common_design: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT]
    feasibility_tolerance: float
    retain_candidates: bool
    use_variant_score: bool
    variant_score_policy: DeficitScoringOptions
    variant_score_weights: ArrayLike | None
    reuse_evaluated_costs: bool
    assignment_streams: AssignmentStreams

class FamilyDiagnostics(TypedDict):
    assignment_evaluations: int
    pattern_checks: int
    common_design_searches: int
    search_misses: int
    classification_cells: int
    scored_rows: int
    objective_evaluations: int
    constraint_evaluations: int
    cache_hits: int
    elapsed_seconds: float
    pooled_rows: int
    pooled_member_rows: int
    failed_superset_prunes: int
    backtracking_steps: int
    singleton_fallbacks: int
    cache_entries: int
    linear_program_tests: int
    linear_program_reuses: int
    requested_method: str | None
    selected_method: str | None
    number_product_variants: int | None
    number_component_variants: int | None

class FamilyTrial(TypedDict):
    design: FloatArray
    objective: float
    feasible: bool
    violation: float
    inequality: list[float]
    equality: list[float]

class ContinuousSearchResult(TypedDict):
    best: FamilyTrial | None
    best_proposal: FamilyTrial | None
    evaluations: int
    iterations: int
    termination: FamilyTermination
    history: list[FamilyTrial] | None

class ContinuousOptimizerOutput(TypedDict):
    proposal: FloatArray | None
    reported_iterations: int | None
    detail: str | None

class CommonDesignResult(TypedDict):
    outcome: SearchOutcome
    design: FloatArray | None
    score: float | None
    bounds: DesignBox | None
    termination: FamilyTermination
    diagnostics: FamilyDiagnostics
    search: ContinuousSearchResult | None
    adapter_output: ContinuousOptimizerOutput | None
    evidence: SubproblemEvidence | None
    reason: str
    linear_program: PolyhedralEvidence | None

class BoxGrouping(TypedDict):
    assignment: AssignmentScheme
    shared_boxes: list[DesignBox]
    minimum_group_count_certified: bool

class GroupingResult(TypedDict):
    assignment: AssignmentScheme
    variant_indices: list[int]
    unresolved_variants: list[int]
    designs: list[FloatArray]
    bounds: list[DesignBox | None]
    proposal_support_complete: bool | None
    termination: FamilyTermination
    diagnostics: FamilyDiagnostics
    history: list[CommonDesignResult] | None
    complete: bool
    stop_reason: FamilyStopReason
    subset_results: list[SubsetResult]

class CommonalityEntry(TypedDict):
    pattern: list[bool]
    evidence: CommonDesignResult

class CommonalityValidationResult(TypedDict):
    entries: list[CommonalityEntry]
    termination: FamilyTermination
    diagnostics: FamilyDiagnostics
    patterns: list[list[bool]]
    designs: list[FloatArray]
    lower_bounds: list[FloatArray]
    upper_bounds: list[FloatArray]
    failed_patterns: list[list[bool]]
    unresolved_patterns: list[list[bool]]
    complete: bool
    stop_reason: FamilyStopReason
    number_evaluations: int
    number_pruned: int
    next_pattern: list[list[bool]]
    subset_results: list[SubsetResult]

class FamilyOptimizationCandidate(TypedDict):
    assignment: AssignmentScheme
    outcome: SearchOutcome
    design: FloatArray | None
    cost: float | None
    bounds: DesignBox | None
    termination: FamilyTermination
    continuous: ContinuousSearchResult | None
    adapter_output: ContinuousOptimizerOutput | None
    cached_solve_diagnostics: FamilyDiagnostics | None
    diagnostics: FamilyDiagnostics
    evidence: SubproblemEvidence

class FamilyOptimizationResult(TypedDict):
    best: FamilyOptimizationCandidate | None
    candidates: list[FamilyOptimizationCandidate] | None
    traversal_complete: bool
    assignment_search: FamilyAssignmentSearch
    termination: FamilyTermination
    diagnostics: FamilyDiagnostics
    stop_reason: FamilyStopReason
    processed_assignments: int
    subset_results: list[SubsetResult]
    assignment_results: list[AssignmentResult]
    selected_assignment: AssignmentScheme | None
    metaheuristic_output: str | None
    final_status: FamilyFinalStatus | None

class BoxIterationMetrics(TypedDict):
    phase: Literal['exploration', 'consolidation']
    iteration: int
    evaluations: int
    cumulative_evaluations: int
    purity_before_trim: float
    good_count: int
    physically_feasible_count: int
    acceptable_count: int
    useful_count: int
    joint_count: int
    growth_rate: float | None
    measure_before_trim: float
    measure_after_trim: float
    normalized_measure_before_trim: float | None
    normalized_measure_after_trim: float | None
    ratio_measure_change_before_trim: float
    ratio_measure_change_after_trim: float
    interval_size_before_trim: list[float]
    interval_size_after_trim: list[float]
    normalized_interval_size_before_trim: list[float]
    normalized_interval_size_after_trim: list[float]
    ratio_interval_size_change_before_trim: list[float]
    ratio_interval_size_change_after_trim: list[float]
    timings: IterationTimings
    cumulative_seconds: float
    rolled_back: bool

class BoxRunMetrics(TypedDict):
    iterations: int
    evaluated_rows: int
    evaluation_batches: int
    termination_reason: SsoTerminationReason
    final_measure: float
    domain_measure: float | None
    final_box_volume: float | None
    normalized_box_volume: float | None
    is_using_requirement_spaces: bool
    exploration_span: list[int] | None
    consolidation_span: list[int] | None
    elapsed_seconds: float
    history: list[BoxIterationMetrics] | None
    termination_reasons: list[SsoTerminationReason]
    has_useful_retained_evidence: bool

class ComponentIterationMetrics(TypedDict):
    phase: Literal['exploration', 'consolidation']
    iteration: int
    evaluations: int
    cumulative_evaluations: int
    purity_before_trim: float
    good_count: int
    physically_feasible_count: int
    acceptable_count: int
    useful_count: int
    joint_count: int
    growth_rate: float | None
    measures_before: list[MeasureEstimate]
    measures_after: list[MeasureEstimate]
    measure_before_trim: float | None
    measure_after_trim: float | None
    normalized_measure_before_trim: float | None
    normalized_measure_after_trim: float | None
    ratio_measure_change_before_trim: float | None
    ratio_measure_change_after_trim: float | None
    normalized_component_measure_before_trim: list[float | None]
    normalized_component_measure_after_trim: list[float | None]
    ratio_component_measure_change_before_trim: list[float | None]
    ratio_component_measure_change_after_trim: list[float | None]
    generated_padding: int
    used_padding: int
    padding_ratio: float
    shape_samples: int
    sampler_proposals: int
    timings: IterationTimings
    elapsed_seconds: float
    cumulative_seconds: float
    rolled_back: bool

class ComponentRunMetrics(TypedDict):
    iterations: int
    evaluated_rows: int
    evaluation_batches: int
    sampler_proposals: int
    termination_reason: SsoTerminationReason
    geometry_status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    final_measure: float | None
    final_component_measures: list[MeasureEstimate]
    is_using_requirement_spaces: bool
    exploration_span: list[int] | None
    consolidation_span: list[int] | None
    elapsed_seconds: float
    history: list[ComponentIterationMetrics] | None
    termination_reasons: list[SsoTerminationReason]
    has_useful_retained_evidence: bool

class DescriptiveStatistics(TypedDict):
    count: int
    missing: int
    mean: float | None
    sample_variance: float | None
    standard_error: float | None
    minimum: float | None
    maximum: float | None

class BoxBatchCase(TypedDict):
    id: str
    reference_id: NotRequired[str | None]
    options: NotRequired[BoxSsoOptions]

class ComponentBatchCase(TypedDict):
    id: str
    reference_id: NotRequired[str | None]
    options: NotRequired[ComponentSsoOptions]

class LiteralBatchCase(TypedDict):
    id: str
    reference_id: NotRequired[str | None]
    options: NotRequired[dict[str, str]]

class BoxBatchOutput(TypedDict):
    solution_space: DesignBox
    metrics: BoxRunMetrics
    optimization_result: BoxOptimizationResult | None
    executed_options: BoxSsoOptions

class ComponentBatchOutput(TypedDict):
    solution_space: list[CandidateRegion]
    metrics: ComponentRunMetrics
    optimization_result: ComponentOptimizationResult | None
    executed_options: ComponentSsoOptions

class BoxBatchRun(TypedDict):
    case: BoxBatchCase
    result: BoxBatchOutput

class ComponentBatchRun(TypedDict):
    case: ComponentBatchCase
    result: ComponentBatchOutput

FamilyTermination: TypeAlias = Literal['complete', 'assignment-limit', 'pattern-limit', 'common-design-limit', 'evaluation-limit', 'cancelled', 'witness-found']

FamilyStopReason: TypeAlias = Literal['completed', 'evaluation-budget', 'cancelled']

SearchOutcome: TypeAlias = Literal['feasible', 'certified-infeasible', 'search-miss']

SampleRanking: TypeAlias = Literal['worst-case', 'cumulative']

FamilyAssignmentSearch: TypeAlias = Literal['exhaustive', 'custom'] | GeneticAssignmentSearch

class FamilyMetaheuristicReport(TypedDict):
    assignment_values: list[int]
    output: NotRequired[str | None]

FamilyMetaheuristic: TypeAlias = Callable[[list[int], list[int]], FamilyMetaheuristicReport | Generator[Sequence[int], float, FamilyMetaheuristicReport]]

class FamilyMetaheuristicWithOptions(Protocol[_KeywordOptionT_contra]):

    def __call__(self, lower_bounds: list[int], upper_bounds: list[int], /, **options: _KeywordOptionT_contra) -> FamilyMetaheuristicReport | Generator[Sequence[int], float, FamilyMetaheuristicReport]:
        ...

def enumerate_assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups', evaluation_budget: int | None=None) -> AssignmentEnumeration: ...
def restricted_assignment_schemes(n_variants: Sequence[int], patterns_by_component: Sequence[Sequence[Sequence[bool]]], *, order: Literal['by-groups', 'restricted-growth']='by-groups', evaluation_budget: int | None=None) -> RestrictedAssignmentEnumeration:
    ...

class RestrictedAssignmentEnumeration(TypedDict):
    schemes_by_component: list[list[AssignmentSchemeData]]
    complete: bool
    stop_reason: FamilyStopReason
    visited_states: int

class SubproblemCheck(TypedDict):
    design: FloatArray | None
    accepted: bool
    rejection_reason: FamilyRejectionReason | None
    cost: float | None
    inequality: list[float] | None
    equality: list[float] | None
    linear_inequality: list[float] | None
    linear_equality: list[float] | None

class SubproblemEvidence(TypedDict):
    source: Literal['candidate', 'incumbent', 'none']
    candidate: SubproblemCheck | None
    incumbent: SubproblemCheck | None
    reason: str | None

class SubsetResult(TypedDict):
    members: list[int]
    result: CommonDesignResult

class AssignmentResult(TypedDict):
    assignment: AssignmentScheme
    cost: float | None
    status: SearchOutcome

class BatchCaseLimits:

    def __new__(cls, *, sample_count: int | None=None, maximum_iterations: int | None=None, maximum_function_evaluations: int | None=None) -> BatchCaseLimits:
        ...

    @property
    def sample_count(self) -> int | None:
        ...

    @property
    def maximum_iterations(self) -> int | None:
        ...

    @property
    def maximum_function_evaluations(self) -> int | None:
        ...

class CaseLimitsWarning(UserWarning):
    ...
```

Declared product domains and authoritative membership signs govern feasibility.
One nonnegative physical residual tolerance defaults to `1e-6`.
Bounds and membership remain exact checks; the physical tolerance does not enlarge either domain.
Conflicting nondefault common and family tolerances are rejected.
Variant constraints return inequalities only.
Complete-family constraints receive the packed design and assignment, returning inequalities or separate inequality/equality vectors.
NaN residuals are invalid. Positive infinity rejects; negative infinity disables an inequality.

Hard linear rows. `CommonDesignOptions` takes `linear_inequalities` (`{"matrix": A, "rhs": b}`, the rows `A @ x <= b`)
and `linear_equalities` (`{"matrix": E, "rhs": e}`, the rows `E @ x = e`); both default to None. They are requirements
of every witness of `find_common_design` and of the grouping functions that take `common_options`, with the one allowance
`feasibility_tolerance`: an inequality residual `a x - b` passes at most the tolerance, an absolute equality residual
`|e_row x - e|` passes at most the tolerance, and a nonfinite residual rejects the design. They qualify the known designs
and the retained samples (`pooled_member_rows` counts only rows that pass them), reach the score search as solver rows,
and enter the linear-program test before `physical_linear_inequalities`. The independent checks of the start and the
proposal apply, in this order: a finite design of the bound width, the exact bounds, the linear rows, membership, the
nonlinear residuals, and the cost. A failing point records the rejection reason `"nonfinite-linear-residual"`,
`"linear-inequality"`, or `"linear-equality"`, and `SubproblemCheck` keeps the residual vectors in `linear_inequality`
and `linear_equality` (None for an absent group or a check that stopped earlier). The native call rejects a nonfinite
entry or another right-hand side count than rows (`"linear rows need finite coefficients and one right-hand side per
row"`) and another column count than the region width (`"linear rows need one column per design coordinate"`) as
`ValueError`, before any search. `physical_linear_inequalities` stays a description of the physical constraint for the
linear program only. Theory: one allowance in every step keeps one feasibility claim, so every returned witness meets
the rows within `feasibility_tolerance`, and an `"empty"` certificate covers the same rows with the same allowance.
A row whose product overflows, such as `[1.7e308, -1.7e308]` at `[2, 1.5]`, gives `inf - inf = NaN` and rejects the
point: the rule is conservative.

The start and final proposal receive independent original-residual, membership, and cost checks.
In a family assignment solve with `reuse_evaluated_costs` (the default), the cost of a check comes from the
same solve's cost evaluation at the same design; the residual and membership checks stay independent.
Intermediate optimizer queries do not implicitly select a returned design.
A witness-search miss remains unresolved. Only conclusive evidence can establish infeasibility.
Discrete traversal completion does not certify a global optimum for heuristic continuous searches.
Results retain requested/processed entry counts, subset and assignment summaries, stop reasons, and incomplete coverage.
Call-local conclusive memo answers can avoid repeated work within an operation.
There is no persistent public cache, revision keyword, or retired score-grouping alias.

`FamilyOptimizationResult["final_status"]` names the outcome of the reported design: `"feasible"`,
`"certified-infeasible"`, `"search-miss"`, or `"empty-family"` (component geometry with zero product variants).
It is `None` for the exhaustive search. Without a feasible assignment, the genetic search of DesignOptRs reports
`"certified-infeasible"` only when every processed entry is certified infeasible, and `"search-miss"` otherwise.
It reports the cheapest verified candidate, not a genetic selection, so the status never claims more than the record
shows. DesignOptPy reports the outcome of its selected assignment instead, which can be `"certified-infeasible"` where
DesignOptRs reports `"search-miss"`. The custom search and the empty family follow the DesignOptPy rule.
`selected_assignment` and `metaheuristic_output` belong to the custom outer search and are `None` for the built-in searches.

Caller outer assignment search. The keyword `metaheuristic` lets a caller search the assignment labels. Supplying it
selects `options["assignment_search"] = "custom"` when the options omit `assignment_search`, as in DesignOptPy.
For `n` products, the callable receives `lower_bounds` (`n - 1` zeros) and
`upper_bounds` (`[1, 2, ..., n - 1]`), plus `metaheuristic_options` as keyword arguments. Entry `p - 1` bounds the
label of product `p`; product 0 has the fixed label 0. The callable returns a `FamilyMetaheuristicReport` at once, or
a generator. The generator yields one label vector at a time: `n - 1` reduced labels inside the bounds, or `n` full
labels. Native code relabels the vector by first appearance, so equivalent labelings name one assignment and share
one memo answer (reduced `[0, 2]` and full `[5, 5, 9]` both give `[0, 0, 1]`), and sends back the verified finite cost
of the assignment, or `inf` when the assignment has no verified design or after a budget or cancellation stop.
The generator returns `{"assignment_values": labels, "output": text}`. Native code then requests the selected
assignment once more and reports it in `selected_assignment` and the text in `metaheuristic_output`; `best` stays the
cheapest verified candidate of every request, which can differ from the selection. Invalid labels or a model failure
close the generator, and that first error is the error of the call. The evaluation budget, cancellation, the
call-local memo, and `retain_candidates` apply to every request. The custom search without `metaheuristic`, or
`metaheuristic` with another explicit search, raises `ValueError` before model work.

Theory: a canonical assignment (restricted-growth string) gives product `p` a label of at most `p`, so the integer box
of the bounds holds every canonical assignment. It also holds other labelings of the same partitions; relabeling maps
each of them to its canonical assignment, so the box loses no partition and the memo solves each partition once. The
generator protocol keeps the native objective inside native code: Python receives copied labels and costs only.
DesignOptPy passes the objective itself to its callable; the generator is the DesignOptRs host form of the same
search.

Variant scores rank designs only; region membership alone decides feasibility. The common and family options take
`variant_score_policy` (`{"good": "geometric-mean" | "worst-case", "bad": "euclidean-norm" | "worst-case"}`, default
geometric mean and Euclidean norm) and `variant_score_weights` (positive finite weights; `None` gives unit weights).
`find_common_design` takes one weight per region; the grouping and family functions take one weight per product
variant, and each subset search uses the weights of its members. The keyword callbacks `variant_good(scores, weights)`
and `variant_bad(scores, weights)` of `find_common_design`, `group_regions` (clique methods only),
`validate_component_commonality`, `optimize_product_family`, and `optimize_product_family_runs` replace the built-in
rule of their kind. Each receives the region-score rows of its kind and the expanded weights and returns one finite
value per row. `variant_good` rows mark an inactive score as NaN; `variant_bad` rows hold the violations, with
nonpositive and inactive scores as zero. A row with a positive-infinity score never reaches a callback. Rules, weights,
and callbacks need `use_variant_score` and no custom `score_function`; the native call checks this before model work.

Batch cases share one cloned native generator start and the same mutable evaluator.
Different algorithms can consume later draws differently.
Every case and reference validates before model work.
`BatchCaseLimits` applies one common phase-sample scale, floors counts, and retains at least one sample.
Iteration limits cap each resolved phase independently. Evaluation limits do not redistribute phase iterations.
`CaseLimitsWarning` reports changed/equalized execution settings.
The warnings come after the native check of the initial box (and the region conversion) and before the first case runs.
An invalid initial box therefore raises its error without a warning.
`executed_options` remains available with metrics-only retention.
Optional measures and all SSO stop facts remain available according to their native presence.
A preflight work refusal with no evaluated rows reports `not-run` before `work-limit`.
Component metrics retain `final_measure=None` when geometry measurement is unavailable.
The `membership-tolerance` tag identifies comparison unavailability caused by a positive explicit membership tolerance.
Batch failures preserve original Python callback errors; other native failures identify the case.
Sample variance uses `n-1`; one observation leaves variance and standard error unavailable.
Case tables are delimited text (`.csv`, `.tsv`, `.txt`, `.dat`), Office Open XML workbooks (`.xlsx`, `.xlsm`, `.xltx`,
`.xltm`; no macro runs), or OpenDocument spreadsheets (`.ods`). Another suffix, such as `.xls`, raises `ValueError`. `sheet` selects a workbook sheet by its exact name;
None takes the first sheet. They use the bounded native literal grammar. Blank cells inherit fixed options.
The readers choose the delimiter of delimited text by suffix: a comma for `.csv`, a tab for `.tsv`, and detection from
the header line for `.txt` and `.dat`. `delimiter` (one ASCII character) replaces that rule for every delimited-text
suffix, for example `delimiter=";"` for a semicolon table saved as `.csv`. A double quote, a line break, NUL, a longer
text, or a non-ASCII character raises `ValueError("delimiter must be one ASCII character other than a double quote,
a line break, or NUL")`. A delimiter with a workbook path also raises `ValueError`, because a workbook has no delimiter.
`write_batch_cases` writes comma-separated CSV or XLSX and takes no delimiter.
The headers `id` and `reference_id` are required. Other columns are the option names of DesignOptPy, compared exactly, as `crates/designopt-sso/batch.md` lists them.
An unknown column is an error, even when its cells are blank. Several `save_*` columns can set one Rust retention field, which is then true when any of them is true.
`Inf` means no limit on the documented caps, and `[]` sets an optional field to `None`. Case identifiers compare exactly.
Batch metrics hold the per-iteration series of DesignOptPy, normalized by the configured domain measure, and component metrics keep their per-component uncertainty.
A non-finite box or domain measure keeps the completed run, and the matching metric is `None`.
A custom box `measure` receives `None` as its fraction for a lean box without rows, because that fraction is unavailable.
Genetic assignment defaults to mutation probability `1 / variants`, `crossover_fraction` 0.8, and two children per parent pair.
`optimize_product_family_runs` runs one genetic search per seed in one call and returns one result per run.
Later runs reuse the assignments that earlier runs solved, so they report fewer solves, more cache hits, and shorter times.
Every solve must draw no random number, so the call has no `optimizer`, `optimizer_options`, or `common_optimizer` keyword.
A Python optimizer receives a seed drawn from the native generator on every call, and a reused answer would skip that draw.
The method `"differential-evolution"` in `continuous` raises `ValueError`.
With regions and `check_score_optimization`, the group score search follows the same rule:
`"differential-evolution"` in `common_design["search"]` and a `common_design["score_optimizer"]` raise `ValueError`.
With deterministic callbacks, each run then gives the genetic decisions, best design, and costs of an independent call with its seed.

## Parametric truss batch interfaces

```python
class TrussApplicationDefinition:
    def __init__(self, node_positions: ArrayLike, prescribed_displacements: ArrayLike, node_forces: ArrayLike, connectivity: ArrayLike) -> None: ...
    node_positions: FloatArray
    prescribed_displacements: FloatArray
    node_forces: FloatArray
    connectivity: NDArray[np.uintp]

def two_bar_definition(load: float) -> TrussApplicationDefinition: ...
def truss_performance_names(definition: TrussApplicationDefinition, *, normalized_stress: bool = True, local_buckling: bool = False) -> list[str]: ...
def evaluate_truss_bar_properties(designs: ArrayLike, definition: TrussApplicationDefinition, *, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, keep_diagnostics: bool = False, workers: int = 1, condition_method: Literal['exact', 'hager-higham-estimate'] = 'exact', nonfinite_material_policy: Literal['raise', 'reject'] = 'raise') -> TrussMappingResult: ...
def evaluate_truss_bar_properties_fixed_material(designs: ArrayLike, definition: TrussApplicationDefinition, density: ArrayLike, yield_strength: ArrayLike, *, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, keep_diagnostics: bool = False, workers: int = 1, condition_method: Literal['exact', 'hager-higham-estimate'] = 'exact', nonfinite_material_policy: Literal['raise', 'reject'] = 'raise') -> TrussMappingResult: ...
def evaluate_truss_bar_properties_movable_nodes(designs: ArrayLike, definition: TrussApplicationDefinition, *, density: ArrayLike | Callable[[FloatArray], ArrayLike], yield_strength: ArrayLike | Callable[[FloatArray], ArrayLike], poisson_ratio: ArrayLike | Callable[[FloatArray], ArrayLike] | None = None, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None = None, keep_diagnostics: bool = False, workers: int = 1, condition_method: Literal['exact', 'hager-higham-estimate'] = 'exact', nonfinite_material_policy: Literal['raise', 'reject'] = 'raise') -> TrussMappingResult: ...
def tube_section_properties(radius: ArrayLike, thickness: ArrayLike) -> TubeSectionProperties: ...
def truss_topology(name: str) -> TrussTopology: ...
def bar_property_truss_study(name: str) -> BarPropertyTrussStudy: ...
def movable_node_truss_study(name: str) -> MovableNodeTrussStudy: ...
TRUSS_TOPOLOGY_NAMES: tuple[str, ...]
BAR_PROPERTY_TRUSS_STUDY_NAMES: tuple[str, ...]
MOVABLE_NODE_TRUSS_STUDY_NAMES: tuple[str, ...]
def evaluate_movable_node_truss(designs: ArrayLike, definition: TrussApplicationDefinition, cross_section_areas: ArrayLike, young_moduli: ArrayLike, *, density: ArrayLike | None = None, moments_of_inertia: ArrayLike | None = None, keep_diagnostics: bool = False, workers: int = 1, condition_method: Literal['exact', 'hager-higham-estimate'] = 'exact') -> TrussMappingResult: ...

class TrussEvaluationDiagnostics(TypedDict):
    elapsed_seconds: float
    responses: list[TrussResult | None]
    rejection_reasons: list[str | None]

class TrussMappingResult(TypedDict):
    performance: FloatArray
    physical_feasibility: FloatArray
    performance_names: list[str]
    diagnostics: TrussEvaluationDiagnostics | None
```

TrussApplicationDefinition owns matching nonempty node-position, prescribed-displacement, and nodal-force matrices.
Connectivity contains at least one zero-based endpoint pair with distinct in-range nodes.
Connectivity accepts integer sequences or integer NumPy arrays. Boolean, fractional, and complex endpoints are invalid.
Position NaNs mark movable coordinates. Support NaNs mark free displacement coordinates.
Other coordinates and loads are finite. Use one consistent system of engineering units.
Every exposed array is copied. Editing it cannot change the checked application definition.

Tube designs use one consecutive property block per element.
The full block is `[radius, thickness, Young_modulus, density, yield_strength]`.
The fixed-material block is `[radius, thickness, Young_modulus]`.
All five properties are positive and finite. Fixed density/yield inputs accept scalar, per-element vector, or sample-by-element matrix.
The native tube model computes area, second moment, stiffness, loads, and engineering response measures.
Bindings do not repeat those numerical calculations.

Tube performance columns are load-direction displacement, mass, absolute stress/yield ratios, then compression/Euler-load ratios.
performance_names provides exact aligned zero-based element column labels.
Physical columns are thickness-radius, optional element material deficits, then structural rejection.
The optional material estimator receives owned modulus and density vectors and returns finite element-aligned deficits.
It is called once per design row.
The optional batch form, `material_feasibility_estimator_batch`, is called once per batch.
It receives owned sample-by-element modulus and density matrices and returns a sample-by-element deficit matrix.
Both forms give the same deficits for a row-independent material model. Supply at most one of them.
Rejected design rows still reach either form. An empty batch makes no call.
Original Python exceptions of both forms preserve their identity and traceback.

`condition_method` selects the condition numbers of every row solve, as in `analyze_truss`: `'exact'` (default) or the lower-bound `'hager-higham-estimate'`.
The estimate saves solves on large structures. Accepted rows keep their measures. A row near the rank threshold can be accepted with the estimate where the exact method rejects it.
-node designs replace position NaNs in node-row order. Fixed material inputs are scalar or per-element vectors.
Their performance columns are displacement, optional mass, absolute stresses, and optional buckling ratios.
Density enables mass. Moments of inertia enable buckling ratios. Missing optional properties omit those columns.
Euler ratios assume straight elastic bars with pinned ends. They do not describe post-buckling response.

`nonfinite_material_policy` governs NaN and infinite material values of the tube evaluations. `'raise'` (default) is an
input error. `'reject'` marks a design physically infeasible for NaN or positive infinity, and negative infinity stays
satisfied. `evaluate_truss_bar_properties_movable_nodes` evaluates `[radius, thickness, Young_modulus]` per element
followed by the movable coordinates. `density`, `yield_strength`, and the optional `poisson_ratio` are fixed values
(scalar, per element, or per design) or material relations `f(modulus) -> property`, called once per nonempty batch
with the sample-by-element modulus matrix, in that order. A Poisson ratio adds one local buckling ratio per element;
`truss_performance_names(..., local_buckling=True)` gives those column names. `tube_section_properties` returns the area
`pi*t*(2r - t)`, the second moment `area*(r^2 + (r - t)^2)/4` (NaN where the section is invalid), and the wall deficit
`t - r` (positive infinity for a radius or thickness that is not positive and finite). `truss_topology`,
`bar_property_truss_study`, and `movable_node_truss_study` return the teaching catalogues; `TRUSS_TOPOLOGY_NAMES`,
`BAR_PROPERTY_TRUSS_STUDY_NAMES`, and `MOVABLE_NODE_TRUSS_STUDY_NAMES` list their names, and an unknown name is a
`ValueError`.

Accepted structural-rejection entries are negative infinity. Rejected rows have positive-infinity performance and structural deficits.
A rejected row has no mechanical response in diagnostics. Disabled diagnostics remain None.

`workers` is the number of native threads that solve the design rows. The default 1 runs the serial loop.
Each row is an independent solve, so every measure, rejection, and error is the same for any worker count.
A failed batch raises the error of the first failed row in row order. Zero workers raises ValueError.
Batches with fewer than 1024 element rows (design rows times elements) stay serial, because thread starts would cost more.
Material callbacks always run on the calling thread, after the row solves. No Python object reaches a worker thread.
Shared invalid input, shared geometry rejection, and numerical range failures remain distinct from individual rejected designs.
Shared geometry rejection raises TrussDesignRejected. Numerical range failures raise RuntimeError.
The native small-displacement model assumes pin joints and axial linear elasticity.

## Additional integration release notes

Added native stateful prediction, multi-fidelity, compensation, and actual-model-row work interfaces.
Added custom box strategy callbacks with native validation and unchanged original callback exceptions.
Added native family assignment/grouping/commonality/optimization and matched comparison batches with table IO and scientific statistics.
Added checked native parametric tube and movable-node truss batches with optional row evidence and truthful structural rejection.

## Frozen dynamic geometry integration

CandidateRegion is immutable and unsendable. Native dynamic snapshots can contain single-threaded callback providers.
The wrapper does not add Send or Sync guarantees to those providers.
A membership_box is a certified whole-set outer bound. None means no finite containment certificate was supplied.
The sampling_box is a proposal envelope. It can differ from whole-set membership bounds.
A proposal envelope alone cannot certify empty intersections, whole-set containment, or full-support sampling.

Geometry evidence can use the provider_defined metric. provider_metric retains the provider's exact metric name.
Provider-defined geometry does not imply a Hausdorff comparison or a native linear-program solve.
When native_work_applicable is False, native zero counters describe no native solver work.
Optional provider_work retains only reported actual work. Missing provider counts remain None.
Numerical tolerance remains None when the provider supplied no applicable numerical tolerance.
Missing comparison capability retains capability_unavailable; it does not become zero change.

Grouping bounds contains one optional certified box per accepted group.
A None entry means an absent finite certificate, not an empty or unverified group.
Random grouping reports proposal_support_complete only when that method provides proposal-envelope provenance.
Other methods leave proposal_support_complete as None.
Every retained shared design still passes authoritative region membership and constraints.

Release note: Region wrappers retain frozen dynamic geometry without thread-safety claims.
Geometry and grouping results now retain optional containment certificates and provider work evidence directly.

## Frozen Python region providers

These factories return the existing immutable, unsendable CandidateRegion wrapper.

```python
from typing import Protocol

RegionJson = None | bool | int | float | str | list["RegionJson"] | dict[str, "RegionJson"]

class RegionMetadataOnly(TypedDict):
    kind: Literal["metadata-only"]

class RegionRegistryRestore(TypedDict):
    kind: Literal["requires-registry"]
    key: str
    version: int

class RegionDescriptor(TypedDict):
    implementation: str
    schema_version: int
    configuration: RegionJson
    restore: NotRequired[RegionMetadataOnly | RegionRegistryRestore]

class RegionCapabilities(TypedDict, total=False):
    sampling: bool
    rejection_sampling: bool
    exact_measure: bool
    measure: bool
    initialize: bool
    growth: bool
    trimming: bool
    geometry_change: bool
    containment: bool
    exact_proposal_masks: bool

class DynamicRegionSnapshot(TypedDict):
    descriptor: RegionDescriptor
    bounds: DesignBox
    sampling_box: DesignBox
    membership_box: DesignBox | None
    definition: NotRequired[RegionDefinition | None]
    capabilities: RegionCapabilities
    complete_dependency_key: NotRequired[str | None]

class DynamicProviderProposal(TypedDict):
    removal: ArrayLike
    metadata: RegionJson
    payload: RegionJson

class DynamicGeometryEvidence(TypedDict):
    change: float | None
    complete: bool
    status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    metric: str
    work: DynamicWorkEvidence | None
    numerical_tolerance: float | None

class DynamicSubsetEvidence(TypedDict):
    is_subset: bool | None
    complete: bool
    status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None
    method: str
    work: DynamicWorkEvidence | None

class DynamicRegionProvider(Protocol):
    def config_snapshot(self) -> DynamicRegionSnapshot: ...
    def classify(self, samples: FloatArray) -> RegionClassification: ...

class SnapshotRegionProvider(DynamicRegionProvider, Protocol):
    def clone_region_snapshot(self) -> DynamicRegionProvider: ...

class DynamicRegionOperations(DynamicRegionProvider, Protocol):
    def sample(self, count: int, seed: int, options: RegionSamplingOptions) -> RegionSamplingResult: ...
    def exact_measure(self, geometry_work: GeometryWorkPolicy) -> float | None: ...
    def measure(self, options: MeasureOptions, geometry_work: GeometryWorkPolicy) -> MeasureEstimate: ...
    def initialize_from_box(self, initial: DesignBox, geometry_work: GeometryWorkPolicy) -> DynamicRegionProvider: ...
    def expanded(self, rate: float, geometry_work: GeometryWorkPolicy) -> DynamicRegionProvider: ...
    def propose_trimming(self, samples: FloatArray, target: int, keep: BooleanArray, geometry_work: GeometryWorkPolicy) -> Sequence[DynamicProviderProposal]: ...
    def apply_trimmings(self, samples: FloatArray, retained: BooleanArray, payloads: list[RegionJson], trial: bool, geometry_work: GeometryWorkPolicy) -> DynamicRegionProvider: ...
    def geometry_change(self, current: CandidateRegion, geometry_work: GeometryWorkPolicy) -> DynamicGeometryEvidence: ...
    def geometry_subset_evidence(self, container: CandidateRegion, geometry_work: GeometryWorkPolicy) -> DynamicSubsetEvidence: ...

RegionSnapshotCallback = Callable[[DynamicRegionProvider], DynamicRegionProvider]
AnalyticalScore = Callable[[FloatArray], ArrayLike]
AnalyticalSnapshotCallback = Callable[[AnalyticalScore], AnalyticalScore]

def dynamic_region(provider: DynamicRegionProvider, *, snapshot: RegionSnapshotCallback | None = None, immutable: bool = False) -> CandidateRegion: ...
def analytical_region(domain: DesignBox, *, score: AnalyticalScore | None = None, sampling_bounds: DesignBox | None = None, consider_sampling_box: bool = True, descriptor: RegionDescriptor | None = None, snapshot: AnalyticalSnapshotCallback | None = None, immutable: bool = False) -> CandidateRegion: ...

class RegionMetadataData(TypedDict):
    format_version: int
    source_snapshot: int
    snapshot: DynamicRegionSnapshot
    executable_in_export: bool
    portable_restore: bool

class RegionMetadata:
    @staticmethod
    def from_json(metadata: str) -> RegionMetadata: ...
    def to_json(self) -> str: ...
    snapshot: DynamicRegionSnapshot
    data: RegionMetadataData

class RegionRegistry:
    def __init__(self) -> None: ...
    def register(self, key: str, version: int, restore: Callable[[DynamicRegionSnapshot], DynamicRegionProvider], *, snapshot: RegionSnapshotCallback | None = None, immutable: bool = False) -> None: ...
    def restore(self, metadata: RegionMetadata) -> CandidateRegion: ...

class DynamicRegionCut:
    metadata: RegionJson
    source_snapshot: int
    descriptor: RegionDescriptor

class DynamicTrimmingProposal(TypedDict):
    removal: BooleanArray
    cut: DynamicRegionCut

def region_metadata(region: CandidateRegion) -> RegionMetadata: ...
def dynamic_trimming_candidates(region: CandidateRegion, samples: ArrayLike, target: int, keep: ArrayLike, *, geometry_work: GeometryWorkPolicy | None = None) -> list[DynamicTrimmingProposal]: ...
def apply_dynamic_trimmings(region: CandidateRegion, samples: ArrayLike, retained: ArrayLike, cuts: Sequence[DynamicRegionCut], *, trial: bool = False, geometry_work: GeometryWorkPolicy | None = None) -> CandidateRegion: ...
def dynamic_subset_evidence(region: CandidateRegion, container: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None = None) -> DynamicSubsetEvidence: ...
def initialize_dynamic_region(region: CandidateRegion, initial: DesignBox, *, geometry_work: GeometryWorkPolicy | None = None) -> CandidateRegion: ...
def dynamic_region_with_evidence(region: CandidateRegion, samples: ArrayLike) -> CandidateRegion: ...
```

Each provider must implement config_snapshot and classify.
It must also implement clone_region_snapshot, or the factory must receive snapshot(provider).
The explicit snapshot operation must detach every mutable semantic parameter, model, closure capture, and external dependency.
It must return a separate provider holder. Sharing immutable code is allowed.
The binding rejects the same returned holder, but cannot prove that nested mutable captures were detached.
Provider authors own that explicit contract. The binding never substitutes generic deepcopy or a shallow Python clone.

Native construction compares original and detached configuration snapshots.
Every later operation starts from another detached working copy.
The retained provider never executes geometry operations or changes its logical rule.
Provider and score callbacks run only on the Python thread that created the region.
If native code queries the region on a worker thread, that query fails, and no Python code runs there.

`immutable=True` is an opt-in declaration for providers and analytical scores that never change their own state.
Every provider that such a provider returns must also be immutable.
The working copy then is the same Python object, so no `clone_region_snapshot` or `snapshot` call runs.
A query then makes one Python call instead of two. This helps most when the snapshot copy costs more than the query.
The default is `False`. It keeps one detached working copy per operation.
The declaration removes the protection of detached copies. A provider that declares itself immutable but changes its state
can change frozen geometry and later results. The binding cannot check the declaration.
`immutable=True` together with a `snapshot` callback raises `ValueError`, because the declaration replaces every snapshot.
Provider outputs from growth, initialization, and trimming are frozen through the same protocol.
Returned rules keep their declared domain and pass native consistency validation.

Capabilities are independent and default to False. A capability requires its matching method.
The operations protocol lists available method signatures; providers implement only their declared optional operations.
Direct sampling returns a complete native report with actual work and termination.
The native wrapper independently verifies accepted and padding rows and adds its actual validation membership count.
The seed comes from the workflow's explicit native random stream. No borrowed native generator escapes to Python.
sample_region(method="native") selects native direct-provider sampling when declared, then native rejection when permitted.
The existing rejection default remains unchanged. Direct provider distributions need not be uniform or independent.
Exact measures and complete proof evidence undergo native numerical validation.
Incomplete comparison or containment evidence retains its explicit status and absent result.

Descriptors, cut metadata, and cut payloads contain finite JSON-compatible data only.
No executable Python payload or opaque object is retained inside a cut.
Each cut keeps its exact process-local frozen source identity. Stale or foreign cuts are rejected.
Every selected cut is applied together to a detached provider.
The trial flag requests separate trial geometry; it does not authorize changes to retained geometry.

Analytical score providers use the same explicit snapshot operation.
The score callback receives owned sample rows and returns one non-NaN real score per row.
Nonpositive scores define membership. An omitted score accepts every point before optional box intersection.
Native code clips sampling_bounds to the declared domain.
With consider_sampling_box=True, the analytical rule intersects score membership with that box.
With consider_sampling_box=False, accepted rows may lie outside the declared domain and membership_box is None.
The proposal box still limits rejection-sampling proposals. It does not certify whole-set support.
Native analytical regions expose query and declared proposal-restricted rejection capabilities.
They do not invent growth, exact measure, or whole-set proof capabilities.

Numerical result arrays and proof evidence use the direct Python serializer.
They retain signed infinity, actual dtypes, zero axes, and None.
Only finite data-only descriptor/cut metadata and metadata export use JSON.
Every callback array owns copied storage. Callback changes cannot alter retained native evidence.
Original Python callback errors preserve exception identity and traceback through direct and high-level workflows.

Metadata contains no executable callback and claims neither executable_in_export nor portable_restore.
from_json validates metadata without running provider code or importing a descriptor-named module.
An explicit matching registry key and version are required for restoration.
The restore callback receives copied configuration and returns an actual snapshot-capable provider.
Native restoration requires exact snapshot agreement. Matching metadata alone cannot prove semantic callback equivalence.
Registry authors own reconstruction of the declared mathematical rule and dependencies.
A complete_dependency_key is an explicit claim covering all opaque geometry and external model revisions.
Omit it when that completeness cannot be guaranteed; dependent native caches then avoid callback answer reuse.

Release note: Added frozen Python Dynamic and native Analytical region rules with explicit detached snapshots, declared capabilities, original callback errors, detached data-only cuts, and explicit metadata registry restoration.

## Prepared and custom family execution

The option dictionaries below preserve separate types for membership guidance, common optimization,
variant constraints, complete-family constraints, and outer optimization.
Each `dict[str, T]` is expanded only into its matching callback's `**options: T`.
Membership guidance supplies finite solver residuals. It never replaces authoritative membership.
Consecutive `cost` and `family_constraint` calls with the same assignment receive the same immutable `AssignmentScheme` object.
A different assignment receives a new object. Each membership-guidance call receives a new list of regions.

```python
class FamilyMembershipResidual(Protocol[_KeywordOptionT_contra]):

    def __call__(self, samples: FloatArray, regions: list[CandidateRegion], /, **options: _KeywordOptionT_contra) -> ArrayLike:
        ...

class FamilyVariantConstraint(Protocol[_KeywordOptionT_contra]):

    def __call__(self, point: FloatArray, /, **options: _KeywordOptionT_contra) -> ArrayLike:
        ...

class FamilyCompleteConstraint(Protocol[_KeywordOptionT_contra]):

    def __call__(self, point: FloatArray, assignment: AssignmentScheme, /, **options: _KeywordOptionT_contra) -> ArrayLike | tuple[ArrayLike, ArrayLike]:
        ...

class FamilyOptimizerWithOptions(Protocol[_KeywordOptionT_contra]):

    def __call__(self, request: FamilyOptimizerRequest, seed: int, /, **options: _KeywordOptionT_contra) -> FamilyOptimizerReport | None | Generator[ArrayLike, list[FamilyTrial], FamilyOptimizerReport | None]:
        ...

class FamilyOptimizerRequest(TypedDict):
    bounds: DesignBox
    initial_designs: list[FloatArray]
    options: ContinuousSearchOptions
    feasibility_tolerance: float

class FamilyOptimizerReport(TypedDict, total=False):
    proposal: ArrayLike | None
    reported_iterations: int | None
    detail: str | None

FamilyOptimizer: TypeAlias = Callable[[FamilyOptimizerRequest, int], FamilyOptimizerReport | None | Generator[ArrayLike, list[FamilyTrial], FamilyOptimizerReport | None]]

class PreparedFamilyAssignment(TypedDict):
    assignment: AssignmentScheme | Sequence[int]
    bounds: NotRequired[DesignBox | None]
    initial_design: NotRequired[ArrayLike | None]
    linear_inequalities: NotRequired[LinearInequalities | None]
    linear_equalities: NotRequired[LinearEqualities | None]
```

An optimizer receives a copied finite box, one start, effective controls, physical tolerance, and a native unsigned seed.
It returns `None`, a report, or a generator.
The generator yields finite in-bound two-dimensional query rows and receives actual `FamilyTrial` evidence.
Returned reports contain only proposal, reported iterations, and detail.
Native verification checks the start and final proposal; reported objective or feasibility cannot override observations.
Original generator creation, send, close, and parsing exceptions retain identity and traceback.
Interrupted queries keep completed native work and close the generator without fabricated feedback.

Prepared assignments must be unique and canonical.
A prepared assignment can hold hard linear rows of its packed design: `linear_inequalities` and `linear_equalities`
(`{"matrix", "rhs"}`, one column per packed coordinate, the component width times the number of groups). The solver of
that assignment receives them as solver rows, and the checks of the start and the proposal apply them after the exact
bounds and before membership, with the family `feasibility_tolerance` and the reasons and residual fields of
`CommonDesignOptions`. Rows that exclude every checked point give a search miss (`design=None`, cost `inf`), never a
certificate, so a family can end with `final_status="search-miss"` but not `"certified-infeasible"` because of them.
Rows with nonfinite entries, another right-hand side count, or another column count raise `ValueError` before any
solve. The family searches take linear rows only per assignment: `options["common_design"]` with `linear_inequalities`
or `linear_equalities` raises `ValueError`, because rows in the group witness search alone would let a certified
infeasible group refer to requirements that the cost check does not apply. One family has one set of linear
requirements.
A supplied box bypasses witness preparation but still obeys declared product domains and original membership checks.
An omitted box derives from native geometry. An omitted start uses verified evidence or the midpoint.
Call-local memo answers retain conclusive summaries in insertion order.
Search misses do not become infeasibility certificates.
No persistent cache/revision arguments are accepted.

## Learning example: detached analytical state

This example defines one real coordinate and the membership rule `x <= threshold`.
The snapshot method copies the only mutable model parameter into a separate holder.
Models with mutable arrays or nested models must also detach those values explicitly.

```pycon
>>> import numpy as np
>>> from numpy.typing import NDArray
>>> from designoptrs import DesignBox, analytical_region
>>> class ThresholdScore:
...     def __init__(self, threshold: float) -> None:
...         """Store the finite scalar threshold for one-dimensional real query rows."""
...         self.threshold = threshold
...     def clone_region_snapshot(self) -> "ThresholdScore":
...         """Copy numerical model state into a separate score provider."""
...         return ThresholdScore(self.threshold)
...     def __call__(self, samples: NDArray[np.float64]) -> NDArray[np.float64]:
...         """Return one real score per row; nonpositive values define membership."""
...         return samples[:, 0] - self.threshold
>>> model = ThresholdScore(0.5)
>>> region = analytical_region(DesignBox([0.0], [1.0]), score=model,
...                            consider_sampling_box=False)
>>> model.threshold = 0.1
>>> region.contains([[-2.0], [0.4], [0.8]]).tolist()
[True, True, False]
>>> region.membership_box is None
True
```

The retained region uses its frozen threshold of 0.5.
The negative query lies outside the declared domain, but the analytical rule accepts it.
The finite proposal box therefore cannot certify the whole membership set or its total measure.
Native total-measure estimation requires a finite certified membership box or an explicit measure provider.
Set consider_sampling_box=True when the intended mathematical set also includes that box intersection.



## Component trimming strategies and observed work

```python
from collections.abc import Generator

class ComponentExternalWork(TypedDict, total=False):
    passes_completed: int | None
    candidates_evaluated: int | None
    search_complete: bool | None
    provider_work: DynamicWorkEvidence | None

class ComponentStrategyWork(TypedDict):
    passes_completed: int
    proposals_generated: int
    proposals_considered: int
    trial_regions: int
    final_regions: int
    measure_requests: int
    trial_measure_requests: int
    containment_queries: int
    ranking_calls: int
    callback_internal_work: DynamicWorkEvidence | None
    provider_operations: list[DynamicWorkEvidence | None]
    external: ComponentExternalWork | None
    unavailable: list[Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"]]

class ComponentStrategyOutcome(TypedDict):
    trimming: ComponentTrimResult | None
    component_measures: list[MeasureEstimate] | None
    work: ComponentStrategyWork

class DynamicCutMetadata(TypedDict):
    source_snapshot: int
    descriptor: RegionDescriptor
    metadata: RegionJson
    executable_in_export: bool
    portable_restore: bool

class DynamicCutTag(TypedDict):
    dynamic: DynamicCutMetadata

ComponentCutDescription = PlanarCutTag | CornerCutTag | DynamicCutTag

class ComponentStrategyCut:
    kind: Literal["planar", "corner", "dynamic"]
    description: ComponentCutDescription

class ComponentCutDiagnostic(TypedDict):
    component: int
    target: int
    anchor: int | None
    cut: ComponentStrategyCut
    viable_inside: int
    excluded_inside: int
    excluded_removed: int
    nonexcluded_inside: int
    component_viable_inside: int
    component_excluded_removed: int
    component_nonexcluded_inside: int

class ComponentPassCut(TypedDict):
    component: int
    target: int
    anchor: int | None
    cut: ComponentStrategyCut

class ComponentPassDiagnostic(TypedDict):
    pass_index: int
    anchor: int | None
    viable_inside: int
    excluded_inside: int
    nonexcluded_inside: int
    is_inside: BooleanArray
    regions: list[CandidateRegion]
    cuts: list[ComponentPassCut]

class ComponentMeasureReply(TypedDict):
    value: float | None
    status: Literal["work-limit", "degenerate", "arithmetic-unavailable", "hull-consistency", "capability-unavailable", "membership-tolerance"] | None

ComponentCutMeasureQuery = Literal["viable-volume", "component-measure", "total-measure", "weighted-measure"]
ComponentCutRanker = Callable[[ComponentCutDiagnostic], ArrayLike | Generator[ComponentCutMeasureQuery, ComponentMeasureReply, ArrayLike]]
ComponentPassRanker = Callable[[ComponentPassDiagnostic], ArrayLike | Generator[Literal["viable-volume", "total-measure"], ComponentMeasureReply, ArrayLike]]

class ComponentTrimmerRequest(TypedDict):
    regions: list[CandidateRegion]
    layout: ComponentLayout
    samples: FloatArray
    acceptable: BooleanArray
    useful: BooleanArray
    scores: FloatArray
    protected: BooleanArray | None
    orders: list[list[int]]

class ComponentTrimmingControls(TypedDict):
    options: ComponentTrimmingOptions

class ComponentTrimmerOutput(TypedDict):
    candidate_regions: Sequence[CandidateRegion]
    work: NotRequired[ComponentExternalWork]

ComponentWholeTrimmer = Callable[[ComponentTrimmerRequest, ComponentTrimmingControls, int], ComponentTrimmerOutput | Generator[Literal["run_builtin"], ComponentTrimmerOutput, ComponentTrimmerOutput]]

def trim_components_with_strategies(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, *, protected: ArrayLike | None = None, options: ComponentTrimmingOptions | None = None, seed: int = 0, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None = None, trimmer: ComponentWholeTrimmer | None = None, cut_ranker: ComponentCutRanker | None = None, component_ranker: ComponentCutRanker | None = None, pass_ranker: ComponentPassRanker | None = None) -> ComponentStrategyOutcome: ...
```

The input contains finite full-design rows and aligned actual Boolean masks.
Scores may contain positive infinity. NaN and negative infinity are invalid.
An explicit protected row must initially belong to the source product.
Native code preserves protected rows and at least one viable row after an accepted change.
Viable means acceptable and useful. Viable rows guide ranking; they are not all protected automatically.

Cut and component callbacks receive copied counts and an immutable owning ComponentStrategyCut.
The cut wrapper has no public constructor. Its kind and copied description getters execute no geometry operations.
The wrapper is frozen and unsendable. Its description contains owned arrays and data-only Dynamic metadata.
Pass callbacks receive copied counts, copied observed labels, frozen candidate regions, and accepted cut records.
These regions describe the actual current pass, even when detailed cut diagnostics are not retained.
Each cut record keeps the selected component, target row, optional anchor, and owning immutable cut.
Snapshots remain valid after callback return. Editing copied dictionaries, lists, arrays, or descriptions cannot alter native evidence.
Creating snapshots executes no membership query, measure query, or provider callback.
Explicit Python queries on retained region snapshots are external collaborator work outside the native strategy counters.
Callbacks must honor and report their own opaque work. Native counters do not imply zero external work.
Lazy measure requests and built-in delegation requests add to the native strategy counters.
No callback receives a callable native measure handle, borrowed diagnostic, or borrowed control.
A callback can return a one-dimensional numeric rank directly.
Alternatively, it returns a generator that yields an allowed measure-name string.
Only that request invokes the corresponding native lazy method.
Cut and pass generators can request viable_volume, calculated once from their current full-design sample evidence.
The estimate uses the viable bounding-box volume and observed viable fraction inside that box.
It requires no geometry measure or model callback. Its result stays local to that diagnostic.
The reply contains a finite value and status=None, or value=None and the exact unavailable status.
Repeated reads use the native diagnostic's current-trial cache.
No binding cache survives a different diagnostic or invocation.
An unavailable observation keeps the native candidate unavailable, even if the generator returns a favorable rank.
An original callback error propagates with its original identity and traceback. It does not become missing geometry.

Native code requires nonempty finite rank vectors and compares them lexicographically.
Larger vectors win. Exact ties keep the earlier candidate.
Replacing a ranker changes selection and can change solution quality.
The default count policy performs no trial measures. Selected output measurements remain required.
Numeric rank arrays use the separate numeric-array contract, including Boolean arrays converted to real values.
Integer and Boolean controls and scalar evidence use strict scalar extraction.

A whole trimmer receives copied prepared input, copied options, and a native-derived unsigned 64-bit seed.
Its output supplies geometry and separate optional work facts. It cannot supply authoritative labels or counts.
The whole trimmer may return directly, or yield "run_builtin" from a generator.
Delegation uses the original synchronous native request, controls, rankers, random stream, and counters.
Editing request copies or reply arrays cannot change those inputs.
The delegation reply owns candidate wrappers and actual optional work facts.
Repeated delegation cannot reset the native counters.
Unavailable built-in geometry retains the native source product and false completion evidence in the delegation reply.
Its exact unavailable status remains in the native work record.
Delegation errors propagate from the native Result boundary. The binding never infers statuses from error text.
Generators close on protocol or native failure. A later close error cannot replace the original failure.

Every candidate undergoes native whole-set containment checks, original-row classification, and protected-row checks.
No design model is evaluated during this validation.
Externally reported passes, constructions, completion, and provider work remain None when omitted.
The work record keeps native observed operations separate from the opaque work of the callback.
Planar and corner proposals rank from masks when detachment is zero. Accepted cuts apply once per trim.
Exact native box trial membership constructs no trial geometry and computes no classification scores.
Successful wrappers report completed_rows and completed_classification_calls, including actual zeros.
A failed wrapper may conceal internal completion. Both completion fields then remain None.
The admitted unresolved rows remain in membership_rows_reserved and still consume the native row budget.
membership_evaluations counts successfully returned rows and reported measurement rows.
It is not an exact total of executed internal rows while reservations remain.
classification_calls counts direct calls entered and internal calls confirmed after a successful wrapper.
An unobserved internal call count remains None in its admission record.
A rejected admission creates no record and performs no associated query or construction.
Successful exact measurement releases its fallback-row reservation and records zero completed classification rows and calls.
Failed measurement retains that reservation when fallback classification could have occurred.
This conservative admission can stop later work earlier after unavailable geometry. It protects the work cap.
Provider-internal work remains in the separate optional provider observations.
The binding copies every native field directly. It does not derive completed counts or replace None with zero.
Unknown or false external completion produces completion_unavailable, never search_complete=True.
If query caps prevent initial validation, trimming and component_measures remain None.
These fields do not describe an empty or verified result.

ComponentIterationRecord.trimming_strategy_work retains the current invocation or None for ordinary dispatch.
ComponentOptimizationResult.trimming_strategy_work retains every strategy invocation, even when iteration history is disabled.
CompletionUnavailable remains completion_unavailable in every component trimming status field.

Native component trimming exposes propose, rank, and apply seconds through ComponentTrimResult.timings.
ComponentIterationRecord.trimming_timings retains the summary when detailed trimming history is disabled.
Progress receives the summary even when iteration history is also disabled.
None means trimming did not run or a whole-trimmer callback supplied no internal timings.
Zero remains a measured stage value. Iteration leanness has its own clock.
Propose prepares and requests cuts. Rank checks trial membership and compares proposals.
Requested trial construction, trial measures, and selected-cut diagnostics belong to rank.
Apply completes selected updates and checks their actual membership.
Ordering, initial preparation, complete-pass comparisons, and final summary measures remain outside these stages.

Selected box updates preserve merged prior evidence. Opaque whole-trimmer output retains mandatory evidence attachment.
Concrete boxes can rank exact trial membership without constructing trial regions.
Dynamic providers retain their authoritative trial, final, membership, containment, and measure callbacks.

Box IterationTimings includes trimming_order, leanness, and measure alongside every existing stage.
The stages do not overlap. Trimming order excludes the separate leanness order.
Leanness includes its own order. Measure includes lean-box membership and the retained useful fraction.
Measurements inside the trimmer remain in trim. Total excludes the progress callback.
Skipped stages stay zero. Progress receives box timings when retain_history is False.

optimize_components accepts the same whole trimmer and independent rankers.
The standalone interface calls that keyword limits.
The ordering callback returns complete local exclusion permutations. Native code validates those orders.
Omitting these callbacks preserves the native built-in workflow.
Native strategy work is independent of completed model rows and retained history.
Unknown external completion can preserve accepted geometry, but cannot certify convergence.
The callback receives observation copies of options and limits. Editing them cannot change native controls.
Native options() and limits() accessors expose immutable original controls to the bridge.
No report or delegated reply can replace those controls.

Release note: Added checked component trimming strategies with independent rankings, owned pass geometry and cut snapshots, explicit lazy measures, whole-trimmer delegation, native admission and optional completion evidence, and separate opaque work.

The actual new native exports are ComponentStrategyCut and trim_components_with_strategies.
All other new names in this section describe dictionaries or callback types.

## Region policies and current source alignment

`PlanarRegionOptions.shape_definition` accepts `"none"`, `"extremes"`, and `"extremes-and-anchors"`.
The default is `"none"`. `CornerRegionOptions.shape_definition` accepts the same values and defaults to `"extremes-and-anchors"`.
The retired `include_anchors_in_shape_definition` option has no alias.
These choices control extra shape evidence. They can change seeded search trajectories and final geometry.

Planar detailed redundancy checks default to every fifth cut-adding update.
Corner checks default to every tenth cut-adding update. Growth and evidence-only refreshes consume no cadence slot.
Keeping redundant cuts longer saves proof work but can change later growth and search quality.
Setting the cadence to one requests a detailed check at every eligible update.
Planar `redundancy_rule` is `"exact"` by default: a cut without a witness is removed only with a linear-program proof.
`"witness"` removes older cuts without a projected-evidence witness with no proof. It solves no linear program, but it can remove a cut
that still bounds the region, so the region can accept bad designs and run statuses can change.
`witness_source` selects the rows that the witness rule projects: `"evidence"` (default; the region evidence, the update
samples, and the current anchors) or `"anchors"` (the anchors only). `"anchors"` projects fewer rows and costs less work,
but it usually removes more older cuts without proof, so the region grows more and can accept more bad designs.

`GeometryWorkPolicy.planar_vertex_method` is `"enumeration"` by default: a convex comparison solves every choice of `k`
boundary rows of a planar region. `"incremental"` is the opt-in double description method. It inserts one cut at a time,
so its work follows the vertex count, and `maximum_combinations` then caps its work units as they occur. Both methods give
the same vertices when both complete. `"incremental"` tests near-singular rows only for the row choices that define a vertex,
so a comparison that `"enumeration"` reports as `"work-limit"` or `"arithmetic-unavailable"` can complete, and a component
search can then converge on geometry.

Corner `redundancy_neighbor_count` defaults to 24; zero disables the neighbor proof.
`sampling_box_maximum_points` defaults to 100000 and must be positive.
The tightened sampling box limits proposal generation. It does not replace the authoritative membership envelope.

Trimming order names are `"score-ascending"`, `"score-descending"`, `"score-ascending-then-descending"`, and `"random"`.
Component trimming defaults to `"reduced"` passes, and box trimming defaults to `"full"` passes, as in DesignOptPy.
`"full"` remains available. It costs more trial work and can select other regions.

`"geometry-incomplete"` reports an unavailable final attempted convergence comparison.
A diagnostic-only comparison during fixed iterations does not set this stopping fact.
The complete `SsoTerminationReason` type uses the native serializer's hyphenated names.

`CompensationRetention.base_evaluations=True` retains completed optimizer-verification records.
Each record keeps the verified design and raw performance and physical feasibility deficit matrices.
It makes no extra model call. Failed verification can leave fewer records than `search_outputs`.
The default `False` keeps this evidence unavailable as `None`.

## Component trial-work counters

`ComponentTrimResult.candidates_evaluated` counts actual construction attempts. It does not count every cheap membership trial.
`ComponentTrimResult.unavailable_trials` counts proposals dropped because their trial geometry was unavailable. The trim stays in use.
`shortcut_trials` counts trials whose hull membership came from a `fast_trial_membership` shortcut without the full update.
`ComponentLeannessResult` has the same count, and each iteration record holds `trimming_shortcut_trials` and `leanness_shortcut_trials`.
The count is zero with the default `HullRegionOptions(fast_trial_membership=False)`.
A shortcut skips fits, so the failure of a skipped fit is not recorded. A positive count with `search_complete=True` states that the completion relies on the shortcuts.
`rank_deficient_trials` counts hull trials rejected because their inside rows cannot span a full-dimensional hull:
at most `dimension` rows, or rows that fail the rank test of a hull fit. Such a trial is a point, a segment, or another set of zero measure.
A hull region cannot represent it, and it can never be the best proposal. The search rejects it and does not record it as unavailable.
These trials therefore keep `search_complete=True` and do not give the `geometry-unavailable` status.
`ComponentLeannessResult` has the same count, and each iteration record holds `trimming_rank_deficient_trials` and `leanness_rank_deficient_trials`.
The rule applies to trials that rank a proposal. Proposal generation, evidence refresh, and the update of a selected proposal keep their failures.
A hull fit failure on full-rank rows, such as a construction tolerance or a consistency check, stays an unavailable trial.
The counts count executed trial attempts. Trimming skips a repeated retained mask before its trial, so the repeat adds to no count; a custom cut ranker turns that skip off. Leanness does not skip repeated masks, so each repeated leanness trial counts. No shortcut gives a membership to a rank-deficient trial.
These counters do not describe private work inside a custom whole-trimmer callback. That work remains unavailable unless reported separately.

## Region descriptions, point hulls, custom base samplers, and evaluator metadata

```python
def describe_geometry(region: CandidateRegion, *, geometry: GeometryWorkPolicy | None = None) -> GeometryDescription: ...
def compute_convex_hull(points: ArrayLike, *, geometry: GeometryWorkPolicy | None = None) -> ConvexHullFacets: ...
def find_facet_reference_point_normal(facet_vertices: ArrayLike, facet_indices: ArrayLike, *, face_point_preference: Literal["center", "vertex"] = "center") -> FacetReferences: ...
def find_convex_hull_facet_normal_inside(points: ArrayLike, *, face_point_preference: Literal["center", "vertex"] = "center", geometry: GeometryWorkPolicy | None = None) -> InwardHullFacets: ...
def is_in_convex_hull_with_facet_normal(facet_points: ArrayLike, inward_normals: ArrayLike, query_points: ArrayLike, *, options: FacetMembershipOptions | None = None, variant_good: VariantScoreCallback | None = None, variant_bad: VariantScoreCallback | None = None) -> RegionClassification: ...
def is_in_convex_hull_linear_programming(hull_points: ArrayLike, query_points: ArrayLike, *, options: LinearProgrammingMembershipOptions | None = None, geometry: GeometryWorkPolicy | None = None) -> LinearProgrammingMembership: ...
# New keywords of existing functions:
def sample_individual_feasible(..., sampler: Callable[[DesignBox, int, int], ArrayLike] | None = None) -> RegionSamplingResult: ...
def sample_all_feasible(..., sampler: Callable[[DesignBox, int, int], ArrayLike] | None = None) -> RegionSamplingResult: ...

class GeometryDescription(TypedDict):
    kind: Literal["box", "convex", "corner"]
    bounds: FloatArray | None
    boundary: FloatArray | None
    complete: bool
    status: GeometryUnavailableStatus | None

class PlanarHullEvidence(TypedDict):
    vertices: FloatArray | None
    simplices: RegionIndexArray | None
    measure: float | None
    complete: bool
    status: Literal["complete", "undefined", "work-limit", "arithmetic-unavailable"]

class ConvexHullFacets(TypedDict):
    facet_indices: RegionIndexArray
    measure: float

class FacetReferences(TypedDict):
    reference_points: FloatArray
    normals: FloatArray

class InwardHullFacets(TypedDict):
    facet_points: FloatArray
    inward_normals: FloatArray
    facet_indices: RegionIndexArray
    measure: float
    facet_offsets: FloatArray

class FacetMembershipOptions(TypedDict, total=False):
    tolerance: float | None
    facet_offset: ArrayLike | None
    coordinate_range: ArrayLike | None
    scoring: RegionScoringOptions
    membership_batch_size: int | None

class LinearProgrammingMembershipOptions(TypedDict, total=False):
    tolerance: float
    hull_vertices_only: bool

class LinearProgrammingMembership(TypedDict):
    is_inside: BoolArray
    score: FloatArray
    linear_programs: int
    pivots: int
    elapsed_seconds: float

class MultiFidelityEvaluationMetadata(TypedDict):
    is_uncertain: BoolArray
    low_fidelity_evaluation_metadata: object | None
    high_fidelity_evaluation_metadata: object | None

StartBatchRowMetadata: TypeAlias = Callable[[object, int], object | None]
```

`describe_geometry` returns the normalized description that `geometry_change` and `is_subset` compare.
Coordinates are normalized to the declared domain, `(x - lower) / width`, and rounded to `precision_digits` decimal places.
A bounding box, an unfitted hull, and a planar region without cuts are `"box"`: `boundary` holds the lower and upper endpoints.
A fitted hull and a planar region with cuts are `"convex"`: `boundary` holds the sorted unique vertices.
A corner-removal region is `"corner"`: each row of `boundary` is one merged exposed face (face axis, plane coordinate,
then the lower and upper limits of the other coordinates). A work cap or unavailable arithmetic is not an error: the record
has `complete=False`, no arrays, and the geometry status, for example `"work-limit"` when the planar reconstruction needs more
than `maximum_combinations` plane choices. A dynamic region has no native description and raises `ValueError`.
One normalized format lets one metric compare different representations, because a box enters a comparison with convex
geometry as its corners, and a convex set is the convex hull of its vertices.

`CandidateRegion.convex_hull_evidence` (planar regions only) returns the vertices, the facets (`simplices`, rows of vertex
indices), and the measure of the region or of one slice. `fixed_variables` holds one value per coordinate, NaN for a free
coordinate; the slice lives in the free coordinates, so its vertices have one column per free coordinate. An empty slice is
complete with measure 0, and a lower-dimensional slice has vertices, no facet, and measure 0. The method enumerates the
vertices: it solves every choice of `active` plane rows and keeps the solutions that satisfy every cut within `tolerance`.
Its work is the binomial count of plane choices, so `maximum_candidates` caps it before any solve and gives `"work-limit"`
with no arrays. A region without evidence and without an explicit envelope gives `"undefined"`.
Other region kinds raise `ValueError`.

The point-hull functions work on plain point matrices, without a design domain or a region object.
`compute_convex_hull` returns zero-based facet row indices (one facet of `d` rows per row) and the measure in `[0, +inf]`;
`+inf` means only that the measure exceeds the float64 range. Boundary points that are not vertices are dropped, and the facet
order is not part of the contract. Points of affine rank below `d` raise `RuntimeError` with `geometry_status="degenerate"`.
`find_facet_reference_point_normal` returns one reference point (the facet center, or with `face_point_preference="vertex"`
the first indexed vertex) and one unit normal of arbitrary sign per facet. `find_convex_hull_facet_normal_inside` turns every
normal into the hull and returns `facet_offsets`, the nonnegative outward plane shifts that keep every input point inside.
Its `face_point_preference` selects the same reference point: `"center"` (default) or `"vertex"` (the row
`points[facet_indices[f, 0]]`), returned in `facet_points`. Another text raises `ValueError` before any hull work.
Both choices name a point on the same facet plane, so the normals, the facet indices, and the measure do not change.
The offsets and the automatic tolerance of `is_in_convex_hull_with_facet_normal` use the reference point, so labels can
differ between the choices only for queries within the rounding allowance of a facet plane. A vertex is an input row,
so the plane passes exactly through it; a center lies in the middle of the facet, so nearby queries have smaller
distances to it. Pass the range of `points` as `coordinate_range` to keep the automatic tolerance independent of the
range of the reference points.
`is_in_convex_hull_with_facet_normal` labels a query inside when it passes every facet within the tolerance: `tolerance`
(None, the default, selects an automatic tolerance from the floating-point spacing of each projection), `facet_offset`
(the offsets above), `coordinate_range` (the width of the automatic tolerance), `scoring` (a region scoring record), and
`membership_batch_size` (rows per deficit matrix). With `scoring.enabled`, the optional `variant_good` and `variant_bad`
callables `(deficits, weights) -> scores` replace the built-in variant score; they rank rows and never change labels.
`is_in_convex_hull_linear_programming` solves one feasibility linear program per query: the query is inside exactly when
nonnegative weights that sum to one reproduce it from the hull points (barycentric weights). The test also decides point sets
of lower dimension, such as a segment in a plane. A score of -1 is a feasible program, 1 is certified infeasibility, and NaN
is inconclusive (a pivot cap or a numerical failure); NaN does not prove that the query is outside.
`hull_vertices_only=True` (default `False`) first reduces the points to the hull vertices, so each program is smaller and
faster. Tradeoff: the solver works on another program, so a query within the tolerance of the boundary can change its label,
and an inconclusive result can appear or disappear.

`sample_individual_feasible(..., sampler=f)` and `sample_all_feasible(..., sampler=f)` take a custom base sampler with the
form of the box SSO `sampler`: `f(bounds, count, seed)` returns `(count, width)` rows in the `DesignBox` `bounds`.
The individual sampler calls it with the proposal box of one component for every proposal batch and padding filler; the
joint sampler calls it with the combined proposal box of complete designs. Native code rejects rows of another shape,
nonfinite values (`"sampler must return finite samples with the requested shape"`), and rows outside the box
(`"sampler samples must lie within the proposal box"`), all as `ValueError`. An exception of `f` propagates unchanged.
Rejection keeps the distribution of the sampler restricted to the region, so only a uniform sampler gives uniform samples.

Evaluator metadata. A Python `DesignEvaluation(..., metadata=obj)` keeps `obj` by identity. Native metadata must be
`Send + Sync`, and a Python object handle is both, so the object itself travels with the evaluation and comes back
unchanged wherever a record keeps the metadata. The composite native evaluators attach their own records:
a multi-fidelity evaluation has the `MultiFidelityEvaluationMetadata` record `{is_uncertain, low_fidelity_evaluation_metadata,
high_fidelity_evaluation_metadata}` (the performance selection and the member metadata of both calls, None when a call did not
run or attached none), and a compensation evaluation has its `CompensationDiagnostics` record. These records convert to new
dictionaries at each read. Each retained compensation base record (`retention={"base_evaluations": True}`) holds
`evaluation_metadata`, the metadata of its verified base evaluation, or None.
With `options={"batch_start_evaluation": True}` (and `do_not_optimize_if_initial_is_valid=False`), one base call evaluates all
starts of an A-space row, so the call metadata describes the whole batch. `NativeEvaluator.compensation(...,
start_batch_row_metadata=f)` then calls `f(call_metadata, row)` with the zero-based row of each start in that call; the start,
and a selected evaluation that came from it, keeps the returned object (None for no metadata). Without `f`, a batched start
has no metadata; a call without metadata makes no call of `f`. One-row calls keep their own metadata and never call `f`.
