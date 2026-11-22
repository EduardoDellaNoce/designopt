# Native core model and sampling interfaces

This fragment defines complete new modules for coordinator registration and central contract integration.
Register `core_evaluation`, `core_sampling`, and `functional_mapping` through their `register` functions.
The coordinator owns declarations, package exports, contracts, stubs, and shared release notes.
No existing simple sampling or geometry interface changes.

All numerical algorithms run in `designopt-core`. Callback numerical arrays are owned copies.
Original Python callback exceptions retain their instance and traceback.
Classes with Python callbacks remain on their creating Python thread. No callback requires `Send` or `Sync`.
Numeric arrays accept Boolean arrays under the existing numeric-array contract.
Classification labels and region criteria require actual Boolean arrays.
Every integer, real, and Boolean control uses the shared strict scalar helpers.
Integer controls reject Boolean values. Real scalar callbacks reject Boolean and complex scalars.
Unknown options raise `ValueError`. Missing evidence remains `None`.

The declarations below use existing `FloatArray`, `BoolArray`, `DistanceOptions`, and `SamplingResult` contracts.
They also use existing native `DesignBox`, `MappingResponse`, `FunctionalVariable`, and `InterpolationCurve` classes.
Imports needed by central integration are `Callable`, `Generic`, `Literal`, `NotRequired`, `Protocol`, `Sequence`, `TypeAlias`, `TypeVar`, and `TypedDict`.
`ArrayLike` comes from `numpy.typing`.

## Sample evaluation and classification

`evaluate_samples` calls once in vectorized mode, including empty input batches.
Per-row mode passes a one-dimensional copy of each row.
Finite samples and finite callback outputs are required.
Native normalization keeps the sample axis first. Scalars become one column and require one vectorized sample.
A vector becomes one row for one sample, or one column for multiple samples.
Per-row trailing output shapes must agree. Empty per-row batches require `output_shape`.
An empty `output_shape` declares one scalar column. Shape dimensions can be zero.

Classification metrics aggregate all entries, regardless of array rank.
Confusion masks preserve the original Boolean array shape. `sample_count` counts entries across all axes.
Fractional externally weighted counts are supported by `classification_evaluation_metrics`.
Membership metrics independently count four masks along axis zero and preserve the remaining dimensions.
Membership masks need equal shapes and at least one axis. They need not be mutually exclusive.
Every undefined metric remains native `NaN`; no zero score is substituted.

```python
class ClassificationMetrics(TypedDict):
    """Aggregate classification ratios; undefined populations produce NaN."""
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_score: float
    balanced_accuracy: float
    false_positive_rate: float
    false_negative_rate: float
    matthews_correlation: float

class ConfusionMatrix(TypedDict):
    """Copied mutually exclusive masks and native population counts."""
    true_positive: BoolArray
    true_negative: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray
    true_positive_count: float
    true_negative_count: float
    false_positive_count: float
    false_negative_count: float
    sample_count: int

class ClassificationEvaluationArrays(TypedDict):
    """Classification ratios after reducing membership arrays along axis zero."""
    accuracy: FloatArray
    precision: FloatArray
    recall: FloatArray
    specificity: FloatArray
    f1_score: FloatArray
    balanced_accuracy: FloatArray
    false_positive_rate: FloatArray
    false_negative_rate: FloatArray
    matthews_correlation: FloatArray

def evaluate_samples(
    function: Callable[[FloatArray], ArrayLike], samples: ArrayLike, *,
    mode: Literal["vectorized", "per-row"] = "vectorized",
    output_shape: Sequence[int] | None = None,
) -> FloatArray: ...
def classification_metrics(expected: ArrayLike, predicted: ArrayLike) -> ClassificationMetrics: ...
def classification_evaluation_metrics(
    false_positive: float, false_negative: float, true_positive: float, true_negative: float,
) -> ClassificationMetrics: ...
def confusion_matrix(expected: ArrayLike, predicted: ArrayLike) -> ConfusionMatrix: ...
def classification_membership_metrics(
    false_positive: ArrayLike, false_negative: ArrayLike,
    true_positive: ArrayLike, true_negative: ArrayLike,
) -> ClassificationEvaluationArrays: ...
```

## Structured scalar grids

Grid evaluation supports one to three free coordinates. `NaN` fixed-variable entries mark free coordinates.
Finite fixed coordinates must lie in the box. Omitted fixed variables make every coordinate free.
Counts accept one shared strict integer or one count per free coordinate.
One node uses the midpoint; more nodes include both endpoints.
Two- and three-dimensional grids use `xy` indexing: axis zero varies the second free coordinate.
Final grid channels contain natural-order free coordinates followed by the scalar output.
An available zero-column secondary group produces a secondary coordinate-only grid.
The callback runs once with a copied full-design matrix and returns a strict `GridResponse` instance.
Numerical response and grid arrays are copied. Opaque metadata retains its Python identity.
Metadata is generic and is never interpreted by native numerics.

```python
MetadataT = TypeVar("MetadataT")

class GridResponse(Generic[MetadataT]):
    """Finite primary and optional secondary scalar groups with opaque typed metadata."""
    def __new__(
        cls, primary: ArrayLike, secondary: ArrayLike | None = None,
        metadata: MetadataT | None = None,
    ) -> GridResponse[MetadataT]: ...
    @property
    def primary(self) -> FloatArray: ...
    @property
    def secondary(self) -> FloatArray | None: ...
    @property
    def metadata(self) -> MetadataT | None: ...

class DesignSpaceGridData(TypedDict, Generic[MetadataT]):
    """Evaluated rows, structured coordinate/value grids, and opaque callback metadata."""
    points_evaluated: FloatArray
    function_values: FloatArray
    secondary_function_values: FloatArray | None
    function_metadata: MetadataT | None
    primary_grid: FloatArray
    secondary_grid: FloatArray | None
    free_variables: list[int]
    grid_shape: list[int]
    elapsed_seconds: float

def compute_design_space_grid_value(
    function: Callable[[FloatArray], GridResponse[MetadataT]], bounds: DesignBox,
    number_points: int | Sequence[int], *, fixed_variables: ArrayLike | None = None,
) -> DesignSpaceGridData[MetadataT]: ...
```

## Fixed and functional mappings

`FixedVariableMapping` exposes the full native fixed-coordinate adapter without replacing `expand_fixed_variables`.
Each `None` consumes a free input column. Finite coordinates prescribe full-design values.
The mask constructor requires actual Boolean labels and one fixed value per true entry.
All-fixed adapters accept zero input columns.
`reduce_bounds` removes fixed entries from finite full-width vectors.
The caller owns bound ordering and fixed-coordinate feasibility.
Optional empty design vectors remain unavailable as `None`.
A supplied full-width vector becomes an available empty vector when all coordinates are fixed.
Component remapping removes fixed indices and preserves order, repetitions, and empty groups.

`ContinuousVariableMapping` uses existing `FunctionalVariable` records and existing native interpolation curves.
It adds complete setup expansion and optional custom interpolation factories.
One free setup node uses the location midpoint. Multiple nodes include both endpoints.
Fixed support points replace coincident free nodes before setup bounds and component groups expand.
Fixed values are prescribed independently of free-value bounds. `NaN` fixed locations ignore their paired values.
Location bounds must be finite and strictly increasing. Value bounds may be infinite but cannot contain `NaN`.
Initial values must be finite and lie inside their value intervals.

Native interpolation defaults to shape-preserving cubic Hermite interpolation (`pchip`) with extrapolation enabled.
A custom factory receives copied sorted support locations and aligned finite values for each design and variable.
It returns a mutable callable. That callable receives copied real query arrays and returns real arrays or strict real scalars.
The custom callable owns query/output shapes, finiteness policy, and extrapolation policy.
Factory and curve failures propagate directly. There is no native fallback for a failed custom interpolation rule.
Built-in policy options must be omitted with custom factories; they would otherwise be ignored.
Capture custom options in the Python factory closure.

Both mapping classes can store an optional system callback. Calling the adapter requires this callback.
It returns a strict `MappingResponse` with one row per design. Signed infinity rejection signals remain present.
`build_functions` works without a system callback. Curve handles own their required support data.
Empty batches make no custom factory calls. All-fixed functional variables consume zero input columns.

```python
class FixedVariableDesignData(TypedDict):
    """Native reduced vectors and remapped component groups; unavailable vectors remain None."""
    lower_bound: FloatArray | None
    upper_bound: FloatArray | None
    initial_design: FloatArray | None
    component_indices: list[list[int]]

class FunctionalCurve:
    """Owned custom mutable curve returned by a native functional mapping."""
    def __call__(self, queries: ArrayLike) -> FloatArray: ...

FunctionalCurveHandle: TypeAlias = InterpolationCurve | FunctionalCurve
FunctionalModel: TypeAlias = Callable[[list[list[FunctionalCurveHandle]]], MappingResponse]
InterpolatorFactory: TypeAlias = Callable[[FloatArray, FloatArray], Callable[[FloatArray], ArrayLike]]

class ContinuousMappingOptions(TypedDict, total=False):
    """Native node placement, prescribed support, interpolation, and component expansion controls."""
    number_of_free_interpolation_nodes: int | Sequence[int]
    fixed_point_locations: ArrayLike | None
    fixed_point_values: ArrayLike | None
    component_indices: Sequence[Sequence[int]]
    interpolation_method: Literal["pchip", "linear"]
    extrapolate: bool
    free_interpolation_nodes: Sequence[ArrayLike] | None

class ContinuousMappingSetup(TypedDict):
    """Functional mapping and copied bounds, starting values, and component groups expanded over free nodes."""
    mapping: ContinuousVariableMapping
    functional_bounds: FloatArray
    initial_design: FloatArray
    component_indices: list[list[int]]

class FixedVariableMapping:
    """Native fixed-coordinate insertion and full-design data reduction."""
    def __new__(
        cls, coordinates: Sequence[float | None], *,
        mapping: Callable[[FloatArray], MappingResponse] | None = None,
    ) -> FixedVariableMapping: ...
    @classmethod
    def from_mask(
        cls, is_fixed: ArrayLike, fixed_values: ArrayLike, *,
        mapping: Callable[[FloatArray], MappingResponse] | None = None,
    ) -> FixedVariableMapping: ...
    @property
    def free_dimension(self) -> int: ...
    @property
    def free_indices(self) -> list[int]: ...
    def expand(self, samples: ArrayLike) -> FloatArray: ...
    def reduce_bounds(self, lower: ArrayLike, upper: ArrayLike) -> tuple[FloatArray, FloatArray]: ...
    def transform_design_data(
        self, *, lower_bound: ArrayLike | None = None, upper_bound: ArrayLike | None = None,
        initial_design: ArrayLike | None = None, component_indices: Sequence[Sequence[int]] | None = None,
    ) -> FixedVariableDesignData: ...
    def __call__(self, samples: ArrayLike) -> MappingResponse: ...

class ContinuousVariableMapping:
    """Native nodal reconstruction with optional system mapping and custom interpolation factory."""
    def __new__(
        cls, variables: Sequence[FunctionalVariable], *, mapping: FunctionalModel | None = None,
        method: Literal["pchip", "linear"] | None = None, extrapolate: bool | None = None,
        interpolator_factory: InterpolatorFactory | None = None,
    ) -> ContinuousVariableMapping: ...
    @classmethod
    def from_design_spaces(
        cls, base_variable_bounds: ArrayLike, functional_bounds: ArrayLike, initial_design: ArrayLike, *,
        mapping: FunctionalModel | None = None, options: ContinuousMappingOptions | None = None,
        interpolator_factory: InterpolatorFactory | None = None,
    ) -> ContinuousMappingSetup: ...
    @property
    def n_discrete_values(self) -> int: ...
    def set_method(self, method: Literal["pchip", "linear"]) -> None: ...
    def set_extrapolate(self, enabled: bool) -> None: ...
    def build_functions(self, samples: ArrayLike) -> list[list[FunctionalCurveHandle]]: ...
    def __call__(self, samples: ArrayLike) -> MappingResponse: ...
```

## Full Latin, hit-and-run, and region-filtered box sampling

Latin options retain native defaults: scrambling enabled, strength one, no ranking, one candidate, and no history.
`optimization=None` selects coordinate descent for maximin/correlation ranking and disables it otherwise.
Explicit `"none"` disables optimization. A budget dictionary selects coordinate descent directly.
Automatic budgets allow 10,000 proposed swaps and 100 consecutive rejected swaps per candidate.
More candidates or swaps cost work and can improve quality without establishing an optimum.
The educational native discrepancy calculation costs quadratic work in sample count per proposed swap.
Strength two requires a prime-squared count and at most prime-plus-one free dimensions.
Coordinate descent preserves Latin strata but can change strength-two pair balance.
Quality zero means disabled or inapplicable comparison. Absent history or discrepancy evidence remains `None`.

Core hit-and-run uses a direct Boolean criterion, unlike the existing region-object sampler.
Its preferred initial point defaults to the midpoint, followed by uniform probes and bounded line scans.
It combines directional ray moves and adaptive shell moves. Initialization failure does not prove an empty region.
Actual criterion row and call counts include initialization, ray probes, and candidate checks.
Adaptation and distance thinning do not guarantee independent or uniformly distributed output rows.
Criterion membership should be deterministic for meaningful feasibility and boundary evidence.
`thinning_distance_metric` takes a `RegionMetricSource` record, as the region distance options do.
A supplied record (`source` omitted or `"supplied"`) keeps its parameters fixed and checks them once before the chain.
`{'source': 'pooled', 'metric': 'seuclidean'}` or `{'source': 'pooled', 'metric': 'mahalanobis'}` estimates the
unbiased variance or covariance again at each max-distance selection, from the earlier returned rows and the states of
that thinning group, after the optional `thinning_normalize_dimensions` mapping. A singular estimate (for example a
fixed coordinate) raises `ValueError` at that selection. The pooled form follows the spread of the chain itself, so
no caller statistic is needed; the estimate changes from one selection to the next.
`max_steps` (default None) is a hard transition budget, checked before criterion work.
The option `line_search_batched_first_search` (default false) sends the complete initial probe ladder of both rays
of a directional move in one criterion call. The ladder uses the probe steps of the sequential search, so the
brackets and the samples do not change for a deterministic criterion that labels each row by itself.
The criterion receives fewer calls but more rows: the ladder rows after the first state change are also evaluated,
counted in `evaluations`, and kept in the optional history. The option helps when the fixed cost of one Python call
dominates. A criterion with a high cost per row can become slower.

Region-filtered box sampling proposes the original requested count per batch by default.
It keeps accepted rows in proposal order and truncates the final batch.
Exhausting `max_iterations` or `max_proposals` raises an error and returns no partial sample.
The option `adaptive_batch_size` (default false) sizes each uniform batch after an accepted row by the rows still missing:
`ceil(1.25 * missing * proposals / accepted)` rows, at least the missing count and at most the requested count.
For a criterion that labels each row by itself, the samples are those of the default, because both rules keep the
first accepted rows of one proposal stream. The criterion labels fewer discarded rows. The counts, the history, and
the state of the seeded generator after the call differ, and more, shorter batches can reach `max_iterations` sooner.
The option with `method="latin-hypercube"` raises an error, because a Latin batch is one design of its full size.
Region sampling options accept the same `adaptive_batch_size` rule.
Uniform proposals give rejection sampling for deterministic positive-volume regions.
Rejection, truncation, and combined batches can remove Latin or orthogonal-array balance.
Latin candidate history and region proposal history are independent options.
Zero-count calls validate controls without criterion calls or random draws.

```python
class LatinCoordinateDescentOptions(TypedDict, total=False):
    """Positive coordinate-swap and consecutive rejected-swap budgets."""
    maximum_swaps: int
    maximum_stall: int

class LatinHypercubeOptions(TypedDict, total=False):
    """Native coordinate stratification, candidate ranking, and discrepancy-search controls."""
    scramble: bool
    strength: Literal[1, 2]
    criterion: Literal["none", "maximin", "correlation"]
    iterations: int
    optimization: Literal["none"] | LatinCoordinateDescentOptions | LatinLloydOptimization | None
    retain_history: bool

class LatinCandidateDiagnostics(TypedDict):
    """One native candidate with actual swap work and optional discrepancy evidence."""
    iteration: int
    quality: float
    discrepancy: float | None
    proposed_swaps: int
    accepted_swaps: int
    samples: FloatArray
    lloyd: LloydResult | None

class LatinHypercubeResult(TypedDict):
    """Selected Latin design, quality, actual work, and optional candidate evidence."""
    samples: FloatArray
    quality: float
    candidates: int
    proposed_swaps: int
    accepted_swaps: int
    elapsed_seconds: float
    history: list[LatinCandidateDiagnostics] | None
    lloyd: LloydResult | None
    lloyd_work: LloydWork | None
    lloyd_terminations: list[LloydTermination] | None
    lloyd_free_coordinates: list[int] | None

class CoreHitAndRunOptions(TypedDict, total=False):
    """All native direct-criterion chain controls; omitted fields retain native defaults."""
    initial_point: ArrayLike | None
    initial_random_draws: int
    initial_line_scans: int
    initial_line_scan_grid_points: int
    burn_in_steps: int
    thinning_steps: int
    thinning_criterion: Literal["last", "max-distance"]
    ball_walk_probability: float
    ball_walk_initial_radius_factor: float
    ball_walk_minimum_radius_factor: float
    ball_walk_maximum_radius_factor: float
    ball_walk_update_frequency: int
    ball_walk_minimum_acceptance_ratio: float
    ball_walk_maximum_acceptance_ratio: float
    ball_walk_target_acceptance_ratio: float
    ball_walk_radius_update_factor: float
    ball_walk_ensure_in_box: bool
    line_search_iterations: int
    line_search_first_search: Literal["bracketing", "linear", "none"]
    line_search_tolerance: float | None
    line_search_batched_first_search: bool
    thinning_normalize_dimensions: bool
    thinning_distance_metric: RegionMetricSource
    max_steps: int | None
    retain_history: bool

class CoreHitAndRunTransition(TypedDict):
    """One completed native chain transition, including discarded burn-in transitions."""
    transition: int
    burn_in: bool
    proposal: Literal["directional", "ball-walk-shell"]
    accepted: bool
    moved: bool
    point: FloatArray
    ball_radius_factor: float

class CoreHitAndRunHistory(TypedDict):
    """Actually evaluated predicate rows, labels, and completed transitions."""
    evaluated_points: FloatArray
    labels: BoolArray
    transitions: list[CoreHitAndRunTransition]

class CoreHitAndRunResult(TypedDict):
    """Accepted sample prefix and truthful initialization, budget, and work evidence."""
    samples: FloatArray
    current_point: FloatArray | None
    termination: Literal["sample-count-reached", "initialization-failed"]
    evaluations: int
    calls: int
    transitions: int
    accepted_transitions: int
    moved_transitions: int
    ball_radius_factor: float
    elapsed_seconds: float
    history: CoreHitAndRunHistory | None

class BoxRegionSamplingOptions(TypedDict, total=False):
    """Positive complete-batch cap, optional need-sized uniform batches, and independent proposal-history retention."""
    max_iterations: int
    retain_history: bool
    max_proposals: int | None
    adaptive_batch_size: bool

class BoxRegionSamplingResult(TypedDict):
    """Accepted rows and independent optional Latin candidate-search evidence."""
    sampling: SamplingResult
    latin_batches: list[LatinHypercubeResult] | None

def sample_latin_hypercube_with_options(
    bounds: DesignBox, count: int, *, options: LatinHypercubeOptions | None = None, seed: int = 0,
) -> LatinHypercubeResult: ...
def sample_hit_and_run(
    bounds: DesignBox, count: int, criterion: Callable[[FloatArray], ArrayLike], *,
    options: CoreHitAndRunOptions | None = None, seed: int = 0,
) -> CoreHitAndRunResult: ...
def sample_box_region(
    bounds: DesignBox, count: int, *, criterion: Callable[[FloatArray], ArrayLike] | None = None,
    method: Literal["uniform", "latin-hypercube"] = "uniform",
    latin_options: LatinHypercubeOptions | None = None, options: BoxRegionSamplingOptions | None = None,
    seed: int = 0,
) -> BoxRegionSamplingResult: ...
```

## Modified Lloyd relaxation

`relax_lloyd_unit` relaxes finite sample-major unit-cube coordinates through native finite Voronoi vertices.
Positive batches need at least two free coordinates. Empty samples and zero free coordinates return explicit no-work results.
Planar geometry uses native Delaunay triangulation. Higher dimensions enumerate native empty circumspheres.
Each update moves toward the arithmetic mean of a cell's finite vertices with a decaying relaxation factor.
Outside or nonfinite proposals are rejected. Finite Voronoi vertices are never clipped to the unit box.
The default geometry adds a geometry-only sample mean site. `input-sites` uses only supplied sites.
The implementation does not reproduce random Qhull joggle trajectories.

Default controls allow ten iterations, a minimum-pairwise-L1-distance change tolerance of `1e-5`, and 50 million charged operations.
Other defaults allow 100000 vertices, geometry tolerance `1e-12`, and minimum reciprocal condition `1e-12`.
History and geometry retention default to false. History stride defaults to one, with no recent-record limit.
Zero iteration, work, and vertex caps are valid explicit limits. They do not imply convergence.
Tolerance zero disables stopping by distance change. `converged` is true only after the strict native distance-change test passes.
The distance-change test does not certify equal spacing, discrepancy improvement, or a centroidal optimum.
Higher budgets cost more geometry work and may change the returned design.
The work cap counts dimension-dependent predicates and comparisons; it is neither a wall-time nor a floating-point-operation limit.

Incomplete geometry or distance work preserves the last complete sample.
Actual work includes discarded partial attempts. Uncomputed minimum distances remain `None`.
Optional geometry distinguishes complete enumeration from a committed iteration.
Missing cell means and proposals remain `None`. Rejected outside/nonfinite proposals remain visible when native diagnostics contain them.
All diagnostic arrays are owned copies.

Select Latin relaxation with `optimization={"method": "lloyd", "options": {...}}`.
The nested options are optional and use native Lloyd defaults when omitted or `None`.
Lloyd relaxation can change marginal Latin strata and strength-two pair balance.
The selected `lloyd` design uses only free unit coordinates; `lloyd_free_coordinates` maps them to original box columns.
`lloyd_work` aggregates actual work across every candidate. Each candidate has its own geometry-work cap.
`lloyd_terminations` retains one actual stop reason per generated candidate even when candidate history is disabled.
All Lloyd fields are present as `None` when that optimization is not requested.

```python
LloydTermination: TypeAlias = Literal[
    "tolerance-satisfied", "maximum_iterations", "maximum-geometry-work", "maximum-vertices",
    "no_samples", "no_free_coordinates", "degenerate_geometry", "numerical_geometry",
]

class LloydOptions(TypedDict, total=False):
    """Native modified Lloyd stopping, numerical geometry, resource, and evidence controls."""
    maximum_iterations: int
    tolerance: float
    maximum_geometry_work: int
    maximum_vertices: int
    geometry_tolerance: float
    minimum_reciprocal_condition: float
    voronoi_mode: Literal["scipy-mean-site", "input-sites"]
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_geometry: bool

class EffectiveLloydOptions(TypedDict):
    """All native Lloyd controls after default resolution."""
    maximum_iterations: int
    tolerance: float
    maximum_geometry_work: int
    maximum_vertices: int
    geometry_tolerance: float
    minimum_reciprocal_condition: float
    voronoi_mode: Literal["scipy-mean-site", "input-sites"]
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_geometry: bool

class LatinLloydOptimization(TypedDict):
    """Select native modified Lloyd relaxation instead of coordinate descent."""
    method: Literal["lloyd"]
    options: NotRequired[LloydOptions | None]

class LloydWork(TypedDict):
    """Actual charged operations and separate geometry build/storage counts."""
    total: int
    triangulation_tests: int
    simplex_tests: int
    site_tests: int
    vertex_comparisons: int
    separation_pairs: int
    singular_simplices: int
    vertices: int
    attempted_builds: int
    completed_builds: int

class LloydGeometryDiagnostics(TypedDict):
    """Actual sites, finite vertices, cell incidence, means, and accepted/rejected proposals."""
    sites: FloatArray
    vertices: FloatArray
    cell_vertices: list[list[int]]
    vertex_means: list[FloatArray | None]
    proposals: list[FloatArray | None]
    accepted: list[bool]
    complete: bool
    committed: bool

class LloydIteration(TypedDict):
    """One complete committed relaxation iteration with actual cumulative work."""
    iteration: int
    relaxation: float
    minimum_l1_before: float
    minimum_l1_after: float
    separation_change: float
    maximum_displacement: float
    moved_sites: int
    boundary_rejections: int
    empty_cells: int
    work: LloydWork
    samples: FloatArray
    geometry: LloydGeometryDiagnostics | None
    elapsed_seconds: float

class LloydResult(TypedDict):
    """Last complete unit design, exact stop reason, actual work, and optional native evidence."""
    samples: FloatArray
    termination: LloydTermination
    converged: bool
    detail: str | None
    iterations: int
    initial_minimum_l1: float | None
    final_minimum_l1: float | None
    work: LloydWork
    options: EffectiveLloydOptions
    history: list[LloydIteration] | None
    last_geometry: LloydGeometryDiagnostics | None
    elapsed_seconds: float

def relax_lloyd_unit(samples: ArrayLike, *, options: LloydOptions | None = None) -> LloydResult: ...
```

## Typed callable and surrogate mapping facades

The separate complete `mapping_facades` module adds typed response records and native mapping facades.
Register it after its focused source/runtime checkpoint. Existing `MappingResponse` remains unchanged.
`MappingResult` declares a strict integer sample count even when both measure groups are unavailable.
Available groups must have that row count and exclude `NaN`. Signed infinity and zero columns remain valid.
Properties copy numerical arrays. Opaque metadata retains Python identity.
`to_response` explicitly converts unavailable groups to zero-column groups using the native bridge.
The original typed record keeps its unavailable-versus-empty distinction and metadata.

`CallableMapping.response` calls the system with copied finite design rows and requires a strict `MappingResult`.
Available system feasibility takes precedence, including an available zero-column matrix.
Otherwise a supplied feasibility function runs and returns strict `MeasureOutput`; otherwise the native default row repeats.
An absent or empty default leaves feasibility unavailable.
Only a used default is validated. Callable measures and used defaults exclude `NaN` and retain signed infinity.
System-only/default feasibility preserves original system metadata directly.
A separate feasibility call returns a combined metadata dictionary with both outputs, including `None` values.

`SurrogateMapping` accepts native `Surrogate`, explicit `CallbackSurrogate`, or a typed predictor callback per channel.
A predictor callback receives copied finite rows and returns strict `MappingPrediction(values, output)`.
This explicit record selects predicted means without reflection on an arbitrary object's attributes.
Native/callback surrogate inputs retain a copied native `Prediction` as their model output.
`mean_only=True` (default False) predicts model means only. The retained `Prediction` then has no deviations,
and a Gaussian process solves no posterior variance. `mean_only` rejects callable predictors.
Custom `MappingPrediction.output` is opaque and keeps its identity.
Present predictors override defaults. Absent or empty defaults leave their channels unavailable.
Used surrogate predictions and defaults must be finite and row-aligned.
Every response has a metadata record containing the optional performance and feasibility model outputs.
Default rows produce no model-output evidence.

For both facades, `response` preserves optional groups and returns its own metadata.
Calling the facade uses the native `MappingResponse` bridge and retains its metadata in `last_output`.
`take_output` returns that bridge metadata and clears it. Explicit `response` calls leave bridge metadata unchanged.
Original system, feasibility, factory, fit, and prediction exceptions retain Python identity and traceback.
Numerical callback inputs and outputs are copied. Opaque metadata is never interpreted by native numerical code.
Generic runtime subscription is supported on all new record and facade classes.

The declarations use the existing native `Surrogate`, `CallbackSurrogate`, `Prediction`, and `MappingResponse` classes.

```python
SystemT = TypeVar("SystemT")
FeasibilityT = TypeVar("FeasibilityT")
PerformanceT = TypeVar("PerformanceT")
OutputT = TypeVar("OutputT")

class MappingResult(Generic[MetadataT]):
    """Checked optional physical measure groups and opaque typed metadata for a declared sample count."""
    def __new__(
        cls, n_samples: int, performance: ArrayLike | None = None,
        physical_feasibility: ArrayLike | None = None, metadata: MetadataT | None = None,
    ) -> MappingResult[MetadataT]: ...
    @property
    def n_samples(self) -> int: ...
    @property
    def performance(self) -> FloatArray | None: ...
    @property
    def physical_feasibility(self) -> FloatArray | None: ...
    @property
    def metadata(self) -> MetadataT | None: ...
    def to_response(self) -> MappingResponse: ...

class MeasureOutput(Generic[MetadataT]):
    """Copied feasibility callback values and opaque metadata; native consumption validates numerical rows."""
    def __new__(cls, values: ArrayLike, metadata: MetadataT | None = None) -> MeasureOutput[MetadataT]: ...
    @property
    def values(self) -> FloatArray: ...
    @property
    def metadata(self) -> MetadataT | None: ...

class MappingPrediction(Generic[OutputT]):
    """Copied explicit mean values and opaque model output; native consumption requires finite aligned rows."""
    def __new__(cls, values: ArrayLike, output: OutputT) -> MappingPrediction[OutputT]: ...
    @property
    def values(self) -> FloatArray: ...
    @property
    def output(self) -> OutputT: ...

class CallableMappingMetadata(TypedDict, Generic[SystemT, FeasibilityT]):
    """Original metadata from separately executed system and feasibility callbacks."""
    system_function_metadata: SystemT | None
    physical_feasibility_function_metadata: FeasibilityT | None

class SurrogateMappingMetadata(TypedDict, Generic[PerformanceT, FeasibilityT]):
    """Opaque model outputs; defaults leave their corresponding evidence None."""
    performance_prediction_metadata: PerformanceT | None
    physical_feasibility_prediction_metadata: FeasibilityT | None
    performance_prediction_skipped: BoolArray | None
    physical_feasibility_prediction_skipped: BoolArray | None

class CallableMapping(Generic[SystemT, FeasibilityT]):
    """Native callable source precedence, repeated default feasibility, and original typed metadata."""
    def __new__(
        cls, system_function: Callable[[FloatArray], MappingResult[SystemT]], *,
        feasibility_function: Callable[[FloatArray], MeasureOutput[FeasibilityT]] | None = None,
        default_feasibility: ArrayLike | None = None,
    ) -> CallableMapping[SystemT, FeasibilityT]: ...
    def response(
        self, samples: ArrayLike,
    ) -> MappingResult[SystemT | CallableMappingMetadata[SystemT, FeasibilityT]]: ...
    def __call__(self, samples: ArrayLike) -> MappingResponse: ...
    @property
    def last_output(self) -> SystemT | CallableMappingMetadata[SystemT, FeasibilityT] | None: ...
    def take_output(self) -> SystemT | CallableMappingMetadata[SystemT, FeasibilityT] | None: ...

class SurrogateMapping(Generic[PerformanceT, FeasibilityT]):
    """Native finite mean/default channels with explicit typed model-output evidence."""
    def __new__(
        cls, *,
        performance_model: Surrogate | CallbackSurrogate | Callable[[FloatArray], MappingPrediction[PerformanceT]] | None = None,
        feasibility_model: Surrogate | CallbackSurrogate | Callable[[FloatArray], MappingPrediction[FeasibilityT]] | None = None,
        default_performance: ArrayLike | None = None, default_feasibility: ArrayLike | None = None,
        performance_trusted_range: ArrayLike | None = None, feasibility_trusted_range: ArrayLike | None = None,
        mean_only: bool = False,
        performance_measure_index: Sequence[int] | None = None,
        feasibility_measure_index: Sequence[int] | None = None,
    ) -> SurrogateMapping[PerformanceT, FeasibilityT]: ...
    def response(
        self, samples: ArrayLike,
    ) -> MappingResult[SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction]]: ...
    def __call__(self, samples: ArrayLike) -> MappingResponse: ...
    @property
    def last_output(self) -> SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction] | None: ...
    def take_output(self) -> SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction] | None: ...
```

`performance_measure_index` and `feasibility_measure_index` select zero-based prediction columns of their model, in
the given order; a repeated index repeats its column, and `None` keeps every column. The response validates the whole
prediction first and then selects, so a design outside the trusted range has positive infinity in every selected
column. An empty index, or an index at or above the prediction width, raises `ValueError`. The constructor checks that
each trusted range and each measure index has the model of its group and raises `ValueError` otherwise, before any
model call, as DesignOptPy does: a range or an index acts on model predictions only, so without the model it would
change nothing.

`ContinuousMappingOptions(free_interpolation_nodes=...)` gives explicit free node coordinates, one strictly
increasing finite vector per functional variable inside its base-variable bounds. The vectors replace the grid of
`number_of_free_interpolation_nodes`; fixed points then replace coincident free nodes. A node count other than one
cannot be combined with them. Explicit nodes place the free values where the design needs resolution.

## Shared release-note fragment

Add native vectorized/per-row tensor evaluation, Boolean confusion and membership metrics, and typed structured scalar grids.
Expose complete fixed-coordinate transformations and functional setup, including owned custom interpolation callbacks.
Expose all native Latin controls, direct-criterion hit-and-run diagnostics, and complete-batch region-filtered box sampling.
Preserve original callback exceptions, copied numerical arrays, optional evidence, and actual native work counts.
Add typed native callable/surrogate mapping facades with explicit mean protocols, optional response groups, and opaque metadata identity.
Expose native modified Lloyd relaxation and Latin integration with complete controls, actual capped geometry work, and optional evidence.
