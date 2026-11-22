# Native core continuation interfaces

The Python package copies real arrays before native calls. Results own their arrays.
Boolean numeric arrays remain accepted. Boolean scalars and complex values are rejected.
Numeric controls reject Boolean and complex scalar values before numeric conversion.

## Affine rank and masked-subset positions

```python
class IndexBaseConversion(TypedDict):
    positions: FloatArray
    mask: BoolArray

def compute_affine_rank(points: ArrayLike) -> int | None: ...
def convert_index_base(is_in_subset: ArrayLike, index_query: ArrayLike, direction: Literal['subset-to-full', 'full-to-subset']) -> IndexBaseConversion: ...
```

`compute_affine_rank` returns the dimension of the smallest affine subspace that holds the point rows: zero for one
point, one for points on a line, and the coordinate count for a full-dimensional set. A singular value of the offsets
at or below the rounding tolerance does not count, so the rank describes what the arithmetic can tell apart. It
returns `None` when the singular values are not representable, for example for offsets near the float64 limit.
The coordinates are not scaled; scale coordinates with different units first.

`convert_index_base` translates zero-based positions between a full list and the subset that `is_in_subset`
selects. A query holds integer positions or a Boolean mask over the source list, one query per column.
`"subset-to-full"` reads subset positions, and `"full-to-subset"` reads full positions; a full position outside the
subset gives NaN. `mask` marks the available destination positions. A one-dimensional query gives one-dimensional
outputs, as in DesignOptPy. An empty position query keeps its column count: a `(0, p)` query gives `(0, p)`
positions and an all-False mask with `p` columns. An empty vector query gives empty positions and an all-False
mask vector with one entry per destination position.

## Custom finite-difference plans

The plan creates sample-first evaluation rows and shares each participating base evaluation.
Models return a nonempty sequence of finite response matrices. Zero-column groups remain valid.
Each response matrix has one row per planned evaluation point.
An adapter receives the original Python model and an owned point matrix.
No native callback reference escapes into a Python object.

The default uses relative steps: `h*max(abs(x), typical_x)`, with `typical_x=1`.
Set `use_relative_step_size=False` for absolute steps.
Three evaluation controls bound the model work. `max_evaluations` (None, no cap) is a hard cap on the rows of one
evaluation; the plan compares its rows with the cap before any model call, so an excess raises `ValueError` and
evaluates no row. `evaluation_batch_size` (None, one call) cuts the rows in plan order into calls of at most that
many rows; for a model that treats its rows independently the derivative does not depend on it, but more calls cost
more call overhead. `base_value` gives the known model rows at the single sample, one row per output group. It saves
one row only when a fitted stencil weights offset zero, for example the forward stencil `[0, 1]`; `replaces_base_row`
reports this, and `evaluation_points` then omits planned row 0. The value must come from the same model at the same
sample; the plan cannot verify this. Results report `evaluations`, the rows sent to the model, and `batch_metadata`,
one text map per call. A model or adapter that returns `FunctionEvaluation(values, metadata=...)` fills that map.
`from_group_values(group, values)` reconstructs one group from stored rows and inserts its known base row.
Independent lower and upper arrays accept outward infinite bounds. Equal finite bounds fix a coordinate.
Each free coordinate shifts toward the side with more room, choosing the upper side on a tie.
The plan then shrinks only when needed. Node, rounding-distortion, and polynomial-moment checks precede callbacks.
Small steps amplify rounding and noise. Larger physical steps can increase truncation error.
The reciprocal condition estimates describe the moment system; they do not establish derivative accuracy.

```python
class FittedCoordinateStencil(TypedDict):
    relative_points: FloatArray
    nodes: FloatArray
    first_coefficients: FloatArray
    second_coefficients: FloatArray | None
    step_size: float
    evaluation_rows: list[int]
    reciprocal_condition: float
    ill_conditioned: bool

class StencilSampleLayout(TypedDict):
    offset: int
    size: int
    base_row: int | None
    coordinates: list[FittedCoordinateStencil | None]

class StencilOptions(TypedDict, total=False):
    relative_points: ArrayLike
    step_size: ArrayLike | Literal['default', 'automatic'] | None
    use_relative_step_size: bool
    retain_evaluation_trace: bool
    typical_x: ArrayLike | None
    lower_bound: ArrayLike | None
    upper_bound: ArrayLike | None
    max_evaluations: int | None
    evaluation_batch_size: int | None
    base_value: Sequence[ArrayLike] | None

class StencilDerivativeResult(TypedDict):
    jacobian: FloatArray
    hessian: FloatArray | None
    evaluation_points: FloatArray
    function_values: FloatArray
    relative_points: FloatArray
    step_sizes: FloatArray
    reciprocal_condition: float
    ill_conditioned: bool
    evaluations: int
    batch_metadata: list[dict[str, str]]

class FiniteDifferenceCoefficientResult(TypedDict):
    coefficients: FloatArray
    reciprocal_condition: float
    ill_conditioned: bool

class SignalDerivativeResult(TypedDict):
    values: FloatArray
    minimum_reciprocal_condition: float
    ill_conditioned: bool

StencilModel: TypeAlias = Callable[[FloatArray], Sequence[ArrayLike] | FunctionEvaluation]

StencilAdapter: TypeAlias = Callable[[StencilModel, FloatArray], Sequence[ArrayLike] | FunctionEvaluation]

class StencilDifferentiationPlan:

    def __new__(cls, samples: ArrayLike, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None) -> StencilDifferentiationPlan:
        ...

    @property
    def evaluation_points(self) -> FloatArray:
        ...

    @property
    def step_sizes(self) -> FloatArray:
        ...

    @property
    def relative_points(self) -> FloatArray:
        ...

    @property
    def reciprocal_condition(self) -> float:
        ...

    @property
    def ill_conditioned(self) -> bool:
        ...

    @property
    def replaces_base_row(self) -> bool:
        ...

    def from_function_values(self, values: ArrayLike) -> StencilDerivativeResult:
        ...

    def from_group_values(self, group: int, values: ArrayLike) -> StencilDerivativeResult:
        ...

    def evaluate(self, model: StencilModel, *, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]:
        ...
    @property
    def sample_layouts(self) -> list[StencilSampleLayout]:
        ...

def differentiate_stencil(samples: ArrayLike, model: StencilModel, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]:
    ...

def finite_differences_coefficients_with_diagnostics(offsets: ArrayLike, order: int, *, threshold: float=1e-12) -> FiniteDifferenceCoefficientResult:
    ...

def signal_derivative(values: ArrayLike, spacing: ArrayLike | None=None, *, order: int=1, stencil_width: int=3) -> SignalDerivativeResult:
    ...

def gradient_from_function_values(values: ArrayLike, is_base_point_included: bool, active_coefficients: ArrayLike, step_sizes: ArrayLike) -> FloatArray:
    ...
```

Jacobian axes are base sample, output, coordinate. Hessians append a second coordinate axis.
Disabled trace retention returns empty evaluation matrices with their original column widths.
Stored-response reuse calls no model. It requires the exact fitted sample layouts.
`sample_layouts` gives each block's offset, size, optional global base row, and coordinate records.
Fixed coordinates have no fitted record. Sample block sizes can differ.
Only exactly nonzero participating weights need probes; mixed probes use nonzero first weights.
A centered gradient needs two rows per free coordinate and no base row.
One model call receives the complete planned matrix. All-fixed plans make one zero-row call to declare widths.
Result offsets and step sizes describe the requested stencil; fitted coordinate records describe actual probes.
Assembly divides by physical steps sequentially, with the smaller mixed step first.
Positive finite subnormal spacings remain valid when the final derivative arithmetic is representable.
Signal windows center on the derivative sample and preserve shifted endpoint decisions.

## Filters and auxiliary integration outputs

`filter_first_order` returns filtered values and immutable `FilterState` continuation evidence.
Continuation times must follow the saved time. Native updates retain the effective time constant.
`derivative_with_low_pass_filter` estimates startup derivatives with the native polynomial rule.
`spencer_smoothing` requires at least nine finite samples and preserves three samples at each end.

`OdeEvaluation` stores a finite state derivative and an optional finite auxiliary-output vector.
`integrate_ode_runge_kutta_with_outputs` accepts these checked records from its model.
Output policy `auto` detects outputs during multi-time integration.
Policy `required` also evaluates a single initial time. Policy `disabled` makes no extra output calls.
Results separate derivative and output evaluation counts. Auxiliary outputs do not change the state equations.
The first stage of each interval already evaluates the model at the stored interval start, so its output is reused.
`output_evaluations` counts only additional calls: usually one, for the last time row.
The native fixed-grid method assumes sufficient temporal resolution. It does not estimate integration error.

## Prepared supplied and pooled distances

```python
class DistanceOptions(TypedDict, total=False):
    metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation', 'minkowski', 'seuclidean', 'mahalanobis']
    power: float | None
    variance: ArrayLike | None
    inverse_covariance: ArrayLike | None

class DirectDistanceParameters(TypedDict):
    metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation']

class MinkowskiDistanceParameters(TypedDict):
    metric: Literal['minkowski']
    power: float

class StandardizedDistanceParameters(TypedDict):
    metric: Literal['seuclidean']
    variance: FloatArray

class MahalanobisDistanceParameters(TypedDict):
    metric: Literal['mahalanobis']
    inverse_covariance: FloatArray

EffectiveDistanceMetric: TypeAlias = DirectDistanceParameters | MinkowskiDistanceParameters | StandardizedDistanceParameters | MahalanobisDistanceParameters

class PreparedDistanceMetric:

    def __new__(cls, dimension: int, *, options: DistanceOptions | None=None) -> PreparedDistanceMetric:
        ...

    @staticmethod
    def from_population(samples: ArrayLike, *, metric: Literal['mahalanobis', 'seuclidean']='mahalanobis') -> PreparedDistanceMetric:
        ...

    @property
    def dimension(self) -> int:
        ...

    @property
    def metric(self) -> EffectiveDistanceMetric:
        ...

    def pairwise(self, first: ArrayLike, second: ArrayLike, *, workers: int = 1) -> FloatArray:
        ...

    def distance(self, first: ArrayLike, second: ArrayLike) -> float:
        ...
```

Supplied parameters remain authoritative. Preparation never estimates missing supplied parameters.
Pooled construction fixes unbiased variance or covariance from the complete supplied population.
Its `metric` name selects the parameter record. Returned array parameters are owned float64 copies.
Singular or ill-conditioned statistics fail. Preparation never replaces the chosen metric.
Choose Euclidean distance explicitly when statistical scaling is unsuitable.
Mahalanobis parameters must be finite, symmetric, positive definite, and numerically well-conditioned.
The reciprocal 1-norm condition number must exceed `100 * float64_epsilon`.
The symmetry allowance is `100 * spacing(max(abs(matrix)))`.
An empty coordinate space has empty statistical parameters and zero distance.
Only the selected metric's variance or inverse-covariance option is read.
Irrelevant statistical options are ignored without array conversion or validation.

## Measure policies and finite solver data

```python
def box_volumes(lower: ArrayLike, upper: ArrayLike, factors: float | ArrayLike=1.0) -> FloatArray:
    ...

def box_measure_volume(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float:
    ...

def box_measure_minimum_length(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float:
    ...

def finite_solver_residuals(deficits: ArrayLike, weights: ArrayLike | None=None) -> FloatArray:
    ...
```

`box_volumes` returns a float64 vector with one scaled volume per bounds row.
Bounds have equal `(box_count, dimension)` shapes, finite ordered values, and positive dimension.
Zero rows are valid. Factors are finite nonnegative scalars, one-entry vectors, or one value per row.
Every supplied factor is validated, including scalar factors for an empty batch.
The binding copies strided real arrays. Complex, object, string, and Boolean scalar inputs fail.
Boolean arrays follow the native numeric-array policy.
Each result uses native scalar volume arithmetic with unit coordinate weights and no reference widths.
Fixed sides and zero factors give positive zero. Final overflow gives positive infinity.
Final underflow rounds to a subnormal value or zero. This API makes no measured speedup claim.

`box_measure_volume` uses `useful_fraction * product(length_i ** weight_i)`.
The fraction is finite and lies in `[0,1]`. Weights are finite and positive.
One weight broadcasts. Otherwise, weights align with box coordinates.
Minimum length uses `min(length_i / weight_i)` and intentionally ignores the fraction.
That policy accepts NaN or infinite fractions because the fraction does not enter its computation.
Both policies preserve true fixed-coordinate zero measures after validating every option.
The native Rust `box_measure` primitive uses separated binary fractions/exponents and optional reference widths.
Compensating thin and wide sides can retain a representable complete product.
The raw primitive returns positive infinity on final overflow and zero on final underflow.
`DesignBox.measure` rejects nonfinite final values. Workflow measure callbacks retain their stated finite domain.

Finite solver conversion replaces negative and positive infinity with `-1` and `+1`, then applies weights.
Raw input arrays remain unchanged. Empty groups still validate supplied scalar weights.
Finite placeholders cannot retain infinite model rejection semantics.
Solver adapters must append an independent unweighted rejection inequality and verify final raw evaluations.

## Native region distance, path, ray, and growth helpers

All points use sample-major finite matrices. Labels use actual Boolean vectors.
Supplied metric parameters remain authoritative. Pooled metrics estimate one geometry per operation.
Normalize coordinates before preparing pooled statistics when point options request normalization.
Singular or ill-conditioned statistical geometry returns an input error.

Boundary selection chooses rows nearest to an opposite label. It does not certify a physical boundary.
The default union uses Euclidean, standardized Euclidean, Manhattan, Chebyshev, and Mahalanobis distances.
Statistical degeneracy fails. Select a different metric explicitly when appropriate.
The pairwise limit bounds stored matrix entries. It does not cap total distance evaluations.

Farthest-first selection updates nearest distances after each accepted query row.
Nearest-neighbor ordering retains the tested path with the smallest longest segment.
Fewer initial starts reduce work and can worsen path quality.
Negative or zero signed starts select one native start. Boolean counts are rejected.
The Python signed start control is a 64-bit integer. Native clipping also limits starts to the row count.

```python
RegionIndexArray: TypeAlias = NDArray[np.uintp]

class RegionMetricSource(DistanceOptions, total=False):
    source: Literal['supplied', 'pooled']

class DistanceFunction(Protocol):
    def __call__(self, first: FloatArray, second: FloatArray, /) -> ArrayLike: ...

class RegionDistanceOptions(TypedDict, total=False):
    metric: RegionMetricSource | DistanceFunction

class PointDistanceOptions(TypedDict, total=False):
    normalize_dimensions: bool
    distance: RegionDistanceOptions

class BoundarySelectionOptions(TypedDict, total=False):
    metrics: Sequence[RegionMetricSource | DistanceFunction]
    maximum_pairwise_distances: int | None

class BoundarySelectionResult(TypedDict):
    selected: BoolArray
    pairwise_evaluations: int
    distance_blocks: int
    effective_metrics: list[EffectiveDistanceMetric]
    elapsed_seconds: float

class SelectMaxDistanceResult(TypedDict):
    indices: RegionIndexArray
    nearest_distances: FloatArray
    distance_evaluations: int
    effective_metric: EffectiveDistanceMetric | None
    normalization: DesignBox | None
    elapsed_seconds: float

class DistancePathResult(TypedDict):
    order: RegionIndexArray
    path_distance: FloatArray
    starts_tested: int
    distance_evaluations: int
    effective_metric: EffectiveDistanceMetric | None
    normalization: DesignBox | None
    elapsed_seconds: float

class RegionLineSearchOptions(TypedDict, total=False):
    max_iterations: int
    first_search: Literal['bracketing', 'linear', 'none']
    tolerance: float | None
    retain_history: bool
    batched_first_search: bool

class RegionLineSearchHistory(TypedDict):
    points: FloatArray
    steps: FloatArray
    states: BoolArray
    ray_indices: RegionIndexArray
    phases: list[Literal['initial', 'probe', 'refinement']]

class RegionLineSearchResult(TypedDict):
    inside_step: FloatArray
    outside_step: FloatArray | None
    maximum_step: FloatArray
    initial_state: BoolArray | None
    box_boundary_probed: BoolArray
    criterion_calls: int
    criterion_rows: int
    evaluations_per_ray: RegionIndexArray
    refinement_iterations: RegionIndexArray
    termination: list[Literal['box_boundary_only', 'no_sampled_change', 'initial_search_limit', 'tolerance_reached', 'refinement_limit', 'precision_limit']]
    history: RegionLineSearchHistory | None
    elapsed_seconds: float

def prepare_distance_metric(population: ArrayLike, *, options: RegionDistanceOptions | None=None) -> PreparedDistanceMetric:
    ...

def closest_points_with_different_labels(samples: ArrayLike, labels: ArrayLike, *, distance: RegionDistanceOptions | None=None, maximum_pairwise_distances: int | None=1000000) -> BoundarySelectionResult:
    ...

def boundary_samples(samples: ArrayLike, labels: ArrayLike, *, options: BoundarySelectionOptions | None=None) -> BoundarySelectionResult:
    ...

def select_max_distance(reference: ArrayLike, query: ArrayLike, count: int | None=None, *, options: PointDistanceOptions | None=None) -> SelectMaxDistanceResult:
    ...

def sort_min_distance(query: ArrayLike, initial_starts: int | None=None, *, options: PointDistanceOptions | None=None) -> DistancePathResult:
    ...

def region_limit_line_search(initial: ArrayLike, directions: ArrayLike, bounds: DesignBox, *, criterion: Callable[[FloatArray], ArrayLike] | CandidateRegion | None=None, options: RegionLineSearchOptions | None=None) -> RegionLineSearchResult:
    ...
```

Use `{'metric': {'source': 'pooled', 'metric': 'mahalanobis'}}` for a pooled distance.
A pooled metric accepts no supplied variance or inverse covariance.
Use `source='supplied'`, or omit source, with the existing flat metric parameters.

Distance functions (custom metrics). The four selectors also accept a Python callable in place of a metric record:
`distance={'metric': f}` in `closest_points_with_different_labels`, `options={'distance': {'metric': f}}` in
`select_max_distance` and `sort_min_distance`, and callable entries of `options['metrics']` in `boundary_samples`.
`f(first, second)` receives two float64 blocks `(n_first, d)` and `(n_second, d)` and returns the
`(n_first, n_second)` matrix of finite nonnegative distances (`DistanceFunction`). The blocks are copies in the
coordinates of the operation, after any `normalize_dimensions` mapping:

- the opposite-label selector passes the negative rows of a block as `first` and the positive rows as `second`;
- farthest-point selection passes query blocks against all reference rows, then all query rows against the chosen row;
- the path selector passes all rows twice in one call, and the segment from row `a` to row `b` is entry `(a, b)`.

Each entry must depend only on its own two rows, because the block sizes are not part of the contract.
A returned shape other than the requested block raises `ValueError`; NaN, an infinity, or a negative entry raises
`RuntimeError`; an exception of `f` propagates unchanged. A function estimates no statistic, so it adds no entry to
`effective_metrics`, and `effective_metric` is None. In `boundary_samples`, the selection of each function joins the
union after every metric record.
The selection rules do not depend on the metric form. A distance function therefore covers geometries that have no
named metric, for example a weighted city-block distance, the Hamming distance, or a rank-correlation distance.
A block call fills many pairs at once, so it costs fewer Python calls than one call per pair.

Ray search observes agreement with each ray's initial Boolean state.
`inside_step` names that state, which can be false. It does not always mean physical feasibility.
Undetected changes have NaN in `outside_step`. An absent criterion gives `outside_step=None` and zero predicate work.
Bracketing and linear probing can miss multiple crossings or narrow intervals.
The optional history records actual calls. It does not certify the nearest boundary.
The option `batched_first_search` (default false) evaluates the initial probes of all rays in one criterion call.
For a deterministic criterion that labels each row by itself, the endpoints do not change. `criterion_calls` falls,
and `criterion_rows` can rise, because probes after a detected change are also evaluated, counted, and kept in the
history. A nonfinite ladder point keeps the sequential search. The option helps when the fixed cost of one Python call
dominates. A criterion with a high cost per row can become slower.
Every callback receives copied points. Frozen dynamic regions retain their original callback exceptions.

For a contained box, `DesignBox.grow(domain, rate)` expands both faces by a fraction of each domain width.
The rate is finite and nonnegative. The result clips to the domain and preserves fixed domain coordinates.
The source box stays unchanged.

`CandidateRegion.expanded(rate)` returns independent grown geometry under each region's configured growth policy.
Pending planar, corner, and hull seeds without evidence grow their envelope faces like a box.
Truly uninitialized cut and hull regions remain whole-domain geometry with unavailable measure.
An uninitialized planar region can infer its envelope through `with_evidence(samples)`.
Planar growth then retains earlier evidence, adds bounded radial copies of in-domain rows, and applies actual geometry labels.
The source region and input arrays stay unchanged. Labels do not certify unsampled physical feasibility.

## Distance rounding and decisions

Ordinary `pairwise_distances` norm matrices can use guarded squared-difference sums.
Their values can differ from repeated scalar distances by floating-point rounding.
Extreme values retain stable norm handling, finite-error checks, and exact zero/nonzero signals.
Mahalanobis batches keep the original difference-first transformed vector and permit guarded norm rounding.
Manhattan, Chebyshev, cosine, and correlation batch arithmetic retains scalar result bits.
`workers` in `pairwise_distances` and `PreparedDistanceMetric.pairwise` fills blocks of output rows on native threads.
Each pair keeps its arithmetic, so every value and the first row-major error are the same for any worker count.
The default 1 runs the serial fill. Outputs with too little work for a thread start stay serial. Zero raises ValueError.
Boundary and farthest-first selection refine all possible winners with stable scalar arithmetic.
A conservative comparison envelope retains near ties; strict updates keep the original first-index rule.
The envelope assumes finite nonnegative library hypot results with relative error at most 256 machine epsilons.
This is a qualified platform assumption. Other ranges retain the checked stable path.
Returned winning distances keep scalar bits. Distance paths retain their existing stable arithmetic.
The metric parameters, defaults, and logical comparison counts do not change.

## Classification diagnostics and predictor support

Membership diagnostics reduce the sample axis and preserve remaining dimensions.
They expose accuracy, precision, recall, specificity, F1, balanced accuracy, false-positive rate,
false-negative rate, and Matthews correlation.
Undefined populations remain NaN. Matthews correlation multiplies bounded factors `sqrt(count) / sqrt(marginal sum)`, so it neither overflows nor drops a tiny count beside a huge count.

```python
class ClassificationEvaluationArrays(TypedDict):
    accuracy: FloatArray
    precision: FloatArray
    recall: FloatArray
    specificity: FloatArray
    f1_score: FloatArray
    balanced_accuracy: FloatArray
    false_positive_rate: FloatArray
    false_negative_rate: FloatArray
    matthews_correlation: FloatArray

def classification_membership_metrics(false_positive: ArrayLike, false_negative: ArrayLike, true_positive: ArrayLike, true_negative: ArrayLike) -> ClassificationEvaluationArrays:
    ...
```

`SurrogateMapping` can restrict each predictor with its own inclusive two-row trusted range.
NaN is invalid; infinite and reversed intervals are valid.
Only admitted designs reach that predictor. Skipped means become positive infinity.
An all-skipped request makes one zero-row width query and keeps model output metadata unavailable.
Optional skipped-row masks distinguish absent predictors from configured unrestricted predictors.
A trusted range is a caller support heuristic, not a feasibility certificate.
See [mapping setup](CORE_MODEL_INTERFACES.md) for its constructor and output records.
