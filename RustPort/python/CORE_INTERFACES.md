# Native core continuation interfaces

The Python package copies real arrays before native calls. Results own their arrays.
Boolean numeric arrays remain accepted. Boolean scalars and complex values are rejected.
Numeric controls reject Boolean and complex scalar values before numeric conversion.

## Custom finite-difference plans

The plan creates sample-first evaluation rows and shares each participating base evaluation.
Models return a nonempty sequence of finite response matrices. Zero-column groups remain valid.
Each response matrix has one row per planned evaluation point.
An adapter receives the original Python model and an owned point matrix.
No native callback reference escapes into a Python object.

The unbounded stencil reconstructs a local interpolation polynomial's derivatives.
Small steps amplify rounding and noise. Smoothness and sufficient spacing remain caller assumptions.
The reciprocal condition estimates diagnose the stencil moment system, not derivative accuracy.
Use `differentiate` for box-restricted, shifted finite-difference stencils.

```python
class StencilOptions(TypedDict, total=False):
    relative_points: ArrayLike
    step_size: ArrayLike | Literal['default', 'automatic'] | None
    relative_step: bool
    retain_evaluation_trace: bool

class StencilDerivativeResult(TypedDict):
    jacobian: FloatArray
    hessian: FloatArray | None
    evaluation_points: FloatArray
    function_values: FloatArray
    relative_points: FloatArray
    step_sizes: FloatArray
    reciprocal_condition: float
    ill_conditioned: bool

class FiniteDifferenceCoefficientResult(TypedDict):
    coefficients: FloatArray
    reciprocal_condition: float
    ill_conditioned: bool

class SignalDerivativeResult(TypedDict):
    values: FloatArray
    minimum_reciprocal_condition: float
    ill_conditioned: bool

StencilModel: TypeAlias = Callable[[FloatArray], Sequence[ArrayLike]]
StencilAdapter: TypeAlias = Callable[[StencilModel, FloatArray], Sequence[ArrayLike]]

class StencilDifferentiationPlan:
    def __init__(self, samples: ArrayLike, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None) -> None: ...
    evaluation_points: FloatArray
    step_sizes: FloatArray
    relative_points: FloatArray
    active_relative_points: FloatArray
    first_coefficients: FloatArray
    second_coefficients: FloatArray | None
    has_base_point: bool
    block_size: int
    reciprocal_condition: float
    ill_conditioned: bool
    def from_function_values(self, values: ArrayLike) -> StencilDerivativeResult: ...
    def evaluate(self, model: StencilModel, *, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]: ...

def differentiate_stencil(samples: ArrayLike, model: StencilModel, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]: ...
def finite_differences_coefficients_with_diagnostics(offsets: ArrayLike, order: int, *, threshold: float=1e-12) -> FiniteDifferenceCoefficientResult: ...
def signal_derivative(values: ArrayLike, spacing: ArrayLike | None=None, *, order: int=1, stencil_width: int=3) -> SignalDerivativeResult: ...
def gradient_from_function_values(values: ArrayLike, is_base_point_included: bool, active_coefficients: ArrayLike, step_sizes: ArrayLike) -> FloatArray: ...
```

Jacobian axes are base sample, output, coordinate. Hessians append a second coordinate axis.
Disabled trace retention returns empty evaluation matrices with their original column widths.
Stored-response reuse calls no model. It requires the plan's sample-first block order.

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
The native fixed-grid method assumes sufficient temporal resolution. It does not estimate integration error.

## Prepared supplied and pooled distances

```python
class DistanceOptions(TypedDict, total=False):
    metric: Literal['euclidean', 'squared_euclidean', 'manhattan', 'chebyshev', 'cosine', 'correlation', 'minkowski', 'standardized_euclidean', 'mahalanobis']
    power: float | None
    variance: ArrayLike | None
    inverse_covariance: ArrayLike | None

class DirectDistanceParameters(TypedDict):
    metric: Literal['euclidean', 'squared_euclidean', 'manhattan', 'chebyshev', 'cosine', 'correlation']

class MinkowskiDistanceParameters(TypedDict):
    metric: Literal['minkowski']
    power: float

class StandardizedDistanceParameters(TypedDict):
    metric: Literal['standardized_euclidean']
    variance: FloatArray

class MahalanobisDistanceParameters(TypedDict):
    metric: Literal['mahalanobis']
    inverse_covariance: FloatArray

EffectiveDistanceMetric: TypeAlias = DirectDistanceParameters | MinkowskiDistanceParameters | StandardizedDistanceParameters | MahalanobisDistanceParameters

class PreparedDistanceMetric:
    def __init__(self, dimension: int, *, options: DistanceOptions | None=None, degenerate_policy: Literal['error', 'euclidean', 'pseudoinverse']='error') -> None: ...
    @staticmethod
    def from_population(samples: ArrayLike, *, metric: Literal['mahalanobis', 'standardized_euclidean']='mahalanobis', degenerate_policy: Literal['error', 'euclidean', 'pseudoinverse']='error') -> PreparedDistanceMetric: ...
    dimension: int
    metric: EffectiveDistanceMetric
    def pairwise(self, first: ArrayLike, second: ArrayLike) -> FloatArray: ...
    def distance(self, first: ArrayLike, second: ArrayLike) -> float: ...
```

Supplied parameters remain authoritative. Preparation never estimates missing supplied parameters.
Pooled construction fixes unbiased variance or covariance from the complete supplied population.
The effective metric property records an explicitly selected native Euclidean fallback.
Its `metric` name selects the parameter record. Returned array parameters are owned float64 copies.
Pseudoinverse policy can discard unresolved pooled covariance directions.
For a supplied positive-semidefinite inverse covariance, it preserves that matrix without another inversion.
Null directions can have zero distance. Lost nonzero arithmetic remains a native numerical error.

## Measure policies and finite solver data

```python
def box_measure_volume(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float: ...
def box_measure_minimum_length(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float: ...
def finite_solver_residuals(deficits: ArrayLike, weights: ArrayLike | None=None) -> FloatArray: ...
```

Volume uses `useful_fraction * product(length_i ** weight_i)`.
The fraction is finite and lies in `[0,1]`. Weights are finite and positive.
One weight broadcasts. Otherwise, weights align with box coordinates.
Minimum length uses `min(length_i / weight_i)` and intentionally ignores the fraction.
That policy accepts NaN or infinite fractions because the fraction does not enter its computation.
Both policies preserve true fixed-coordinate zero measures and reject unsupported positive numerical range.

Finite solver conversion replaces negative and positive infinity with `-1` and `+1`, then applies weights.
Raw input arrays remain unchanged. Empty groups still validate supplied scalar weights.
Finite placeholders cannot retain infinite model rejection semantics.
Solver adapters must append an independent unweighted rejection inequality and verify final raw evaluations.

## Native region distance, path, ray, and growth helpers

All points use sample-major finite matrices. Labels use actual Boolean vectors.
Supplied metric parameters remain authoritative. Pooled metrics estimate one geometry per operation.
Normalize coordinates before preparing pooled statistics when point options request normalization.
An explicit pseudoinverse can assign zero distance to distinct points in discarded directions.

Boundary selection chooses rows nearest to an opposite label. It does not certify a physical boundary.
The default union uses Euclidean, standardized Euclidean, Manhattan, Chebyshev, and Mahalanobis distances.
Statistical degeneracy fails by default. Select a fallback explicitly when appropriate.
The pairwise limit bounds stored matrix entries. It does not cap total distance evaluations.

Farthest-first selection updates nearest distances after each accepted query row.
Nearest-neighbor ordering retains the tested path with the smallest longest segment.
Fewer initial starts reduce work and can worsen path quality.
Negative or zero signed starts select one native start. Boolean counts are rejected.
The Python signed start control is a 64-bit integer. Native clipping also limits starts to the row count.

```python
RegionIndexArray = NDArray[np.uintp]

class RegionMetricSource(DistanceOptions, total=False):
    source: Literal['supplied', 'pooled']

class RegionDistanceOptions(TypedDict, total=False):
    metric: RegionMetricSource
    degenerate_policy: Literal['error', 'euclidean', 'pseudoinverse']

class PointDistanceOptions(TypedDict, total=False):
    normalize_dimensions: bool
    distance: RegionDistanceOptions

class BoundarySelectionOptions(TypedDict, total=False):
    metrics: Sequence[RegionMetricSource]
    degenerate_policy: Literal['error', 'euclidean', 'pseudoinverse']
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

class RegionGrowthResult(TypedDict):
    samples: FloatArray
    labels: BoolArray
    positive_centroid: FloatArray
    outward_steps: FloatArray
    inward_steps: FloatArray
    nearest_positive_distances: FloatArray
    effective_metric: EffectiveDistanceMetric
    distance_evaluations: int
    elapsed_seconds: float

class RegionLineSearchOptions(TypedDict, total=False):
    max_iterations: int
    first_search: Literal['bracketing', 'linear', 'none']
    tolerance: float | None
    retain_history: bool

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

def prepare_distance_metric(population: ArrayLike, *, options: RegionDistanceOptions | None=None) -> PreparedDistanceMetric: ...
def closest_points_with_different_labels(samples: ArrayLike, labels: ArrayLike, *, distance: RegionDistanceOptions | None=None, maximum_pairwise_distances: int | None=1_000_000) -> BoundarySelectionResult: ...
def boundary_samples(samples: ArrayLike, labels: ArrayLike, *, options: BoundarySelectionOptions | None=None) -> BoundarySelectionResult: ...
def select_max_distance(reference: ArrayLike, query: ArrayLike, count: int | None=None, *, options: PointDistanceOptions | None=None) -> SelectMaxDistanceResult: ...
def sort_min_distance(query: ArrayLike, initial_starts: int | None=None, *, options: PointDistanceOptions | None=None) -> DistancePathResult: ...
def grow_positive_label_region(samples: ArrayLike, labels: ArrayLike, bounds: DesignBox, growth_rate: float, *, distance: RegionDistanceOptions | None=None) -> RegionGrowthResult: ...
def region_limit_line_search(initial: ArrayLike, directions: ArrayLike, bounds: DesignBox, *, criterion: Callable[[FloatArray], ArrayLike] | CandidateRegion | None=None, options: RegionLineSearchOptions | None=None) -> RegionLineSearchResult: ...
```

Use `{'metric': {'source': 'pooled', 'metric': 'mahalanobis'}}` for a pooled distance.
A pooled metric accepts no supplied variance or inverse covariance.
Use `source='supplied'`, or omit source, with the existing flat metric parameters.

Ray search observes agreement with each ray's initial Boolean state.
`inside_step` names that state, which can be false. It does not always mean physical feasibility.
Undetected changes have NaN in `outside_step`. An absent criterion gives `outside_step=None` and zero predicate work.
Bracketing and linear probing can miss multiple crossings or narrow intervals.
The optional history records actual calls. It does not certify the nearest boundary.
Every callback receives copied points. Frozen dynamic regions retain their original callback exceptions.

Positive-label growth normalizes physical coordinates to the box.
It moves original rows radially using native Manhattan-normalized directions around the positive centroid.
The returned centroid uses unit-box coordinates. Returned samples use physical coordinates.
Native fixed-metric nearest-positive distances assign the new labels.
These labels describe the transformation and do not certify physical feasibility.

## Distance rounding and decisions

Ordinary `pairwise_distances` norm matrices can use guarded squared-difference sums.
Their values can differ from repeated scalar distances by floating-point rounding.
Extreme values retain stable norm handling, finite-error checks, and exact zero/nonzero signals.
Mahalanobis batches keep the original difference-first transformed vector and permit guarded norm rounding.
Manhattan, Chebyshev, cosine, and correlation batch arithmetic retains scalar result bits.
Boundary and farthest-first selection refine all possible winners with stable scalar arithmetic.
A conservative comparison envelope retains near ties; strict updates keep the original first-index rule.
The envelope assumes finite nonnegative library hypot results with relative error at most 256 machine epsilons.
This is a qualified platform assumption. Other ranges retain the checked stable path.
Returned winning distances keep scalar bits. Distance paths retain their existing stable arithmetic.
The metric parameters, defaults, and logical comparison counts do not change.
