# Native optimization interface fragments

These fragments define the Python integration contract for optimization bindings.
The coordinator maintains central exports, type stubs, contracts, and release notes.
Numerical algorithms run in Rust. Python adapters copy arrays at every callback boundary.
Boolean arrays follow the numeric-array contract and convert to float64 values.
Scalar controls reject Boolean, complex, string, and nonscalar values.
Integer controls also reject fractional values. Boolean controls require actual Boolean scalars.
Original Python callback exceptions retain their identity and traceback.

## Scalarization

Registration: declare `mod scalarization;` and call `scalarization::register(module)?`.

```python
class ScalarizationOptions(TypedDict, total=False):
    weights: ArrayLike | None
    normalization: ArrayLike | None
    nominal: ArrayLike | None
    lower: ArrayLike | None
    upper: ArrayLike | None

class ScalarizationResult(TypedDict):
    values: FloatArray
    selected_terms: FloatArray | None

def objective_base_terms(values: ArrayLike, options: ScalarizationOptions | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...
def select_objective_terms(values: ArrayLike,
    options: ScalarizationOptions | None = None) -> FloatArray: ...
def scalarize(values: ArrayLike, *, options: ScalarizationOptions | None = None,
    aggregation: Literal["linear", "quadratic", "worst_case"] = "linear",
    retain_terms: bool = False) -> ScalarizationResult: ...
def scalarize_linear(values: ArrayLike, options: ScalarizationOptions | None = None) -> FloatArray: ...
def scalarize_quadratic(values: ArrayLike, options: ScalarizationOptions | None = None) -> FloatArray: ...
def scalarize_worst_case(values: ArrayLike, options: ScalarizationOptions | None = None) -> FloatArray: ...
```

Values contain finite sample rows and at least one response column.
A one-dimensional input represents samples of one response.
Empty sample sets are valid with positive response width.
Each supplied option is a nonempty vector with length one or response width.
Length-one vectors broadcast. None selects native defaults.
Weights are finite and may be signed. Normalization values are positive and finite.
Nominal targets are finite or NaN. NaN omits a target.
Lower targets also allow negative infinity. Upper targets also allow positive infinity.
These outward infinite targets select zero violations. They do not omit limit selection.
Finite lower and upper pairs must be ordered.

Limit violations replace nominal and raw values in each response column.
Both limit violations add before aggregation. Nominal deviation replaces raw values when no limit applies.
Normalization divides limit violations only. Without explicit normalization, Rust derives a positive finite divisor.
It tries target width, upper magnitude, lower magnitude, and nominal magnitude, then one.
Linear aggregation sums signed weighted terms. Quadratic aggregation squares weighted terms before summing.
Worst-case aggregation takes the signed maximum. It does not compare absolute magnitudes.
Selected terms remain None unless requested. Diagnostic retention does not change numerical selection.
Arithmetic overflow raises an explicit native numerical error.
Base-term inspection returns four matrices. Missing target families contain NaN markers.
Selected-term aggregation does not evaluate unused families, so unused-family overflow cannot change its policy.

## Standalone line searches

Registration: declare `mod line_search;` and call `line_search::register(module)?`.

```python
class GoldenSectionOptions(TypedDict, total=False):
    max_iterations: int
    sectioning_relative_tolerance: float
    evaluate_final_step: bool
    initial_step_relative_factor: float
    bracketing_update_factor: float
    retain_history: bool

class BacktrackingOptions(TypedDict, total=False):
    sufficient_decrease_fraction: float
    step_contraction_factor: float
    max_iterations: int
    retain_history: bool

class ScalarLineSearchIteration(TypedDict):
    iteration: int
    phase: str
    step_size: float
    point: FloatArray
    objective_value: float | None
    working_interval: tuple[float, float]

class ScalarLineSearchResult(TypedDict):
    step_size: float
    point: FloatArray
    objective_value: float | None
    best_objective_value: float
    best_step_size: float
    best_point: FloatArray
    converged: bool
    budget_exhausted: bool
    n_evaluations: int
    history: list[ScalarLineSearchIteration]

def golden_section_search(objective: Callable[[FloatArray], float],
    starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *,
    options: GoldenSectionOptions | None = None,
    starting_value: float | None = None) -> ScalarLineSearchResult: ...
def backtracking_search(objective: Callable[[FloatArray], float],
    starting_point: ArrayLike, direction: ArrayLike, maximum_step: float,
    gradient: ArrayLike, *, options: BacktrackingOptions | None = None,
    starting_value: float | None = None) -> ScalarLineSearchResult: ...
```

Start and direction have matching finite nonempty dimensions. Maximum step is finite and nonnegative.
The endpoint must remain finite. Objective returns a finite real scalar.
Supplying the finite starting value avoids one objective call. It must equal the starting objective.
Backtracking requires a matching finite analytic gradient vector.
Golden-section search assumes local unimodality. It brackets, reduces the interval, and tries guarded quadratic interpolation.
Multimodal and noisy objectives can violate the interval-reduction assumption.
Armijo backtracking shortens steps until strict sufficient decrease passes.
Its decrease test uses the actual rounded displacement.
Line convergence describes the search policy. It does not establish objective stationarity or global optimality.
Disabled final interpolation evaluation retains None in the result and final trace record.
Standalone searches have no enclosing evaluation budget, so budget_exhausted is false.
Counts include only actual objective calls. Retained starting evidence can reuse the supplied value.
Standalone options omit `kind`; gradient-method nested options retain their existing `kind` field.

## Nested local line-search options

The native `gradient.rs::line_options` parser reads the optional `kind` discriminator.
Omitting it selects golden-section search. Armijo selection requires `kind="armijo"`.
Standalone functions reject this discriminator because their function name already selects the policy.
These complete records replace the previous `LocalOptions.line_search` union.
This is a typing correction for existing native behavior. It changes no numerical defaults or runtime parser.

```python
class LocalGoldenSectionOptions(GoldenSectionOptions, total=False):
    """Select nested golden-section controls; omitted kind retains the native default."""
    kind: Literal["golden_section"]

class LocalBacktrackingOptions(BacktrackingOptions):
    """Select nested Armijo controls with the required native policy discriminator."""
    kind: Literal["armijo"]

class LocalOptions(TypedDict, total=False):
    """Control bounded local gradient work, native line policy, and optional diagnostic retention."""
    max_iterations: int
    max_evaluations: int | None
    objective_tolerance: float
    gradient_tolerance: float
    gradient_step: float
    hessian_step: float
    curvature_tolerance: float
    normalize_direction: bool
    line_search: LocalGoldenSectionOptions | LocalBacktrackingOptions
    retain_history: bool
    retain_derivatives: bool
    retain_line_search: bool
    history_stride: int
    history_limit: int | None
```

## Custom gradient-method line search

`optimize_gradient` gains one keyword, `line_search=None`. Existing controls retain their meaning.

```python
class CustomLineSearchChoice(TypedDict):
    """Return the minimum native selection fields without claiming optional probe evidence."""
    step_size: float
    converged: bool

class CustomLineSearchSelection(CustomLineSearchChoice):
    """Add optional checked probe counts and custom trace records to a native selection."""
    n_trials: NotRequired[int]
    iterations: NotRequired[list[ScalarLineSearchIteration]]

class CustomLineSearchGenerator(Protocol):
    """Describe the structural request/cleanup methods used by the native generator driver."""
    def send(self, value: float, /) -> FloatArray:
        """Receive one actual objective scalar and yield the next finite bounded point."""
        ...
    def close(self) -> CustomLineSearchChoice | None:
        """Close suspended requests; Python 3.13 and later may return the final selection."""
        ...

CustomLineSearch: TypeAlias = Callable[
    [FloatArray, FloatArray, float],
    CustomLineSearchChoice | CustomLineSearchGenerator,
]
```

The required choice fields match native parsing: `step_size` and `converged`.
The extended record describes optional diagnostics without making absent keys mandatory.
The structural generator protocol accepts concrete generators with either selection record as their return type.
It also preserves Python 3.13's generator-close return contract.
The native driver starts a generator with `send(None)`, then sends only evaluated real scalars.
It validates the final returned dictionary and every optional field at runtime.
No type cast can bypass those native checks.

The callback receives owned point and direction arrays, plus the admissible maximum multiplier.
It may return a selection directly when it needs no probes.
Otherwise it returns a generator with this protocol:

```python
def choose_step(point: FloatArray, direction: FloatArray,
    maximum_step: float) -> Generator[FloatArray, float, CustomLineSearchSelection]:
    """Request a finite owned point, receive its scalar, then select an admissible step."""
    step = min(0.25, maximum_step)
    value = yield point + step * direction
    return {"step_size": step, "converged": value < 1.0}
```

Each yield contains a finite one-dimensional point within the supplied design box.
Rust copies that point before invoking the native counted objective.
Rust sends the scalar back with `generator.send(value)`.
The generator returns the selection dictionary through its return statement.
Creation, send, and return-parsing exceptions retain their original Python identity and traceback.
Rust closes a suspended generator when a probe fails or the native budget prevents evaluation.
Native budget exhaustion remains an ordinary solver termination.
The generator has no borrowed native callable and cannot keep a borrowed objective alive.
Callbacks stay on the current thread.

Rust derives the successful probe count. Optional `n_trials` must match that count exactly.
Native result counts use actual objective calls, independently of supplied diagnostics.
Native code validates the finite multiplier against `[0, maximum_step]`.
It evaluates the selected endpoint independently, even when `converged` is false.
A custom selection may increase the objective. Its completion flag does not certify stationarity.
Trace records require iteration, nonempty phase, step, point, and ordered finite working_interval.
Missing or None objective_value remains unavailable. No trace records or scalar values are synthesized.
Custom phase labels survive through the native `Custom(String)` variant.
The common phase field is a string because custom labels are open-ended.
Projected limited-memory BFGS trace dictionaries also expose phase and working_interval.
Their objective_value field is optional, matching the current native trace contract.

## Release-note fragment

Add native scalarization, standalone golden-section and Armijo searches, and custom generator line searches for local gradient methods.
Preserve selected-term evidence, missing interpolation values, custom phases, working intervals, exact native counts, and original Python exceptions.

## Constrained methods and feasible-start recovery

Existing `optimize_constrained` adds method literals `sequential_linear_programming`, `sequential_quadratic_programming`, and `moving_asymptotes`.
Its existing signature and result fields remain valid.
Sequential and moving-asymptotes methods preserve their native default of 100 outer iterations.
Penalty, barrier, and augmented-Lagrangian methods preserve their existing defaults.

```python
OptimizationStatus: TypeAlias = Literal[
    "converged", "optimal", "objective_threshold", "max_iterations", "max_evaluations",
    "infeasible", "unbounded", "no_feasible_step", "no_representable_progress",
    "stalled", "stopped", "numerical_error",
]

class AugmentedLagrangianOptions(TypedDict, total=False):
    common: ConstrainedCommonOptions
    initial_penalty: float
    maximum_penalty: float
    penalty_growth: float
    required_progress: float

class SequentialOptions(TypedDict, total=False):
    common: ConstrainedCommonOptions
    move_limit_fraction: float
    minimum_move_fraction: float
    maximum_move_fraction: float
    merit_penalty: float
    line_search_contraction: float
    sufficient_decrease_fraction: float
    max_line_search_iterations: int
    curvature_tolerance: float
    subproblem_tolerance: float
    subproblem_max_iterations: int
    retain_subproblem_history: bool

class MovingAsymptotesOptions(TypedDict, total=False):
    common: ConstrainedCommonOptions
    initial_asymptote_fraction: float
    asymptote_contraction: float
    asymptote_expansion: float
    move_limit_fraction: float
    pole_margin_fraction: float
    reciprocal_regularization: float
    merit_penalty: float
    max_line_search_iterations: int
    subproblem_options: AugmentedLagrangianOptions

class FeasibleStartOptions(TypedDict, total=False):
    inner_solver: Literal["limited_memory_bfgs", "pattern_search"]
    inner_options: LimitedMemoryBfgsOptions | PatternSearchOptions
    random_restarts: int
    random_seed: int
    max_evaluations: int | None
    strict_margin: float
    retain_history: bool

class CustomInnerResult(TypedDict):
    method: Literal["custom"]
    point: FloatArray
    status: OptimizationStatus
    n_iterations: int | None
    message: str

class FeasibleStartResult(TypedDict):
    point: FloatArray
    constraints: ConstraintResiduals | None
    success: bool
    feasible: bool
    final_checked: bool
    status: OptimizationStatus
    counts: EvaluationCounts
    elapsed_seconds: float
    inner_results: list[PointOptimizationResult | PatternSearchResult | CustomInnerResult]

def find_feasible_start(constraints: Callable[[FloatArray], ConstraintResiduals],
    initial_point: ArrayLike, bounds: DesignBox, *,
    inequality_tolerances: ArrayLike | None = None,
    equality_tolerances: ArrayLike | None = None,
    options: FeasibleStartOptions | None = None,
    callbacks: ConstrainedCallbacks | None = None) -> FeasibleStartResult: ...
```

Sequential linear programming solves bounded affine models with native simplex.
Sequential quadratic programming uses guarded Lagrangian BFGS models and native active-set quadratic solves.
Both methods search the physical L1 merit and verify physical first-order evidence independently.
Sequential methods do not use `common.inner_solver`; native program controls select their subproblem work.
Moving asymptotes matches reciprocal approximations and linearizes equality residuals.
Fixed coordinates are excluded from reciprocal sums. Diagnostics include `free_coordinates: list[int]`.
Approximation callback counts remain inside `approximation_result`. Physical result counts contain original-model work.
Optional nested subproblem settings preserve the native tighter approximation defaults when fields are omitted.
Feasible-start recovery evaluates only residuals. Its `counts.objective` remains zero.
Strict positive margins seek inequality interiors. Recovery failure does not prove infeasibility.
The independent final residual call can reject a previously observed feasible start.
Zero budget retains absent residual evidence as None.
Constrained inner-result unions now include CustomInnerResult with optional iteration count.

## Additional population methods

Registration: declare `mod population_extra;` and call `population_extra::register(module)?`.

```python
class CovarianceMatrixAdaptationOptions(TypedDict, total=False):
    max_iterations: int
    max_evaluations: int
    population_size: int | None
    initial_step_size: float
    point_tolerance: float
    objective_tolerance: float
    boundary_repair: Literal["mirrored", "clipped"]
    invalid_objective: Literal["error", "reject"]
    retain_populations: bool
    history: PopulationHistoryOptions

class BruteForceOptions(TypedDict, total=False):
    max_evaluations: int
    batch_size: int | None
    objective_threshold: float | None
    sampling: Literal["uniform", "latin_hypercube"]
    invalid_objective: Literal["error", "reject"]
    retain_populations: bool
    history: PopulationHistoryOptions

class ParetoSearchOptions(TypedDict, total=False):
    population_size: int
    offspring_size: int | None
    max_iterations: int
    max_evaluations: int
    crossover_rate: float
    mutation_rate: float
    mutation_scale: float
    max_stall_iterations: int
    front_tolerance: float
    archive_size_limit: int | None
    sampling: Literal["uniform", "latin_hypercube"]
    invalid_objective: Literal["error", "reject"]
    retain_populations: bool
    history: PopulationHistoryOptions

class MultiobjectivePopulation(TypedDict):
    points: FloatArray
    objectives: list[FloatArray | None]

class ParetoIteration(TypedDict):
    iteration: int
    evaluations: int
    invalid_evaluations: int
    front_change: float
    stall_iterations: int
    pareto_designs: FloatArray | None
    pareto_objectives: FloatArray | None
    population: MultiobjectivePopulation | None
    selection_ranks: list[int] | None
    selection_crowding: list[float] | None
    elapsed_seconds: float

class ParetoResult(TypedDict):
    method: Literal["pareto_search"]
    seed: int
    random_algorithm: str
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    objective_count: int | None
    status: str
    success: bool
    feasible: bool
    n_iterations: int
    evaluations: int
    invalid_evaluations: int
    elapsed_seconds: float
    initial_population: MultiobjectivePopulation | None
    final_population: MultiobjectivePopulation | None
    history: list[ParetoIteration]

def covariance_matrix_adaptation(objective: Callable[[FloatArray], float],
    initial_mean: ArrayLike, bounds: DesignBox, *, seed: int = 0,
    options: CovarianceMatrixAdaptationOptions | None = None,
    progress: Callable[[PopulationIteration], bool] | None = None) -> PopulationResult: ...
def brute_force_sampling(objective: Callable[[FloatArray], float], bounds: DesignBox,
    *, points: ArrayLike | None = None, seed: int = 0,
    options: BruteForceOptions | None = None,
    progress: Callable[[PopulationIteration], bool] | None = None) -> PopulationResult: ...
def pareto_search(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox,
    *, initial: ArrayLike | None = None, seed: int = 0,
    options: ParetoSearchOptions | None = None,
    progress: Callable[[ParetoIteration], bool] | None = None) -> ParetoResult: ...
def nondominated_mask(objectives: ArrayLike, tolerance: float = 0.0) -> BoolArray: ...
```

CMA uses a finite feasible initial mean, positive logarithmic recombination weights, and native Gaussian offspring.
Only free coordinates enter its normalized covariance model. Fixed coordinates remain unchanged.
Mirroring preserves the default repair policy. Clipping can accumulate offspring at a face.
Small sampling scale and offspring spread certify distribution contraction only.
CMA diagnostics already use the existing `CovarianceMatrixAdaptationDetails` contract.
Its result method literal is `covariance_matrix_adaptation`.
Direct sampling reports `brute_force_sampling`. Explicit rows stay subject to the hard evaluation cap.
Sample exhaustion is unsuccessful completion. A finite threshold hit can report success without an optimality claim.
Pareto callbacks return at least two minimized objective values with fixed width.
Native nondominance ranks and crowding distances select survivors.
Archive tolerance and archive change use raw objective units. Archive stall does not prove a complete front.
Rejected vector observations remain None. Unknown objective width remains None when no callback ran.
All methods preserve original callback failures and native counts.
Seeds record ChaCha8Rng provenance and do not reproduce NumPy random streams.

## Population physical domains and callback operators

Registration: declare `mod population_domain;` and call `population_domain::register(module)?`.
These APIs retain physical residual evidence and integer projection choices.
They preserve all five native scalar methods and native constrained Pareto search.

```python
ScalarDomainMethod: TypeAlias = Literal["differential_evolution", "particle_swarm",
    "genetic_algorithm", "covariance_matrix_adaptation", "brute_force_sampling"]
DomainPopulationOptions: TypeAlias = (DifferentialEvolutionOptions | ParticleSwarmOptions |
    GeneticAlgorithmOptions | CovarianceMatrixAdaptationOptions | BruteForceOptions)

class PopulationFeasibilityOptions(TypedDict, total=False):
    max_constraint_evaluations: int
    integer_projection: Literal["ties_to_even", "ties_away_from_zero"]
    violation_measure: Literal["maximum_excess", "euclidean_excess", "sum_excess"]
    infeasible_spread: Literal["continue_search", "stop_with_evidence"]

class DirectSamplingOptions(TypedDict, total=False):
    outside_points: Literal["reject", "sweep"]
    initial_designs: ArrayLike | None

class ParetoViolationTies(TypedDict, total=False):
    kind: Literal["exact", "relative"]
    relative: float
    absolute: float

class ConstraintToleranceEvidence(TypedDict):
    inequality: FloatArray
    equality: FloatArray

class PhysicalCandidateEvidence(TypedDict):
    point: FloatArray
    residuals: ConstraintResiduals
    domain_feasible: bool
    physically_feasible: bool
    raw_violation: float
    violation: float
    violation_scale: float
    scaled_violation: float

class FeasiblePopulationCandidate(PhysicalCandidateEvidence):
    objective_value: float | None

class FeasibleParetoCandidate(PhysicalCandidateEvidence):
    objectives: FloatArray | None

class PopulationConvergenceState(TypedDict):
    iteration: int
    population: list[FeasiblePopulationCandidate]
    population_previous: list[FeasiblePopulationCandidate] | None
    optimum: FeasiblePopulationCandidate | None
    optimum_previous: FeasiblePopulationCandidate | None
    counts: EvaluationCounts

PopulationSampler: TypeAlias = Callable[[FloatArray, FloatArray, int, int], ArrayLike]

class GeneticOperators(TypedDict, total=False):
    fitness: Callable[[list[float | None]], list[float]]
    selection: Callable[[list[float], int, int], list[tuple[int, int]]]
    crossover: Callable[[FloatArray, FloatArray, list[float], list[float], int], tuple[ArrayLike, ArrayLike]]
    mutation: Callable[[FloatArray, FloatArray, FloatArray, int], ArrayLike]

class FeasiblePopulationIteration(TypedDict):
    iteration: int
    best_feasible: FeasiblePopulationCandidate | None
    best_violation: FeasiblePopulationCandidate | None
    best_infeasible: FeasiblePopulationCandidate | None
    best_objective: FeasiblePopulationCandidate | None
    counts: EvaluationCounts
    invalid_objectives: int
    population_spread_satisfied: bool
    all_physical_feasible: bool
    population: list[FeasiblePopulationCandidate] | None
    details: PopulationDetails | None
    elapsed_seconds: float

class PopulationDomainEvidence(TypedDict):
    method: str
    seed: int
    random_algorithm: str
    feasible: bool
    success: bool
    status: str
    counts: EvaluationCounts
    invalid_objectives: int
    n_iterations: int
    bounds: DesignBox
    integer_variables: list[int]
    constraint_tolerances: ConstraintToleranceEvidence | None
    violation_measure: Literal["maximum_excess", "euclidean_excess", "sum_excess"]
    integer_projection: Literal["ties_to_even", "ties_away_from_zero"]
    elapsed_seconds: float

class FeasiblePopulationResult(PopulationDomainEvidence):
    point: FloatArray | None
    objective_value: float | None
    best_feasible: FeasiblePopulationCandidate | None
    best_violation: FeasiblePopulationCandidate | None
    best_infeasible: FeasiblePopulationCandidate | None
    best_objective: FeasiblePopulationCandidate | None
    population_spread_satisfied: bool
    all_physical_feasible: bool
    outside_points: Literal["reject", "sweep"]
    initial_population: list[FeasiblePopulationCandidate] | None
    final_population: list[FeasiblePopulationCandidate] | None
    history: list[FeasiblePopulationIteration]

class FeasibleParetoIteration(TypedDict):
    iteration: int
    counts: EvaluationCounts
    invalid_objectives: int
    front_change: float
    stall_iterations: int
    archive: list[FeasibleParetoCandidate] | None
    population: list[FeasibleParetoCandidate] | None
    selection_ranks: list[int] | None
    selection_crowding: list[float] | None
    elapsed_seconds: float

class FeasibleParetoResult(PopulationDomainEvidence):
    archive: list[FeasibleParetoCandidate]
    observed_archive: list[FeasibleParetoCandidate]
    archive_verification_complete: bool
    verification_rejections: list[FeasibleParetoCandidate]
    search_status: str
    objective_count: int | None
    best_violation: FeasibleParetoCandidate | None
    best_infeasible: FeasibleParetoCandidate | None
    violation_ties: ParetoViolationTies
    initial_population: list[FeasibleParetoCandidate] | None
    final_population: list[FeasibleParetoCandidate] | None
    history: list[FeasibleParetoIteration]

def optimize_population_domain(method: ScalarDomainMethod,
    objective: Callable[[FloatArray], float], bounds: DesignBox, *,
    initial: ArrayLike | None = None, initial_mean: ArrayLike | None = None,
    constraints: Callable[[FloatArray], ConstraintResiduals] | None = None,
    inequality_tolerances: ArrayLike | None = None,
    equality_tolerances: ArrayLike | None = None, integer_variables: list[int] | None = None,
    seed: int = 0, options: DomainPopulationOptions | None = None,
    feasibility: PopulationFeasibilityOptions | None = None,
    sampling: PopulationSampler | None = None,
    convergence: Callable[[PopulationConvergenceState], bool] | None = None,
    operators: GeneticOperators | None = None, direct: DirectSamplingOptions | None = None,
    progress: Callable[[FeasiblePopulationIteration], bool] | None = None
    ) -> FeasiblePopulationResult: ...
def pareto_search_domain(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *,
    initial: ArrayLike | None = None,
    constraints: Callable[[FloatArray], ConstraintResiduals] | None = None,
    inequality_tolerances: ArrayLike | None = None,
    equality_tolerances: ArrayLike | None = None, integer_variables: list[int] | None = None,
    seed: int = 0, options: ParetoSearchOptions | None = None,
    feasibility: PopulationFeasibilityOptions | None = None,
    violation_ties: ParetoViolationTies | None = None, sampling: PopulationSampler | None = None,
    progress: Callable[[FeasibleParetoIteration], bool] | None = None
    ) -> FeasibleParetoResult: ...
```

`PopulationDetails` is the existing union of native algorithm detail TypedDict classes.
The coordinator may use its existing union name if that differs.
Every candidate contains original residuals. Numeric arrays are owned copies.
Physical feasibility uses supplied per-residual tolerances after native integer projection.
Objective and residual budgets remain independent.
Best feasible, best violation, best infeasible, and best objective are distinct observed candidates.
Scaled violation evidence preserves norm comparisons when a norm product overflows.
An invalid objective remains None under rejection policy. It does not erase physical residual evidence.
Zero work retains absent candidates as None.
Convergence callbacks receive a copied current/previous state and cannot modify native solver state.
Native scalar convergence utilities remain inside the native workflow; no Python comparison replaces them.

Sampling callbacks receive copied lower and upper bounds, missing row count, and a seed drawn from the native random generator.
The callback can construct its own generator from that seed. It cannot retain a borrowed native generator.
This seed handoff consumes one native u64 draw per callback invocation.
Genetic selection, crossover, and mutation use the same seed handoff.
Genetic fitness receives aligned optional objective scalars and returns finite nonnegative weights.
Selection returns zero-based parent pairs. Native code validates pair ranges and distinct parents.
Crossover returns two finite matrices matching the paired parent shape.
Mutation returns a finite matrix matching its selected-row shape, including zero rows.
Native code validates every output before model work.
CMA rejects initialization sampling callbacks because it uses its Gaussian distribution.
Direct sampling rejects population convergence callbacks because threshold/exhaustion controls its stopping.
Pareto uses archive stall and exposes custom initialization sampling only.

CMA requires `initial_mean` and rejects initial population rows.
Other methods reject `initial_mean`. Only genetic methods accept `operators`.
Only direct sampling accepts `direct` controls.
Direct `initial` rows represent the explicit sample set. Otherwise native sampling fills after `direct.initial_designs`.
Sweep permits continuous explicit rows outside the original box and retains `domain_feasible=False` evidence.
Declared integer domains project all coordinates into the bounded lattice even under sweep.
Pareto returns both observed and independently verified archives.
Final residual verification can reject observed rows or exhaust its independent residual budget.
Unverified rows do not become returned verified evidence.
The final status can differ from search_status after verification.
Violation tie tolerances affect infeasible ranks and never change physical feasibility tolerances.

## Coefficient recovery and callback programs

Registration: declare `mod programming_callbacks;` and call `programming_callbacks::register(module)?`.
Callbacks return `FunctionEvaluation` with stable sample-major output groups.
All callback input arrays and model getter arrays are owned copies.

```python
class FunctionEvaluation:
    def __init__(self, values: list[ArrayLike], *, metadata: dict[str, str] | None = None) -> None: ...
    @staticmethod
    def single(values: ArrayLike) -> FunctionEvaluation: ...
    @property
    def values(self) -> list[FloatArray]: ...
    @property
    def metadata(self) -> dict[str, str]: ...

class AffineCoefficients:
    def __init__(self, linear: ArrayLike, constant: ArrayLike) -> None: ...
    @property
    def linear(self) -> FloatArray: ...
    @property
    def constant(self) -> FloatArray: ...
    def evaluate(self, points: ArrayLike) -> FloatArray: ...

class QuadraticCoefficients:
    def __init__(self, quadratic: ArrayLike, linear: ArrayLike, constant: ArrayLike) -> None: ...
    @property
    def quadratic(self) -> FloatArray: ...
    @property
    def linear(self) -> FloatArray: ...
    @property
    def constant(self) -> FloatArray: ...
    def evaluate(self, points: ArrayLike) -> FloatArray: ...

class ProgramBoundsInput(TypedDict):
    lower: ArrayLike
    upper: ArrayLike

class CoefficientProbeOptions(TypedDict, total=False):
    bounds: ProgramBoundsInput | None
    center: ArrayLike | None
    scale: ArrayLike | None
    batch_size: int
    retain_probes: bool

class CoefficientEvaluationCounts(TypedDict):
    rows: int
    batches: int

class CoefficientEvaluation(TypedDict):
    points: FloatArray
    values: list[FloatArray]
    batch_metadata: list[dict[str, str]]

class CoefficientRecoveryEvidence(TypedDict):
    center: FloatArray
    scale: FloatArray
    free_coordinates: list[int]
    counts: CoefficientEvaluationCounts
    evaluation: CoefficientEvaluation | None
    elapsed_seconds: float

class AffineCoefficientRecovery(TypedDict):
    models: list[AffineCoefficients]
    evidence: CoefficientRecoveryEvidence

class QuadraticCoefficientRecovery(TypedDict):
    models: list[QuadraticCoefficients]
    evidence: CoefficientRecoveryEvidence

class CoefficientValidationEvidence(TypedDict):
    passed: bool
    tolerance: float
    maximum_level_error: float
    maximum_variation_error: float
    counts: CoefficientEvaluationCounts
    evaluation: CoefficientEvaluation | None
    predictions: list[FloatArray] | None
    message: str
    elapsed_seconds: float

class CallbackProgramOptions(TypedDict, total=False):
    probes: CoefficientProbeOptions
    validate_model: bool
    validation_tolerance: float

class ProgramValidationEvidence(TypedDict):
    passed: bool
    objective: CoefficientValidationEvidence
    constraints: CoefficientValidationEvidence | None

class LinearProgramRecovery(TypedDict):
    program: LinearProgram
    objective_evidence: CoefficientRecoveryEvidence
    constraint_evidence: CoefficientRecoveryEvidence | None
    validation: ProgramValidationEvidence | None
    elapsed_seconds: float

class QuadraticProgramRecovery(TypedDict):
    program: QuadraticProgram
    objective_evidence: CoefficientRecoveryEvidence
    constraint_evidence: CoefficientRecoveryEvidence | None
    validation: ProgramValidationEvidence | None
    elapsed_seconds: float

class LinearCallbackProgramResult(TypedDict):
    recovery: LinearProgramRecovery
    solver_result: ProgramResult | None
    elapsed_seconds: float

class QuadraticCallbackProgramResult(TypedDict):
    recovery: QuadraticProgramRecovery
    solver_result: ProgramResult | None
    elapsed_seconds: float

CoefficientFunction: TypeAlias = Callable[[FloatArray], FunctionEvaluation]

def extract_affine_coefficients(function: CoefficientFunction | None, dimension: int,
    *, options: CoefficientProbeOptions | None = None) -> AffineCoefficientRecovery: ...
def extract_quadratic_coefficients(function: CoefficientFunction | None, dimension: int,
    *, options: CoefficientProbeOptions | None = None) -> QuadraticCoefficientRecovery: ...
def validate_affine_coefficients(function: CoefficientFunction, models: list[AffineCoefficients],
    *, options: CoefficientProbeOptions | None = None,
    tolerance: float = 1e-8) -> CoefficientValidationEvidence: ...
def validate_quadratic_coefficients(function: CoefficientFunction, models: list[QuadraticCoefficients],
    *, options: CoefficientProbeOptions | None = None,
    tolerance: float = 1e-8) -> CoefficientValidationEvidence: ...
def recover_linear_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike,
    *, constraints: CoefficientFunction | None = None,
    options: CallbackProgramOptions | None = None) -> LinearProgramRecovery: ...
def recover_quadratic_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike,
    *, constraints: CoefficientFunction | None = None,
    options: CallbackProgramOptions | None = None) -> QuadraticProgramRecovery: ...
def solve_linear_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike,
    lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None = None,
    options: CallbackProgramOptions | None = None,
    solver_options: SimplexOptions | None = None) -> LinearCallbackProgramResult: ...
def solve_quadratic_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike,
    lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None = None,
    options: CallbackProgramOptions | None = None,
    solver_options: ActiveSetOptions | None = None) -> QuadraticCallbackProgramResult: ...
```

Every output group has exactly the submitted row count. Group widths stay fixed across batches.
Program objectives contain one group and one column.
Program constraints contain two groups: inequality residuals `<=0`, then equality residuals `=0`.
Absent families use matrices with zero columns. All evaluated values must remain finite.
Metadata contains string keys and values. Native arithmetic does not interpret it.
Affine coefficients have shape `(output_count, variable_count)`.
Quadratic tensors have shape `(output_count, variable_count, variable_count)`.
The model uses `x.T*Q*x + linear*x + constant`, with no one-half factor.
Model evaluation runs in Rust and validates dimensions and finite arithmetic.

Probe options select physical bounds, center, nonnegative half-steps, positive batch size, and optional diagnostic retention.
Low-level recovery without bounds uses origin/unit probes. Program recovery inherits the program bounds.
Explicit narrower probe bounds must lie within the program bounds.
Fixed coordinates cannot be separately identified and receive zero coefficients.
None callbacks produce one zero-width model with zero callback work.
Recovery counts contain actual submitted rows and callback batches, independently of retained arrays.
Validation uses independent samples and compares normalized levels and changes.
Sampled agreement does not prove polynomial identity over an unsampled domain.
Validation defaults on for callback program workflows. Disabling it solves the recovered interpolant explicitly.
Failed validation keeps its diagnostics and returns `solver_result=None`.
Native solver certificates apply to the recovered coefficient model.
Recovery and validation callback work remain separate from native simplex/active-set iterations.
The existing coefficient solver and certificate paths retain their behavior.

## Residual, trust-region, and simplex workflows

Registration: declare `mod local_methods;` and call `local_methods::register(module)?`.
These wrappers preserve each native algorithm's distinct result signals and defaults.

```python
class LeastSquaresOptions(TypedDict, total=False):
    """Describe native LeastSquaresOptions controls or retained numerical evidence."""
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    step_tolerance: float
    jacobian_step: float
    rank_tolerance: float
    retain_history: bool
    history_stride: int
    history_limit: int | None

class GaussNewtonOptions(TypedDict, total=False):
    """Describe native GaussNewtonOptions controls or retained numerical evidence."""
    common: LeastSquaresOptions
    max_backtracks: int
    sufficient_decrease_fraction: float
    step_contraction_factor: float

class LevenbergMarquardtOptions(TypedDict, total=False):
    """Describe native LevenbergMarquardtOptions controls or retained numerical evidence."""
    common: LeastSquaresOptions
    initial_damping: float
    minimum_damping: float
    maximum_damping: float
    damping_increase: float
    damping_decrease: float
    acceptance_threshold: float

class TrustRegionOptions(TypedDict, total=False):
    """Describe native TrustRegionOptions controls or retained numerical evidence."""
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    gradient_step: float
    hessian_step: float
    initial_radius: float
    maximum_radius: float
    minimum_radius: float
    acceptance_threshold: float
    cg_tolerance: float
    retain_history: bool
    retain_derivatives: bool
    history_stride: int
    history_limit: int | None

class NelderMeadOptions(TypedDict, total=False):
    """Describe native NelderMeadOptions controls or retained numerical evidence."""
    max_iterations: int
    max_evaluations: int | None
    initial_step: float
    point_tolerance: float
    objective_tolerance: float
    reflection: float
    expansion: float
    contraction: float
    shrink: float
    retain_history: bool
    retain_simplex: bool
    retain_trials: bool
    history_stride: int
    history_limit: int | None

class LeastSquaresTrial(TypedDict):
    """Describe native LeastSquaresTrial controls or retained numerical evidence."""
    point: FloatArray
    objective_value: float
    step_size: float

class LeastSquaresIteration(TypedDict):
    """Describe native LeastSquaresIteration controls or retained numerical evidence."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    residuals: FloatArray
    jacobian: FloatArray
    gradient: FloatArray
    search_direction: FloatArray
    step_size: float
    step_accepted: bool
    jacobian_rank: int
    damping: float | None
    next_damping: float | None
    predicted_reduction: float | None
    actual_reduction: float
    agreement_ratio: float | None
    trials: list[LeastSquaresTrial]
    counts: EvaluationCounts
    elapsed_seconds: float

class LeastSquaresResult(TypedDict):
    """Describe native LeastSquaresResult controls or retained numerical evidence."""
    method: Literal["gauss_newton", "levenberg_marquardt"]
    point: FloatArray
    final_residuals: FloatArray | None
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    gradient_norm: float | None
    jacobian_rank: int | None
    elapsed_seconds: float
    history: list[LeastSquaresIteration]

class TrustRegionIteration(TypedDict):
    """Describe native TrustRegionIteration controls or retained numerical evidence."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    gradient: FloatArray | None
    hessian: FloatArray | None
    trial_point: FloatArray
    trial_objective_value: float | None
    search_direction: FloatArray
    trust_radius: float
    next_trust_radius: float
    predicted_reduction: float
    actual_reduction: float | None
    reduction_ratio: float | None
    step_accepted: bool
    cg_iterations: int
    cg_stop_reason: str
    used_cauchy_step: bool
    projected_gradient_norm: float | None
    counts: EvaluationCounts
    elapsed_seconds: float

class TrustRegionResult(TypedDict):
    """Describe native TrustRegionResult controls or retained numerical evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    success: bool
    feasible: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    projected_gradient_norm: float | None
    final_radius: float
    elapsed_seconds: float
    history: list[TrustRegionIteration]

class NelderMeadTrial(TypedDict):
    """Describe native NelderMeadTrial controls or retained numerical evidence."""
    point: FloatArray
    objective_value: float

class NelderMeadIteration(TypedDict):
    """Describe native NelderMeadIteration controls or retained numerical evidence."""
    iteration: int
    point: FloatArray
    objective_value: float
    starting_simplex: FloatArray | None
    simplex: FloatArray | None
    simplex_objectives: FloatArray | None
    trial_evaluations: list[NelderMeadTrial]
    operation: str
    simplex_diameter: float
    objective_spread: float
    counts: EvaluationCounts
    elapsed_seconds: float

class NelderMeadResult(TypedDict):
    """Describe native NelderMeadResult controls or retained numerical evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    success: bool
    feasible: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    free_coordinates: list[int]
    simplex_diameter: float | None
    objective_spread: float | None
    simplex: FloatArray | None
    simplex_objectives: FloatArray | None
    elapsed_seconds: float
    history: list[NelderMeadIteration]

def optimize_least_squares(method: Literal["gauss_newton", "levenberg_marquardt"],
    residuals: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, *,
    options: GaussNewtonOptions | LevenbergMarquardtOptions | None = None,
    jacobian: Callable[[FloatArray], ArrayLike] | None = None,
    progress: Callable[[LeastSquaresIteration], bool] | None = None) -> LeastSquaresResult: ...
def trust_region(objective: Callable[[FloatArray], float], initial_point: ArrayLike,
    bounds: DesignBox, *, options: TrustRegionOptions | None = None,
    gradient: ScalarDerivativeProvider | None = None,
    hessian: ScalarDerivativeProvider | None = None,
    progress: Callable[[TrustRegionIteration], bool] | None = None) -> TrustRegionResult: ...
def nelder_mead(objective: Callable[[FloatArray], float], initial_point: ArrayLike,
    bounds: DesignBox, *, options: NelderMeadOptions | None = None,
    progress: Callable[[NelderMeadIteration], bool] | None = None) -> NelderMeadResult: ...
```

Least-squares residual callbacks return a fixed nonempty finite vector.
The optional Jacobian is residual-by-variable. Native central differences apply when it is absent.
Residual objective values equal half the squared Euclidean residual norm.
Counts.objective records residual calls. Counts.gradient records Jacobian attempts.
Counts.subproblems records attempted native singular-value residual solves.
Only a small residual gradient `J.T*r` gives success. Small steps alone report stagnation.
A stationary residual objective can retain nonzero residuals or represent a nonminimum stationary point.
Gauss-Newton uses Armijo backtracking. Levenberg-Marquardt adapts damping from model agreement.
Levenberg-Marquardt acceptance_threshold lies in `[0, 0.25)`.
Zero residual budget retains final_residuals, objective values, gradient norm, and rank as unavailable.

Trust-region methods build bounded quadratic models and solve them with truncated conjugate gradients.
Negative curvature or a model boundary can truncate that inner solve.
Optional gradient and Hessian callbacks return matching finite derivatives from owned points.
Native bound-aware differences apply when a derivative is absent.
Model agreement controls acceptance and radius changes.
Only independently verified projected stationarity and box feasibility give success.
Missing trial evaluation remains None. Diagnostic derivative retention does not change the model.

Nelder-Mead operates on free normalized coordinates and preserves physical fixed coordinates.
Reflection, expansion, contraction, shrink, and geometric repair remain native operations.
Convergence requires small normalized simplex diameter and finite objective spread.
This certifies geometric contraction only. It does not establish first-order stationarity.
Its retained trials include rejected proposals in actual evaluation order.
Optional simplex arrays and trials follow their separate native retention controls.
All three workflows preserve Python exception identity and traceback.

## Counted local derivative providers

The existing local methods now accept the same safe scalar-request protocol as constrained derivatives.
No new module registration is needed. Update the three existing function signatures centrally.
The ScalarDerivativeProvider alias is defined in the next section.

```python
def limited_memory_bfgs(objective: Objective, initial_point: ArrayLike, bounds: DesignBox, *,
    options: LimitedMemoryBfgsOptions | None = None,
    gradient: ScalarDerivativeProvider | None = None,
    progress: PointProgress | None = None) -> PointOptimizationResult: ...

def optimize_gradient(method: GradientMethod, objective: Objective, initial_point: ArrayLike,
    bounds: DesignBox, *, options: LocalOptions | None = None,
    gradient: ScalarDerivativeProvider | None = None,
    hessian: ScalarDerivativeProvider | None = None,
    convergence: ConvergenceCallback | None = None,
    progress: GradientProgress | None = None,
    conjugacy_coefficient: ConjugacyCallback | None = None,
    check_positive_definite: bool = True, gradient_fallback: bool = True,
    line_search: CustomLineSearch | None = None) -> GradientOptimizationResult: ...
```

Limited-memory BFGS, all four optimize_gradient methods, and trust_region accept counted gradient providers.
Modified Newton and trust_region also accept counted Hessian providers.
Providers receive an independent finite point copy. Direct derivative-array returns retain their existing meaning.
A provider can instead return a generator that yields finite box-feasible design vectors.
Rust copies each yielded point, invokes the actual native counted objective, and sends its scalar back.
The generator returns its finite derivative array. Native algorithms validate dimensions and Hessian symmetry.
Every request consumes the enclosing objective budget. Missing budgets remain None rather than synthetic counts.
Exhausted native budgets close suspended generators and produce the native unsuccessful termination result.
Generator creation, next/send, and derivative parsing preserve original Python exception identity and traceback.
Arrays and scalar results are owned values. No Python object retains a borrowed native callback.
Derivative providers remain responsible for derivative accuracy. A counted context does not validate numerical accuracy.
Least-squares Jacobians keep their native point-only residual-by-variable callback contract.

Release-note fragment: added counted generator derivative providers to local point methods using native ObjectiveGradient and ObjectiveHessian contexts.

## Constrained derivative contexts and policy hooks

Registration: declare `mod constrained_callbacks;` and call `constrained_callbacks::register(module)?`.
Existing `optimize_constrained` and `find_feasible_start` gain keyword `callbacks=None`.
No callback can replace native independent physical verification or hard callback budgets.

```python
ScalarDerivativeProvider: TypeAlias = Callable[[FloatArray],
    ArrayLike | Generator[FloatArray, float, ArrayLike]]
ConstraintJacobianProvider: TypeAlias = Callable[[FloatArray],
    tuple[ArrayLike, ArrayLike] |
    Generator[FloatArray, ConstraintResiduals, tuple[ArrayLike, ArrayLike]]]

class CustomInnerSelection(TypedDict):
    point: ArrayLike
    status: OptimizationStatus
    n_iterations: int | None
    message: str

CountedInnerOptimizer: TypeAlias = Callable[[FloatArray, DesignBox, int | None],
    CustomInnerSelection | Generator[FloatArray, float, CustomInnerSelection]]

class ConstrainedCallbacks(TypedDict, total=False):
    gradient: ScalarDerivativeProvider | None
    jacobian: ConstraintJacobianProvider | None
    hessian: ScalarDerivativeProvider | None
    hessian_model: Literal["lagrangian", "objective"] | None
    linear_solver: Callable[[LinearProgram, SimplexOptions], ProgramResult] | None
    quadratic_solver: Callable[[QuadraticProgram, FloatArray, ActiveSetOptions], ProgramResult] | None
    line_search: CustomLineSearch | None
    move_limits: Callable[[FloatArray, float, DesignBox], DesignBox] | None
    convergence: Callable[[float, float, ConstraintResiduals, int, float], bool] | None
    convergence_tolerance: float | None
    inner_optimizer: CountedInnerOptimizer | None
    penalty_update: Callable[[float, float, int], float] | None
    mma_solver: Callable[[MmaSubproblem, AugmentedLagrangianOptions], ConstrainedOptimizationResult] | None

class MmaSubproblem:
    def __init__(self, initial_point: ArrayLike, positive_coefficients: ArrayLike,
        negative_coefficients: ArrayLike, constants: ArrayLike,
        lower_asymptote: ArrayLike, upper_asymptote: ArrayLike, bounds: DesignBox, *,
        equality_initial_values: ArrayLike | None = None,
        equality_gradients: ArrayLike | None = None,
        inequality_tolerances: ArrayLike | None = None,
        equality_tolerances: ArrayLike | None = None) -> None: ...
    @property
    def initial_point(self) -> FloatArray: ...
    @property
    def positive_coefficients(self) -> FloatArray: ...
    @property
    def negative_coefficients(self) -> FloatArray: ...
    @property
    def constants(self) -> FloatArray: ...
    @property
    def lower_asymptote(self) -> FloatArray: ...
    @property
    def upper_asymptote(self) -> FloatArray: ...
    @property
    def bounds(self) -> DesignBox: ...
    @property
    def equality_initial_values(self) -> FloatArray: ...
    @property
    def equality_gradients(self) -> FloatArray: ...
    @property
    def inequality_tolerances(self) -> FloatArray: ...
    @property
    def equality_tolerances(self) -> FloatArray: ...
    def objective(self, point: ArrayLike) -> float: ...
    def constraints(self, point: ArrayLike) -> ConstraintResiduals: ...

def optimize_constrained(method: ConstrainedMethod, objective: Callable[[FloatArray], float],
    constraints: Callable[[FloatArray], ConstraintResiduals], initial_point: ArrayLike,
    bounds: DesignBox, *, inequality_tolerances: ArrayLike | None = None,
    equality_tolerances: ArrayLike | None = None,
    options: ConstrainedOptions | SequentialOptions | MovingAsymptotesOptions | None = None,
    progress: Callable[[ConstrainedIteration], bool] | None = None,
    callbacks: ConstrainedCallbacks | None = None) -> ConstrainedOptimizationResult: ...
def mma_subproblem(problem: MmaSubproblem, *, options: AugmentedLagrangianOptions | None = None,
    solver: Callable[[MmaSubproblem, AugmentedLagrangianOptions], ConstrainedOptimizationResult] | None = None
    ) -> ConstrainedOptimizationResult: ...
```

Objective gradients and Hessians receive owned points.
They return finite derivative arrays directly or use the counted request generator protocol.
Each generator yield requests one finite box-feasible point from the actual native scalar context.
Rust sends the scalar value back. The generator returns its derivative array.
Gradient probes consume objective calls only. Hessian probes use the scalar selected by `hessian_model`.
Lagrangian is the default SQP Hessian model. Objective selects the original scalar alone.
Analytic providers must accurately describe their selected scalar. Native code checks dimensions and finite values.
These providers can change work, search paths, and final solution quality.

Constraint Jacobians return `(inequality_matrix, equality_matrix)` with residual rows and variable columns.
Their generators yield finite bounded points and receive `ConstraintResiduals` through `send`.
Only residual calls consume that context's budget.
Zero-width families use explicit matrices with zero rows and the full variable column count.
Native code zeros fixed-coordinate derivatives and inactive negative-infinity inequality contributions.
Penalty and augmented-Lagrangian methods combine the original derivative families through their actual transformations.
Sequential and moving-asymptotes methods use the same providers for physical model construction and final checks.

Custom line search uses the accepted owned-point generator protocol on the counted physical L1 merit.
Its selected step receives independent physical acceptance checks.
Move-limit callbacks return a finite physical sub-box. Native code checks its dimensions and containment.
Convergence callbacks receive original scalars, actual residuals, iteration, and hook tolerance.
Their requested stop cannot certify success when physical first-order checks fail.
The hook tolerance is independent of physical stationarity and complementarity tolerances.
Penalty-update callbacks return a positive finite divisor from initial divisor, current divisor, and iteration.

Custom inner optimizers receive an owned start, copied box, and remaining evaluation allowance.
An unlimited allowance remains None. They may return a selection directly or yield counted scalar probes.
Their status and optional iteration count remain explicit. No success flag substitutes for native physical checks.
The native ledger records observed objective/residual work. Unobservable internal provider work remains provider-owned.
Budget failures close suspended generators and remain ordinary native work-limit termination.
Original exceptions from generator creation, send, or result parsing retain identity and traceback.

Custom linear and quadratic solvers receive owned native program objects and exact copied native solver options.
Return the complete `ProgramResult` dictionary, including explicit None fields and retained history.
The adapter parses every supplied numerical field through strict scalar or owned-array boundaries.
It retains real native diagnostics instead of reconstructing missing evidence.
Native code independently checks coefficient candidates and multipliers. Stop/work-limit statuses remain unsuccessful.

The standalone MMA model uses positive and negative reciprocal coefficient matrices.
Row zero is its objective. Later rows are inequality residuals. Equalities are affine about the initial point.
Free move bounds lie strictly inside their reciprocal poles. Fixed-coordinate coefficient columns are zero.
Objective-only and all-fixed models are supported by native validation.
Model getters return copies, and model evaluation runs in Rust.
Custom MMA solvers receive owned models and actual augmented-Lagrangian settings.
They return a complete constrained result dictionary. The native approximation path independently verifies their endpoint.
Approximation counts remain separate from external original-model counts.

## Constrained pattern search

Registration: declare `mod pattern_constraints;` and call `pattern_constraints::register(module)?`.

```python
class ConstrainedPatternSearchOptions(TypedDict, total=False):
    search: PatternSearchOptions
    max_constraint_evaluations: int | None

class ConstrainedPollEvaluation(TypedDict):
    """Retain actual native ConstrainedPollEvaluation physical evidence."""
    point: FloatArray
    objective_value: float
    constraints: ConstraintResiduals
    violation: float
    feasible: bool
    accepted: bool

class ConstrainedPatternSearchIteration(TypedDict):
    """Retain actual native ConstrainedPatternSearchIteration physical evidence."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    constraints: ConstraintResiduals
    violation: float
    feasible: bool
    mesh_size: float
    next_mesh_size: float
    poll_complete: bool
    n_poll_evaluations: int
    poll_evaluations: list[ConstrainedPollEvaluation]
    accepted: bool
    counts: EvaluationCounts
    elapsed_seconds: float

class ConstrainedPatternSearchResult(TypedDict):
    """Retain actual native ConstrainedPatternSearchResult physical evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    initial_constraints: ConstraintResiduals | None
    final_constraints: ConstraintResiduals | None
    violation: float | None
    status: OptimizationStatus
    success: bool
    feasible: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    rejected_evaluations: int
    final_mesh_size: float
    elapsed_seconds: float
    history: list[ConstrainedPatternSearchIteration]

def pattern_search_with_constraints(objective: Callable[[FloatArray], float],
    initial_point: ArrayLike, bounds: DesignBox,
    constraints: Callable[[FloatArray], ConstraintResiduals], *,
    inequality_tolerances: ArrayLike | None = None,
    equality_tolerances: ArrayLike | None = None,
    options: ConstrainedPatternSearchOptions | None = None,
    progress: Callable[[ConstrainedPatternSearchIteration], bool] | None = None
    ) -> ConstrainedPatternSearchResult: ...
```

Native coordinate polls compare physical feasibility before objective values.
Among infeasible designs, they reduce the sum of tolerance-adjusted violation excesses first.
Objective and residual caps remain separate. Either exhausted cap prevents the next callback pair.
A zero cap retains absent scalar and residual evidence as None.
Positive infinity rejects a raw scalar or residual. Negative infinity marks an inactive inequality.
NaN and negative-infinity objectives remain callback errors.
Callbacks receive owned point copies. Progress receives copied physical poll records.
All counts come from actual paired callbacks, independently of history retention.
Geometric convergence requires physical feasibility for success and does not certify stationarity.
Returned final_constraints describe the retained observation. They do not imply a new final callback pair.

## Native optimization utilities

Registration: declare `mod optimization_utilities;` and call `optimization_utilities::register(module)?`.

```python
def finite_difference_gradient(objective: Callable[[FloatArray], float], point: ArrayLike,
    bounds: DesignBox, *, relative_step: float = 1.4901161193847656e-8,
    value_at_point: float | None = None) -> FloatArray: ...
def finite_difference_hessian(objective: Callable[[FloatArray], float], point: ArrayLike,
    bounds: DesignBox, *, relative_step: float = 6.055454452393343e-6,
    value_at_point: float | None = None) -> FloatArray: ...
def finite_difference_jacobian(function: Callable[[FloatArray], ArrayLike], point: ArrayLike,
    bounds: DesignBox, *, relative_step: float = 1.4901161193847656e-8,
    value_at_point: ArrayLike | None = None) -> FloatArray: ...
def projected_gradient_norm(point: ArrayLike, gradient: ArrayLike, bounds: DesignBox) -> float: ...
def bfgs_inverse_update(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike,
    *, curvature_tolerance: float = 1e-12) -> tuple[FloatArray, bool]: ...
def bfgs_hessian_update(hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike,
    *, curvature_tolerance: float = 1e-12) -> tuple[FloatArray, bool]: ...
def is_negligible_step(step: ArrayLike, reference: ArrayLike) -> tuple[bool, float, float]: ...
def fletcher_reeves_coefficient(current: ArrayLike, previous: ArrayLike) -> float: ...
```

Derivative points are finite, dimension-matched, and inside finite box bounds.
All callbacks receive owned point copies. Scalars reject Boolean and complex coercion.
Three-point native stencils remain bounded and reuse optional center values.
Relative steps are positive and finite. Stencils require three representable probes and normal squared steps.
Fixed coordinates contribute zero gradient entries, Hessian rows/columns, and Jacobian columns.
Vector callbacks retain a fixed finite response width, including zero responses.
Jacobian output rows represent responses. Its columns represent design variables.
Smaller steps can reduce truncation error while increasing rounding error and callback noise.
The default gradient/Jacobian step is sqrt(machine epsilon). The Hessian default is its cube root.
These standalone utilities have no enclosing objective budget or optimization certificate.

Projected-gradient norm uses derivatives and available bound distances before coordinate subtraction.
It retains small nonzero derivative evidence when large coordinates cannot represent the corresponding displacement.
BFGS inverse updates return an owned unchanged matrix and False when numerical curvature guards reject the update.
Direct BFGS Hessian updates use the native direct secant formula, with both relative curvature guards.
They satisfy B_new*step=gradient_change in exact arithmetic when applied.
Both BFGS utilities require matching finite nonempty dimensions and a finite symmetric matrix.
Their curvature tolerance lies in [0,1). Rejected arithmetic also returns an unchanged copy and False.
Invalid dimensions, nonfinite inputs, asymmetry, and invalid scalar controls raise explicit errors.
Negligible-step classification accepts finite vectors with independent lengths, including empty vectors.
It returns the decision, Euclidean step norm, and sqrt(machine epsilon)*max(1,Euclidean reference norm).
Scaled native norms preserve tiny steps and avoid avoidable square overflow.
Unrepresentable returned diagnostics raise an error. No infinite diagnostics or convergence certificate are fabricated.
Fletcher-Reeves uses the squared current-gradient norm divided by the previous squared norm.
It returns zero for a tiny denominator or nonfinite ratio. Exact quadratic line searches motivate its conjugacy property.

Release-note fragment: added native direct BFGS Hessian updates and reference-scaled step classification with truthful rejection and finite diagnostics.

## Coefficient-model affine row getters

Both existing LinearProgram and QuadraticProgram classes add a read-only `constraints` property.
It returns all four original coefficient arrays as independent owned copies.
This permits custom solver callbacks to inspect the full coefficient model without mutating native storage.
The property type is LinearConstraintsEvidence for both classes.

```python
class LinearConstraintsEvidence(TypedDict):
    inequality_matrix: FloatArray
    inequality_rhs: FloatArray
    equality_matrix: FloatArray
    equality_rhs: FloatArray
```

Add `constraints: LinearConstraintsEvidence` to each existing program class stub.
Empty constraint families retain their native zero-row matrix and zero-length right-side shapes.

Callback fields may contain None to retain the native default.
Method-specific hooks reject unsupported routes before any model work.
Only SQP accepts explicit Hessians, Hessian-model selection, and quadratic-solver hooks.
Only SLP accepts linear-solver hooks. Sequential methods accept move-limit hooks.
Sequential methods and moving asymptotes accept custom physical merit line search.
Penalty and barrier accept penalty-divisor updates.
Penalty, barrier, augmented Lagrangian, and feasible-start recovery accept custom inner optimizers.
Only moving asymptotes accepts an MMA approximation solver.
Feasible-start recovery accepts only its inner-optimizer hook.
Original objective/residual providers and convergence policies apply to all constrained optimization methods.

## Standalone genetic operators

Registration: declare `mod population_operators;` and call `population_operators::register(module)?`.

```python
def normalized_fitness(objectives: ArrayLike, *, exponent: float = 1.0) -> FloatArray: ...

def inverse_fitness(objectives: ArrayLike) -> FloatArray: ...

def roulette_wheel_selection(fitness: ArrayLike, *, pairs: int | None = None,
    seed: int = 0) -> list[tuple[int, int]]: ...

def arithmetic_crossover(one: ArrayLike, two: ArrayLike, *, seed: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

def variable_exchange_crossover(one: ArrayLike, two: ArrayLike, *, seed: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

def heuristic_crossover(one: ArrayLike, two: ArrayLike, fitness_one: ArrayLike,
    fitness_two: ArrayLike, *, seed: int = 0) -> tuple[FloatArray, FloatArray]: ...

def uniform_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int = 0) -> FloatArray: ...

def boundary_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int = 0) -> FloatArray: ...
```

All operator arithmetic and random draws run in the existing native population module.
Each stochastic call creates a local ChaCha8 random stream from its unsigned 64-bit seed.
Equal inputs and seeds reproduce draws. Calls do not change Python or NumPy global random state.
Native stream values need not match NumPy generators or other random algorithms.
Custom genetic hooks can pass their supplied native stream seed into these standalone operators.
The enclosing run supplies a new seed for each hook call.

Fitness inputs are finite vectors. Normalized fitness requires a nonempty vector and a positive finite exponent.
Lower objectives receive higher normalized fitness. Constant objectives receive ones.
An exponent above one increases selection pressure toward lower objective values.
Inverse fitness accepts empty vectors and computes signed reciprocals.
Negative input produces negative fitness. Signed zero produces signed infinity.
Such reciprocals may fail the separate finite nonnegative roulette-weight contract.

Roulette selection requires a nonempty nonnegative finite vector with positive mass.
Its optional integer pair count defaults to half the population size, rounded down.
Nonempty pairs require at least two members. Indices are zero-based and distinct within each pair.
Pairs may repeat across rows. If first-parent exclusion removes positive mass, second-parent selection becomes uniform.

Crossover parents are matching finite matrices with positive coordinate width. Zero parent rows are valid.
Arithmetic crossover draws one factor per row and returns complementary convex parent combinations.
Variable exchange independently swaps each pair's coordinate with probability one-half.
Heuristic crossover copies the fitter parent and extrapolates the other child away from its partner.
Its finite fitness vectors match the row count; higher fitness wins and ties select parent two.
Heuristic extrapolation can leave bounds. Native overflow raises an error.

Mutation parents are finite rows matching the finite box dimension. Zero rows and fixed coordinates are valid.
Each mutation changes one randomly selected coordinate per row.
Uniform mutation draws inside that coordinate's box interval. Boundary mutation selects either endpoint equally.
Other coordinates retain their input values, including any outside bounds.
These standalone operators do not project complete designs or claim physical feasibility.
All array outputs are independent owned copies.

Release-note fragment: added native fitness, weighted parent-pair selection, crossover, and mutation utilities with explicit reproducible seeds.
