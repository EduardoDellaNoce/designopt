# Native optimization interface fragments

These fragments define the Python integration contract for optimization bindings.
The coordinator maintains central exports, type stubs, contracts, and release notes.
Numerical algorithms run in Rust. Python adapters copy arrays at every callback boundary.
Boolean arrays follow the numeric-array contract and convert to float64 values.
Scalar controls reject Boolean, complex, string, and nonscalar values.
Integer controls also reject fractional values. Boolean controls require actual Boolean scalars.
Original Python callback exceptions retain their identity and traceback.

## Point bounds, counts, and result qualification

Smooth local methods, standalone derivatives, line searches, and constrained methods accept `PointBounds | DesignBox`.
`PointBounds` permits outward infinite endpoints while evaluated coordinates remain finite.
Nelder-Mead, pattern polling, population sampling, and finite-geometry conversions still require representable finite widths.
Equal finite endpoints fix a coordinate.

```python
class PointBounds:

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> PointBounds:
        ...

    @staticmethod
    def unbounded(dimension: int) -> PointBounds:
        ...

    @property
    def lower(self) -> FloatArray:
        ...

    @property
    def upper(self) -> FloatArray:
        ...

    @property
    def dimension(self) -> int:
        ...

    @property
    def lengths(self) -> FloatArray:
        ...

    def contains(self, point: ArrayLike) -> bool:
        ...

    def clip(self, point: ArrayLike) -> FloatArray:
        ...

    def maximum_step(self, point: ArrayLike, direction: ArrayLike) -> float:
        ...

CoordinateControl: TypeAlias = float | FloatArray

class EvaluationBudget(TypedDict, total=False):
    total: int | None

class EvaluationCounts(TypedDict):
    objective: int
    objective_batches: int
    gradient: int
    constraints: int
    constraint_batches: int
    hessian: int
    subproblems: int
    analytic_gradient: int | None
    analytic_hessian: int | None
    analytic_constraint_jacobian: int | None
    total: int

class ObservationWitness(TypedDict):
    point: FloatArray
    objective_value: float | None
    feasible: bool
    constraint_violation: float | None

class BfgsUpdateRecord(TypedDict):
    skipped: bool
    damping: float
    curvature: float
    model_curvature: float

BfgsSkipReason: TypeAlias = Literal['no-change', 'curvature', 'nonfinite']

class BfgsInverseUpdateRecord(TypedDict):
    applied: bool
    skip_reason: BfgsSkipReason | None
    curvature: float
    curvature_threshold: float
    first_term: FloatArray | None
    second_term: FloatArray | None
    third_term: FloatArray | None

class StationarityOptions(TypedDict, total=False):
    verify: bool
    tolerance: float | None
    active_set_tolerance: float | None
    radius: float
    simplex_options: SimplexOptions
```

Total budgets count actual objective and nonlinear-constraint design rows.
Rows and callback batches are different counts. A scalar callback adds one batch per row.
A complete numerical stencil batch preflights all required rows separately for each physical channel.
Each real endpoint admits its objective first, then its combined constraint callback.
Explicit derivative batches admit all objective probes before all constraint probes.
A later constraint denial retains already invoked objective work and cannot create a complete observation.
Held but unstarted work does not become an invoked count.
Nested merit solvers retain their own row/batch limits; their transformed rows do not add physical callback work.
Their private limit cannot be inferred by dividing remaining physical rows by two.
Population policies can reserve a whole initialization or generation before starting that population work.

`gradient` and `hessian` count completed numerical sweeps.
Optional analytic counters count attempts: `None` means absent; zero means present but unused.
Analytic arithmetic consumes no physical rows unless its provider probes the model.
`solver_status` preserves the numerical stop when required qualification is unavailable or budget-denied.
Completed physical infeasibility changes nominal convergence or optimality to `infeasible` in both status fields.
`feasible=None` means required observation evidence was unavailable.
A denied required endpoint check gives no success or known feasibility.
Accepted witnesses attach values/residuals to an actual observation, including repeated or noisy coordinates.
Coincident coordinates alone do not prove shared observation identity.

## Vectorized objectives and constraints

The functions in the table below accept the keyword `vectorized`, with default `False`.
Other point methods, such as `trust_region` and `nelder_mead`, do not accept it.
Each objective call then receives one 1-D design, and each call is one counted objective batch.
With `vectorized=True`, each call receives one 2-D float64 array with one design per row.
The objective returns a 1-D array with one value per row.
A Pareto objective returns a 2-D array with one objective row per design.
A constraints callback returns a sequence with one `ConstraintResiduals` per row.
A single design, such as a starting point, arrives as an array with one row.

The native solvers then send each complete batch of independent designs in one call.
A batch is one population initialization or generation, one sampling batch, one finite-difference stencil, or one complete coordinate poll.
Constrained methods evaluate the objective rows of a batch before its constraint rows.
The ledger admits the complete batch before the call, and `objective_batches` and `constraint_batches` count calls, not rows.
The designs, the random stream, and the accepted values stay the same for a deterministic model.
The whole batch runs before any value is checked, so a failing or nonfinite row does not prevent the later rows of its batch.
Under a binding budget, an inner merit generation is admitted or denied as a whole, so its row counts can differ from the default.
The gain is fewer Python calls: a generation of `n` designs is one call instead of `n` calls.
A vectorized callable can also evaluate its rows with NumPy or with threads of its own.

| Function | Batched work with `vectorized=True` |
| --- | --- |
| `optimize_population`, `covariance_matrix_adaptation`, `brute_force_sampling` | Initialization, generations, sampling batches |
| `pareto_search` | Initial population and offspring |
| `optimize_population_domain`, `pareto_search_domain` | The same batches, for the objective and the constraints |
| `optimize_gradient`, `limited_memory_bfgs` | Finite-difference gradient and Hessian stencils |
| `pattern_search`, `pattern_search_with_constraints` | Complete polls (`complete_poll=True`) |
| `optimize_constrained` | Derivative stencils, inner differential-evolution generations, and complete inner polls |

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

class ObjectiveBaseTerms(TypedDict):
    raw: FloatArray
    nominal: FloatArray
    lower: FloatArray
    upper: FloatArray
    has_nominal: BoolArray
    has_lower: BoolArray
    has_upper: BoolArray

def objective_base_terms(values: ArrayLike, options: ScalarizationOptions | None=None) -> ObjectiveBaseTerms:
    ...

def select_objective_terms(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    ...

def scalarize(values: ArrayLike, *, options: ScalarizationOptions | None=None, aggregation: Literal['linear', 'quadratic', 'worst-case']='linear', retain_terms: bool=False) -> ScalarizationResult:
    ...

def scalarize_linear(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    ...

def scalarize_quadratic(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    ...

def scalarize_worst_case(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    ...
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

`objective_base_terms` returns an `ObjectiveBaseTerms` record: the four weighted sample-by-response matrices `raw`,
`nominal`, `lower`, and `upper`, and the Boolean masks `has_nominal`, `has_lower`, and `has_upper`, one entry per
response column. A mask is True where the target is defined (not NaN). It depends only on the options, so it also
exists for zero sample rows. An undefined target gives NaN entries in its term matrix; a defined target gives none.
The masks record the declared targets that the selection reads; they do not certify a finite term.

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
    initial_step_relative_factor: float
    bracketing_update_factor: float
    retain_history: bool
    initial_step: float

class BacktrackingOptions(TypedDict, total=False):
    sufficient_decrease_fraction: float
    step_contraction_factor: float
    max_iterations: int
    retain_history: bool
    initial_step: float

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
    accepted_trial: ScalarLineSearchIteration | None
    last_rejected_trial: ScalarLineSearchIteration | None
    accepted_evaluation: ObjectiveEvaluation | None

def golden_section_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, options: GoldenSectionOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    ...

def backtracking_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, directional_derivative: float | None=None, options: BacktrackingOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    ...
```

Start and direction have matching finite nonempty dimensions. Maximum step is finite and nonnegative.
The endpoint must remain finite. Objective returns a finite real scalar.
Supplying the finite starting value avoids one objective call. It must equal the starting objective.
Backtracking accepts an optional finite directional derivative. Omission uses numerical slope work.
Both standalone searches default to absolute initial step one and accept optional point bounds.
Golden-section search assumes local unimodality. It brackets, reduces the interval, and tries guarded quadratic interpolation.
Multimodal and noisy objectives can violate the interval-reduction assumption.
Armijo backtracking shortens steps until its sufficient-decrease inequality passes, including equality.
Its decrease test uses the actual rounded displacement.
Line convergence describes the search policy. It does not establish objective stationarity or global optimality.
Golden-section selection is always observed and must strictly improve the starting scalar.
The retired final-evaluation toggle has no alias.
Standalone searches have no enclosing evaluation budget, so budget_exhausted is false.
Counts include only actual objective calls. Retained starting evidence can reuse the supplied value.
Standalone options omit `kind`; gradient-method nested options retain their existing `kind` field.
With `constraints` (and its `nonfinite_policy` and tolerances) or an `evaluation` record, both standalone searches
search the merit of the native objective evaluator instead of the raw objective: the objective plus the terms of
`evaluation` at the residuals (see "Gradient methods with constraints"; the default record has no term). Each trial
is one evaluator call, so the penalty and barrier policies run for every trial, and `accepted_evaluation` keeps the
`ObjectiveEvaluation` record of the accepted design. A `+inf` trial merit (a barrier at or beyond its boundary) is a
rejected trial; a `+inf` merit at a backtracking slope probe raises `RuntimeError`, because the slope is undefined.
Tolerances without `constraints` raise `ValueError`. Tradeoff: the search keeps one record per trial until it returns.

## Nested local line-search options

The native `gradient.rs::line_options` parser reads the optional `kind` discriminator.
Omitting it selects golden-section search. Armijo selection requires `kind="backtracking_search"`.
Standalone functions reject this discriminator because their function name already selects the policy.
These complete records replace the previous `LocalOptions.line_search` union.
This is a typing correction for existing native behavior. It changes no numerical defaults or runtime parser.

```python
class LocalGoldenSectionOptions(GoldenSectionOptions, total=False):
    kind: Literal['golden-section']

class LocalBacktrackingOptions(BacktrackingOptions):
    kind: Literal['backtracking_search']

class LocalOptions(TypedDict, total=False):
    max_iterations: int
    max_evaluations: int | None
    objective_tolerance: float
    gradient_tolerance: float
    gradient_step: CoordinateControl
    hessian_step: CoordinateControl
    curvature_tolerance: float
    normalize_direction: bool
    line_search: LocalGoldenSectionOptions | LocalBacktrackingOptions
    retain_history: bool
    retain_derivatives: bool
    retain_line_search: bool
    history_stride: int
    history_limit: int | None
    typical_x: CoordinateControl
    objective_relative_tolerance: float
    gradient_relative_points: ArrayLike | None
    hessian_relative_points: ArrayLike | None
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool
    evaluation: EvaluationOptions

class EvaluationOptions(TypedDict, total=False):
    penalty_constant: float
    inequality_penalty: Callable[[FloatArray], ArrayLike] | None
    equality_penalty: Callable[[FloatArray], ArrayLike] | None
    inequality_barrier: Callable[[FloatArray], ArrayLike] | None
    inequality_lagrange: float | ArrayLike
    equality_lagrange: float | ArrayLike
    inequality_merit_weight: float | ArrayLike
    equality_merit_weight: float | ArrayLike
```

## Custom gradient-method line search

`optimize_gradient` gains one keyword, `line_search=None`. Existing controls retain their meaning.

```python
class CustomLineSearchChoice(TypedDict):
    step_size: float
    converged: bool

class CustomLineSearchSelection(CustomLineSearchChoice):
    n_trials: NotRequired[int]
    iterations: NotRequired[list[ScalarLineSearchIteration]]

class CustomLineSearchGenerator(Protocol):

    def send(self, value: float, /) -> FloatArray:
        ...

    def close(self) -> CustomLineSearchChoice | None:
        ...

CustomLineSearch: TypeAlias = Callable[[FloatArray, FloatArray, float], CustomLineSearchChoice | CustomLineSearchGenerator]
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
A false `converged` flag rejects the selected multiplier.
An accepted endpoint can reuse only the last actual matching probe; trace values do not create observations.
Search completion does not certify stationarity.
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

Existing `optimize_constrained` adds method literals `slp`, `sqp`, and `mma`.
Current signatures use point bounds and optional qualified feasibility.
Penalty, barrier, and the sequential methods default to 100 outer iterations, augmented Lagrangian to 50, and
moving asymptotes to 1,000. A supplied `common` record keeps the default of the selected method for each omitted key.
Penalty, barrier, and augmented-Lagrangian methods retain their explicit transformation controls.

```python
OptimizationStatus: TypeAlias = Literal['converged', 'optimal', 'objective_threshold', 'max_iterations', 'max_evaluations', 'infeasible', 'unbounded', 'no_feasible_step', 'no_representable_progress', 'stalled', 'stopped', 'numerical_error', 'evaluations_completed', 'no_finite_candidate', 'final_objective_threshold_failed', 'rejected_design', 'final_feasibility_failed', 'best_feasible_selected', 'max_model_fits', 'max_acquisition_rows']

class InnerDifferentialEvolutionOptions(TypedDict, total=False):
    seed: int
    population: PopulationOptions
    mutation_factor: float
    crossover_probability: float
    crossover: Literal['whole-vector', 'binomial']

class ConstrainedCommonOptions(TypedDict, total=False):
    max_iterations: int
    max_evaluations: int | None
    gradient_step: float
    jacobian_step: float
    stationarity_tolerance: float
    complementarity_tolerance: float
    inner_solver: Literal['differential-evolution', 'quasi-newton', 'limited-memory-bfgs', 'pattern-search'] | None
    inner_options: InnerDifferentialEvolutionOptions | LocalOptions | LimitedMemoryBfgsOptions | PatternSearchOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None
    objective_tolerance: float
    stationarity: StationarityOptions
    objective_relative_tolerance: float
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool
    retain_derivatives: bool
    retain_inner_results: bool

class ConstrainedOptions(TypedDict, total=False):
    common: ConstrainedCommonOptions
    initial_penalty_factor: float
    factor_reduction: float
    initial_penalty: float
    maximum_penalty: float
    penalty_growth: float
    required_progress: float
    duality_gap_tolerance: float
    penalty_function: Callable[[FloatArray], ArrayLike] | None
    barrier_function: Callable[[FloatArray], ArrayLike] | None
    reuse_observations: bool
    equality_penalty_function: Callable[[FloatArray], ArrayLike] | None

class AugmentedLagrangianOptions(TypedDict, total=False):
    common: ConstrainedCommonOptions
    initial_penalty: float
    maximum_penalty: float
    penalty_growth: float
    required_progress: float
    reuse_observations: bool

class SequentialOptions(TypedDict, total=False):
    hessian_step: float
    common: ConstrainedCommonOptions
    move_limit: float
    relative_move_limit: bool
    move_limit_update: float
    minimum_move_limit: float
    initial_penalty_weight: float
    optimality_tolerance: float
    simplex_options: SimplexOptions
    use_bfgs: bool
    curvature_policy: Literal['diagonal-shift', 'strict']
    minimum_subproblem_curvature: float
    normalize_direction: bool
    initial_inequality_multipliers: ArrayLike | None
    initial_equality_multipliers: ArrayLike | None
    quadratic_program_options: ActiveSetOptions
    line_search_options: LocalGoldenSectionOptions | LocalBacktrackingOptions
    hessian_relative_points: ArrayLike | None

class MovingAsymptotesOptions(TypedDict, total=False):
    common: ConstrainedCommonOptions
    initial_asymptote_fraction: float
    asymptote_update: float
    asymptote_relaxation_exponent: float
    move_limit_fraction: float
    asymptote_distance_bounds: tuple[float, float]
    raa0: float
    artificial_linear_cost: float
    artificial_quadratic_cost: float
    subproblem_tolerance: float
    subproblem_max_iterations: int

class FeasibleStartOptions(TypedDict, total=False):
    inner_solver: Literal['differential-evolution', 'quasi-newton', 'limited-memory-bfgs', 'pattern-search'] | None
    inner_options: LimitedMemoryBfgsOptions | PatternSearchOptions
    random_restarts: int
    random_seed: int
    max_evaluations: int | None
    strict_margin: float
    retain_history: bool
    equality_residual_weight: float

class CustomInnerResult(TypedDict):
    method: Literal['custom']
    point: FloatArray
    status: OptimizationStatus
    n_iterations: int | None
    message: str

class FeasibleStartResult(TypedDict):
    point: FloatArray
    constraints: ConstraintResiduals | None
    success: bool
    feasible: bool | None
    final_checked: bool
    status: OptimizationStatus
    solver_status: OptimizationStatus
    counts: EvaluationCounts
    elapsed_seconds: float
    inner_results: list[ConstrainedInnerResult]
    constraint_violation: float | None

class ConstrainedOptimizationResult(TypedDict):
    point: FloatArray
    objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    success: bool
    feasible: bool | None
    final_checked: bool
    converged: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    rejected_evaluations: int
    finite_view_clips: int
    stationarity: float | None
    complementarity: float | None
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    elapsed_seconds: float
    history: list[ConstrainedIteration]
    solver_status: OptimizationStatus
    observation_witness: ObservationWitness | None
    initial_objective_value: float | None
    stationarity_threshold: float | None
    curvature_modification_count: int
    maximum_curvature_shift: float
    subproblem_failure: ProgramResult | None
    mma_subproblem_failure: MmaSubproblemResult | None
    budget_exhausted: bool
    constraint_violation: float | None
    stationarity_evidence: StationarityEvidence | None

def nonlinear_constraint_violation(residuals: ConstraintResiduals, *, equality_residual_weight: float=1.0) -> float:
    ...

def verify_constrained_stationarity(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: StationarityOptions | None=None, scale: float=1.0, objective_value: float | None=None, constraint_values: ConstraintResiduals | None=None, inequality_multipliers: ArrayLike | None=None, gradient_step: float=6.055454452393339e-06, jacobian_step: float=6.055454452393339e-06, use_relative_step_size: bool=True, typical_x: CoordinateControl=1.0, evaluation_batch_size: int | None=None, gradient: ScalarDerivativeProvider | None=None, jacobian: ConstraintJacobianProvider | None=None) -> StationarityEvidence:
    ...

def find_feasible_start(constraints: Callable[[FloatArray], ConstraintResiduals], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: FeasibleStartOptions | None=None, callbacks: ConstrainedCallbacks | None=None) -> FeasibleStartResult:
    ...
```

Sequential linear programming solves elastic affine merit models and accepts by actual/predicted reduction ratios.
Defaults use move fraction 0.5, update factor 0.5, and minimum `1e-6`.
Sequential quadratic programming uses native active-set quadratic solves and diagonal curvature shifts by default.
Optional BFGS uses Powell damping. Diagnostics retain shifts, damping, rejected searches, and failed subproblems.
`line_search_options` selects the SQP merit search with the nested line-search records above.
Omitting `kind` selects golden section, the default. It needs about nine merit samples for an improving full step.
`kind="backtracking_search"` selects Armijo backtracking with the slope of the L1 merit model, which costs no model call.
An improving full step then costs one merit sample.
Tradeoff: Armijo accepts a sufficient decrease, not the interval minimum, so steps, iteration counts, and a status near a tolerance can change.
Final feasible-direction linear programs check local first-order evidence independently.
`verify_constrained_stationarity` runs the same check for one design. It computes the objective gradient and the
residual Jacobians (the `gradient` and `jacobian` providers, or bound-aware central differences with `gradient_step`,
`jacobian_step`, `use_relative_step_size`, `typical_x`, and the row cap `evaluation_batch_size`, as in
`ConstrainedOptions`), finds the active inequalities and bounds, and solves a linear program for the steepest
first-order descent direction `d` with `||d||_1 <= radius` in the linearized feasible cone. The design is stationary
when the program ends `"optimal"` and `max(0, -g'd) / radius <= tolerance * scale`; the default tolerance is
`max(sqrt(t), 1e-6)` for the smallest residual tolerance `t`. Without `constraints` the check is the projected-gradient
test of the bounds. `objective_value` and `constraint_values` are known stencil base values;
`inequality_multipliers` also activate a row whose multiplier times its largest Jacobian entry exceeds the threshold.
The result is a `StationarityEvidence` record with the derivative counts; no budget applies. Theory: by Farkas' lemma,
`g'd >= 0` on the cone is the Karush-Kuhn-Tucker stationarity condition with nonnegative multipliers. The check is
tolerance-limited first-order evidence at one design and does not prove a local minimum.
`nonlinear_constraint_violation(residuals, *, equality_residual_weight=1.0)` returns `sum(max(c, 0)) + w * sum(h**2)`
of one residual record, the recovery measure of `find_feasible_start`. An inactive `-inf` inequality adds zero, a
rejecting residual gives `inf`, and a NaN residual gives NaN. For `w > 0` it is zero exactly when every residual
holds with zero tolerance; `w = 0` ignores the equalities. A negative or nonfinite weight raises `ValueError`.
Sequential methods do not use `common.inner_solver`; native program controls select their subproblem work.
Moving asymptotes uses Svanberg's 2007 artificial-variable reciprocal model with affine equality terms.
The perturbed optimality-system solver defaults to artificial costs 1,000/one, tolerance `1e-7`, and 200 subproblem iterations.
Fixed coordinates are excluded from reciprocal sums. Diagnostics include `free_coordinates: list[int]`.
Approximation callback counts remain inside `approximation_result`. Physical result counts contain original-model work.
Optional nested subproblem settings preserve the native tighter approximation defaults when fields are omitted.
A partial nested record keeps the default of the record that holds it: an SLP or SQP `simplex_options` record keeps the
sequential tolerances `1e-6`, and a `common.stationarity.simplex_options` record keeps `retain_history=False`.
Omitting `common.inner_solver` follows DesignOptPy: penalty and barrier use differential evolution, and augmented Lagrangian uses quasi-Newton.
Differential evolution needs finite bounds and draws from a seeded stream. Its `inner_options` hold `seed`, `population`, `mutation_factor`, `crossover_probability`, and `crossover`.
Quasi-Newton uses 300 iterations and objective tolerance `1e-12`. Its `inner_options` use the local gradient controls.
`inner_solver="limited-memory-bfgs"` uses 300 iterations, gradient tolerance `1e-8`, gradient step `1e-6`, and disabled inner history.
`inner_solver="pattern-search"` selects `PatternSearchOptions`. `inner_options` needs a named solver and must match it.
Feasible-start recovery defaults to limited-memory BFGS. Custom inner optimizers use the explicit callback hook.
A caller that omits both tolerance families gets the absolute tolerance `1e-6` on every row that the first counted residual evaluation returns. No uncounted callback runs, so a zero budget makes no call. A population method follows the same rule.
Supplying one family keeps the other family empty.
Inner results retain their own method and transformed-scalar counts. These counts do not add physical rows.
An inner `max_evaluations` limits merit rows independently of the outer physical allowance.
`reuse_observations` (penalty, barrier, and augmented Lagrangian; default `True`) answers the inner start request at the accepted design from its stored observation.
An inner endpoint equal to a stored design also reuses its observation. This saves up to two objective and two residual rows per outer iteration.
The inner merit counts still include the answered request, so inner results do not change.
The reuse assumes a deterministic model. Set it to `False` for a model that can return other values at the same design.
A bound-only SQP solve checks its empty residual callback once at the start. Later residual requests, also the final check, make no call and charge no row.
After a zero SQP or SLP step, the final stationarity check reuses the central derivatives of the last iteration.

Constrained results retain accepted objective and `final_constraints` observation evidence.
An unlimited finalizer queries residuals again for feasibility only. It keeps the accepted scalar and residual witness.
Final feasibility requires both the accepted witness and the fresh verdict to be feasible.
Changed residual values preserve convergence when both verdicts remain feasible. Either infeasible verdict prevents success.
This conservative conjunction extends the target's fresh-only feasibility field for stateful callbacks with disagreeing observations.
It keeps an accepted infeasible witness from publishing feasible=True and keeps result signals consistent.
Completed physical infeasibility changes nominal convergence to `infeasible` in both status fields.
Budget denial preserves the nominal solver stop and prevents success.
An incomplete trial cannot replace the accepted endpoint.
Unavailable internal physical derivative evidence gives `numerical_error` at that endpoint. Callback exceptions retain their identity.

Feasible-start recovery evaluates only residuals. Its `counts.objective` remains zero.
Strict positive margins seek inequality interiors. Recovery failure does not prove infeasibility.
The independent final residual call can reject a previously observed feasible start.
Recovery reserves that final residual row before inner work.
An inner merit limit ends one start and permits later restarts while physical capacity remains.
A completed recovery-satisfying probe stops further restarts, including after a custom inner own-limit error.
Only physical denial exhausts the shared physical allowance.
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
    boundary_repair: Literal['mirrored', 'clipped']
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    retain_populations: bool
    history: PopulationHistoryOptions
    evaluation_budget: EvaluationBudget | None

class BruteForceOptions(TypedDict, total=False):
    max_evaluations: int
    batch_size: int | None
    objective_threshold: float | None
    initial_designs: ArrayLike | None
    sampling: Literal['uniform', 'latin-hypercube']
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    retain_populations: bool
    history: PopulationHistoryOptions
    evaluation_budget: EvaluationBudget | None
    lazy_sampling: bool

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
    sampling: Literal['uniform', 'latin-hypercube']
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    retain_populations: bool
    history: PopulationHistoryOptions
    evaluation_budget: EvaluationBudget | None
    hypervolume_target: HypervolumeTarget | None
    hypervolume_options: HypervolumeOptions

class HypervolumeTarget(TypedDict):
    reference_point: ArrayLike
    target: float

class HypervolumeOptions(TypedDict, total=False):
    remove_dominated_rows: bool
    remove_contained_section_rows: bool
    dimension_sweep: bool
    workers: int

class HypervolumeTargetRecord(TypedDict):
    reference_point: FloatArray
    target: float

class MultiobjectivePopulation(TypedDict):
    points: FloatArray
    objectives: list[FloatArray | None]

class ParetoIteration(TypedDict):
    iteration: int
    evaluations: int
    invalid_evaluations: int
    front_change: float
    stall_iterations: int
    hypervolume: float | None
    pareto_designs: FloatArray | None
    pareto_objectives: FloatArray | None
    population: MultiobjectivePopulation | None
    offspring: MultiobjectivePopulation | None
    selection_ranks: list[int] | None
    selection_crowding: list[float] | None
    elapsed_seconds: float

class ParetoResult(TypedDict):
    method: Literal['pareto-search']
    seed: int
    random_algorithm: str
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    objective_count: int | None
    status: OptimizationStatus
    solver_status: PopulationStop
    success: bool
    feasible: bool | None
    n_iterations: int
    evaluations: int
    invalid_evaluations: int
    elapsed_seconds: float
    initial_population: MultiobjectivePopulation | None
    final_population: MultiobjectivePopulation | None
    history: list[ParetoIteration]
    qualification_available: bool
    counts: EvaluationCounts
    planned_initial_population: FloatArray | None
    final_hypervolume: float | None
    hypervolume_target: HypervolumeTargetRecord | None
    initial_rng_state: ChaChaGeneratorState | None

def covariance_matrix_adaptation(objective: Callable[[FloatArray], float] | VectorizedObjective, initial_mean: ArrayLike, bounds: DesignBox, *, seed: int=0, options: CovarianceMatrixAdaptationOptions | None=None, progress: Callable[[PopulationIteration], bool] | None=None, vectorized: bool=False) -> PopulationResult:
    ...

def brute_force_sampling(objective: Callable[[FloatArray], float] | VectorizedObjective, bounds: DesignBox, *, points: ArrayLike | None=None, seed: int=0, options: BruteForceOptions | None=None, progress: Callable[[PopulationIteration], bool] | None=None, vectorized: bool=False) -> PopulationResult:
    ...

def pareto_search(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, seed: int=0, options: ParetoSearchOptions | None=None, progress: Callable[[ParetoIteration], bool] | None=None, vectorized: bool=False) -> ParetoResult:
    ...

def nondominated_mask(objectives: ArrayLike, tolerance: float=0.0) -> BoolArray:
    ...
```

CMA uses a finite feasible initial mean, positive logarithmic recombination weights, and native Gaussian offspring.
Only free coordinates enter its normalized covariance model. Fixed coordinates remain unchanged.
Mirroring preserves the default repair policy. Clipping can accumulate offspring at a face.
Small sampling scale and offspring spread certify distribution contraction only.
CMA diagnostics already use the existing `CovarianceMatrixAdaptationDetails` contract.
Its result method literal is `covariance-matrix-adaptation`.
Direct sampling reports `sampling`. Explicit rows stay subject to the hard evaluation cap.
Sample exhaustion is unsuccessful completion. A finite threshold hit can report success without an optimality claim.
Pareto callbacks return at least two minimized objective values with fixed width.
Native nondominance ranks and crowding distances select survivors.
Archive tolerance and archive change use raw objective units. Archive stall does not prove a complete front.
An archive stall is the convergence test of the search. It reports `status` `converged` and `success` true for a nonempty feasible archive. `solver_status` stays `archive_stall`.
The stall proves neither a complete front nor Pareto stationarity.
`hypervolume_target` (default `None`) stops the search when the archive hypervolume up to `reference_point` reaches `target`.
That stop reports `objective_threshold` and success. `pareto_search_domain` keeps it only when the checked archive still reaches the target,
and otherwise reports `final_objective_threshold_failed`. Records hold `hypervolume`, and results hold `final_hypervolume`.
The first evaluated objective vector fixes the objective count. A `reference_point` of another width then raises an input error at once, also when the checked archive stays empty.
`hypervolume_options` controls the target measure. All Booleans default to `False`, and `workers` defaults to one, which keeps the exact slicing on one thread.
`workers` above one computes the top-level slices of four or more objectives on threads; the value does not change.
`remove_dominated_rows` drops contained rows before the slicing, and `remove_contained_section_rows` drops them from every cross-section.
`dimension_sweep` measures every three-objective cross-section by a dimension sweep in `O(n log n)`.
These three options keep the exact measure, but the sums have other terms, so the last bits can differ and a value at the target boundary can change the stop.
A removed row cannot make the measure unavailable. With the sweep, a positive added or removed area term below the normal range makes it unavailable.
Rejected vector observations remain None. Unknown objective width remains None when no callback ran.
All methods preserve original callback failures and native counts.
Seeds record ChaCha8Rng provenance and do not reproduce NumPy random streams.

## Population physical domains and callback operators

Registration: declare `mod population_domain;` and call `population_domain::register(module)?`.
These APIs retain physical residual evidence and integer projection choices.
They preserve all five native scalar methods and native constrained Pareto search.

```python
ScalarDomainMethod: TypeAlias = Literal['differential-evolution', 'particle-swarm', 'genetic-algorithm', 'covariance-matrix-adaptation', 'sampling']

DomainPopulationOptions: TypeAlias = DifferentialEvolutionOptions | ParticleSwarmOptions | GeneticAlgorithmOptions | CovarianceMatrixAdaptationOptions | BruteForceOptions

ConstraintSelection: TypeAlias = Literal['feasible-first', 'scalar-merit']

class PopulationFeasibilityOptions(TypedDict, total=False):
    max_constraint_evaluations: int
    integer_projection: Literal['ties-to-even', 'ties-away-from-zero']
    infeasible_spread: Literal['continue-search', 'stop-with-evidence']
    infeasible_objective: Literal['evaluate', 'skip']
    reuse_equal_designs: bool
    constraint_selection: ConstraintSelection
    evaluation: EvaluationOptions
    retain_evaluations: bool

class DirectSamplingOptions(TypedDict, total=False):
    outside_points: Literal['reject', 'sweep']

class ParetoViolationTies(TypedDict, total=False):
    kind: Literal['exact', 'relative']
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

class FeasiblePopulationCandidate(PhysicalCandidateEvidence):
    objective_value: float | None
    merit: float | None
    objective_skipped: bool
    evaluation: ObjectiveEvaluation | None

class FeasibleParetoCandidate(PhysicalCandidateEvidence):
    objectives: FloatArray | None
    objective_skipped: bool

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
    best_merit: FeasiblePopulationCandidate | None
    evaluation: ObjectiveEvaluation | None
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
    feasible: bool | None
    success: bool
    status: OptimizationStatus
    counts: EvaluationCounts
    invalid_objectives: int
    reused_evaluations: int
    n_iterations: int
    bounds: DesignBox
    integer_variables: list[int]
    constraint_tolerances: ConstraintToleranceEvidence | None
    integer_projection: Literal['ties-to-even', 'ties-away-from-zero']
    elapsed_seconds: float
    qualification_available: bool
    planned_initial_population: FloatArray | None

class FeasiblePopulationResult(PopulationDomainEvidence):
    point: FloatArray | None
    objective_value: float | None
    best_feasible: FeasiblePopulationCandidate | None
    best_violation: FeasiblePopulationCandidate | None
    best_infeasible: FeasiblePopulationCandidate | None
    best_objective: FeasiblePopulationCandidate | None
    best_merit: FeasiblePopulationCandidate | None
    constraint_violation: float | None
    final_evaluation: ObjectiveEvaluation | None
    initial_rng_state: ChaChaGeneratorState | None
    population_spread_satisfied: bool
    all_physical_feasible: bool
    outside_points: Literal['reject', 'sweep']
    initial_population: list[FeasiblePopulationCandidate] | None
    final_population: list[FeasiblePopulationCandidate] | None
    history: list[FeasiblePopulationIteration]
    solver_status: FeasiblePopulationStop

class FeasibleParetoIteration(TypedDict):
    iteration: int
    counts: EvaluationCounts
    invalid_objectives: int
    front_change: float
    stall_iterations: int
    hypervolume: float | None
    archive: list[FeasibleParetoCandidate] | None
    population: list[FeasibleParetoCandidate] | None
    offspring: list[FeasibleParetoCandidate] | None
    selection_ranks: list[int] | None
    selection_crowding: list[float] | None
    elapsed_seconds: float

class FeasibleParetoResult(PopulationDomainEvidence):
    archive: list[FeasibleParetoCandidate]
    observed_archive: list[FeasibleParetoCandidate]
    archive_verification_complete: bool
    verification_rejections: list[FeasibleParetoCandidate]
    solver_status: FeasiblePopulationStop
    objective_count: int | None
    best_violation: FeasibleParetoCandidate | None
    best_infeasible: FeasibleParetoCandidate | None
    violation_ties: ParetoViolationTies
    initial_population: list[FeasibleParetoCandidate] | None
    final_population: list[FeasibleParetoCandidate] | None
    history: list[FeasibleParetoIteration]
    final_hypervolume: float | None
    hypervolume_target: HypervolumeTargetRecord | None
    constraint_violation: float | None
    initial_rng_state: ChaChaGeneratorState | None

def optimize_population_domain(method: ScalarDomainMethod, objective: Callable[[FloatArray], float] | VectorizedObjective, bounds: DesignBox, *, initial: ArrayLike | None=None, initial_mean: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: DomainPopulationOptions | None=None, feasibility: PopulationFeasibilityOptions | None=None, sampling: PopulationSampler | None=None, convergence: Callable[[PopulationConvergenceState], bool] | PopulationConvergenceCallback[ConvergenceOptionT] | None=None, convergence_options: dict[str, ConvergenceOptionT] | None=None, velocity_sampling: PopulationVelocitySampler[VelocityOptionT] | None=None, velocity_sampling_options: dict[str, VelocityOptionT] | None=None, operators: GeneticOperators | None=None, direct: DirectSamplingOptions | None=None, progress: Callable[[FeasiblePopulationIteration], bool] | None=None, vectorized: bool=False) -> FeasiblePopulationResult:
    ...

def pareto_search_domain(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: ParetoSearchOptions | None=None, feasibility: PopulationFeasibilityOptions | None=None, violation_ties: ParetoViolationTies | None=None, sampling: PopulationSampler | None=None, progress: Callable[[FeasibleParetoIteration], bool] | None=None, vectorized: bool=False) -> FeasibleParetoResult:
    ...
```

`PopulationDetails` is the existing union of native algorithm detail TypedDict classes.
The coordinator may use its existing union name if that differs.

Constraint selection. `PopulationFeasibilityOptions.constraint_selection` decides how constraints enter the comparison
of two designs. `"feasible-first"` (the default) ranks by the pair (largest tolerance-adjusted excess, original
objective), known as Deb's rules, and a convergence test stops only a physically feasible population unless
`infeasible_spread` is `"stop-with-evidence"`. `"scalar-merit"` ranks by the candidate `merit` only, the original
objective plus the terms of the `evaluation` record (an `EvaluationOptions`, see "Gradient methods with constraints"),
and no feasibility gate applies. The residuals still qualify the returned design in both modes, so `feasible` and
`success` stay truthful. Differential evolution, particle swarm, the genetic algorithm, and CMA-ES support both modes.
Direct sampling and Pareto search rank feasible first only and reject `"scalar-merit"`, merit terms, and
`retain_evaluations=True`. `"feasible-first"` rejects a merit term, because its ranking would not read it, and
`"scalar-merit"` requires `infeasible_objective="evaluate"`. An unknown value raises
`ValueError("constraint_selection must be feasible-first or scalar-merit")`.
Theory: feasible-first ranking needs no weight that converts constraint units into objective units; scalar-merit
ranking is the comparison in which penalties, barriers, multipliers, and weights take effect. With
`objective_threshold`, the target has the units of the ranked scalar (the merit under `"scalar-merit"`).

Candidates report `merit` (None without an objective, `+inf` for a rejecting residual), and records and results report
`best_merit`, the lowest-merit observation. With `retain_evaluations=True` each evaluated candidate keeps its
`evaluation` decomposition (an `ObjectiveEvaluation`), each generation record keeps the `evaluation` of its incumbent,
the result keeps `final_evaluation`, and the differential-evolution details keep `trial_evaluations`. It changes no
callback count, draw, design, or status; the cost is policy work and memory per evaluated row.
Domain results report `constraint_violation`, the largest raw excess (tolerance zero) of the returned design.
Population, domain, and Pareto results report `initial_rng_state`, the `ChaChaGeneratorState` copy of the generator
before the first draw (None for direct sampling of explicit points, which draws nothing).
Differential-evolution details add `base_vectors`, `difference_vectors` (before the mutation factor and clipping), and
`recombination_factors` (the crossover draws; NaN at the forced coordinate). Genetic details add `crossover_factors`
(one draw per parent pair) and `mutation_factors` (one draw per member). Pareto records add `offspring` when the
populations are retained. Recording adds no draw, so seeded runs do not change.
Every candidate contains original residuals. Numeric arrays are owned copies.
Physical feasibility uses supplied per-residual tolerances after native integer projection.
One total callback-row budget covers objective and residual work. An additional population residual cap remains explicit.
Best feasible, best violation, best infeasible, and best objective are distinct observed candidates.
Scaled violation evidence preserves norm comparisons when a norm product overflows.
An invalid objective remains None under rejection policy. It does not erase physical residual evidence.
Zero work retains absent candidates as None.
Convergence callbacks receive a copied current/previous state and cannot modify native solver state.
Under `"feasible-first"`, a True return stops the run only through the feasibility gate of the default tests:
every current design is physically feasible, or `infeasible_spread` is `"stop-with-evidence"` (an unsuccessful stop).
Native scalar convergence utilities remain inside the native workflow; no Python comparison replaces them.

Each candidate is one dictionary, so a reader can inspect one design with all its evidence.
`stack_population_candidates(candidates)` copies a nonempty list of candidate dictionaries of one kind into stacked
arrays, one row or entry per candidate in list order. This layout is called the stacked form, or structure of arrays.
NumPy can then compute a feasible-row mask or a mean violation over the whole population in one call.
The helper is pure Python and changes no native record. The dictionary form stays the form of every record and callback.
`points` has shape (n, d), and the residual families `inequality` and `equality` have shapes (n, p) and (n, q).
Scalar candidates give `objective_values` (n,); vector candidates give `objectives` (n, m).
An unavailable objective becomes NaN (a NaN row for vectors). `objective_available` is the reliable signal.
`objective_skipped` copies the flag of each candidate. It tells a skipped objective (True, no objective call)
from an evaluated objective that was rejected (False with `objective_available` False).
The width m is the length of the first available vector, or zero when no vector is available.
An empty list, mixed kinds, or candidates with different point, residual, or objective lengths raise `ValueError`.

```python
class StackedCandidateEvidence(TypedDict):
    points: FloatArray
    objective_available: BoolArray
    objective_skipped: BoolArray
    inequality: FloatArray
    equality: FloatArray
    domain_feasible: BoolArray
    physically_feasible: BoolArray
    raw_violation: FloatArray
    violation: FloatArray

class StackedPopulationCandidates(StackedCandidateEvidence):
    objective_values: FloatArray

class StackedParetoCandidates(StackedCandidateEvidence):
    objectives: FloatArray

@overload
def stack_population_candidates(candidates: Sequence[FeasiblePopulationCandidate]) -> StackedPopulationCandidates: ...
@overload
def stack_population_candidates(candidates: Sequence[FeasibleParetoCandidate]) -> StackedParetoCandidates: ...
```

For example, `stacked = stack_population_candidates(state["population"])` inside a convergence callback gives
`stacked["points"][stacked["physically_feasible"]]`, the physically feasible designs of the generation.

Sampling callbacks receive copied lower and upper bounds, missing row count, and a seed drawn from the native random generator.
The callback can construct its own generator from that seed. It cannot retain a borrowed native generator.
This seed handoff consumes one native u64 draw per callback invocation.
Genetic selection, crossover, and mutation use the same seed handoff.
Genetic fitness receives aligned optional objective scalars and returns finite nonnegative weights.
Selection returns zero-based parent pairs. Native code validates pair ranges and distinct parents.
Crossover returns two finite matrices matching the paired parent shape.
Mutation returns a finite matrix matching selected rows. Empty selections invoke no mutation callback.
Native code validates every output before model work.
CMA rejects initialization sampling callbacks because it uses its Gaussian distribution.
Direct sampling rejects population convergence callbacks because threshold/exhaustion controls its stopping.
Pareto uses archive stall and exposes custom initialization sampling only.

CMA requires `initial_mean` and rejects initial population rows.
Other methods reject `initial_mean`. Only genetic methods accept `operators`.
Only direct sampling accepts `direct` controls.
Direct `initial` rows represent the explicit sample set. Otherwise `options.initial_designs` run first, and native sampling fills the rest of the same budget.
The `invalid_objective` default is `error` in every method, also in the genetic algorithm.
`nonfinite_policy` applies to constraint residuals. Its default `error` stops at a raw nonfinite residual, and `reject` selects explicit rejection.
Each constrained method selects a feasible design first. A feasible design beats an infeasible one, feasible pairs compare the objective, and infeasible pairs compare the largest tolerance-adjusted excess, then the objective.
Objective agreement cannot stop a population with infeasible members. Tradeoff: a run can use more evaluations than a scalar search.
`feasibility["infeasible_objective"]` (default `evaluate`) calls the objective first and the constraints second at every design.
`skip` calls the constraints first and calls the objective only when every residual meets its tolerance.
A skipped design has `objective_value=None` (or `objectives=None`) and `objective_skipped=True`.
Tradeoff: `skip` saves the objective calls of infeasible designs, but exact violation ties lose their objective tie-break, and the objective spread test sees fewer values.
The genetic algorithm and covariance adaptation reject `skip`, because they select among finite objectives.
The scalar `optimize_population("genetic-algorithm", ...)` accepts `options["reuse_equal_designs"]` (default `False`).
It then reuses the observation of every design evaluated earlier in the run, and of an equal earlier sibling, without an objective call.
`evaluation_is_reused` marks those rows. The domain form reads `feasibility["reuse_equal_designs"]` and rejects the scalar key.
`feasibility["reuse_equal_designs"]` (default `False`) stores every evaluated candidate by its exact projected design.
A later equal design then reuses the stored candidate without a callback or a reserved row. `reused_evaluations` counts these designs.
The reuse helps integer and coarse mixed domains, where projected designs repeat. It assumes a deterministic model.
Tradeoff: a budget-limited run can continue further, so its result can differ; memory grows with the number of distinct designs.
`status` has the names of DesignOptPy, such as `converged` and `evaluations_completed`. `solver_status` keeps the test that stopped the run, such as `population_spread` or `samples_exhausted`.
Sweep permits continuous explicit rows outside the original box and retains `domain_feasible=False` evidence.
Explicit domain sweeps preserve raw supplied rows, including noninteger rows.
Off-domain rows cannot establish feasible threshold success. Ordinary population candidates retain integer projection.
Pareto returns both observed and independently verified archives.
Final residual verification can reject observed rows or be denied by the total row budget.
Denied verification preserves observed archives with unavailable feasibility and no success.
`solver_status` retains the loop stop. There is no `search_status` alias.
Violation tie tolerances affect infeasible ranks and never change physical feasibility tolerances.

## Coefficient recovery and callback programs

Registration: declare `mod programming_callbacks;` and call `programming_callbacks::register(module)?`.
Callbacks return `FunctionEvaluation` with stable sample-major output groups.
All callback input arrays and model getter arrays are owned copies.

```python
class FunctionEvaluation:

    def __new__(cls, values: list[ArrayLike], *, metadata: dict[str, str] | None=None) -> FunctionEvaluation:
        ...

    @staticmethod
    def single(values: ArrayLike) -> FunctionEvaluation:
        ...

    @property
    def values(self) -> list[FloatArray]:
        ...

    @property
    def metadata(self) -> dict[str, str]:
        ...

class AffineCoefficients:

    def __new__(cls, linear: ArrayLike, constant: ArrayLike) -> AffineCoefficients:
        ...

    @property
    def linear(self) -> FloatArray:
        ...

    @property
    def constant(self) -> FloatArray:
        ...

    def evaluate(self, points: ArrayLike) -> FloatArray:
        ...

class QuadraticCoefficients:

    def __new__(cls, quadratic: ArrayLike, linear: ArrayLike, constant: ArrayLike) -> QuadraticCoefficients:
        ...

    @property
    def quadratic(self) -> FloatArray:
        ...

    @property
    def linear(self) -> FloatArray:
        ...

    @property
    def constant(self) -> FloatArray:
        ...

    def evaluate(self, points: ArrayLike) -> FloatArray:
        ...

class ProgramBoundsInput(TypedDict):
    lower: ArrayLike
    upper: ArrayLike

class CoefficientProbeOptions(TypedDict, total=False):
    bounds: ProgramBoundsInput | None
    center: ArrayLike | None
    scale: ArrayLike | None
    batch_size: int
    retain_probes: bool
    max_evaluations: int | None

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
    unresolved_outputs: list[list[int]]
    bounds: ProgramBoundsRecord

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
    final_qualification: CallbackProgramQualification | None
    objective_counts: CoefficientEvaluationCounts
    constraint_counts: CoefficientEvaluationCounts

class QuadraticCallbackProgramResult(TypedDict):
    recovery: QuadraticProgramRecovery
    solver_result: ProgramResult | None
    elapsed_seconds: float
    final_qualification: CallbackProgramQualification | None
    objective_counts: CoefficientEvaluationCounts
    constraint_counts: CoefficientEvaluationCounts

CoefficientFunction: TypeAlias = 'Callable[[FloatArray], FunctionEvaluation]'

def extract_affine_coefficients(function: CoefficientFunction | None, dimension: int, *, options: CoefficientProbeOptions | None=None) -> AffineCoefficientRecovery:
    ...

def extract_quadratic_coefficients(function: CoefficientFunction | None, dimension: int, *, options: CoefficientProbeOptions | None=None) -> QuadraticCoefficientRecovery:
    ...

def validate_affine_coefficients(function: CoefficientFunction, models: list[AffineCoefficients], *, options: CoefficientProbeOptions | None=None, tolerance: float=1e-08) -> CoefficientValidationEvidence:
    ...

def validate_quadratic_coefficients(function: CoefficientFunction, models: list[QuadraticCoefficients], *, options: CoefficientProbeOptions | None=None, tolerance: float=1e-08) -> CoefficientValidationEvidence:
    ...

def recover_linear_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None) -> LinearProgramRecovery:
    ...

def recover_quadratic_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None) -> QuadraticProgramRecovery:
    ...

def solve_linear_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None, solver_options: SimplexOptions | None=None) -> LinearCallbackProgramResult:
    ...

def solve_quadratic_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None, solver_options: ActiveSetOptions | None=None) -> QuadraticCallbackProgramResult:
    ...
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
Validation defaults to four independent designs and compares normalized levels and changes.
Nominal probe rounding checks occur before callbacks. Unresolved outputs become finite constants with explicit evidence and warnings.
Sampled agreement does not prove polynomial identity over an unsampled domain.
Validation defaults on for callback program workflows. Disabling it solves the recovered interpolant explicitly.
Failed validation keeps its diagnostics and returns `solver_result=None`.
Native solver certificates apply to the recovered coefficient model.
Recovery and validation callback work remain separate from native simplex/active-set iterations.
Simplex defaults to Dantzig pivots; Bland remains explicit.
`ActiveSetOptions.tangent_basis` defaults to `'gram-schmidt'`, which projects each coordinate axis against the working rows.
`'householder'` takes the tangent basis and the multipliers from one Householder QR of the working rows.
It costs about `4 n^2 k` instead of about `4 n^3` operations per active-set iteration for `n` coordinates and `k` working rows.
Tradeoff: another orthonormal basis changes steps and multipliers by rounding, so the history, the iteration count,
and the status of a near-degenerate model can differ.
QP feasibility preparation defaults to 100 iterations and retains its scaled displacement program/result.
Its certificates apply to displacement coordinates. Final callback residual checks retain separate counts.

## Residual, trust-region, and simplex workflows

Registration: declare `mod local_methods;` and call `local_methods::register(module)?`.
These wrappers preserve each native algorithm's distinct result signals and defaults.

```python
class LeastSquaresOptions(TypedDict, total=False):
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    step_tolerance: float
    jacobian_step: float
    rank_tolerance: float | None
    retain_history: bool
    retain_derivatives: bool
    history_stride: int
    history_limit: int | None
    jacobian_relative_points: ArrayLike | None
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool

class GaussNewtonOptions(TypedDict, total=False):
    common: LeastSquaresOptions
    max_backtracks: int
    sufficient_decrease_fraction: float
    step_contraction_factor: float

class LevenbergMarquardtOptions(TypedDict, total=False):
    common: LeastSquaresOptions
    initial_damping: float
    minimum_damping: float
    maximum_damping: float
    damping_increase: float
    damping_decrease: float
    acceptance_threshold: float

class TrustRegionOptions(TypedDict, total=False):
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    gradient_step: CoordinateControl
    hessian_step: CoordinateControl
    initial_radius: float
    maximum_radius: float
    minimum_radius: float
    acceptance_threshold: float
    cg_tolerance: float
    retain_history: bool
    retain_derivatives: bool
    history_stride: int
    history_limit: int | None
    typical_x: CoordinateControl
    gradient_relative_points: ArrayLike | None
    hessian_relative_points: ArrayLike | None
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool
    evaluation: EvaluationOptions

class NelderMeadOptions(TypedDict, total=False):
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
    retain_evaluations: bool

class LeastSquaresTrial(TypedDict):
    point: FloatArray
    objective_value: float
    step_size: float

class LeastSquaresIteration(TypedDict):
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    residuals: FloatArray
    jacobian: FloatArray | None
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
    descent_fallback: bool
    jacobian_record: StencilDerivativeResult | None

class LeastSquaresResult(TypedDict):
    method: Literal['gauss-newton', 'levenberg-marquardt']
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
    solver_status: OptimizationStatus
    feasible: bool | None
    final_damping: float | None

class TrustRegionIteration(TypedDict):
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
    gradient_record: StencilDerivativeResult | None
    hessian_record: StencilDerivativeResult | None

class TrustRegionResult(TypedDict):
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    success: bool
    feasible: bool | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    projected_gradient_norm: float | None
    final_radius: float
    elapsed_seconds: float
    history: list[TrustRegionIteration]
    solver_status: OptimizationStatus
    constraint_violation: float | None

class NelderMeadTrial(TypedDict):
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None

class NelderMeadIteration(TypedDict):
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
    evaluation: ObjectiveEvaluation | None

class NelderMeadResult(TypedDict):
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    success: bool
    feasible: bool | None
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
    solver_status: OptimizationStatus
    final_constraints: ConstraintResiduals | None
    constraint_violation: float | None
    initial_simplex: FloatArray | None
    initial_simplex_objectives: FloatArray | None
    initial_simplex_evaluations: list[ObjectiveEvaluation] | None

def optimize_least_squares(method: Literal['gauss-newton', 'levenberg-marquardt'], residuals: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, options: GaussNewtonOptions | LevenbergMarquardtOptions | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, progress: Callable[[LeastSquaresIteration], bool] | None=None) -> LeastSquaresResult:
    ...

def trust_region(objective: Callable[[FloatArray], float], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: TrustRegionOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian: ScalarDerivativeProvider | None=None, progress: Callable[[TrustRegionIteration], bool] | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> TrustRegionResult:
    ...

def nelder_mead(objective: Callable[[FloatArray], float], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: NelderMeadOptions | None=None, progress: Callable[[NelderMeadIteration], bool] | None=None) -> NelderMeadResult:
    ...
```

Least-squares residual callbacks return a fixed nonempty finite vector.
The optional Jacobian is residual-by-variable. Native central differences apply when it is absent.
Residual objective values equal half the squared Euclidean residual norm.
Counts.objective records actual residual callback rows. Completed numerical Jacobian sweeps and analytic attempts remain separate.
Counts.subproblems records attempted native singular-value residual solves.
Only a small residual gradient `J.T*r` gives success. Small steps alone report stagnation.
A stationary residual objective can retain nonzero residuals or represent a nonminimum stationary point.
Gauss-Newton uses Armijo backtracking. Levenberg-Marquardt adapts damping from model agreement.
Levenberg-Marquardt acceptance_threshold lies in `[0, 0.25)`.
Zero residual budget retains final_residuals, objective values, gradient norm, and rank as unavailable.
`retain_derivatives` (default `True`) keeps the residual Jacobian in each history record. With `False`, record `jacobian` is `None`.
The history then holds no `m x n` matrix per record. The path, the counts, and the status do not change.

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
Accepted vertices retain original nonlinear residual witnesses.
Geometric convergence can yield public infeasibility while preserving the solver's converged status.
Final witness qualification does not add another callback.
Optional simplex arrays and trials follow their separate native retention controls.
All three workflows preserve Python exception identity and traceback.

## Counted local derivative providers

The existing local methods now accept the same safe scalar-request protocol as constrained derivatives.
No new module registration is needed. Update the three existing function signatures centrally.
The ScalarDerivativeProvider alias is defined in the next section.

```python
def limited_memory_bfgs(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: LimitedMemoryBfgsOptions | None=None, gradient: ScalarDerivativeProvider | None=None, progress: PointProgress | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> PointOptimizationResult:
    ...

def optimize_gradient(method: GradientMethod, objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: LocalOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian: ScalarDerivativeProvider | None=None, convergence: ConvergenceCallback | None=None, progress: GradientProgress | None=None, conjugacy_coefficient: ConjugacyCallback | None=None, line_search: CustomLineSearch | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> GradientOptimizationResult:
    ...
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

### Gradient methods with constraints

`optimize_gradient`, `limited_memory_bfgs`, and `trust_region` take the keywords `constraints`, `nonfinite_policy`
(`"error"` or `"reject"`), `inequality_tolerances`, and `equality_tolerances`, with the meanings of `optimize_constrained`.
With a `constraints` callable each method minimizes a merit instead of the raw objective. The options key `evaluation`
(an `EvaluationOptions` record) defines the merit of one design with inequality residuals `c`, equality residuals
`h`, objective `u`, and penalty constant `r`:

```text
merit = u + sum(inequality_lagrange * c) + sum(inequality_merit_weight * max(c, 0))
          + sum(equality_lagrange * h) + sum(equality_merit_weight * |h|)
          + [r > 0] * (r * sum(B(c)) + (sum(P_i(c)) + sum(P_e(h))) / r)
```

`P_i` (`inequality_penalty`, default `max(c, 0)^2`), `P_e` (`equality_penalty`, default `h^2`), and the barrier `B`
(`inequality_barrier`, used only without an inequality penalty) receive one residual row of shape `(1, m)` and return
the same shape. A multiplier or weight is one value for every residual of its group or one value per residual; the
defaults are zero, and `penalty_constant` defaults to `0`. The default record therefore has no constraint terms: the
merit equals the objective, and the residuals still qualify the returned design. A supplied gradient, Hessian,
conjugacy coefficient, or line search works on the merit.

The result keeps the fields of the plain method. `objective_value`, `initial_objective_value`, and the records report
the merit. `feasible`, `success`, `status`, and `constraint_violation` come from the final qualification: a fresh
constraint query of the returned design, or under `max_evaluations` the agreeing residuals observed with its merit
rows. `max_evaluations` caps objective rows plus constraint rows. A merit minimum outside the constraints reports
`infeasible` in both status fields, without success. A `+inf` trial merit (a barrier at or beyond its boundary) is a
rejected trial. Tolerances or `evaluation` without `constraints` raise `ValueError`, and an unknown `evaluation` key
raises `ValueError("unknown evaluation option: <name>")`.

Theory: a penalty divided by `r` grows as `r` falls, and a barrier multiplied by `r` weakens as `r` falls, so a
sequence of runs with a falling `r` approaches the constrained minimum from outside or from inside. The Lagrange and
merit-weight terms form an augmented Lagrangian when the multipliers estimate the constraint multipliers. The merit
only discourages violation; it never certifies feasibility, so the residuals decide `feasible` and `success`.
DesignOptPy passes the same policy as `LocalOptions.evaluation`.

### Custom convergence rules

```python
class ConvergenceState(TypedDict):
    iteration: int
    point: FloatArray
    starting_point: FloatArray
    objective_value: float
    starting_objective_value: float
    tolerance: float
    constraints: ConstraintResiduals | None

ConvergenceCallback: TypeAlias = Callable[[ConvergenceState], bool]
```

The `convergence` keyword of `optimize_gradient` and the `convergence` field of `ConstrainedCallbacks` take one
callable with one argument, a `ConvergenceState` record of the completed iteration. The record holds the one-based
`iteration`, owned copies of the accepted design after (`point`) and before (`starting_point`) the iteration, the two
objective values, the absolute objective-change `tolerance` of the method (`objective_tolerance`, or the
`convergence_tolerance` hook value of a constrained method), and the residuals at `point` (`constraints`, None for the
unconstrained gradient methods). A True return requests a stop. A gradient method then runs its projected-gradient
test, and a constrained method stops only at a feasible design and then runs its final stationarity check.
The supplied rule replaces the default objective-change rule (`objective_change_within_tolerance`).

Theory: both designs and both objectives make a rule able to test the objective change, the displacement, or single
coordinates, for example `np.max(np.abs(state["point"] - state["starting_point"])) <= 1e-6`. A small change detects
stagnation; it does not prove stationarity, so the native verification of the method keeps the final status
truthful. The arrays are copies, so a rule cannot change the solver state. DesignOptPy passes the same fields in its
`ConvergenceState` record.

## Numerical derivative controls and derivative records

The local gradient methods, limited-memory BFGS, the trust region, least squares, and the constrained methods share
five numerical-derivative controls. Each one changes only a numerical derivative; an analytic or counted provider
ignores it.

- `gradient_relative_points`, `hessian_relative_points` (local methods, trust region, SLP and SQP), and
  `jacobian_relative_points` (least squares, constrained methods): general stencil offsets, at least two distinct
  finite integers for a first derivative and three for a Hessian, such as `[-2, -1, 0, 1, 2]`. `None` (the default)
  keeps the nominal stencil. Tradeoff: more rows per derivative, and the default step suits the three-point stencil,
  so set the step for the stencil.
- `use_relative_step_size` (default `True`): scale each step by `max(|x_i|, typical_x_i)`. `False` uses the step as an
  absolute step at every design; `typical_x` is then unused. An absolute step can round away at large coordinates,
  which raises the representability error.
- `evaluation_batch_size` (default `None`, one batch per sweep): the largest row count of one counted objective batch
  of a derivative sweep. Smaller chunks let a run near its row limit spend the rows that fit and raise the batch counts.
- `retain_derivative_records` (default `False`): keep the finite-difference record of each numerical derivative in the
  iteration records (`gradient_record`, `hessian_record`, `jacobian_record`, `constraint_jacobian_record`). A record
  is a `StencilDerivativeResult`. Counts, iterates, and statuses do not change; a gradient record holds about `2 n` rows.
- `objective_relative_tolerance` (local and constrained methods, default `0.0`): the relative partner of
  `objective_tolerance`. The stop passes when `|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance *
  max(|f_k|, |f_(k-1)|)`; with `objective_tolerance = 0` a positive rescaling of the objective does not change the stop.
  A supplied convergence callback replaces the rule.

Results report `constraint_violation`: the largest raw residual excess (tolerance zero) of the returned design, in
residual units. Positive inequality residuals and absolute equality residuals count; `0.0` meets every constraint
exactly, `+inf` marks a rejected residual, and `None` means that feasibility was not measured.
Least squares reports `final_damping`. Scalar line searches report `accepted_trial`, `last_rejected_trial`, and the merit
record `accepted_evaluation` (an `ObjectiveEvaluation`) when a solver evaluates trials through a merit. Nelder-Mead takes
`retain_evaluations` and then reports one `ObjectiveEvaluation` per trial and iteration and the initial simplex with its
objectives and evaluations. Constrained records report `linearization`, `augmented_lagrangian` (the subproblem start,
the fixed multipliers, and the progress measure), and the SQP `curvature_matrix`; the result reports
`stationarity_evidence`. Penalty and barrier methods take `equality_penalty_function` for the equality term.
`None` for `penalty_function`, `barrier_function`, or `equality_penalty_function` keeps the native formula of that
term, the same as an omitted key. In `optimize_constrained`, the derivative controls above, `retain_derivatives`,
and `retain_inner_results` are keys of the `common` record (`ConstrainedCommonOptions`).
A custom `linear_solver` or `quadratic_solver` reply may include the iteration `tableau` and the
`infeasibility_candidates` of its program result; the retained program results keep them. A reply without them
stays valid and has none.
`SimplexOptions` take `retain_tableau` and `history_limit`, iteration records then hold `tableau`, and program results
list the tested `infeasibility_candidates`. `ActiveSetOptions` take `lagrange_tolerance`. Coefficient probes take
`max_evaluations`, a cap on the callback rows that is checked before the first probe, and the recovery evidence reports
the probe `bounds`.

The shared `population` options of differential evolution, particle swarm, and the genetic algorithm take
`objective_threshold` (default `None`): the run stops when a feasible member has a finite ranked scalar at or below
the target. The stop is a threshold test, not a
convergence certificate; the final check still qualifies the design. `BruteForceOptions(lazy_sampling=True)` draws each
sampling batch only when it is evaluated; the default uniform sampler then gives the rows of one eager draw, and a
threshold or callback stop leaves later rows ungenerated, so the generator stops earlier. `FeasibleStartOptions`
take `equality_residual_weight` (default `1.0`, positive and finite), the weight of the squared equality excess in the
recovery objective; it changes only that preparation objective, not the feasibility test.

## Constrained derivative contexts and policy hooks

Registration: declare `mod constrained_callbacks;` and call `constrained_callbacks::register(module)?`.
Existing `optimize_constrained` and `find_feasible_start` gain keyword `callbacks=None`.
No callback can replace native independent physical verification or hard callback budgets.

```python
ScalarDerivativeProvider: TypeAlias = Callable[[FloatArray], ArrayLike | Generator[FloatArray, float, ArrayLike]]

ConstraintJacobianProvider: TypeAlias = 'Callable[[FloatArray], tuple[ArrayLike, ArrayLike] | Generator[FloatArray, ConstraintResiduals, tuple[ArrayLike, ArrayLike]]]'

class CustomInnerSelection(TypedDict):
    point: ArrayLike
    status: OptimizationStatus
    n_iterations: int | None
    message: str

CountedInnerOptimizer: TypeAlias = 'Callable[[FloatArray, PointBounds, int | None], CustomInnerSelection | Generator[FloatArray, float, CustomInnerSelection]]'

class ConstrainedCallbacks(TypedDict, total=False):
    gradient: ScalarDerivativeProvider | None
    jacobian: ConstraintJacobianProvider | None
    hessian: ScalarDerivativeProvider | None
    hessian_model: Literal['lagrangian', 'objective'] | None
    linear_solver: Callable[[LinearProgram, SimplexOptions], ProgramResult] | None
    quadratic_solver: Callable[[QuadraticProgram, FloatArray, ActiveSetOptions], ProgramResult] | None
    line_search: CustomLineSearch | None
    move_limits: Callable[[FloatArray, float, PointBounds], PointBounds | DesignBox] | None
    convergence: ConvergenceCallback | None
    convergence_tolerance: float | None
    inner_optimizer: CountedInnerOptimizer | None
    penalty_update: Callable[[float, float, int], float] | None
    mma_solver: MmaSubproblemSolver | None

class MmaSubproblem:

    def __new__(cls, initial_point: ArrayLike, positive_coefficients: ArrayLike, negative_coefficients: ArrayLike, constants: ArrayLike, lower_asymptote: ArrayLike, upper_asymptote: ArrayLike, bounds: DesignBox, *, equality_initial_values: ArrayLike | None=None, equality_gradients: ArrayLike | None=None) -> MmaSubproblem:
        ...

    @property
    def initial_point(self) -> FloatArray:
        ...

    @property
    def positive_coefficients(self) -> FloatArray:
        ...

    @property
    def negative_coefficients(self) -> FloatArray:
        ...

    @property
    def constants(self) -> FloatArray:
        ...

    @property
    def lower_asymptote(self) -> FloatArray:
        ...

    @property
    def upper_asymptote(self) -> FloatArray:
        ...

    @property
    def bounds(self) -> DesignBox:
        ...

    @property
    def equality_initial_values(self) -> FloatArray:
        ...

    @property
    def equality_gradients(self) -> FloatArray:
        ...

def optimize_constrained(method: ConstrainedMethod, objective: Callable[[FloatArray], float] | VectorizedObjective, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: ConstrainedOptions | AugmentedLagrangianOptions | SequentialOptions | MovingAsymptotesOptions | None=None, progress: Callable[[ConstrainedIteration], bool] | None=None, callbacks: ConstrainedCallbacks | None=None, vectorized: bool=False) -> ConstrainedOptimizationResult:
    ...

def mma_subproblem(problem: MmaSubproblem, *, options: MmaSubproblemOptions | None=None, solver: MmaSubproblemSolver | None=None) -> MmaSubproblemResult:
    ...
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
Convergence callbacks receive one `ConvergenceState` record: both designs, both original scalars, the actual residuals in `constraints`, the iteration, and the hook tolerance.
Their requested stop cannot certify success when physical first-order checks fail.
The hook tolerance defaults to `common.objective_tolerance`; physical stationarity controls remain independent.
MMA honors a true custom stop at an infeasible completed endpoint and reports `infeasible` in both status fields.
Its default objective-change stop still requires feasibility. SLP and SQP retain feasibility requirements for custom convergence requests.
Penalty continuation can honor an infeasible custom stop, then report `infeasible` after physical qualification.
Barrier stopping also retains its duality-gap test. Augmented Lagrangian reports `stalled` when requested stopping fails physical optimality checks.
Penalty-update callbacks return a positive finite divisor from initial divisor, current divisor, and iteration.

Custom inner optimizers receive an owned start, copied box, and remaining evaluation allowance.
An unlimited allowance remains None. They may return a selection directly or yield counted scalar probes.
Their status and optional iteration count remain explicit. No success flag substitutes for native physical checks.
The native ledger records observed objective/residual work. Unobservable internal provider work remains provider-owned.
Budget failures close suspended generators and remain ordinary native work-limit termination.
Original exceptions from generator creation, send, or result parsing retain identity and traceback.

Custom linear and quadratic solvers receive owned native program objects and exact copied native solver options.
Return the complete `ProgramResult` dictionary, including explicit None fields and retained history.
Keep its actual `initial_point`, optional `preparation_program`, and recursively complete `preparation_result`.
The adapter parses every supplied numerical field through strict scalar or owned-array boundaries.
It retains real native diagnostics instead of reconstructing missing evidence.
Native code independently checks coefficient candidates and multipliers. Stop/work-limit statuses remain unsuccessful.

The standalone MMA model uses positive and negative reciprocal coefficient matrices.
Row zero is its objective. Later rows are inequality residuals. Equalities are affine about the initial point.
Free move bounds lie strictly inside their reciprocal poles. Fixed-coordinate coefficient columns are zero.
Objective-only and all-fixed models are supported by native validation.
Model getters return copies, and model evaluation runs in Rust.
Custom MMA solvers receive owned objective/constraint adapters, a copied start, and point bounds.
They probe finite matching `[x,y]` variables with design coordinates strictly between reciprocal poles.
Probes can cross move bounds and artificial-variable lower bounds.
They return `(variables, success_or_None)`. Native subproblem result fields preserve missing solver evidence.
Returned selections must satisfy all move and artificial-variable bounds. Unknown success remains unavailable.
Rounded pole or move-bound collisions stop the outer method with `no_representable_progress` at the accepted design.
The approximation path independently checks the endpoint before original-model qualification.
Approximation counts remain separate from external original-model counts.

## Constrained pattern search

Registration: declare `mod pattern_constraints;` and call `pattern_constraints::register(module)?`.

```python
class ConstrainedPatternSearchOptions(TypedDict, total=False):
    search: PatternSearchOptions
    skip_ruled_out_constraints: bool

class ConstrainedPollEvaluation(TypedDict):
    point: FloatArray
    objective_value: float
    constraints: ConstraintResiduals | None
    violation: float | None
    feasible: bool | None
    accepted: bool

class ConstrainedPatternSearchIteration(TypedDict):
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
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    initial_constraints: ConstraintResiduals | None
    final_constraints: ConstraintResiduals | None
    violation: float | None
    constraint_violation: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    rejected_evaluations: int
    final_mesh_size: float
    elapsed_seconds: float
    history: list[ConstrainedPatternSearchIteration]

def pattern_search_with_constraints(objective: Callable[[FloatArray], float] | VectorizedObjective, initial_point: ArrayLike, bounds: DesignBox, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]], *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: ConstrainedPatternSearchOptions | None=None, progress: Callable[[ConstrainedPatternSearchIteration], bool] | None=None, vectorized: bool=False) -> ConstrainedPatternSearchResult:
    ...
```

Native coordinate polls compare physical feasibility before objective values.
Among infeasible designs, they reduce the sum of tolerance-adjusted violation excesses first.
One total row cap admits the objective first, then the combined residual callback.
Late residual denial preserves charged objective work and the prior accepted witness.
A zero cap retains absent scalar and residual evidence as None.
Positive infinity rejects a raw scalar or residual. Negative infinity marks an inactive inequality.
NaN and negative-infinity objectives remain callback errors.
Callbacks receive owned point copies. Progress receives copied physical poll records.
All counts come from invoked objective and residual callbacks, independently of history retention.
Geometric convergence requires physical feasibility for success and does not certify stationarity.
Returned final_constraints describe the retained observation. They do not imply a new final callback pair.
`skip_ruled_out_constraints=True` skips the constraint row of a candidate whose objective cannot beat a feasible incumbent.
The default is False. Such a candidate cannot be selected, whatever its residuals are.
Its poll record has `constraints`, `violation`, and `feasible` set to None, and it still counts toward a complete poll.
The selected designs stay the same while no budget binds. Constraint counts fall, so budget stops come later.
`rejected_evaluations` misses residual rejections of skipped candidates, and a constraint error at a skipped candidate is not seen.

## Native optimization utilities

Registration: declare `mod optimization_utilities;` and call `optimization_utilities::register(module)?`.

```python
def finite_difference_gradient_and_hessian(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> tuple[FloatArray, FloatArray]:
    ...

def finite_difference_gradient(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> FloatArray:
    ...

def finite_difference_hessian(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> FloatArray:
    ...

def finite_difference_jacobian(function: Callable[[FloatArray], ArrayLike], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: ArrayLike | None=None) -> FloatArray:
    ...

def projected_gradient_norm(point: ArrayLike, gradient: ArrayLike, bounds: PointBounds | DesignBox) -> float:
    ...

def bfgs_inverse_update(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12) -> tuple[FloatArray, bool]:
    ...

def bfgs_inverse_update_with_record(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12, include_terms: bool=False) -> tuple[FloatArray, BfgsInverseUpdateRecord]:
    ...

def objective_change_within_tolerance(previous_value: float, current_value: float, *, absolute_tolerance: float=1e-06, relative_tolerance: float=0.0) -> bool:
    ...

def damped_bfgs_hessian_update(hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike) -> tuple[FloatArray, BfgsUpdateRecord]:
    ...

def is_negligible_step(step: ArrayLike, reference: ArrayLike) -> tuple[bool, float, FloatArray]:
    ...

def fletcher_reeves_coefficient(current: ArrayLike, previous: ArrayLike) -> float:
    ...
```

Derivative points are finite and dimension-matched. Optional bounds accept outward infinity.
All callbacks receive owned point copies. Scalars reject Boolean and complex coercion.
Three-point native stencils remain bounded and reuse optional center values.
Relative steps and typical scales are positive finite scalars or coordinate vectors.
Steps use `relative_step*max(abs(x), typical_x)`. Three-point nodes must remain distinct and finite.
Complete stencils validate before callback work. Sequential divisions avoid a normal squared-step requirement.
Fixed coordinates contribute zero gradient entries, Hessian rows/columns, and Jacobian columns.
Vector callbacks retain a fixed finite response width, including zero responses.
Jacobian output rows represent responses. Its columns represent design variables.
Smaller steps can reduce truncation error while increasing rounding error and callback noise.
The default gradient/Jacobian relative step is cube-root epsilon. The Hessian default is `1e-4`; typical scales default to one.
The combined gradient/Hessian utility shares unique probes and reuses a supplied center.
These standalone utilities have no enclosing objective budget or optimization certificate.

Projected stationarity zeros only components blocked by active bounds.
Interior components retain full gradient magnitude.
The infinity norm uses an initial reference scale `max(1, initial_projected_norm)`.
Invalid stationarity evidence cannot pass a stopping test.

`damped_bfgs_hessian_update` returns the Powell-damped Hessian and a `BfgsUpdateRecord`.
Damping blends insufficient secant curvature with current model curvature before the rank-two update.
The record retains skip, damping, curvature, and model curvature.
The separate inverse-update utility retains its own finite nonnegative curvature control.
`bfgs_inverse_update_with_record` makes the same decision and returns the same matrix as `bfgs_inverse_update`, bit for
bit, with a `BfgsInverseUpdateRecord`. The record names the first failed check, in this order: `"no-change"` (every
entry of the step or of the gradient change is zero), `"nonfinite"` (the curvature `s^T y` is not finite),
`"curvature"` (`s^T y` is not above `curvature_tolerance * |s| |y|`), and `"nonfinite"` (an intermediate product or
the updated matrix is not finite). `curvature` and `curvature_threshold` hold their computed values in every record.
With `include_terms=True` the record keeps the three terms of `H + second_term - third_term` whenever the update
arithmetic ran; otherwise each term is None, which means unavailable, not zero. The overflow test comes before the
curvature test, because an overflow is an arithmetic failure, not a curvature verdict. Tradeoff: the terms cost three
more `n x n` matrices.
`objective_change_within_tolerance(previous_value, current_value, *, absolute_tolerance=1e-06, relative_tolerance=0.0)`
is the default objective-change stop rule of the local and constrained methods. It returns True when
`|current - previous| <= absolute_tolerance + relative_tolerance * max(|current|, |previous|)`, and False when either
value is NaN or infinite. Two zeros pass. A negative or nonfinite tolerance raises `ValueError`. The relative branch
compares the change and the allowance after division by the larger magnitude, so it cannot overflow to a false stop
near the float64 limit. A small change shows stagnation, not stationarity: the methods follow a True decision with a
stationarity test.
`is_negligible_step` accepts a step and matching-column reference rows.
It returns a Boolean, Euclidean step norm, and one tolerance per coordinate.
Every coordinate must meet ten floating-point spacings of its largest reference magnitude.
Empty reference rows use spacing at zero. Returned diagnostics do not establish optimality.
Fletcher-Reeves uses the squared current-gradient norm divided by the previous squared norm.
It returns zero for a tiny denominator or nonfinite ratio. Exact quadratic line searches motivate its conjugacy property.

Release-note fragment: use bounded coordinate derivative controls, Powell damping, and coordinate-spacing step classification with explicit evidence.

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
def normalized_fitness(objectives: ArrayLike, *, exponent: float=1.0) -> FloatArray:
    ...

def inverse_fitness(objectives: ArrayLike) -> FloatArray:
    ...

def roulette_wheel_selection(fitness: ArrayLike, *, pairs: int | None=None, seed: int=0) -> list[tuple[int, int]]:
    ...

def arithmetic_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    ...

def variable_exchange_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    ...

def heuristic_crossover(one: ArrayLike, two: ArrayLike, fitness_one: ArrayLike, fitness_two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    ...

def uniform_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0) -> FloatArray:
    ...

def boundary_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0) -> FloatArray:
    ...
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
Inverse fitness requires positive finite inputs and computes `min(f)/f` to avoid reciprocal overflow.
It preserves the same relative selection weights.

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

## Solver selection workflow

Registration: declare `mod workflow;` and call `workflow::register(module)?`.

```python
def solve(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, solver: SolverName='sqp', options: SolveOptions | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, evaluation_budget: int | None=None, vectorized: bool=False, log_evaluations: bool=False, log_history_limit: int | None=None, return_best_feasible: bool=False, reuse_history_residuals: bool=True, refinement: SolverName | None=None, refinement_options: SolveOptions | None=None, feasible_start: FeasibleStartOptions | None=None, return_constraint_tolerance: float | None=None, constraint_backoff: float=0.0, backoff_tolerance: float | None=None) -> SolveResult:
    ...
```

`solve` runs the native `workflow::solve`. It selects one native scalar solver by its name, matched under the choice-name rule of the [README](README.md), and adds the workflow policies.
The names are `sqp` (the default), `slp`, `augmented-lagrangian`, `mma`, `pattern-search`, `nelder-mead`,
`differential-evolution`, `particle-swarm`, `genetic-algorithm`, `covariance-matrix-adaptation`, `sampling`, `bayesian`,
`steepest-descent`, `conjugate-gradient`, `quasi-newton`, `modified-newton`, `limited-memory-bfgs`, and `trust-region`.
DesignOptPy defaults to its SciPy adapter. That adapter has no native analog, so the native default is SQP, the closest analog of SciPy SLSQP.
An unknown name raises `ValueError("solver must be one of 'sqp', ...; got '<name>'")`, which lists every canonical name.

The `options` record mirrors the payload of the native `PointSolver` variant. One rule serves every name:

| Names | Options record |
| --- | --- |
| `sqp`, `slp`, `augmented-lagrangian`, `mma` | The `optimize_constrained` options of the method: an optional `common` record and the method keys. |
| `pattern-search` | The `pattern_search_with_constraints` options (`search`, `skip_ruled_out_constraints`). |
| `nelder-mead` | The `nelder_mead` options. |
| `differential-evolution`, `particle-swarm`, `genetic-algorithm`, `covariance-matrix-adaptation` | `PopulationSolverOptions`: `{options, feasibility, seed=0}` with the `optimize_population` (or covariance) options and the domain policies. |
| `sampling` | `SamplingSolverOptions`: `{options, direct, feasibility, points=None, seed=0}`; explicit `points` replace the start rows. |
| `bayesian` | `BayesianSolverOptions`: `{options, seed=0}` with the `bayesian_optimization` options. `solve` passes no callbacks. |
| The six gradient names | `GradientSolverOptions`: `{options, evaluation}` with the standalone options (without `evaluation`) and an `EvaluationOptions` merit record. |

A wrapper record with another key raises `ValueError("unknown <name> solver option: <key>")`.
An options record never carries an evaluation budget, because the workflow owns it.

The workflow keywords have the DesignOptPy names and defaults.
- `log_evaluations` keeps each objective and constraint call in `objective_log` and `constraint_log`
  (`ObjectiveLog`, `ConstraintLog`: `inputs`, `values`, `number_of_calls`, `number_of_evaluations`, `truncated`).
  `log_history_limit` caps the retained calls of each log; the counts stay complete. Logging changes no design and no count.
  These records are the Python form of the native evaluation loggers. The native logger types wrap a borrowed callback, so they have no standalone Python object.
- `return_best_feasible` returns the best feasible design among the start, the retained history, and the final design.
  A replacement has status `best_feasible_selected` and `success=False`. `reuse_history_residuals` assumes a deterministic constraint model.
- `refinement` names a second solver that starts from the returned design, with `refinement_options`.
  The result then has `details["kind"] == "sequential"`, `search_result`, `refinement_result`, and `returned_phase`.
  `refinement_options` without `refinement` raises `ValueError("refinement_options needs a refinement solver")`.
- `feasible_start` is a `FeasibleStartOptions` record (`{}` uses the defaults). Before each constrained phase, one counted batch
  checks the start rows. Without a feasible row, the native recovery runs and its record goes to `feasibility_result`.
  The record is recovery evidence, not a feasibility certificate of `point`.
- `return_constraint_tolerance` judges every returned-design decision with one finite nonnegative residual tolerance,
  at most the smallest source tolerance. The solvers keep searching with their own tolerances.
- `constraint_backoff` tightens the inequalities and the bounds of the solver phase by a finite nonnegative margin `d`
  (with `refinement`, only the refinement phase). `backoff_tolerance` is the residual tolerance of the tightened problem
  (default `d / 10`). One counted query of the original constraints decides `feasible`. Tradeoff: the design keeps a safety
  margin against model error and can cost more than a design on the original boundary.

`SolveResult` copies the native envelope: `point`, `objective_value` (None without an evaluated design), `status`,
`solver_status`, `success`, `feasible`, `constraint_violation` (None exactly when `feasible` is None), `message`,
`n_iterations`, `counts`, `initial_point`, `initial_objective_value`, `final_constraints`, `objective_threshold`,
`elapsed_seconds`, the logs, the phase results, `feasibility_result`, and `details`.
`details` is `{kind, result}`: `kind` names the native record (`constrained`, `pattern-search`, `unconstrained-pattern-search`,
`nelder-mead`, `population`, `bayesian`, `gradient`, `limited-memory-bfgs`, `trust-region`, `sequential`, or `custom`),
and `result` is the record of the matching standalone function. `success` is true only for a converged or threshold stop
at a verified feasible design. A completed call does not certify a global optimum.

## Mapped quantity workflows

Registration: the same `workflow` module.

```python
def optimize_quantities_of_interest(mapping: BottomUpMapping, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, objective: QuantityMapper, *, inequality: QuantityMapper | None=None, equality: QuantityMapper | None=None, combined: CombinedQuantityMapper | None=None, fixed_variables: ArrayLike | None=None, solver: SolverName='sqp', options: SolveOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, constraint_tolerance: float | None=None, response_cache_size: int=1, evaluation: QuantityEvaluationOptions | None=None) -> MappedOptimizationResult:
    ...

def optimize_quantities_of_interest_pareto(mapping: BottomUpMapping, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, objective: QuantityMapper, *, inequality: QuantityMapper | None=None, equality: QuantityMapper | None=None, combined: CombinedQuantityMapper | None=None, fixed_variables: ArrayLike | None=None, options: ParetoQuantitySolverOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, constraint_tolerance: float | None=None, response_cache_size: int=1) -> MappedParetoResult:
    ...

def optimize_performance_score(evaluator: DesignEvaluator | NativeEvaluator, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, performance_weight: ArrayLike=1.0, physical_feasibility_weight: ArrayLike=1.0, fixed_variables: ArrayLike | None=None, score_good: Literal['geometric-mean', 'worst-case'] | Callable[[FloatArray, FloatArray], ArrayLike] | None=None, score_bad: Literal['euclidean-norm', 'worst-case'] | Callable[[FloatArray, FloatArray], ArrayLike] | None=None, solver: SolverName='sqp', options: SolveOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, response_cache_size: int=1, evaluation: EvaluationOptions | None=None) -> MappedOptimizationResult:
    ...
```

`mapping(designs) -> MappingResponse` maps full design rows. A mapper receives copies of the `[performance, physical]`
measure matrices of the usable rows and returns one row per row: `objective` (one finite column or more),
`inequality` (feasible when `<= 0`), and `equality` (feasible when 0). `combined(performance, physical) -> (inequality, equality)`
returns both residual groups in one call, so a model that computes both from shared values runs that computation once.
A vector is one column, a scalar serves a one-row call, and None or zero columns is an absent group.
`combined` together with a separate constraint mapper raises ValueError before any model call.
Rows that the model rejects (infinite measures) get the placeholders 1.0 (objective) and +1 (rejection column).

`initial_design` is one full design or zero rows (for population and sampling solvers). `lower` and `upper` cover every
variable or only the free ones. `fixed_variables` holds one Boolean per variable; True keeps the initial value.
`response_retention` is `none`, `metrics` (the first and the latest record), or `all`, capped by `maximum_response_records`.
`noisy_repeat_evaluations=False` reuses responses through a cache of `response_cache_size` requests (a deterministic mapping).
True qualifies the returned design with one fresh observation, judged with `constraint_tolerance`.

`evaluation` is the merit record of the solver objective. For `optimize_quantities_of_interest` it also takes
`scalarizer(objective_rows) -> one value per row`, which reduces two or more objective columns (default: the finite row sum).
One column passes unchanged. `optimize_performance_score` minimizes one score column, so its record has no scalarizer.
A population or sampling solver whose own `feasibility["evaluation"]` sets a merit term or a scalarizer raises ValueError,
because the mapped workflow minimizes the merit of its own `evaluation` record only.

`optimize_performance_score` minimizes the deficit score of `evaluator(designs) -> DesignEvaluation` (a `NativeEvaluator` runs natively)
under the weighted physical-feasibility deficits. `score_good` and `score_bad` are rule names or Python scorers
`(deficits, weights) -> one score per row`. The final check also requires every raw physical deficit to be `<= 0`;
otherwise the status is `final_feasibility_failed`.

`optimize_quantities_of_interest_pareto` takes `options={options, feasibility, seed=0}` (`ParetoQuantitySolverOptions`) with
the `pareto_search_domain` options. It returns the reconstructed archive (`designs`, `objectives`, `rejected`, `final_feasible`)
with the native Pareto record in `optimization`. Success does not certify a complete Pareto front.

A Bayesian result (`solver="bayesian"`) is qualified by its selected observation. Deterministic mode runs no mapping call
and leaves `final_evaluation` as None. A failed qualification sets `success=False` and keeps `solver_status`.

## Bayesian optimization

Registration: declare `mod bayesian;` and call `bayesian::register(module)?`.

```python
@final
class BayesianSurrogate:
    @property
    def length_scale(self) -> float | None:
        ...
    @property
    def signal_variance(self) -> float | None:
        ...
    @property
    def noise(self) -> float | None:
        ...
    @property
    def rational_quadratic_alpha(self) -> float | None:
        ...
    def predict(self, points: ArrayLike, *, uncertainty_kind: UncertaintyKind='response') -> BayesianPrediction:
        ...

@final
class FeasibilityModel:
    def probability(self, points: ArrayLike) -> FloatArray:
        ...
    @property
    def inequality_models(self) -> list[BayesianSurrogate | BayesianModel]:
        ...
    @property
    def tolerances(self) -> FloatArray:
        ...

BayesianAcquisitionKind: TypeAlias = Literal['acquisition', 'feasibility_weighted', 'feasibility']

def bayesian_optimization(objective: Objective | VectorizedObjective, bounds: DesignBox, *, initial_design: ArrayLike | None=None, options: BayesianOptions | None=None, seed: int=0, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, sampling_function: BayesianSampler | None=None, acquisition_function: Literal['expected_improvement', 'probability_of_improvement'] | BayesianAcquisition | None=None, acquisition_optimizer: AcquisitionOptimizer | None=None, exploration_update: ExplorationUpdate | None=None, model_trainer: ModelTrainer | None=None, stop_callback: Callable[[BayesianIteration], bool] | None=None) -> BayesianOptimizationResult:
    ...

def fit_bayesian_model(points: ArrayLike, values: ArrayLike, options: BayesianOptions | None=None, *, previous: BayesianSurrogate | BayesianModel | None=None) -> BayesianSurrogate:
    ...
```

`bayesian_optimization` runs the native `bayesian_optimization_with_callbacks`. It evaluates `initial_design` (zero or more rows,
at most `initial_evaluations`) plus sampled rows. Each iteration samples `trial_batch_size` starts, minimizes the negative
acquisition from each start, evaluates the best new candidates, and refits the Gaussian process. It returns the best feasible
observation, or the observation minimum when none is feasible. `options` holds the `BayesianOptions` keys with the DesignOptPy
defaults; unknown keys raise `ValueError("unknown bayesian option: <name>")`. The call owns the run ledger; `max_evaluations` caps
every objective row, constraint row, direct acquisition query, and the fresh final observation.
Constraint residuals must be finite, so `nonfinite_policy="reject"` raises ValueError. Native seeds do not reproduce NumPy samples.

The keywords carry the six collaborators of the native `BayesianCallbacks`. Each one is optional.
- `sampling_function(lower, upper, count, seed, phase) -> rows` returns `count` finite rows inside the box. `phase` is
  `initial` or `trial`, and `seed` is a drawn native integer. Default: uniform box samples.
- `acquisition_function` is `expected_improvement` (the default), `probability_of_improvement`, or a callable
  `(points, model, current_best, exploration) -> scores` with one finite nonnegative score per row (larger is preferred).
  `model` is the object of the current fit: the caller's own `model_trainer` object, or a `BayesianSurrogate`.
  Without `model_trainer`, the native Gaussian-process fit runs, as for the built-in acquisitions.
  A custom acquisition reports `acquisition_uncertainty_kind=None`; the built-in ones report `latent`.
- `acquisition_optimizer(start, bounds, constraint_tolerances)` returns a design vector or an `AcquisitionOptimizerOutput`
  directly, or is a generator. The generator yields a design vector and receives the negative acquisition, or yields
  `("constraints", design)` and receives `ConstraintResiduals` (only with constraints). Each direct constraint request reserves
  one constraint row of the budget; surrogate-constraint mode answers from the models without a row. The final value is the design
  or an output record (`design` and the optional `negative_acquisition`, `converged`, `termination`, `iterations`,
  `acquisition_evaluations`; None means not reported). A value that is neither raises `TypeError`. Default: the native SQP search,
  the native analog of SciPy SLSQP. It does not reproduce SLSQP trajectories.
- `exploration_update(initial, current, iteration) -> offset` runs from iteration 2. Default: halving.
- `model_trainer(points, values, options, context) -> model` runs once per model fit on the newest `max_training_samples`
  rows; `options` is the effective `BayesianOptions` record, and `context` is a `BayesianFitContext` record (see "Custom model
  trainers" below). The model is a `BayesianSurrogate` or any object with a callable `predict(points, *, uncertainty_kind)`
  that returns `mean` and `standard_deviation` (a record or an object). Default: the native Gaussian-process fit.
- `stop_callback(record) -> bool` receives each completed `BayesianIteration`; True stops the run with status `stopped`.

A Python object can outlive the call that receives it, so it cannot hold a borrowed native object. The native solver
therefore gives a custom acquisition, and the fit context of a trainer, a shared handle to the fitted model, not a borrow.
The binding wraps the handle: the caller's own object for a model that `model_trainer` returned (a caller model or a
`BayesianSurrogate`), which a weak registry of the call finds by the data address of a live model, and otherwise a
`BayesianSurrogate` that shares the native model. The native solver lends the acquisition problem to
the acquisition optimizer only for one call, so the optimizer is a request generator, the protocol of the counted derivative
providers. The native solver then counts every request as its own.

`BayesianOptimizationResult` keeps every native field: `point`, `objective_value`, `initial_point`, `initial_objective_value`,
`status`, `solver_status`, `success` (a feasible objective-threshold stop), `useful_completion` (also a finite feasible
incumbent at the iteration limit), `feasible`, `constraint_violation`, `message`, `n_iterations`, `counts`, `elapsed_seconds`,
`history`, the observations with their residuals, `constraint_tolerances`, `selected_observation_index`, the models,
`initial_points`, `objective_threshold`, `constraint_tolerance`, `training_sample_count`, `final_reevaluated`, and
`initial_rng_state`. Actual residuals decide feasibility; surrogate predictions never certify it. Models are None when
`retain_surrogates` is false. The work counters `model_fits` (one fit is one call of the built-in fit or of
`model_trainer` for one response column) and `acquisition_rows` (one row is one design at which the solver evaluates
its search score) count the whole run.

Four options add modeled feasibility, two work budgets, and warm starts. All keep the native defaults, so results do not
change without them.
- `modeled_feasibility` (default False) fits one model per inequality column at the start of each iteration and
  searches without constraints and without constraint queries. The search score is the acquisition times the
  probability of feasibility (PF) when a feasible observation exists, and PF alone otherwise. PF is the product over the
  columns of `Phi((t_j - mu_j) / sigma_j)` with the latent prediction of each column model and the column tolerance
  `t_j` (`constraint_tolerance` when set, else the residual tolerances). It needs inequality constraints only
  (`ValueError("modeled_feasibility requires inequality constraints")`, `"... supports inequality constraints only"`) and
  excludes `use_surrogate_constraints`. Each record names its score in `acquisition_kind` (`acquisition`,
  `feasibility_weighted`, or `feasibility`), keeps PF at the candidates in `predicted_feasibility` (None without modeled
  feasibility), and, with `retain_surrogates`, keeps its models in `previous_feasibility_model`, a `FeasibilityModel`.
  `FeasibilityModel.probability(points)` gives PF of design rows with exactly the models and tolerances of that search, so
  a frame can redraw the score that the search optimized. Theory: the product of the expected improvement and PF is the
  expected feasible improvement (constrained expected improvement). It rewards designs that are likely feasible and
  likely better, and it needs no feasible region. It assumes conditionally independent columns; actual residuals still
  decide the incumbent.
- `max_model_fits` (default None, positive when supplied) stops the run with status `max_model_fits` before an
  iteration whose fits exceed the remaining fits. The initial fit is always allowed. A denied refit after the last
  batch keeps the record with `surrogate=None` and `training_sample_count=None` and then stops.
- `max_acquisition_rows` (default None, positive when supplied) stops the run with status `max_acquisition_rows` when no
  row remains, or when a request exceeds the remaining rows; that iteration keeps no record and does not count.
  Tradeoff: the search does not know its request count in advance, so the budget stops a search instead of shortening
  it, and the work of the last iteration is lost.
- `warm_start_hyperparameters` (default False) starts each built-in refit of a response at the fitted hyperparameters
  of the previous fit of that response. It requires `fit_hyperparameters`. With a `model_trainer`, the trainer receives
  its previous model of the response in `context["previous"]` and decides how to use it. Tradeoff: the likelihood search
  usually needs fewer evaluations, but it can stay near the previous optimum, so models, selected designs, and work counts
  can change. A callable `acquisition_function` without `model_trainer` keeps the native fit, so the warm start applies,
  and the callable receives the warm-started models.

Custom model trainers:
- `context["response"]` is a `BayesianResponse` record: `kind` is `objective`, `inequality`, or `equality`, and `column`
  is the zero-based constraint column (None for the objective). In each iteration, the solver fits the objective first
  (when its model is stale), then the inequality columns in column order, then the equality columns.
- `context["previous"]` is the object that the trainer returned at the previous fit of the same response, when
  `warm_start_hyperparameters` is True. It is None at the first fit of each response, and always None without the option.
  The native solver keeps the last model of each response until the next fit of that response.
- `fit_bayesian_model(points, values, options=None, *, previous=None)` is the native built-in fit; it returns a new
  `BayesianSurrogate`. It reads the start values, `fit_hyperparameters`, `noise_standard_deviation_lower_bound`,
  `hyperparameter_max_iterations`, `kernel`, and `basis` from `options`. A `previous` `BayesianSurrogate` of a native
  Gaussian process replaces the start values with its fitted values (the shape only when both kernels are
  `rational_quadratic`); another object raises `TypeError("previous must be a GaussianProcess or None.")`. The previous
  values belong to the standardization of the previous rows, so the start lies near, not at, the previous optimum.
- The trainer `lambda points, values, options, context: fit_bayesian_model(points, values, options,
  previous=context["previous"])` reproduces the built-in fit exactly, with and without warm starts. A trainer that wraps
  or post-processes the returned model keeps the warm start of the built-in fit.
- `BayesianSurrogate.length_scale`, `signal_variance`, and `noise` (read-only) give the fitted values in standardized
  units, and `rational_quadratic_alpha` the fitted shape (None for another kernel). Each is None for a model that is not
  a native Gaussian process.

The statuses `max_model_fits` and `max_acquisition_rows` report a work budget of the surrogate. They are neither a
success nor a useful completion, and they are independent of the evaluation budget (`max_evaluations`). A custom inner
solver of the constrained workflows may also return them.
