"""Typed dictionaries and callback protocols of the DesignOptRs Python interface.

The TypedDict classes describe the plain dictionaries that the native functions accept as
options and return as results. They add no runtime check: the native functions validate every
input before any model work. Unavailable numerical evidence is None.
"""
from __future__ import annotations
from pathlib import Path
from os import PathLike
from typing import TYPE_CHECKING, Callable, Literal, TypeAlias, TypedDict, Generator, NotRequired, Sequence, Required, Protocol, Generic, TypeVar, Mapping, Self, overload
import numpy as np
from numpy.typing import ArrayLike, NDArray
if TYPE_CHECKING:
    from ._native import LinearLeastSquares, ClassificationPredicate, PointBounds, ConstraintResiduals, DesignBox, DesignEvaluation, MappingResponse, RungeKuttaTableau, XRayEvaluation, FilterState, OdeEvaluation, CandidateRegion, Classifier, ComponentLayout, Prediction, ResponseLimits, SelectedSurrogate, Surrogate, NativeEvaluator, AssignmentIterator, AssignmentScheme, StencilDifferentiationPlan, AffineCoefficients, CallbackSurrogate, FunctionEvaluation, QuadraticCoefficients, Ellipsoid, FunctionalVariable, InterpolationCurve, LinearProgram, MappedDesignEvaluator, QuadraticProgram, TrussDesignRejected, TrussGeometry, TrussModel, XRayDomain, PredictionRange, TrussApplicationDefinition, IsosurfaceData, MmaSubproblem, PreparedDistanceMetric, RunArchive, Scene3d, SpreadsheetValue, SvgPlot, Workbook, WorkbookCell, ContinuousVariableMapping, FixedVariableMapping, FunctionalCurve, GridResponse, CallableMapping, DynamicRegionCut, MappingPrediction, MappingResult, MeasureOutput, RegionMetadata, RegionRegistry, SurrogateMapping, ValidationPlan, LearningEvaluation, CheckedXRayResult, WorkflowClassifier, XRayEvaluatorRegistry, XRayInputSnapshot, XRayJobControl, XRaySamplingOutcome, XRaySession, XRayWorker, ScheduledSelector, ComponentStrategyCut
FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]
CoordinateControl: TypeAlias = float | FloatArray
MetadataT = TypeVar('MetadataT')

class TrimOptions(TypedDict, total=False):
    """Override greedy trimming. Full examines every configured order/anchor group."""
    slack: float
    passes: Literal['full', 'single', 'reduced']
    maximum_passes: int | None
    workers: int

class DeficitScoringOptions(TypedDict, total=False):
    """Select separate native ranking policies without changing deficit-based labels."""
    good: Literal['geometric-mean', 'worst-case']
    bad: Literal['euclidean-norm', 'worst-case']

class BoxSsoOptions(TypedDict, total=False):
    """Override native sampled box controls. Omitted fields keep native defaults.

    Only performance rows get a ranking score. Physical rows get only labels from their deficit
    signs, so there are no physical scoring keys, and an unknown key raises ValueError.
    """
    requirement_space: Literal['Omega0', 'Omega1', 'Omega2', 'Omega3']
    number_samples: int
    performance_scoring: DeficitScoringOptions
    performance_weights: ArrayLike | None
    exploration_samples: list[int]
    consolidation_samples: list[int]
    maximum_iterations: int | None
    maximum_exploration_iterations: int | None
    maximum_consolidation_iterations: int | None
    maximum_function_evaluations: int | None
    maximum_exploration_evaluations: int | None
    maximum_consolidation_evaluations: int | None
    growth_rate: float
    adaptive_growth: bool
    do_not_adapt_on_full_purity: bool
    minimum_growth_rate: float
    maximum_growth_rate: float
    minimum_purity_for_adaptation: float
    maximum_purity_for_adaptation: float
    minimum_growth_factor: float
    maximum_growth_factor: float
    target_accepted_fraction: float
    minimum_purity_reset: float
    growth_adaptation: Literal['linear', 'volume', 'volume-conservative']
    exploration_geometry_tolerance: float
    exploration_purity: float
    consolidation_purity: float
    fixed_exploration_iterations: bool
    fixed_consolidation_iterations: bool
    trimming_order: Literal['score-ascending', 'score-descending', 'score-ascending-then-descending', 'random']
    leanness_order: Literal['score-ascending', 'score-descending', 'random']
    minimum_growth_exponent: float
    trimming: TrimOptions
    apply_leanness: Literal['always', 'end-only', 'never']
    retain_history: bool
    save_evaluated_samples: bool
    save_evaluation: bool
    save_evaluation_metadata: bool
    save_labels: bool
    save_candidate_box_before_trim: bool
    save_candidate_box_after_trim: bool
    save_geometry_change: bool

class TrimResult(TypedDict):
    """Separate selected geometry from search completeness and residual conflicts."""
    candidate_box: DesignBox
    measure: float
    passes_completed: int
    search_complete: bool
    residual_exclusions: int
    residual_exclusion_indices: list[int]
    all_requested_exclusions_removed: bool

class IterationTimings(TypedDict):
    """Describe the nonoverlapping stages of one box or component iteration in elapsed seconds; a stage that did not run is None.

    adapt_growth_rate and grow are None in consolidation.
    shape and prepare belong to component trims. trimming_order excludes the leanness order; leanness includes
    its own order. Measurements inside the trimming search stay in trim. A recorded 0.0 is a measured duration.
    total is always measured and excludes progress callbacks.
    """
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
    """Describe the final processing after the phase loops in elapsed seconds; leanness is None when final leanness did not run."""
    leanness: float | None
    total: float

class SsoOperationSummary(TypedDict):
    """Describe evaluated rows and batches per phase and the independent stopping facts of one run, also without history."""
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
    """Describe the copied run generator before the first draw: ChaCha8 key bytes, stream number, and word position."""
    seed: list[int]
    stream: int
    word_pos: int

class TrimmingTimings(TypedDict):
    """Describe native component cut-search stages in nonnegative elapsed seconds.

    Propose prepares and requests cuts. Rank checks trial membership and compares cuts.
    Rank includes requested trial construction, trial measures, and selected-cut diagnostics.
    Apply completes selected updates and checks their actual membership.
    Stages exclude ordering, initial preparation, pass comparison, final measures, and leanness.
    An absent summary means unavailable timing. A zero duration remains a measured value.
    """
    propose: float
    rank: float
    apply: float

class BoxIteration(TypedDict):
    """Describe one sampled step. Unrequested diagnostic arrays remain None."""
    iteration: int
    phase: Literal['exploration', 'consolidation']
    number_samples: int
    number_good: int
    number_physically_feasible: int
    number_acceptable: int
    number_useful: int
    number_joint: int
    purity: float
    growth_rate: float | None
    rolled_back: bool
    measure_before: float
    measure_after: float
    timings: IterationTimings
    interval_size_before_trim: FloatArray
    interval_size_after_trim: FloatArray
    candidate_box_before_trim: DesignBox | None
    candidate_box_after_trim: DesignBox | None
    samples: FloatArray | None
    evaluation: DesignEvaluation | None
    evaluation_metadata: object | None
    labels: DesignLabels | None
    trimming: TrimResult | None
    growth_rate_update: GrowthRateUpdate | None
    growth_rate_after_rollback: float | None
    geometry_change: float | None

class EvaluationOptions(TypedDict, total=False):
    """Configure the merit u + Lagrange terms + merit-weight terms + [r > 0] (r*barrier + penalties/r); penalty and barrier callables map one (1, m) residual row to the same shape."""
    penalty_constant: float
    inequality_penalty: Callable[[FloatArray], ArrayLike] | None
    equality_penalty: Callable[[FloatArray], ArrayLike] | None
    inequality_barrier: Callable[[FloatArray], ArrayLike] | None
    inequality_lagrange: float | ArrayLike
    equality_lagrange: float | ArrayLike
    inequality_merit_weight: float | ArrayLike
    equality_merit_weight: float | ArrayLike

class LimitedMemoryBfgsOptions(TypedDict, total=False):
    """Override projected BFGS controls. Objective budgets include numerical probes; evaluation applies only with constraints."""
    memory_size: int
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    gradient_step: CoordinateControl
    curvature_tolerance: float
    sufficient_decrease_fraction: float
    step_contraction_factor: float
    max_line_search_iterations: int
    line_search: LocalGoldenSectionOptions | LocalBacktrackingOptions | LocalStrongWolfeOptions | LocalApproximateWolfeOptions | None
    retain_history: bool
    history_stride: int
    history_limit: int | None
    typical_x: CoordinateControl
    gradient_relative_points: ArrayLike | None
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool
    evaluation: EvaluationOptions

class EvaluationCounts(TypedDict):
    """Count actual callback rows and invocations separately from derivative work.

    An analytic count is None when its callback is absent. Zero means available but unused.
    """
    objective: int
    objective_batches: int
    gradient: int
    constraints: int
    constraint_batches: int
    hessian: int
    hessian_vector_products: int
    subproblems: int
    analytic_gradient: int | None
    analytic_hessian: int | None
    analytic_constraint_jacobian: int | None
    total: int

_ProblemT = TypeVar("_ProblemT")

class ReferenceMinimum(TypedDict, Generic[_ProblemT]):
    """One native solver problem and a reference minimum.

    The active set lists tight bounds and inequalities, numbered from one.
    "lower1" and "upper1" refer to variable one. "g1" refers to the first
    inequality, with linear inequalities first. Equalities are always active.
    """
    problem: _ProblemT
    design: FloatArray
    value: float
    active_set: tuple[str, ...]

class CurvaturePair(TypedDict):
    """Store a design displacement and its full scalar gradient change."""
    step: FloatArray
    gradient_change: FloatArray

class LineSearchIteration(TypedDict):
    """Describe one evaluated trial, including trials that were rejected."""
    iteration: int
    step_size: float
    point: FloatArray
    objective_value: float | None
    phase: str
    directional_derivative: float | None
    working_interval: tuple[float, float]

class LineSearchResult(TypedDict):
    """Record line search acceptance independently of solver stationarity."""
    step_size: float
    converged: bool
    n_trials: int
    iterations: list[LineSearchIteration]
    n_gradient_evaluations: int | None
    acceptance_condition: Literal['strong-wolfe', 'wolfe', 'approximate-wolfe', 'bound-endpoint'] | None
    wolfe_options: StrongWolfeOptions | ApproximateWolfeOptions | None
    accepted_trial: LineSearchIteration | None
    last_rejected_trial: LineSearchIteration | None

class PointIteration(TypedDict):
    """Describe a BFGS attempt. The gradient belongs to starting_point."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    gradient: FloatArray
    search_direction: FloatArray
    step_size: float
    line_search: LineSearchResult
    memory: list[CurvaturePair]
    initial_inverse_scale: float
    memory_reset: bool
    discarded_search_direction: FloatArray | None
    discarded_line_search: LineSearchResult | None
    curvature: float | None
    update_applied: bool
    next_memory_size: int
    projected_gradient_norm: float | None
    counts: EvaluationCounts
    elapsed_seconds: float
    descent_fallback: bool
    gradient_record: StencilDerivativeResult | None

class PointOptimizationResult(TypedDict):
    """Return a bounded candidate and local first-order termination evidence."""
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
    elapsed_seconds: float
    history: list[PointIteration]
    solver_status: OptimizationStatus
    constraint_violation: float | None

DesignEvaluator: TypeAlias = Callable[[FloatArray], 'DesignEvaluation']
Objective: TypeAlias = Callable[[FloatArray], float]
# With vectorized=True, a point method passes one 2-D array with one design per row
# and the objective returns a 1-D array with one value per row.
VectorizedObjective: TypeAlias = Callable[[FloatArray], ArrayLike]
Gradient: TypeAlias = Callable[[FloatArray], FloatArray]
BoxProgress: TypeAlias = Callable[[BoxIteration], bool]
PointProgress: TypeAlias = Callable[[PointIteration], bool]
BoxMeasure: TypeAlias = Callable[['DesignBox', float | None], float]

class DeficitConversionOptions(TypedDict, total=False):
    """Describe scalar or per-response limits, positive factors, and side weights."""
    lower_limit: ArrayLike | None
    upper_limit: ArrayLike | None
    normalization_factor: ArrayLike | None
    weight: ArrayLike | None
    weight_lower_limit: ArrayLike | None
    weight_upper_limit: ArrayLike | None
    normalize_with_measure: bool

class MappingDiagnostics(TypedDict):
    """Count successful conversions and optionally retain their latest physical response."""
    evaluations: int
    samples: int
    elapsed_seconds: float
    last_response: MappingResponse | None

class SamplingHistory(TypedDict):
    """Retain every proposed row and its region-membership label."""
    proposals: FloatArray
    accepted: BoolArray

class SamplingResult(TypedDict):
    """Separate partial accepted samples from requested-count completion."""
    samples: FloatArray
    proposals: int
    batches: int
    elapsed_seconds: float
    history: SamplingHistory | None

class PatternSearchOptions(TypedDict, total=False):
    """Control coordinate or mesh adaptive polling and the optional progressive barrier.

    max_evaluations caps total objective and constraint callback rows.
    reuse_poll_values stores deterministic observations and skips callbacks at exact repeats.
    """
    poll: Literal['coordinate', 'ltmads', 'orthomads']
    constraint_handling: Literal['current', 'progressive-barrier']
    max_iterations: int
    max_evaluations: int | None
    initial_mesh_size: float
    mesh_expansion: float
    mesh_contraction: float
    mesh_tolerance: float
    objective_tolerance: float
    complete_poll: bool
    randomize_poll: bool
    random_seed: int
    reuse_poll_values: bool
    retain_history: bool
    history_stride: int
    history_limit: int | None

class PollEvaluation(TypedDict):
    """Record an evaluated bounded poll point and its selection decision."""
    point: FloatArray
    objective_value: float
    accepted: bool

class PatternSearchIteration(TypedDict):
    """Describe geometric poll completion without implying gradient stationarity."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    mesh_size: float
    frame_size: float
    h_max: float | None
    infeasible_point: FloatArray | None
    next_mesh_size: float
    poll_complete: bool
    n_poll_evaluations: int
    n_reused_values: int
    poll_evaluations: list[PollEvaluation]
    accepted: bool
    counts: EvaluationCounts
    elapsed_seconds: float

class PatternSearchResult(TypedDict):
    """Return mesh evidence. Feasibility is unavailable without an accepted initial observation."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    final_mesh_size: float
    elapsed_seconds: float
    history: list[PatternSearchIteration]

class DifferentiationOptions(TypedDict, total=False):
    """Control native bounded stencils, model-row budgets, and retained evidence."""
    step_size: ArrayLike | None
    typical_x: ArrayLike | None
    use_relative_step_size: bool
    bounds: DesignBox | None
    max_evaluations: int | None
    evaluation_batch_size: int
    retain_diagnostics: bool

class DerivativeDiagnostics(TypedDict):
    """Retain evaluated stencil rows, model values, physical steps, and batch counts."""
    points: FloatArray
    values: FloatArray
    step_size: FloatArray
    batches: int

class DifferentiationResult(TypedDict):
    """Return complete derivative rows and a separate budget-completion signal."""
    values: FloatArray
    jacobian: FloatArray
    hessian: FloatArray | None
    evaluations: int
    elapsed_seconds: float
    diagnostics: DerivativeDiagnostics | None
    termination: Literal['all-samples-completed', 'evaluation-budget-exhausted']

class IntegrationOptions(TypedDict, total=False):
    """Select a fixed-grid explicit method, optional custom table, budget, and history."""
    method: Literal['ForwardEuler', 'HeunMethod', 'MidpointRule', '3rdOrder', '4thOrder', '3/8Rule', 'DormandPrince5Fixed']
    tableau: RungeKuttaTableau | None
    retain_stage_history: bool

class IntegrationStage(TypedDict):
    """Store one evaluated derivative stage with its complete coupled state."""
    interval: int
    stage: int
    time: float
    state: FloatArray
    derivative: FloatArray

class IntegrationResult(TypedDict):
    """Return reached times and states, counts, and complete-interval termination."""
    times: FloatArray
    states: FloatArray
    outputs: FloatArray | None
    output_evaluations: int
    evaluations: int
    elapsed_seconds: float
    history: list[IntegrationStage] | None
BottomUpMapping: TypeAlias = Callable[[FloatArray], 'MappingResponse']
PatternProgress: TypeAlias = Callable[[PatternSearchIteration], bool]
RegionCriterion: TypeAlias = Callable[[FloatArray], BoolArray]
BatchModel: TypeAlias = Callable[[FloatArray], FloatArray]
Ode: TypeAlias = Callable[[FloatArray, FloatArray, float], FloatArray]
OdeWithOutputs: TypeAlias = Callable[[FloatArray, FloatArray, float], 'OdeEvaluation']

class FilterOptions(TypedDict, total=False):
    """Override native first-order filter startup, time-constant policy and saved state."""
    time_constant: float
    time_constant_policy: Literal['clamp', 'error']
    initial_value: float | None
    continuation_state: FilterState | None
    startup_polynomial_degree: int

class FilterResult(TypedDict):
    """Return one filtered value per sample and checked state for a later chunk."""
    values: FloatArray
    state: FilterState

class RigidityEvidence(TypedDict):
    """Describe native material-independent support-rigidity qualification."""
    free_coordinates: int
    minimum_scaled_qr_diagonal: float | None
    largest_rank_tolerance: float
    compatibility_nonzeros: int

class TrussDiagnostics(TypedDict):
    """Retain sparse storage, residuals, refinement, and reusable rigidity evidence."""
    elapsed_seconds: float
    stiffness_nonzeros: int
    stiffness_backward_error: float
    recovered_force_backward_error: float
    rigidity_reused: bool
    rigidity: RigidityEvidence

TrussConditionMethod: TypeAlias = Literal['exact', 'hager-higham-estimate']

class TrussResult(TypedDict):
    """Return finite linear mechanical response and separate conditioning interpretation."""
    displacements: FloatArray
    reactions: FloatArray
    axial_force: FloatArray
    strain: FloatArray
    stress: FloatArray
    condition_number: float | None
    conditioning_warning: bool
    condition_method: TrussConditionMethod
    equilibrium_backward_error: float
    diagnostics: TrussDiagnostics | None

class LinearSurrogateOptions(TypedDict, total=False):
    """Control native intercept, ridge penalty, and relative singular-value cutoff."""
    include_intercept: bool
    ridge: float
    relative_tolerance: float | None

class PolynomialSurrogateOptions(TypedDict, total=False):
    """Control total polynomial degree, basis-size budget, and regularized fitting."""
    degree: int
    maximum_terms: int
    maximum_feature_bytes: int
    ridge: float
    relative_tolerance: float | None

GaussianKernel: TypeAlias = Literal['squared_exponential', 'exponential', 'matern32', 'matern52', 'rational_quadratic']
GaussianBasis: TypeAlias = Literal['zero', 'constant', 'linear', 'quadratic']
GaussianOptimizationParameter: TypeAlias = Literal['all', 'auto', 'none', 'off', 'length_scale', 'signal', 'noise', 'shape']
GaussianOptimizationControl: TypeAlias = bool | GaussianOptimizationParameter | Sequence[GaussianOptimizationParameter]

class GaussianFallbackOptions(TypedDict, total=False):
    """Configure one output's nonrecursive recovery fit in original response units."""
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

class GaussianProcessOptions(TypedDict, total=False):
    """Configure independent output fits, family selection, and profiled covariance optimization."""
    kernel: GaussianKernel
    basis: GaussianBasis
    kernel_candidates: Sequence[GaussianKernel | GaussianCovariance] | None
    basis_candidates: Sequence[GaussianBasis | GaussianTrend] | None
    length_scales: ArrayLike | None
    signal_standard_deviation: float | None
    noise_standard_deviation: float | None
    noise_standard_deviation_lower_bound: float | None
    rational_quadratic_alpha: float
    standardize: bool
    uncertainty_kind: Literal['latent', 'response']
    optimize_hyperparameters: GaussianOptimizationControl
    optimize_length_scales: bool
    optimize_signal: bool
    optimize_noise: bool
    optimize_shape: bool
    optimizer_starts: int
    seed: int
    maximum_search_iterations: int
    search_step_tolerance: float
    fit_failure_action: Literal['error', 'fallback']
    fallback_options: GaussianFallbackOptions
    model_selection_folds: int
    model_selection_plan: ValidationPlan | None
    model_selection_weights: ArrayLike | None
    maximum_model_selection_fits: int
    retain_history: bool
    covariance_callback_rows: int
    workers: int

class RadialBasisOptions(TypedDict, total=False):
    """Control native radial interpolation or smoothing and its polynomial tail."""
    basis: Literal['gaussian', 'inverse-multiquadric', 'multiquadric', 'linear', 'cubic', 'thin-plate-spline']
    tail: Literal['none', 'constant', 'linear']
    shape: float
    smoothing: float
    standardize: bool

class TrainingData(TypedDict):
    """Copy accepted paired rows, optional row weights, and finite-filtering evidence."""
    samples: FloatArray
    measures: FloatArray
    sample_weights: FloatArray | None
    accepted_rows: list[int]
    discarded_rows: int

class RegressionFitDiagnostics(TypedDict):
    """Describe a successful native least-squares fit and its numerical rank."""
    kind: Literal['linear', 'polynomial']
    accepted_rows: int
    discarded_rows: int
    basis_terms: int
    rank: int
    elapsed_seconds: float

class RadialBasisFitDiagnostics(TypedDict):
    """Describe the native augmented radial system and its numerical rank."""
    kind: Literal['radial-basis']
    accepted_rows: int
    discarded_rows: int
    system_rank: int
    system_size: int
    elapsed_seconds: float
SurrogateFitDiagnostics: TypeAlias = 'RegressionFitDiagnostics | RadialBasisFitDiagnostics | GaussianProcessFitDiagnostics | KernelRidgeFitDiagnostics | TreeFitDiagnostics | EnsembleFitDiagnostics | SupportVectorFitDiagnostics | NeuralFitDiagnostics | NonlinearFitDiagnostics | StepwiseFitDiagnostics | RandomFeatureKernelDiagnostics | RegressionFactoryDiagnostics'

class LinearConstraintsOptions(TypedDict, total=False):
    """Store finite affine inequality A*x <= b and equality E*x = d rows."""
    inequality_matrix: ArrayLike
    inequality_rhs: ArrayLike
    equality_matrix: ArrayLike
    equality_rhs: ArrayLike

class SimplexBasis(TypedDict):
    """Reuse basic columns and nonbasic upper bounds after a bound or row change."""
    columns: list[int]
    at_upper: list[bool]
    inequality_count: int

class SimplexOptions(TypedDict, total=False):
    """Control native feasibility/optimization pivots and independent endpoint tolerances."""
    max_iterations: int
    feasibility_tolerance: float
    optimality_tolerance: float
    retain_history: bool
    warm_start: SimplexBasis | None
    pivot_rule: Literal['dantzig', 'bland']
    retain_tableau: bool
    history_limit: int | None

class ActiveSetOptions(TypedDict, total=False):
    """Control convex quadratic working-set steps, feasibility repair, rank checks, and the tangent basis."""
    max_iterations: int
    feasibility_max_iterations: int
    feasibility_tolerance: float
    optimality_tolerance: float
    rank_tolerance: float
    tangent_basis: Literal['gram-schmidt', 'householder']
    retain_history: bool
    lagrange_tolerance: float

class KktEvidence(TypedDict):
    """Keep primal, dual, stationarity, complementarity, and lower-bound evidence separate."""
    primal_residual: float
    stationarity_residual: float | None
    dual_residual: float | None
    complementarity_residual: float | None
    dual_lower_bound: float | None
    duality_gap: float | None

class InfeasibilityCertificate(TypedDict):
    """Record numerical separating multipliers and the resulting right-side contradiction."""
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    contradiction: float

class QuadraticInteriorPointOptions(TypedDict, total=False):
    """Set the predictor-corrector tolerance and boundary fraction."""
    max_iterations: int
    tolerance: float
    step_fraction: float
    history_stride: int
    history_limit: int | None
    retain_history: bool
    print_progress: bool

class AdmmOptions(TypedDict, total=False):
    """Set the splitting penalties, residual limits and polishing policy."""
    max_iterations: int
    rho: float
    adaptive_rho: bool
    sigma: float
    relaxation: float
    absolute_tolerance: float
    relative_tolerance: float
    polish: bool
    tolerance: float
    retain_history: bool
    history_stride: int
    history_limit: int | None
    print_progress: bool

class QuadraticInteriorPointIteration(TypedDict):
    """Inspect the homogeneous model and the accepted step."""
    primal_residual: float
    dual_residual: float
    tau: float
    kappa: float
    complementarity: float
    centering: float
    step_length: float
    subproblems: int
    elapsed_seconds: float

class AdmmIteration(TypedDict):
    """Compare the primal and dual residuals with both stopping thresholds."""
    rho: float
    primal_residual: float
    dual_residual: float
    primal_limit: float
    dual_limit: float
    subproblems: int
    elapsed_seconds: float

class QuadraticOptimalityCertificate(TypedDict):
    """Inspect the verified lower bound and duality gap."""
    primal_feasible: bool
    minimum_change_bound: float | None
    duality_gap: float | None
    dual_lower_bound: float | None
    certified: bool

class InteriorPointOptions(TypedDict, total=False):
    """Primal-dual interior point with a logarithmic barrier."""
    common: ConstrainedCommonOptions
    mu_strategy: Literal['monotone', 'adaptive']
    initial_mu: float
    hessian: Literal['exact', 'bfgs', 'lbfgs']
    memory: int
    bound_push: float
    tolerance: float
    constraint_tolerance: float
    complementarity_tolerance: float
    stationarity: StationarityOptions
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    hessian_step: float
    hessian_relative_points: ArrayLike | None
    two_probe_mixed_derivatives: bool
    retain_evaluations: bool
    retain_derivatives: bool

class TrustRegionSqpOptions(TypedDict, total=False):
    """Trust-region sequential quadratic programming with normal and tangential steps."""
    common: ConstrainedCommonOptions
    mu_strategy: Literal['monotone', 'adaptive']
    initial_mu: float
    hessian: Literal['exact', 'bfgs', 'sr1']
    initial_radius: float
    minimum_radius: float
    maximum_radius: float
    bound_push: float
    tolerance: float
    constraint_tolerance: float
    complementarity_tolerance: float
    stationarity: StationarityOptions
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    hessian_step: float
    hessian_relative_points: ArrayLike | None
    two_probe_mixed_derivatives: bool
    retain_evaluations: bool
    retain_derivatives: bool

class FilterSqpOptions(TypedDict, total=False):
    """Filter acceptance by constraint violation or objective improvement."""
    common: ConstrainedCommonOptions
    tolerance: float
    initial_radius: float
    minimum_radius: float
    maximum_radius: float
    violation_reduction: float
    objective_margin: float
    sigma: float
    stationarity: StationarityOptions
    quadratic_program_options: ActiveSetOptions
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_evaluations: bool
    retain_derivatives: bool

class ReducedHessianSqpOptions(TypedDict, total=False):
    """Reduced-Hessian sequential quadratic programming with a dense working basis."""
    common: ConstrainedCommonOptions
    tolerance: float
    memory: int
    elastic_weight: float
    max_qp_iterations: int
    max_backtracks: int
    stationarity: StationarityOptions
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_evaluations: bool
    retain_derivatives: bool

class GeneralizedReducedGradientOptions(TypedDict, total=False):
    """Generalized reduced gradient with Newton restoration."""
    common: ConstrainedCommonOptions
    tolerance: float
    newton_tolerance: float
    initial_step: float
    max_backtracks: int
    max_restorations: int
    stationarity: StationarityOptions
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_evaluations: bool
    retain_derivatives: bool

class CobyqaOptions(TypedDict, total=False):
    """Constrained quadratic approximation without derivatives."""
    initial_radius: float
    final_radius: float
    n_interpolation_points: int | None
    max_iterations: int
    max_evaluations: int
    evaluation: EvaluationOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_model: bool

class InteriorPointDiagnostics(TypedDict):
    """Inspect one interior point step."""
    mu: float
    delta_w: float
    delta_c: float
    inertia_corrections: list[list[float]]
    primal_step: float
    dual_step: float
    acceptance: str
    restoration: bool
    kkt: BarrierKkt
    evaluation: ObjectiveEvaluation | None

class TrustRegionSqpDiagnostics(TypedDict):
    """Inspect one trust region sqp step."""
    mu: float
    radius: float
    normal_step: FloatArray
    tangential_step: FloatArray
    scale: FloatArray
    step_fraction: float
    penalty: float
    predicted_reduction: float
    reduction_ratio: float | None
    accepted: bool
    kkt: BarrierKkt
    evaluation: ObjectiveEvaluation | None

class FilterSqpDiagnostics(TypedDict):
    """Inspect one filter sqp step."""
    starting_point: FloatArray
    trial_point: FloatArray
    trial_objective: float
    trial_violation: float
    radius: float
    step_type: Literal['f', 'h', 'restoration']
    predicted_reduction: float | None
    reduction_ratio: float | None
    accepted: bool
    filter_size: int
    restoration_count: int
    kkt: FilterSqpKkt | None
    evaluation: ObjectiveEvaluation | None

class ReducedHessianSqpDiagnostics(TypedDict):
    """Inspect one reduced hessian sqp step."""
    basic: list[int]
    superbasic: list[int]
    nonbasic: list[int]
    qp_iterations: int
    elastic_weights: FloatArray
    elastic_variables: FloatArray
    multipliers: FloatArray
    penalties: FloatArray
    step_length: float
    optimality_residual: float | None
    evaluation: ObjectiveEvaluation | None

class GeneralizedReducedGradientDiagnostics(TypedDict):
    """Inspect one generalized reduced gradient step."""
    basic: list[int]
    superbasic: list[int]
    slacks: FloatArray
    reduced_gradient_norm: float | None
    newton_iterations: int
    basis_changes: int
    step_length: float
    evaluation: ObjectiveEvaluation | None

class CobyqaDiagnostics(TypedDict):
    """Inspect one cobyqa step."""
    radius: float
    trust_radius: float
    step_kind: Literal['trust-region', 'geometry', 'recenter', 'reduce-radius', 'converged']
    penalty: float
    normal_step: FloatArray | None
    tangential_step: FloatArray | None
    trial_point: FloatArray | None
    predicted_reduction: float | None
    reduction_ratio: float | None
    accepted: bool
    model_center: FloatArray
    interpolation_points: FloatArray | None
    model_gradients: FloatArray | None
    model_hessians: FloatArray | None

class BarrierKkt(TypedDict):
    """Measure primal, dual and complementarity errors for the barrier method."""
    primal: float
    dual: float
    complementarity: float
    scaled_error: float
    barrier_error: float

class FilterSqpKkt(TypedDict):
    """Inspect residuals and multipliers for the original filter problem."""
    primal_residual: float
    stationarity_residual: float
    dual_residual: float
    complementarity_residual: float
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    lower_multipliers: FloatArray
    upper_multipliers: FloatArray

class FilterEntry(TypedDict):
    """Pair a constraint violation with its objective value."""
    violation: float
    objective: float

class ProgramIteration(TypedDict):
    """Describe one simplex pivot, working-set step, predictor-corrector pair or splitting step."""
    iteration: int
    phase: int
    point: FloatArray
    objective_value: float | None
    active_inequalities: list[int]
    basis: list[int]
    at_upper: list[bool] | None
    step_size: float
    tableau: FloatArray | None
    interior_point: QuadraticInteriorPointIteration | None
    admm: AdmmIteration | None

class ProgramResult(TypedDict):
    """Return the original-model candidate and independent numerical optimality or failure evidence."""
    point: FloatArray
    objective_value: float | None
    status: Literal['optimal', 'converged', 'stopped', 'max_iterations', 'infeasible', 'unbounded', 'dual_infeasible', 'no_representable_progress', 'numerical_error']
    success: bool
    feasible: bool | None
    message: str
    n_iterations: int
    phase_one_iterations: int
    phase_one_objective: float | None
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    lower_bound_multipliers: FloatArray
    upper_bound_multipliers: FloatArray
    active_inequalities: BoolArray
    evidence: KktEvidence
    unbounded_ray: FloatArray | None
    dual_infeasibility_ray: FloatArray | None
    optimality_certificate: QuadraticOptimalityCertificate | None
    subproblems: int
    primal_residual: float | None
    dual_residual: float | None
    infeasibility_certificate: InfeasibilityCertificate | None
    minimum_scaled_eigenvalue: float | None
    elapsed_seconds: float
    basis: SimplexBasis | None
    tableau: FloatArray | None
    history: list[ProgramIteration]
    solver_status: OptimizationStatus
    initial_point: FloatArray
    preparation_result: ProgramResult | None
    preparation_program: LinearProgram | None
    infeasibility_candidates: list[InfeasibilityCandidate]

class GradientIteration(TypedDict):
    """Retain local method safeguards and optional derivative matrices with their actual availability."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    gradient: FloatArray | None
    search_direction: FloatArray | None
    step_size: float
    line_search: ScalarLineSearchResult | None
    step_accepted: bool
    descent_fallback: bool
    conjugacy_coefficient: float | None
    line_search_name: str | None
    restarted: bool
    inverse_hessian: FloatArray | None
    hessian: FloatArray | None
    curvature: float | None
    update_applied: bool | None
    projected_gradient_norm: float | None
    counts: EvaluationCounts
    elapsed_seconds: float
    effective_coefficient: float | None
    hessian_shift: float | None
    gradient_record: StencilDerivativeResult | None
    hessian_record: StencilDerivativeResult | None

GradientMethod: TypeAlias = Literal['steepest-descent', 'conjugate-gradient', 'quasi-newton', 'modified-newton']

class GradientOptimizationResult(TypedDict):
    """Return an explicitly selected direction method and independent projected stationarity evidence."""
    method: GradientMethod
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
    elapsed_seconds: float
    history: list[GradientIteration]
    solver_status: OptimizationStatus
    constraint_violation: float | None

Hessian: TypeAlias = Callable[[FloatArray], FloatArray]
class ConvergenceState(TypedDict):
    """Copy the state of one completed iteration for a custom stop rule; constraints is None for the unconstrained gradient methods."""
    iteration: int
    point: FloatArray
    starting_point: FloatArray
    objective_value: float
    starting_objective_value: float
    tolerance: float
    constraints: ConstraintResiduals | None

ConvergenceCallback: TypeAlias = Callable[[ConvergenceState], bool]
ConjugacyCallback: TypeAlias = Callable[[FloatArray, FloatArray, FloatArray], float]
GradientProgress: TypeAlias = Callable[[GradientIteration], bool]

class InnerDifferentialEvolutionOptions(TypedDict, total=False):
    """Control the differential-evolution inner solver: the base seed of its streams and its population controls."""
    seed: int
    population: PopulationOptions
    mutation_factor: float
    crossover_probability: float
    crossover: Literal['whole-vector', 'binomial']
    control: Literal['fixed', 'jde', 'sade']
    learning_period: int
    retain_adaptation: bool

class ConstrainedCommonOptions(TypedDict, total=False):
    """Control the outer budgets, the derivative steps, and the history of every constrained method.

    difference_scheme "one-sided" uses one probe per coordinate in the iteration sweeps, about half the
    rows of "central" (the default). Its error is O(h) and it keeps the steps, so iterates, iteration
    counts, and a status near a tolerance can change. See the native DifferenceScheme.
    """
    max_iterations: int
    max_evaluations: int | None
    gradient_step: float
    jacobian_step: float
    difference_scheme: Literal['central', 'one-sided']
    retain_history: bool
    history_stride: int
    history_limit: int | None

class PenaltyOptions(TypedDict, total=False):
    """Options of the exterior penalty method and the barrier method.

    penalty_function applies only to method "penalty", and barrier_function only to method "barrier".
    None for a transform keeps the native formula. inner_solver None selects differential evolution.
    inner_options needs a named inner_solver and matches it: InnerDifferentialEvolutionOptions,
    QuasiNewtonOptions, LimitedMemoryBfgsOptions, or PatternSearchOptions.
    """
    common: ConstrainedCommonOptions
    initial_penalty_factor: float
    factor_reduction: float
    duality_gap_tolerance: float
    penalty_function: Callable[[FloatArray], ArrayLike] | None
    barrier_function: Callable[[FloatArray], ArrayLike] | None
    equality_penalty_function: Callable[[FloatArray], ArrayLike] | None
    inner_solver: Literal['differential-evolution', 'quasi-newton', 'limited-memory-bfgs', 'pattern-search'] | None
    inner_options: InnerDifferentialEvolutionOptions | QuasiNewtonOptions | LimitedMemoryBfgsOptions | PatternSearchOptions
    reuse_observations: bool
    retain_inner_results: bool
    objective_tolerance: float
    objective_relative_tolerance: float
    stationarity: StationarityOptions | None
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None

class MovingAsymptotesDiagnostics(TypedDict):
    'For quadratic models, constant holds center values and reciprocal coefficients are None.'
    free_coordinates: list[int]
    matching_point: FloatArray
    lower_poles: FloatArray
    upper_poles: FloatArray
    move_lower: FloatArray
    move_upper: FloatArray
    positive_coefficients: FloatArray | None
    negative_coefficients: FloatArray | None
    constant: FloatArray
    inner_iterations: int
    rho: FloatArray | None
    feasible: bool
    objective_change: float
    monotonicity_verified: bool | None

class ConstrainedLimitedMemoryResult(PointOptimizationResult):
    """Identify the actual native limited-memory inner solve and its transformed scalar evidence."""
    method: Literal['limited-memory-bfgs']

class ConstrainedPatternResult(PatternSearchResult):
    """Identify the actual native polling inner solve and its transformed scalar evidence."""
    method: Literal['pattern-search']

class ConstrainedIteration(TypedDict):
    """Keep original physical values separate from optional transformed subproblem results."""
    iteration: int
    point: FloatArray
    objective_value: float
    constraints: ConstraintResiduals
    constraint_violation: float
    stationarity: float | None
    complementarity: float | None
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    penalty_parameter: float
    inner_result: ConstrainedInnerResult | None
    program_result: ProgramResult | None
    approximation_result: MmaSubproblemResult | None
    moving_asymptotes: MovingAsymptotesDiagnostics | None
    gradient_projection: GradientProjectionDiagnostics | None
    diagnostics: InteriorPointDiagnostics | TrustRegionSqpDiagnostics | FilterSqpDiagnostics | ReducedHessianSqpDiagnostics | GeneralizedReducedGradientDiagnostics | CobyqaDiagnostics | None
    feasible_directions: FeasibleDirectionsDiagnostics | None
    counts: EvaluationCounts
    elapsed_seconds: float
    stationarity_threshold: float | None
    duality_gap: float | None
    slp: SlpDiagnostics | None
    sqp: SqpDiagnostics | None
    augmented_lagrangian: AugmentedLagrangianDiagnostics | None
    linearization: ConstraintLinearization | None
    gradient_record: StencilDerivativeResult | None
    constraint_jacobian_record: StencilDerivativeResult | None
    hessian_record: StencilDerivativeResult | None

class ConstrainedOptimizationResult(TypedDict):
    """Report fresh physical endpoint evidence and independently verified first-order conditions."""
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
    kkt: GradientProjectionKkt | None
    barrier_kkt: BarrierKkt | None
    filter_sqp_kkt: FilterSqpKkt | None
    filter_entries: list[FilterEntry]
    restoration_count: int
    radius: float | None
    reduction_ratio: float | None

ConstrainedMethod: TypeAlias = Literal['penalty', 'barrier', 'augmented-lagrangian', 'slp', 'sqp', 'mma', 'feasible-directions', 'gradient-projection', 'interior-point', 'trust-region-sqp', 'filter-sqp', 'reduced-hessian-sqp', 'generalized-reduced-gradient', 'cobyqa']
ConstraintCallback: TypeAlias = Callable[[FloatArray], 'ConstraintResiduals']
ConstrainedProgress: TypeAlias = Callable[[ConstrainedIteration], bool]

class PopulationHistoryOptions(TypedDict, total=False):
    """Retain optional population rows and variation evidence independently of model work."""
    retain: bool
    stride: int
    limit: int | None
    populations: bool
    algorithm_details: bool

class PopulationOptions(TypedDict, total=False):
    """Control hard callback budgets, native initialization, and objective-spread termination."""
    population_size: int
    max_iterations: int
    max_evaluations: int
    population_tolerance: float | None
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    sampling: Literal['uniform', 'latin-hypercube']
    retain_populations: bool
    history: PopulationHistoryOptions
    evaluation_budget: EvaluationBudget | None
    convergence_options: PopulationConvergenceOptions
    objective_threshold: float | None

class DifferentialEvolutionOptions(TypedDict, total=False):
    """Select whole-vector or coordinate crossover after feasible native differential mutation."""
    population: PopulationOptions
    mutation_factor: float
    crossover_probability: float
    crossover: Literal['whole-vector', 'binomial']
    control: Literal['fixed', 'jde', 'sade']
    learning_period: int
    retain_adaptation: bool

class ExplicitVelocityBounds(TypedDict):
    """Give finite ordered lower and upper velocity fractions of each coordinate width."""
    lower: ArrayLike
    upper: ArrayLike

class ParticleSwarmOptions(TypedDict, total=False):
    """Control particle movement and memories; supplied velocity bounds are fractions of coordinate widths."""
    population: PopulationOptions
    inertia: float
    cognitive: float
    social: float
    coefficients: Literal['fixed', 'signed-uniform', 'positive-uniform']
    velocity_bounds: ArrayLike | ExplicitVelocityBounds

class LaplaceCrossoverOptions(TypedDict, total=False):
    """Set the location and continuous and integer scales of Laplace crossover."""
    location: float
    scale: float
    integer_scale: float

class PowerMutationOptions(TypedDict, total=False):
    """Set the continuous and integer exponents of power mutation."""
    exponent: float
    integer_exponent: float

class GeneticAlgorithmOptions(TypedDict, total=False):
    """Control native selection, variation, and age-based survival with explicit alternatives."""
    population: PopulationOptions
    crossover_rate: float
    mutation_rate: float
    maximum_population_age: int
    fitness_exponent: float
    rank_fitness: bool
    tournament_size: int
    crossover: Literal['heuristic', 'arithmetic', 'variable-exchange', 'laplace']
    mutation: Literal['uniform', 'power']
    crossover_options: LaplaceCrossoverOptions
    mutation_options: PowerMutationOptions
    gaussian_mutation_scale: float
    reuse_equal_designs: bool

class ScalarPopulation(TypedDict):
    """Keep evaluated finite designs aligned with finite scalars or explicit invalid markers."""
    points: FloatArray
    objectives: list[float | None]

class DifferentialEvolutionAdaptation(TypedDict):
    """Keep the controls used for each trial and the evidence for the next generation."""
    mutation_factors: list[float]
    crossover_probabilities: list[float]
    member_mutation_factors: list[float] | None
    member_crossover_probabilities: list[float] | None
    attraction_factors: list[float] | None
    strategy_probabilities: list[float] | None
    crossover_means: list[float] | None
    strategy_attempts: list[list[int]] | None
    strategy_successes: list[list[int]] | None

class DifferentialEvolutionDetails(TypedDict):
    """Retain mutation sources, feasible donors, crossover choices, and strict replacements."""
    kind: Literal['differential-evolution']
    starting_population: FloatArray
    donor_indices: list[list[int]]
    strategy_indices: list[int] | None
    starting_best_index: int | None
    adaptation: DifferentialEvolutionAdaptation | None
    base_vectors: FloatArray
    difference_vectors: FloatArray
    donors: FloatArray
    trials: FloatArray
    trial_evaluations: list[ObjectiveEvaluation | None] | None
    donor_coordinates: BoolArray
    recombination_factors: FloatArray
    accepted: list[bool]
    forced_coordinates: list[int | None]

class ParticleSwarmDetails(TypedDict):
    """Retain physical movement and personal/global memories before and after a generation."""
    kind: Literal['particle-swarm']
    starting_population: FloatArray
    velocities: FloatArray
    starting_personal_best: FloatArray
    starting_global_best: FloatArray | None
    personal_best: ScalarPopulation
    improved: list[bool]

class GeneticDetails(TypedDict):
    """Retain the distinct parent-selection, crossover, mutation, and survival stages."""
    kind: Literal['genetic-algorithm']
    starting_population: FloatArray
    fitness: list[float]
    parent_indices: list[list[int]]
    offspring: FloatArray
    candidates: FloatArray
    crossed: list[bool]
    crossover_factors: list[float]
    mutated: list[bool]
    mutation_factors: list[float]
    accepted: list[bool]
    ages: list[int]
    evaluation_is_reused: list[bool]

PopulationMethod: TypeAlias = Literal['differential-evolution', 'particle-swarm', 'genetic-algorithm']

class CovarianceMatrixAdaptationDetails(TypedDict):
    """Retain native free-coordinate covariance updates and selected parent evidence."""
    kind: Literal['covariance-matrix-adaptation']
    free_indices: list[int]
    starting_mean: FloatArray
    mean: FloatArray
    starting_covariance: FloatArray
    covariance: FloatArray
    starting_step_size: float
    step_size: float
    covariance_path: FloatArray
    step_size_path: FloatArray
    selected_indices: list[int]
    recombination_weights: list[float]
class EschOptions(TypedDict, total=False):
    """Control the evolutionary strategy with Cauchy distribution (ESCH).

    Keep at least two parents (default 40) and generate at least one child (default 60).
    Smaller populations cost less but can lose diversity. The positive finite cauchy_scale
    gives the scale relative to each coordinate width (default 0.1). Smaller values
    concentrate replacements near the interval midpoint. mutation_count defaults to
    one tenth of the offspring count times the number of free coordinates, rounded up.
    Zero permits only recombination of existing coordinate values.

    Nonnegative limits default to 200 generations and 100000 combined callback rows.
    In solve, set evaluation_budget on the workflow. Use feasibility for constraint
    selection and merit controls. ESCH evaluates all rows and rounds integer ties to even.
    """
    population_size: int
    offspring_count: int
    mutation_count: int | None
    cauchy_scale: float
    max_iterations: int
    max_evaluations: int
    evaluation_budget: EvaluationBudget | None
    history: PopulationHistoryOptions


class EschDetails(TypedDict):
    """Replay crossover, mutation and selection for the evaluated offspring.

    Each zero-based parent pair indexes starting_population. Each crossover point counts
    leading coordinates from the first parent. Apply mutation_values to offspring at
    successive (row, coordinate) pairs in mutation_indices to recover mutated.
    survivor_indices select rows from starting_population followed by mutated.
    """
    kind: Literal['esch']
    starting_population: FloatArray
    parent_indices: NDArray[np.uintp]
    crossover_points: list[int]
    offspring: FloatArray
    mutation_indices: NDArray[np.uintp]
    mutation_values: list[float]
    mutated: FloatArray
    offspring_objectives: list[float]
    offspring_constraint_excess: list[float]
    survivor_indices: list[int]


class ControlledRandomSearchOptions(TypedDict, total=False):
    """Set the population size, search limits and history of controlled random search."""
    population_size: int | None
    max_iterations: int
    max_evaluations: int
    evaluation_budget: EvaluationBudget | None
    history: PopulationHistoryOptions

class ControlledRandomSearchDetails(TypedDict):
    """Identify the simplex, the reflection, any local mutation and the replacement decision."""
    kind: Literal['controlled-random-search']
    starting_population: FloatArray
    simplex_indices: list[int]
    worst_index: int
    trials: FloatArray
    trial_objectives: list[float]
    trial_constraint_excess: list[float]
    accepted: bool

class StochasticRankingEvolutionStrategyOptions(TypedDict, total=False):
    """Choose the strategy, parent count and probability of comparing objectives for an infeasible pair."""
    population: PopulationOptions
    variant: Literal['isres', 'sres']
    parent_count: int | None
    objective_probability: float

class StochasticRankingEvolutionStrategyDetails(TypedDict):
    """Index the starting rows in parent rank order. Step sizes and excess norms describe offspring."""
    kind: Literal['stochastic-ranking-evolution-strategy']
    starting_population: FloatArray
    selected_indices: list[int]
    step_sizes: FloatArray
    ranking_violation: FloatArray

class NaturalEvolutionStrategyOptions(TypedDict, total=False):
    """Control the Gaussian distribution, generation limits and observation history."""
    covariance: Literal['full', 'separable']
    initial_step_size: float
    population_size: int | None
    max_iterations: int
    max_evaluations: int
    evaluation_budget: EvaluationBudget | None
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    retain_populations: bool
    history: PopulationHistoryOptions

class NaturalEvolutionStrategyDetails(TypedDict):
    """Record the normal draws, rank weights and distribution update in normalized free coordinates."""
    kind: Literal['natural-evolution-strategy']
    free_indices: list[int]
    natural_samples: FloatArray
    utilities: FloatArray
    starting_mean: FloatArray
    mean: FloatArray
    starting_step_size: float
    step_size: float
    starting_shape_factor: FloatArray
    shape_factor: FloatArray

class ArtificialBeeColonyOptions(TypedDict, total=False):
    """Set colony controls and the failure limit for replacing a stalled source."""
    population: PopulationOptions
    limit: int | None


class ArtificialBeeColonyDetails(TypedDict):
    """Record each bee's trial and decision, then the scout replacement and failure counts."""
    kind: Literal['artificial-bee-colony']
    starting_population: FloatArray
    employed_trials: FloatArray
    employed_accepted: list[bool]
    onlooker_probabilities: list[float]
    onlooker_sources: list[int]
    onlooker_trials: FloatArray
    onlooker_accepted: list[bool]
    scout_source: int | None
    failures: list[int]

class AntColonyOptions(TypedDict, total=False):
    """Sample ants around rank-selected designs in a continuous box.

    The archive holds at least two designs. Each generation draws at least one ant.
    Positive q sets the rank scale. Positive xi scales mean projected distances.
    Rotation adapts directions to the archive when its offsets span the free coordinates.
    """
    archive_size: int
    ants: int
    q: float
    xi: float
    rotate: bool
    max_iterations: int
    max_evaluations: int
    evaluation_budget: EvaluationBudget | None
    retain_populations: bool
    history: PopulationHistoryOptions


class AntColonyDetails(TypedDict):
    """Record the ranked archive, Gaussian kernels and evaluated trials.

    Each ant selects one zero-based row of starting_population. Each direction
    matrix stores one sampling direction per row in normalized free coordinates.
    None indicates fixed axes. Trial rows include designs outside the next archive.
    """
    kind: Literal['ant-colony']
    starting_population: FloatArray
    rank_probabilities: FloatArray
    center_indices: list[int]
    directions: list[FloatArray] | None
    standard_deviations: FloatArray
    trials: FloatArray
    trial_objectives: FloatArray
    trial_constraint_excess: FloatArray
    trial_evaluations: list[ObjectiveEvaluation | None] | None

PopulationDetails: TypeAlias = EschDetails | ControlledRandomSearchDetails | StochasticRankingEvolutionStrategyDetails | NaturalEvolutionStrategyDetails | ArtificialBeeColonyDetails | AntColonyDetails | DifferentialEvolutionDetails | ParticleSwarmDetails | GeneticDetails | CovarianceMatrixAdaptationDetails

class PopulationIteration(TypedDict):
    """Describe completed native generation work and optional aligned algorithm evidence."""
    iteration: int
    point: FloatArray | None
    objective_value: float | None
    evaluations: int
    invalid_evaluations: int
    elapsed_seconds: float
    population: ScalarPopulation | None
    details: PopulationDetails | None

class CovarianceMatrixAdaptationRun(TypedDict):
    """Report one local run under the shared iteration and evaluation limits."""
    regime: Literal['initial', 'large', 'small']
    population_size: int
    initial_step_size: float
    status: OptimizationStatus
    best_value: float | None
    evaluations: int
    n_iterations: int

class PopulationResultFields(TypedDict):
    """Hold the fields of every scalar population result: the best finite observation, native stop reason, and exact work."""
    random_algorithm: str
    point: FloatArray | None
    objective_value: float | None
    status: OptimizationStatus
    success: bool
    feasible: bool | None
    n_iterations: int
    evaluations: int
    invalid_evaluations: int
    elapsed_seconds: float
    initial_population: ScalarPopulation | None
    final_population: ScalarPopulation | None
    history: list[PopulationIteration]
    restart_summaries: list[CovarianceMatrixAdaptationRun]
    solver_status: PopulationStop
    qualification_available: bool
    counts: EvaluationCounts
    planned_initial_population: FloatArray | None
    initial_rng_state: ChaChaGeneratorState | None

class PopulationResult(PopulationResultFields):
    """Return a scalar population result with its method and seed provenance."""
    method: PopulationMethod | Literal['covariance-matrix-adaptation', 'sampling']
    seed: int

PopulationProgress: TypeAlias = Callable[[PopulationIteration], bool]

class XRayWorkPlan(TypedDict):
    """Retain native preflight work and the explicit cooperative deadline limitation."""
    source_mode: Literal['model', 'stored']
    per_pair_counts: list[int]
    pairs: list[list[int]]
    samples_per_pair: int
    sample_count: int
    evaluation_count: int
    figure_count: int
    numeric_channel_layout: list[XRayNumericChannelLayout]
    retained_numeric_bytes: int

class XRayStoredBoxResult(TypedDict):
    """Describes trimming of existing observations without model or sampler work.

    Counts and purity concern stored rows only. The box does not certify unseen designs.
    """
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

class XRayStoredTrimEvidence(XRayStoredBoxResult):
    """Describe a stored trim that a native worker optimization job returned."""
    kind: Literal['stored-trim']
    progress: XRayProgress | None

class XRayProjection(TypedDict, Generic[MetadataT]):
    """Keep raw normalized deficits, performance activation, optional measures, metadata, and markers aligned."""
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

class XRayEvaluator(Protocol[MetadataT]):
    """Evaluate sample rows and retain the exact optional metadata type."""

    def __call__(self, samples: FloatArray, /) -> 'DesignEvaluation | XRayEvaluation[MetadataT]':
        """Return aligned normalized deficits, with optional raw measures and metadata."""
        ...

class SvmClassifierOptions(TypedDict, total=False):
    """Control native support-vector dual fitting with explicit kernel and convergence choices."""
    kernel: Literal['linear', 'radial-basis', 'polynomial']
    c: float
    gamma: float | None
    degree: int
    coefficient: float
    standardize: bool
    balance_classes: bool
    nu: float
    tolerance: float
    maximum_iterations: int
    allow_nonconvergence: bool
    retain_history: bool
    hyperparameter_trials: int | None
    search_seed: int
    workers: int
    search_validation: SvmSearchValidation

class LogisticClassifierOptions(TypedDict, total=False):
    """Control native damped-Newton logistic fitting and optional objective history."""
    ridge: float
    maximum_iterations: int
    gradient_tolerance: float
    standardize: bool
    balance_classes: bool
    retain_history: bool

class ClassificationPrediction(TypedDict):
    """Return copied Boolean labels, positive-for-true scores, and optional model probabilities."""
    labels: BoolArray
    decision: FloatArray
    probability_true: FloatArray | None

class SvmFitDiagnostics(TypedDict):
    """Keep dual convergence, equality preservation, and one-class boundary evidence explicit."""
    kind: Literal['svm']
    converged: bool
    iterations: int
    kkt_gap: float
    dual_objective: float
    equality_residual: float
    one_class_label: bool | None
    gap_history: list[float] | None
    support_vectors: int
    box_constraint: float | None
    kernel_scale: float
    search_score: float | None
    training_score: float | None
    search_trials: int
    estimator_fits: int
    folds: NDArray[np.uintp] | None

class LogisticFitDiagnostics(TypedDict):
    """Keep cross-entropy stationarity and constant one-label behavior explicit."""
    kind: Literal['logistic']
    converged: bool
    iterations: int
    gradient_norm: float
    objective_history: list[float] | None
    constant_class: bool | None
ClassifierKind: TypeAlias = Literal['svm', 'logistic']
ClassifierOptions: TypeAlias = SvmClassifierOptions | LogisticClassifierOptions
ClassifierFitDiagnostics: TypeAlias = SvmFitDiagnostics | LogisticFitDiagnostics

class StencilOptions(TypedDict, total=False):
    """Options of a stencil derivative: offsets, steps, bounds, the model-row budget, and the retained trace."""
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
    """Retain requested offsets and steps, actual fitted probes, and minimum applied reciprocal condition."""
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
    """Finite-difference coefficients with a conditioning estimate of their moment system."""
    coefficients: FloatArray
    reciprocal_condition: float
    ill_conditioned: bool

class SignalDerivativeResult(TypedDict):
    """Derivative of a signal with the worst conditioning estimate of the stencils used."""
    values: FloatArray
    minimum_reciprocal_condition: float
    ill_conditioned: bool
StencilModel: TypeAlias = Callable[[FloatArray], 'Sequence[ArrayLike] | FunctionEvaluation']
StencilAdapter: TypeAlias = Callable[[StencilModel, FloatArray], 'Sequence[ArrayLike] | FunctionEvaluation']

class DistanceOptions(TypedDict, total=False):
    """Distance metric and its optional parameters, for `PreparedDistanceMetric`."""
    metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation', 'minkowski', 'seuclidean', 'mahalanobis']
    power: float | None
    variance: ArrayLike | None
    inverse_covariance: ArrayLike | None

class DirectDistanceParameters(TypedDict):
    """Effective metric that needs no parameter."""
    metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation']

class MinkowskiDistanceParameters(TypedDict):
    """Effective Minkowski metric with its power."""
    metric: Literal['minkowski']
    power: float

class StandardizedDistanceParameters(TypedDict):
    """Effective standardized Euclidean metric with its per-coordinate variances."""
    metric: Literal['seuclidean']
    variance: FloatArray

class MahalanobisDistanceParameters(TypedDict):
    """Effective Mahalanobis metric with its inverse covariance matrix."""
    metric: Literal['mahalanobis']
    inverse_covariance: FloatArray
EffectiveDistanceMetric: TypeAlias = DirectDistanceParameters | MinkowskiDistanceParameters | StandardizedDistanceParameters | MahalanobisDistanceParameters
RegionIndexArray: TypeAlias = NDArray[np.uintp]

class RegionMetricSource(DistanceOptions, total=False):
    """Distance metric whose parameters are supplied or pooled from the sample rows."""
    source: Literal['supplied', 'pooled']

class DistanceFunction(Protocol):
    """Return the distances from every row of ``first`` to every row of ``second`` (a custom metric).

    The selectors pass two float64 blocks of shape ``(n_first, d)`` and ``(n_second, d)`` in the coordinates of
    the operation, after any normalization. The function returns ``(n_first, n_second)`` finite nonnegative
    distances. Each entry must depend only on its own two rows, because the block size is not part of the contract.
    """

    def __call__(self, first: FloatArray, second: FloatArray, /) -> ArrayLike:
        """Return the distance matrix of the two copied blocks."""
        ...

class RegionDistanceOptions(TypedDict, total=False):
    """Describe the metric of one selector: a metric record or a Python distance function."""
    metric: RegionMetricSource | DistanceFunction

class PointDistanceOptions(TypedDict, total=False):
    """Options of `select_max_distance` and `sort_min_distance`."""
    normalize_dimensions: bool
    distance: RegionDistanceOptions

class BoundarySelectionOptions(TypedDict, total=False):
    """Describe the metric records and distance functions whose selections form the union."""
    metrics: Sequence[RegionMetricSource | DistanceFunction]
    maximum_pairwise_distances: int | None

class BoundarySelectionResult(TypedDict):
    """Result of a boundary selection: the selected rows, the distance work, and the metrics used."""
    selected: BoolArray
    pairwise_evaluations: int
    distance_blocks: int
    effective_metrics: list[EffectiveDistanceMetric]
    elapsed_seconds: float

class SelectMaxDistanceResult(TypedDict):
    """Result of `select_max_distance`: the selected query rows, their distances, and the work."""
    indices: RegionIndexArray
    nearest_distances: FloatArray
    distance_evaluations: int
    effective_metric: EffectiveDistanceMetric | None
    normalization: DesignBox | None
    elapsed_seconds: float

class DistancePathResult(TypedDict):
    """Result of `sort_min_distance`: the best tested path, its segment distances, and the work."""
    order: RegionIndexArray
    path_distance: FloatArray
    starts_tested: int
    distance_evaluations: int
    effective_metric: EffectiveDistanceMetric | None
    normalization: DesignBox | None
    elapsed_seconds: float

class RegionLineSearchOptions(TypedDict, total=False):
    """Options of `region_limit_line_search`."""
    max_iterations: int
    first_search: Literal['bracketing', 'linear', 'none']
    tolerance: float | None
    retain_history: bool
    batched_first_search: bool

class RegionLineSearchHistory(TypedDict):
    """Every row that the criterion evaluated, in call order."""
    points: FloatArray
    steps: FloatArray
    states: BoolArray
    ray_indices: RegionIndexArray
    phases: list[Literal['initial', 'probe', 'refinement']]

class RegionLineSearchResult(TypedDict):
    """Result of `region_limit_line_search`, one entry per ray."""
    inside_step: FloatArray
    outside_step: FloatArray | None
    maximum_step: FloatArray
    initial_state: BoolArray | None
    box_boundary_probed: BoolArray
    criterion_calls: int
    criterion_rows: int
    evaluations_per_ray: RegionIndexArray
    refinement_iterations: RegionIndexArray
    termination: list[Literal['box-boundary-only', 'no-sampled-change', 'initial-search-limit', 'tolerance-reached', 'refinement-limit', 'precision-limit']]
    history: RegionLineSearchHistory | None
    elapsed_seconds: float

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

class FixedVariableDesignData(TypedDict):
    """Native reduced vectors and remapped component groups; unavailable vectors remain None."""
    lower_bound: FloatArray | None
    upper_bound: FloatArray | None
    initial_design: FloatArray | None
    component_indices: list[list[int]]
FunctionalCurveHandle: TypeAlias = 'InterpolationCurve | FunctionalCurve'
FunctionalModel: TypeAlias = 'Callable[[list[list[FunctionalCurveHandle]]], MappingResponse]'
InterpolatorFactory: TypeAlias = Callable[[FloatArray, FloatArray], Callable[[FloatArray], ArrayLike]]

class ContinuousMappingOptions(TypedDict, total=False):
    """Native node placement, prescribed support, interpolation, and component expansion controls."""
    number_of_free_interpolation_nodes: int | Sequence[int]
    fixed_point_locations: ArrayLike | None
    fixed_point_values: ArrayLike | None
    component_indices: Sequence[Sequence[int]]
    interpolation_method: Literal['pchip', 'linear']
    extrapolate: bool
    free_interpolation_nodes: Sequence[ArrayLike] | None

class ContinuousMappingSetup(TypedDict):
    """Functional mapping and copied bounds, starting values, and component groups expanded over free nodes."""
    mapping: ContinuousVariableMapping
    functional_bounds: FloatArray
    initial_design: FloatArray
    component_indices: list[list[int]]

class LatinCoordinateDescentOptions(TypedDict, total=False):
    """Positive coordinate-swap and consecutive rejected-swap budgets."""
    maximum_swaps: int
    maximum_stall: int

class LatinHypercubeOptions(TypedDict, total=False):
    """Native coordinate stratification, candidate ranking, and discrepancy-search controls."""
    scramble: bool
    strength: Literal[1, 2]
    criterion: Literal['none', 'maximin', 'correlation']
    iterations: int
    optimization: Literal['none'] | LatinCoordinateDescentOptions | LatinLloydOptimization | None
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
    thinning_criterion: Literal['last', 'max-distance']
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
    line_search_first_search: Literal['bracketing', 'linear', 'none']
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
    proposal: Literal['directional', 'ball-walk-shell']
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
    termination: Literal['sample-count-reached', 'initialization-failed']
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
LloydTermination: TypeAlias = Literal['tolerance-satisfied', 'maximum-iterations', 'maximum-geometry-work', 'maximum-vertices', 'no-samples', 'no-free-coordinates', 'degenerate-geometry', 'numerical-geometry']

class LloydOptions(TypedDict, total=False):
    """Native modified Lloyd stopping, numerical geometry, resource, and evidence controls."""
    maximum_iterations: int
    tolerance: float
    maximum_geometry_work: int
    maximum_vertices: int
    geometry_tolerance: float
    minimum_reciprocal_condition: float
    voronoi_mode: Literal['scipy-mean-site', 'input-sites']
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
    voronoi_mode: Literal['scipy-mean-site', 'input-sites']
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_geometry: bool

class LatinLloydOptimization(TypedDict):
    """Select native modified Lloyd relaxation instead of coordinate descent."""
    method: Literal['lloyd']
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
SystemT = TypeVar('SystemT')
FeasibilityT = TypeVar('FeasibilityT')
PerformanceT = TypeVar('PerformanceT')
OutputT = TypeVar('OutputT')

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

class ScalarizationOptions(TypedDict, total=False):
    """Weights and response targets of a scalarization."""
    weights: ArrayLike | None
    normalization: ArrayLike | None
    nominal: ArrayLike | None
    lower: ArrayLike | None
    upper: ArrayLike | None

class ObjectiveBaseTerms(TypedDict):
    """Hold the four weighted term matrices and the per-column masks of the defined (not NaN) targets."""
    raw: FloatArray
    nominal: FloatArray
    lower: FloatArray
    upper: FloatArray
    has_nominal: BoolArray
    has_lower: BoolArray
    has_upper: BoolArray

class ScalarizationResult(TypedDict):
    """Scores of `scalarize` and, optionally, the selected terms that produced them."""
    values: FloatArray
    selected_terms: FloatArray | None

class GoldenSectionOptions(TypedDict, total=False):
    """Options of `golden_section_search`: expansion, contraction, golden-section refinement, and guarded interpolation."""
    max_iterations: int
    sectioning_relative_tolerance: float
    initial_step_relative_factor: float
    bracketing_update_factor: float
    retain_history: bool
    initial_step: float

class BacktrackingOptions(TypedDict, total=False):
    """Options of `backtracking_search`: Armijo sufficient decrease along a finite descent direction."""
    sufficient_decrease_fraction: float
    step_contraction_factor: float
    max_iterations: int
    retain_history: bool
    initial_step: float

class StrongWolfeOptions(TypedDict, total=False):
    """Set the decrease and curvature tests for a strong Wolfe search."""
    sufficient_decrease_fraction: float
    curvature_fraction: float
    initial_step: float
    max_iterations: int
    retain_history: bool

class ApproximateWolfeOptions(StrongWolfeOptions, total=False):
    """Allow a relative value tolerance for the approximate Wolfe test."""
    relative_value_tolerance: float

class ScalarLineSearchIteration(TypedDict):
    """One evaluated trial of a scalar line search, with its phase and working interval."""
    iteration: int
    phase: str
    step_size: float
    point: FloatArray
    objective_value: float | None
    directional_derivative: NotRequired[float | None]
    working_interval: tuple[float, float]

class ScalarLineSearchResult(TypedDict):
    """Selected step of a scalar line search with its interval or sufficient-decrease evidence."""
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
    n_gradient_evaluations: int | None
    acceptance_condition: Literal['strong-wolfe', 'wolfe', 'approximate-wolfe', 'bound-endpoint'] | None
    wolfe_options: StrongWolfeOptions | ApproximateWolfeOptions | None
    accepted_trial: ScalarLineSearchIteration | None
    last_rejected_trial: ScalarLineSearchIteration | None
    accepted_evaluation: ObjectiveEvaluation | None

class LocalGoldenSectionOptions(GoldenSectionOptions, total=False):
    """Select nested golden-section controls; omitted kind retains the native default."""
    kind: Literal['golden-section']

class LocalBacktrackingOptions(BacktrackingOptions):
    """Select nested Armijo controls with the required native policy discriminator."""
    kind: Literal['backtracking-search']

class LocalStrongWolfeOptions(StrongWolfeOptions):
    """Select the strong Wolfe tests for a smooth solver."""
    kind: Literal['strong-wolfe-search']

class LocalApproximateWolfeOptions(ApproximateWolfeOptions):
    """Select ordinary or approximate Wolfe acceptance for a smooth solver."""
    kind: Literal['approximate-wolfe-search']

class LocalOptions(TypedDict, total=False):
    """Control bounded local gradient work, native line policy, and optional diagnostic retention; evaluation applies only to optimize_gradient with constraints."""
    max_iterations: int
    max_evaluations: int | None
    objective_tolerance: float
    gradient_tolerance: float
    gradient_step: CoordinateControl
    normalize_direction: bool
    line_search: LocalGoldenSectionOptions | LocalBacktrackingOptions | LocalStrongWolfeOptions | LocalApproximateWolfeOptions
    retain_history: bool
    retain_derivatives: bool
    retain_line_search: bool
    history_stride: int
    history_limit: int | None
    typical_x: CoordinateControl
    objective_relative_tolerance: float
    gradient_relative_points: ArrayLike | None
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool
    evaluation: EvaluationOptions

class ConjugateGradientOptions(LocalOptions, total=False):
    """Choose the conjugacy coefficient and an optional Powell restart."""
    beta: Literal['fletcher-reeves', 'polak-ribiere-plus', 'hestenes-stiefel', 'dai-yuan', 'hager-zhang']
    restart: Literal['none', 'powell']

class QuasiNewtonOptions(LocalOptions, total=False):
    """Select the inverse Hessian update and its curvature threshold.

    The native default keeps the rank-two form for BFGS. DFP uses the product form by default.
    """
    update: Literal['bfgs', 'dfp']
    inverse_update_form: Literal['product', 'rank-two']
    curvature_tolerance: float

HessianDifferences: TypeAlias = Literal['objective-four-probe', 'objective-two-probe', 'gradient-differences']

class ModifiedNewtonOptions(LocalOptions, total=False):
    """Add the finite-difference Hessian controls that only the modified Newton method reads; another method raises ValueError for them."""
    hessian_step: CoordinateControl
    hessian_relative_points: ArrayLike | None
    hessian_differences: HessianDifferences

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
class GradientLineSearchGenerator(Protocol):
    """Request a counted gradient with ('trial_gradient', point) or a value with a bare point."""

    def send(self, value: float | FloatArray, /) -> FloatArray | tuple[Literal['trial_gradient'], FloatArray]:
        """Receive the requested scalar or gradient and issue the next request."""
        ...

    def close(self) -> CustomLineSearchChoice | None:
        """Close the suspended search."""
        ...

MeritLineSearch: TypeAlias = Callable[[FloatArray, FloatArray, float], CustomLineSearchChoice | CustomLineSearchGenerator]
CustomLineSearch: TypeAlias = Callable[[FloatArray, FloatArray, float], CustomLineSearchChoice | CustomLineSearchGenerator | GradientLineSearchGenerator]
OptimizationStatus: TypeAlias = Literal['converged', 'optimal', 'objective_threshold', 'max_iterations', 'max_evaluations', 'infeasible', 'unbounded', 'dual_infeasible', 'no_feasible_step', 'no_representable_progress', 'stalled', 'residual_stationary', 'pool_size_stable', 'stopped', 'numerical_error', 'evaluations_completed', 'no_finite_candidate', 'final_objective_threshold_failed', 'rejected_design', 'final_feasibility_failed', 'best_feasible_selected', 'max_model_fits', 'max_acquisition_rows']

class AugmentedLagrangianOptions(TypedDict, total=False):
    """Options of the Powell-Hestenes-Rockafellar augmented Lagrangian method.

    inner_solver None selects quasi-Newton. inner_options follows the rule of PenaltyOptions.
    """
    common: ConstrainedCommonOptions
    initial_penalty: float
    maximum_penalty: float
    penalty_growth: float
    required_progress: float
    stationarity_tolerance: float
    complementarity_tolerance: float
    convergence_callback_tolerance: float
    inner_solver: Literal['differential-evolution', 'quasi-newton', 'limited-memory-bfgs', 'pattern-search'] | None
    inner_options: InnerDifferentialEvolutionOptions | QuasiNewtonOptions | LimitedMemoryBfgsOptions | PatternSearchOptions
    reuse_observations: bool
    retain_inner_results: bool

class SlpOptions(TypedDict, total=False):
    """Options of sequential linear programming: elastic linear models inside adaptive move limits."""
    common: ConstrainedCommonOptions
    move_limit: float
    relative_move_limit: bool
    move_limit_update: float
    minimum_move_limit: float
    initial_penalty_weight: float
    optimality_tolerance: float
    simplex_options: SimplexOptions
    objective_tolerance: float
    objective_relative_tolerance: float
    stationarity: StationarityOptions | None
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_derivative_records: bool
    retain_derivatives: bool

class FiniteDifferenceHessianOptions(TypedDict, total=False):
    """Select the finite-difference SQP Hessian; omitted kind selects this choice."""
    kind: Literal['finite-differences']
    step: float
    relative_points: ArrayLike | None

class DampedBfgsHessianOptions(TypedDict):
    """Select the damped BFGS SQP Hessian, built from gradient differences."""
    kind: Literal['damped-bfgs']

class SqpOptions(TypedDict, total=False):
    """Options of sequential quadratic programming: curvature-checked quadratic models and merit searches."""
    common: ConstrainedCommonOptions
    hessian: FiniteDifferenceHessianOptions | DampedBfgsHessianOptions
    curvature_policy: Literal['diagonal-shift', 'strict']
    minimum_subproblem_curvature: float
    normalize_direction: bool
    initial_inequality_multipliers: ArrayLike | None
    initial_equality_multipliers: ArrayLike | None
    quadratic_program_options: ActiveSetOptions
    line_search_options: LocalGoldenSectionOptions | LocalBacktrackingOptions
    objective_tolerance: float
    objective_relative_tolerance: float
    stationarity: StationarityOptions | None
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_derivative_records: bool
    retain_derivatives: bool

class MovingAsymptotesOptions(TypedDict, total=False):
    """The default uses reciprocal models. Quadratic models require conservative globalization."""
    common: ConstrainedCommonOptions
    approximation: Literal['mma', 'quadratic']
    initial_asymptote_fraction: float
    asymptote_update: float
    asymptote_relaxation_exponent: float
    move_limit_fraction: float
    asymptote_distance_bounds: tuple[float, float]
    raa0: float
    globalization: Literal['none', 'conservative']
    max_inner_iterations: int
    artificial_linear_cost: float
    artificial_quadratic_cost: float
    subproblem_tolerance: float
    subproblem_max_iterations: int
    objective_tolerance: float
    objective_relative_tolerance: float
    stationarity: StationarityOptions | None
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_derivative_records: bool
    retain_derivatives: bool

class FeasibleStartOptions(TypedDict, total=False):
    """Options of `find_feasible_start`: residual-only recovery, optionally of a strictly interior inequality start."""
    inner_solver: Literal['limited-memory-bfgs', 'pattern-search']
    inner_options: LimitedMemoryBfgsOptions | PatternSearchOptions
    random_restarts: int
    random_seed: int
    max_evaluations: int | None
    strict_margin: float
    retain_history: bool
    equality_residual_weight: float

class CustomInnerResult(TypedDict):
    """Endpoint of a custom bounded inner optimizer; its status is not physical convergence evidence."""
    method: Literal['custom']
    point: FloatArray
    status: OptimizationStatus
    n_iterations: int | None
    message: str

class ConstrainedDifferentialEvolutionResult(PopulationResultFields):
    """Identify a native differential-evolution inner solve. Its stream comes from the base seed, so it holds no seed."""
    method: Literal['differential-evolution']

ConstrainedInnerResult: TypeAlias = ConstrainedDifferentialEvolutionResult | GradientOptimizationResult | ConstrainedLimitedMemoryResult | ConstrainedPatternResult | CustomInnerResult

class FeasibleStartResult(TypedDict):
    """Return recovery evidence. A denied final observation leaves feasibility unavailable and cannot establish success."""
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

class CovarianceMatrixAdaptationOptions(TypedDict, total=False):
    """Options of `covariance_matrix_adaptation`."""
    max_iterations: int
    max_evaluations: int
    population_size: int | None
    initial_step_size: float
    point_tolerance: float
    objective_tolerance: float
    covariance: Literal['full', 'diagonal']
    restarts: Literal['none', 'ipop', 'bipop']
    max_restarts: int
    boundary_repair: Literal['mirrored', 'clipped']
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    retain_populations: bool
    history: PopulationHistoryOptions
    evaluation_budget: EvaluationBudget | None

class BruteForceOptions(TypedDict, total=False):
    """Options of `brute_force_sampling` (direct sampling)."""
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

class HypervolumeTarget(TypedDict):
    """Stop Pareto search when its archive hypervolume up to reference_point reaches target.

    reference_point holds one finite value per minimized objective. target is positive and finite.
    """
    reference_point: ArrayLike
    target: float

class HypervolumeOptions(TypedDict, total=False):
    """Control the target hypervolume of a Pareto search.

    All Booleans default to False and workers defaults to one, the exact slicing on one thread.
    workers above one computes the top-level slices of four or more objectives on threads without
    changing the value. remove_dominated_rows, remove_contained_section_rows, and dimension_sweep
    keep the exact measure, but their sums have other terms, so the last bits can differ.
    """
    remove_dominated_rows: bool
    remove_contained_section_rows: bool
    dimension_sweep: bool
    workers: int

class ParetoSearchOptions(TypedDict, total=False):
    """Options of `pareto_search`. Every objective is minimized in its own units.

    hypervolume_target=None (default) runs without a target. A reached target ends the search with
    status objective_threshold and success. An archive stall, the convergence test of the search,
    reports status converged and success for a nonempty feasible archive.
    """
    population_size: int
    offspring_size: int | None
    max_iterations: int
    max_evaluations: int
    crossover_rate: float
    mutation_rate: float
    mutation_scale: float
    max_stall_iterations: int
    front_tolerance: float
    survival: Literal['crowding', 'reference-directions', 'reference-points', 'adaptive-geometry']
    reference_directions: ArrayLike | None
    aspiration_points: ArrayLike | None
    epsilon: float | None
    archive_size_limit: int | None
    sampling: Literal['uniform', 'latin-hypercube']
    invalid_objective: Literal['error', 'positive-infinity', 'reject']
    retain_populations: bool
    history: PopulationHistoryOptions
    evaluation_budget: EvaluationBudget | None
    hypervolume_target: HypervolumeTarget | None
    hypervolume_options: HypervolumeOptions

class HypervolumeTargetRecord(TypedDict):
    """Describe the hypervolume target that a Pareto result returns."""
    reference_point: FloatArray
    target: float

class MultiobjectivePopulation(TypedDict):
    """Evaluated design rows of a Pareto population, with their objective vectors."""
    points: FloatArray
    objectives: list[FloatArray | None]

class ParetoIteration(TypedDict):
    """Record of one completed Pareto generation."""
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
    niche_indices: list[int] | None
    niche_distances: list[float] | None
    niche_selection_count: int
    preference_ranks: list[int] | None
    cleared: list[bool] | None
    geometry_exponent: float | None
    survival_scores: list[float] | None
    elapsed_seconds: float

class ParetoResult(TypedDict):
    """Result of `pareto_search`: the archive of nondominated observations and the stop evidence."""
    budget_exhausted: bool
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

ScalarDomainMethod: TypeAlias = Literal['differential-evolution', 'particle-swarm', 'genetic-algorithm', 'covariance-matrix-adaptation', 'sampling', 'esch', 'controlled-random-search', 'stochastic-ranking-evolution-strategy', 'natural-evolution-strategy', 'artificial-bee-colony', 'ant-colony']
DomainPopulationOptions: TypeAlias = EschOptions | ControlledRandomSearchOptions | StochasticRankingEvolutionStrategyOptions | NaturalEvolutionStrategyOptions | ArtificialBeeColonyOptions | AntColonyOptions | DifferentialEvolutionOptions | ParticleSwarmOptions | GeneticAlgorithmOptions | CovarianceMatrixAdaptationOptions | BruteForceOptions

ConstraintSelection: TypeAlias = Literal['feasible-first', 'scalar-merit']

class PopulationFeasibilityOptions(TypedDict, total=False):
    """Select domain feasibility policies; scalar-merit ranks the evaluation merit, and feasible-first rejects a merit term."""
    max_constraint_evaluations: int
    integer_projection: Literal['ties-to-even', 'ties-away-from-zero']
    infeasible_spread: Literal['continue-search', 'stop-with-evidence']
    infeasible_objective: Literal['evaluate', 'skip']
    reuse_equal_designs: bool
    constraint_selection: ConstraintSelection
    evaluation: EvaluationOptions
    retain_evaluations: bool

class DirectSamplingOptions(TypedDict, total=False):
    """Extra option of direct sampling with physical constraints: the treatment of points outside the domain."""
    outside_points: Literal['reject', 'sweep']

class ParetoViolationTies(TypedDict, total=False):
    """Grouping of sorted violations of infeasible designs into shared ranks in Pareto search."""
    kind: Literal['exact', 'relative']
    relative: float
    absolute: float

class ConstraintToleranceEvidence(TypedDict):
    """Inequality and equality tolerances that the feasibility check applied."""
    inequality: FloatArray
    equality: FloatArray

class PhysicalCandidateEvidence(TypedDict):
    """One evaluated design with its constraint residuals and physical feasibility verdicts."""
    point: FloatArray
    residuals: ConstraintResiduals
    domain_feasible: bool
    physically_feasible: bool
    raw_violation: float
    violation: float

class FeasiblePopulationCandidate(PhysicalCandidateEvidence):
    """Describe one evaluated design; merit is the scalar that scalar-merit ranks, and evaluation its optional decomposition."""
    objective_value: float | None
    merit: float | None
    objective_skipped: bool
    evaluation: ObjectiveEvaluation | None

class FeasibleParetoCandidate(PhysicalCandidateEvidence):
    """One evaluated design of the domain Pareto search, with its physical feasibility evidence."""
    objectives: FloatArray | None
    objective_skipped: bool

class StackedCandidateEvidence(TypedDict):
    """Hold the evidence of n candidates as copied arrays, one row or entry per candidate in list order.

    points has shape (n, d). inequality (n, p) and equality (n, q) hold the original residuals.
    objective_available is the reliable signal of an available objective; the objective arrays hold NaN otherwise.
    objective_skipped is True where the search did not call the objective, and False where it was called.
    """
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
    """Stacked scalar candidates; objective_values (n,) holds NaN where objective_available is False."""
    objective_values: FloatArray

class StackedParetoCandidates(StackedCandidateEvidence):
    """Stacked vector candidates; objectives (n, m) holds a NaN row where objective_available is False."""
    objectives: FloatArray

class PopulationConvergenceState(TypedDict):
    """Read-only state of one completed generation, passed to a population convergence callback."""
    iteration: int
    population: list[FeasiblePopulationCandidate]
    population_previous: list[FeasiblePopulationCandidate] | None
    optimum: FeasiblePopulationCandidate | None
    optimum_previous: FeasiblePopulationCandidate | None
    counts: EvaluationCounts
PopulationSampler: TypeAlias = Callable[[FloatArray, FloatArray, int, int], ArrayLike]

class GeneticOperators(TypedDict, total=False):
    """Custom genetic operators. An absent field keeps the strategy of `GeneticAlgorithmOptions`."""
    fitness: Callable[[list[float | None]], list[float]]
    selection: Callable[[list[float], int, int], list[tuple[int, int]]]
    crossover: Callable[[FloatArray, FloatArray, list[float], list[float], int], tuple[ArrayLike, ArrayLike]]
    mutation: Callable[[FloatArray, FloatArray, FloatArray, int], ArrayLike]

class FeasiblePopulationIteration(TypedDict):
    """Record of one completed generation or batch of a domain population method."""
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
    """Run evidence shared by the results of the domain population methods."""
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
    """Result of a domain population method: the returned design, its physical feasibility, and the best observations of each kind."""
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
    restart_summaries: list[CovarianceMatrixAdaptationRun]
    solver_status: FeasiblePopulationStop

class FeasibleParetoIteration(TypedDict):
    """Record of one completed generation of the domain Pareto search."""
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
    niche_indices: list[int] | None
    niche_distances: list[float] | None
    niche_selection_count: int
    preference_ranks: list[int] | None
    cleared: list[bool] | None
    geometry_exponent: float | None
    survival_scores: list[float] | None
    elapsed_seconds: float

class ParetoEvolutionEvidence(PopulationDomainEvidence):
    """Keep the original observations and the independent archive check separate.

    The observed archive contains feasible nondominated observations selected
    by the method. If the budget denies verification, the archive retains those
    observations and feasible is None. Skipping verification explicitly uses
    the observed residuals alone. Nondominance applies only within the archive.
    """
    archive: list[FeasibleParetoCandidate]
    budget_exhausted: bool
    observed_archive: list[FeasibleParetoCandidate]
    archive_verification_complete: bool
    verify_final_archive: bool
    verification_rejections: list[FeasibleParetoCandidate]
    solver_status: FeasiblePopulationStop
    objective_count: int | None
    best_violation: FeasibleParetoCandidate | None
    best_infeasible: FeasibleParetoCandidate | None
    violation_ties: ParetoViolationTies
    initial_population: list[FeasibleParetoCandidate] | None
    final_population: list[FeasibleParetoCandidate] | None
    final_hypervolume: float | None
    hypervolume_target: HypervolumeTargetRecord | None
    constraint_violation: float | None
    initial_rng_state: ChaChaGeneratorState | None

class FeasibleParetoResult(ParetoEvolutionEvidence):
    """Report the archive and generation history of pareto_search_domain."""
    history: list[FeasibleParetoIteration]

class StrengthParetoEvolutionOptions(TypedDict, total=False):
    """Control strength Pareto evolution. Omitted keys keep native defaults.

    archive_size defaults to population_size. A smaller archive reduces
    distance calculations but can lose tradeoffs. Set retain_pool to inspect
    the observations behind the fitness values in each retained generation.
    """
    population_size: int
    archive_size: int | None
    max_iterations: int
    max_evaluations: int | None
    evaluation_budget: EvaluationBudget | None
    crossover_rate: float
    mutation_rate: float
    mutation_scale: float
    retain_pool: bool
    history: PopulationHistoryOptions

class StrengthParetoEvolutionIteration(TypedDict):
    """Record the previous mating archive followed by offspring as the pool.

    Strength, raw fitness and density use pool order. selected_indices gives
    the pool indices of the mating archive in population order.
    """
    iteration: int
    counts: EvaluationCounts
    elapsed_seconds: float
    front_change: float
    stall_iterations: int
    offspring: list[FeasibleParetoCandidate] | None
    population: list[FeasibleParetoCandidate] | None
    archive: list[FeasibleParetoCandidate] | None
    pool: list[FeasibleParetoCandidate] | None
    strength: list[int] | None
    raw_fitness: list[int] | None
    density: list[float] | None
    selected_indices: list[int] | None
    population_violations: list[float] | None
    nondominated: list[bool] | None

class StrengthParetoEvolutionResult(ParetoEvolutionEvidence):
    """Report the mating parents in final_population and distinct tradeoffs in archive."""
    history: list[StrengthParetoEvolutionIteration]

class HypervolumeEvolutionOptions(TypedDict, total=False):
    """Control one-child hypervolume selection. Omitted keys keep native defaults.

    A fixed reference overrides automatic protection of two-objective extremes.
    Contributions use exact geometry by default. A positive monte_carlo_samples
    count can reduce cost but miss small areas and change survivor selection.
    """
    population_size: int
    max_iterations: int
    max_evaluations: int | None
    evaluation_budget: EvaluationBudget | None
    hypervolume_reference_point: ArrayLike | None
    monte_carlo_samples: int | None
    crossover_rate: float
    mutation_rate: float | None
    crossover_index: float
    mutation_index: float
    retain_populations: bool
    history: PopulationHistoryOptions

class HypervolumeEvolutionIteration(TypedDict):
    """Record one deletion. Indices refer to the parents followed by the child.

    Contributions follow candidate_indices. A single eligible design or a
    decision by constraint violation needs no volume comparison.
    """
    iteration: int
    counts: EvaluationCounts
    elapsed_seconds: float
    front_change: float
    stall_iterations: int
    offspring: FeasibleParetoCandidate | None
    population: list[FeasibleParetoCandidate] | None
    population_violations: list[float] | None
    nondominated: list[bool] | None
    archive: list[FeasibleParetoCandidate] | None
    candidate_indices: list[int] | None
    contributions: FloatArray | None
    reference_point: FloatArray | None
    removed_index: int

class HypervolumeEvolutionResult(ParetoEvolutionEvidence):
    """Report the nondominated survivor archive and retained deletion records."""
    history: list[HypervolumeEvolutionIteration]

class DecompositionEvolutionOptions(TypedDict, total=False):
    """Control decomposition evolution. Omitted keys keep native defaults.

    Each nonnegative nonzero row of weights defines one population slot.
    Rows must differ after normalization to unit sum. Omit population_size
    to use the number of rows, or 100 when the method generates the weights.
    Tchebycheff scores and crossover are the defaults. Only penalty boundary
    intersection uses boundary_penalty. Only differential variation uses
    differential_weight. It needs at least three slots in each neighborhood.
    A smaller archive_size_limit saves memory but can lose tradeoffs.
    """
    population_size: int | None
    weights: ArrayLike | None
    neighborhood_size: int | None
    neighborhood_probability: float
    max_replacements: int
    scalarization: Literal['tchebycheff', 'weighted-sum', 'penalty-boundary-intersection']
    boundary_penalty: float | None
    variation: Literal['crossover', 'differential']
    differential_weight: float | None
    mutation_rate: float | None
    mutation_index: float
    max_iterations: int
    max_evaluations: int | None
    evaluation_budget: EvaluationBudget | None
    archive_size_limit: int | None
    history: PopulationHistoryOptions

class DecompositionEvolutionIteration(TypedDict):
    """Report one generation in population slot order.

    Each child uses two zero-based parent indices. Later children see earlier
    replacements. Each row of replacements gives the slots changed by one
    child, with -1 for unused entries. The ideal point tracks the smallest
    observed feasible value per objective. It is absent before a feasible row.
    """
    iteration: int
    counts: EvaluationCounts
    elapsed_seconds: float
    front_change: float
    stall_iterations: int
    offspring: list[FeasibleParetoCandidate] | None
    population: list[FeasibleParetoCandidate] | None
    archive: list[FeasibleParetoCandidate] | None
    weights: FloatArray | None
    ideal_point: FloatArray | None
    parents: NDArray[np.uintp] | None
    replacements: NDArray[np.int64] | None
    population_violations: list[float] | None
    nondominated: list[bool] | None

class DecompositionEvolutionResult(ParetoEvolutionEvidence):
    """Report the archive, slot population and complete generation records.

    counts.subproblems is the number of initialized weight vectors.
    Completed children in a partial generation still affect the population
    and archive when the row budget interrupts the search.
    """
    history: list[DecompositionEvolutionIteration]

ScalarizationMethod: TypeAlias = Literal['epsilon-constraint', 'chebyshev', 'achievement', 'normal-boundary-intersection']


class ScalarizedParetoFrontOptions(TypedDict, total=False):
    """Configure payoff runs and a tradeoff grid.

    The default uses Chebyshev scalarization and sqp. Set partitions
    to a positive number of intervals per axis or simplex edge. Fewer intervals can miss tradeoffs.
    For epsilon constraints, primary is a zero-based objective index.
    Achievement uses reference or the estimated ideal. Set weight_floor strictly
    between zero and one and augmentation to a finite nonnegative value.
    max_iterations counts all local attempts. max_evaluations counts original
    model rows. Positive history_stride and history_limit control retained records.
    """
    method: ScalarizationMethod
    local_solver: SolverName
    local_options: SolveOptions | None
    partitions: int
    primary: int
    reference: ArrayLike | None
    weight_floor: float
    augmentation: float
    max_iterations: int | None
    max_evaluations: int | None
    history_stride: int
    history_limit: int | None


class ScalarizedEvaluation(TypedDict):
    """Transformed start and bounds, one score per point and residual matrices.

    Original constraints precede the added constraints in each row.
    """
    initial_point: FloatArray
    lower: FloatArray
    upper: FloatArray
    objective: FloatArray
    inequality: FloatArray
    equality: FloatArray


class ScalarizedParetoIteration(TypedDict):
    """Record a local attempt and the resulting archive.

    method is None during payoff estimation. status describes the local run.
    offspring contains one original design or no rows without a feasible observation.
    front_change is the symmetric Hausdorff distance between objective sets.
    Infinity marks a size change or an empty previous set.
    """
    iteration: int
    local_counts_complete: bool
    method: ScalarizationMethod | None
    parameters: FloatArray
    status: OptimizationStatus
    offspring: FloatArray
    offspring_objectives: FloatArray
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    population_violations: FloatArray
    front_change: float
    counts: EvaluationCounts
    elapsed_seconds: float


class ScalarizedSubproblem(TypedDict):
    """Pair a scalar solve with its original feasible observation, if available.

    parameters contains a payoff selector, epsilon limits, weights or simplex coordinates.
    The local result counts transformed rows. Only an archive row that strictly
    dominates this observation sets dominated_by_archive. A missing gap means
    that the local solver supplied no optimality certificate.
    """
    local_counts_complete: bool
    method: ScalarizationMethod | None
    parameters: FloatArray
    result: SolveResult
    objectives: FloatArray | None
    constraints: ConstraintResiduals | None
    dominated_by_archive: bool
    gap: float | None


class ScalarizedParetoFrontResult(TypedDict):
    """Return feasible nondominated observations and all local attempts.

    archive_indices links each archive row to its zero-based subproblem index.
    counts includes original objective rows inside transformed constraints.
    If local_counts_complete is false, derivative and internal subproblem totals
    exclude the interrupted run. Original and transformed callback counts remain exact.
    A completed grid reports evaluations_completed with success false because
    the grid provides no optimality certificate. A row or run cap sets budget_exhausted.
    feasible is None when no qualification was available.
    """
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    final_population_constraints: list[ConstraintResiduals]
    constraint_violation: float | None
    qualification_available: bool
    feasible: bool | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    local_counts_complete: bool
    history: list[ScalarizedParetoIteration]
    initial_feasible_design: FloatArray
    payoff_table: FloatArray
    ideal: FloatArray | None
    nadir: FloatArray | None
    subproblems: list[ScalarizedSubproblem]
    archive_indices: list[int]

class ProgramBoundsRecord(TypedDict):
    """Report inclusive program variable bounds; negative and positive infinity mean no bound."""
    lower: FloatArray
    upper: FloatArray

class InfeasibilityCandidate(TypedDict):
    """Report one tested Phase-I dual candidate; contradiction is None when the proof failed or did not run."""
    separation: float
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    contradiction: float | None
    stationarity_residual: float | None

class ObjectiveEvaluation(TypedDict):
    """Report the merit of one design: raw objectives, scalarized objective, residuals, and one penalty or barrier term per residual."""
    point: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: float
    objective: float
    constraints: ConstraintResiduals | None
    inequality_penalty: float
    equality_penalty: float
    barrier: float
    inequality_penalty_terms: FloatArray
    equality_penalty_terms: FloatArray
    barrier_terms: FloatArray

class ConstraintLinearization(TypedDict):
    """Report the objective gradient and the residual Jacobians at one design, one row per residual."""
    point: FloatArray
    objective_gradient: FloatArray
    inequality_jacobian: FloatArray
    equality_jacobian: FloatArray

class AugmentedLagrangianDiagnostics(TypedDict):
    """Report the start, the fixed multipliers, and the progress measure of one augmented-Lagrangian subproblem."""
    starting_point: FloatArray
    starting_inequality_multipliers: FloatArray
    starting_equality_multipliers: FloatArray
    progress_measure: float

class StationarityEvidence(TypedDict):
    """Report the verdict and the linear-program evidence of one constrained first-order stationarity check."""
    stationary: bool
    measure: float | None
    threshold: float
    direction: FloatArray
    directional_derivative: float | None
    linearization: ConstraintLinearization | None
    active_inequalities: BoolArray
    active_lower_bounds: BoolArray
    active_upper_bounds: BoolArray
    linear_program: ProgramResult | None
    gradient_evaluations: int
    jacobian_evaluations: int

class ProgramBoundsInput(TypedDict):
    """Lower and upper bounds of the probe domain of a coefficient recovery."""
    lower: ArrayLike
    upper: ArrayLike

class CoefficientProbeOptions(TypedDict, total=False):
    """Options of coefficient recovery and validation: the probe domain, the batch size, the row cap, and the evidence retention."""
    bounds: ProgramBoundsInput | None
    center: ArrayLike | None
    scale: ArrayLike | None
    batch_size: int
    retain_probes: bool
    max_evaluations: int | None

class CoefficientEvaluationCounts(TypedDict):
    """Callback rows and calls of one recovery or one validation."""
    rows: int
    batches: int

class CoefficientEvaluation(TypedDict):
    """Retained callback samples: the design rows, the grouped outputs, and the per-batch metadata."""
    points: FloatArray
    values: list[FloatArray]
    batch_metadata: list[dict[str, str]]

class CoefficientRecoveryEvidence(TypedDict):
    """Evidence of one coefficient recovery: the probe geometry and the callback work."""
    center: FloatArray
    scale: FloatArray
    free_coordinates: list[int]
    counts: CoefficientEvaluationCounts
    evaluation: CoefficientEvaluation | None
    elapsed_seconds: float
    unresolved_outputs: list[list[int]]
    bounds: ProgramBoundsRecord

class AffineCoefficientRecovery(TypedDict):
    """Result of `extract_affine_coefficients`: one affine model per output group and the recovery evidence."""
    models: list[AffineCoefficients]
    evidence: CoefficientRecoveryEvidence

class QuadraticCoefficientRecovery(TypedDict):
    """Result of `extract_quadratic_coefficients`: one quadratic model per output group and the recovery evidence."""
    models: list[QuadraticCoefficients]
    evidence: CoefficientRecoveryEvidence

class CoefficientValidationEvidence(TypedDict):
    """Evidence of one validation: a sampled consistency check at independent designs."""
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
    """Options of the coefficient recovery and the sampled model validation of callback programs."""
    probes: CoefficientProbeOptions
    validate_model: bool
    validation_tolerance: float

class ProgramValidationEvidence(TypedDict):
    """Sampled validation evidence of a recovered program."""
    passed: bool
    objective: CoefficientValidationEvidence
    constraints: CoefficientValidationEvidence | None

class LinearProgramRecovery(TypedDict):
    """Result of `recover_linear_program`: the recovered program and its recovery and validation evidence."""
    program: LinearProgram
    objective_evidence: CoefficientRecoveryEvidence
    constraint_evidence: CoefficientRecoveryEvidence | None
    validation: ProgramValidationEvidence | None
    elapsed_seconds: float

class QuadraticProgramRecovery(TypedDict):
    """Result of `recover_quadratic_program`: the recovered program and its recovery and validation evidence."""
    program: QuadraticProgram
    objective_evidence: CoefficientRecoveryEvidence
    constraint_evidence: CoefficientRecoveryEvidence | None
    validation: ProgramValidationEvidence | None
    elapsed_seconds: float

class LinearCallbackProgramResult(TypedDict):
    """Result of `solve_linear_program_callbacks`: the recovery, the solver result, and the callback work."""
    recovery: LinearProgramRecovery
    solver_result: ProgramResult | None
    elapsed_seconds: float
    final_qualification: CallbackProgramQualification | None
    objective_counts: CoefficientEvaluationCounts
    constraint_counts: CoefficientEvaluationCounts

class QuadraticCallbackProgramResult(TypedDict):
    """Result of `solve_quadratic_program_callbacks`: the recovery, the solver result, and the callback work."""
    recovery: QuadraticProgramRecovery
    solver_result: ProgramResult | None
    elapsed_seconds: float
    final_qualification: CallbackProgramQualification | None
    objective_counts: CoefficientEvaluationCounts
    constraint_counts: CoefficientEvaluationCounts

CoefficientFunction: TypeAlias = 'Callable[[FloatArray], FunctionEvaluation]'

class LeastSquaresOptions(TypedDict, total=False):
    """Set the residual loss and the shared least-squares controls."""
    loss: Literal['linear', 'huber', 'soft-l1', 'cauchy', 'arctan']
    loss_scale: float
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    step_tolerance: float
    jacobian_step: float
    first_derivative_stencil: Literal['three-point', 'two-point']
    rank_tolerance: float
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
    """Describe native TrustRegionOptions controls; evaluation applies only with constraints."""
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    gradient_step: CoordinateControl
    hessian_step: CoordinateControl
    hessian: Literal['exact', 'sr1', 'bfgs']
    hessian_vector_difference: Literal['one-sided', 'central'] | None
    initial_radius: float
    maximum_radius: float
    minimum_radius: float
    acceptance_threshold: float
    subproblem: Literal['steihaug-cg', 'dogleg', 'more-sorensen', 'gltr']
    cg_tolerance: float
    gltr_tolerance: float
    retain_history: bool
    retain_derivatives: bool
    history_stride: int
    history_limit: int | None
    typical_x: CoordinateControl
    gradient_relative_points: ArrayLike | None
    hessian_relative_points: ArrayLike | None
    hessian_differences: HessianDifferences
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    retain_derivative_records: bool
    evaluation: EvaluationOptions

class NelderMeadOptions(TypedDict, total=False):
    """Control bounded simplex updates and retained evidence.

    rank_check_interval sets the positive number of updates between rank checks.
    defer_constraint_witness reserves one constraint row to check only the returned vertex.
    """
    max_iterations: int
    max_evaluations: int | None
    initial_step: float
    point_tolerance: float
    objective_tolerance: float
    reflection: float
    expansion: float
    contraction: float
    shrink: float
    rank_check_interval: int
    defer_constraint_witness: bool
    retain_history: bool
    retain_simplex: bool
    retain_trials: bool
    history_stride: int
    history_limit: int | None
    retain_evaluations: bool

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

class TruncatedNewtonOptions(TypedDict, total=False):
    """Control the inner Newton solve, projected line search and diagnostics."""
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    forcing: Literal['superlinear', 'quadratic', 'constant']
    max_inner_iterations: int | None
    preconditioner: Literal['none', 'diagonal']
    hessian_vector_difference: Literal['one-sided', 'central'] | None
    gradient_step: CoordinateControl
    typical_x: CoordinateControl
    use_relative_step_size: bool
    first_derivative_stencil: Literal['three-point', 'two-point']
    gradient_relative_points: ArrayLike | None
    evaluation_batch_size: int | None
    line_search: LocalGoldenSectionOptions | LocalBacktrackingOptions | LocalStrongWolfeOptions | LocalApproximateWolfeOptions
    retain_derivatives: bool
    retain_derivative_records: bool
    retain_line_search: bool
    retain_evaluations: bool
    history_stride: int
    history_limit: int | None
    evaluation: EvaluationOptions

class TruncatedNewtonIteration(TypedDict):
    """Report one completed line search and the inner conjugate gradient solve."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    gradient: FloatArray | None
    gradient_record: StencilDerivativeResult | None
    search_direction: FloatArray | None
    step_size: float
    line_search: ScalarLineSearchResult | None
    descent_fallback: bool
    inner_iterations: int
    inner_exit: Literal['residual', 'negative_curvature', 'limit']
    hessian_vector_products: int
    counts: EvaluationCounts
    elapsed_seconds: float

class TruncatedNewtonResult(TypedDict):
    """Return the retained design, stationarity evidence and completed searches."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    projected_gradient_norm: float | None
    elapsed_seconds: float
    history: list[TruncatedNewtonIteration]

class SpectralProjectedGradientOptions(TypedDict, total=False):
    """Control spectral projection, nonmonotone acceptance and retained diagnostics."""
    memory: int
    spectral_step: Literal['bb1', 'bb2', 'alternating']
    initial_spectral_step: float
    min_spectral_step: float
    max_spectral_step: float
    sufficient_decrease_fraction: float
    step_contraction_factor: float
    max_line_search_iterations: int
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    gradient_step: CoordinateControl
    typical_x: CoordinateControl
    use_relative_step_size: bool
    first_derivative_stencil: Literal['three-point', 'two-point']
    gradient_relative_points: ArrayLike | None
    evaluation_batch_size: int | None
    retain_derivatives: bool
    retain_derivative_records: bool
    retain_line_search: bool
    retain_evaluations: bool
    history_stride: int
    history_limit: int | None
    evaluation: EvaluationOptions

class SpectralProjectedGradientIteration(TypedDict):
    """Keep the spectral scale, merit reference and evidence from one completed search."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    gradient: FloatArray | None
    gradient_record: StencilDerivativeResult | None
    search_direction: FloatArray | None
    step_size: float
    line_search: ScalarLineSearchResult | None
    spectral_step: float
    reference_value: float
    counts: EvaluationCounts
    elapsed_seconds: float

class SpectralProjectedGradientResult(TypedDict):
    """Return the retained design with feasibility and projected stationarity evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    projected_gradient_norm: float | None
    elapsed_seconds: float
    history: list[SpectralProjectedGradientIteration]

class ProximalGradientOptions(TypedDict, total=False):
    """Select momentum, the model search, mapping tolerance and retained diagnostics."""
    acceleration: Literal['none', 'fista']
    restart: Literal['none', 'function', 'gradient']
    initial_lipschitz: float
    backtracking_factor: float
    max_backtracking_trials: int
    mapping_tolerance: float
    max_iterations: int
    max_evaluations: int | None
    retain_derivatives: bool
    history_stride: int
    history_limit: int | None

class ProximalGradientIteration(TypedDict):
    """One accepted step and the momentum decision for the next model."""
    iteration: int
    starting_point: FloatArray
    model_point: FloatArray
    gradient: FloatArray
    point: FloatArray
    objective_value: float
    lipschitz: float
    backtracks: int
    restarted: bool
    mapping_norm: float
    counts: EvaluationCounts
    elapsed_seconds: float

class ProximalGradientResult(TypedDict):
    """Return the last accepted design and the gradient mapping evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    mapping_norm: float | None
    mapping_threshold: float | None
    history: list[ProximalGradientIteration]
    elapsed_seconds: float

class StochasticGradientOptions(TypedDict, total=False):
    """Choose the mini-batch update, epoch schedule, row limits and diagnostics."""
    update: Literal["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "amsgrad"]
    learning_rate: float
    schedule: Literal["constant", "inverse-time", "cosine"]
    batch_size: int
    momentum: float
    beta1: float
    beta2: float
    epsilon: float
    max_iterations: int
    max_evaluations: int | None
    gradient_tolerance: float
    final_stationarity_check: bool
    record_full_objective: bool
    history_stride: int
    history_limit: int | None

class StochasticGradientIteration(TypedDict):
    """Record a completed epoch before the final stationarity check."""
    iteration: int
    point: FloatArray
    objective_value: float | None
    mean_batch_loss: float
    gradient_norm: float
    learning_rate: float
    counts: EvaluationCounts
    elapsed_seconds: float

class StochasticGradientResult(TypedDict):
    """Return the last projected design and available full-gradient evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    projected_gradient_norm: float | None
    history: list[StochasticGradientIteration]
    elapsed_seconds: float
    initial_rng_state: ChaChaGeneratorState | None

class FeasibleDirectionsOptions(TypedDict, total=False):
    """Control the direction LP, feasible line search and mandatory final verification."""
    common: ConstrainedCommonOptions
    variant: Literal['topkis-veinott', 'zoutendijk']
    push_off_factors: CoordinateControl | None
    initial_epsilon: float | None
    tolerance: float
    simplex_options: SimplexOptions
    stationarity: StationarityOptions
    initial_step_size: float
    max_line_search_iterations: int
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_evaluations: bool
    retain_derivatives: bool
    retain_derivative_records: bool

class FeasibleDirectionsDiagnostics(TypedDict):
    """Describe the direction and accepted step of a constrained iteration."""
    direction: FloatArray
    epsilon: float | None
    step_size: float
    line_search_iterations: int
    evaluation: ObjectiveEvaluation | None

class GradientProjectionOptions(TypedDict, total=False):
    """Control the active set, tangent step, Newton corrections and final stationarity check."""
    common: ConstrainedCommonOptions
    tolerance: float
    active_tolerance: float
    initial_step: float
    max_backtracks: int
    max_restorations: int
    stationarity: StationarityOptions
    typical_x: CoordinateControl
    use_relative_step_size: bool
    evaluation_batch_size: int | None
    gradient_relative_points: ArrayLike | None
    jacobian_relative_points: ArrayLike | None
    retain_evaluations: bool
    retain_derivatives: bool

class GradientProjectionDiagnostics(TypedDict):
    """Compare the projected direction with the accepted step after restoration."""
    evaluation: ObjectiveEvaluation | None
    step: FloatArray
    direction: FloatArray | None
    step_length: float
    active_rank: int
    released: int
    restorations: int

class GradientProjectionKkt(TypedDict):
    """Report Karush-Kuhn-Tucker residuals and multipliers at the returned design."""
    primal_residual: float
    stationarity_residual: float
    dual_residual: float
    complementarity_residual: float
    equality_multipliers: FloatArray
    inequality_multipliers: FloatArray
    lower_multipliers: FloatArray
    upper_multipliers: FloatArray

class BrentOptions(TypedDict, total=False):
    """Control bounded line refinement and trial retention."""
    max_iterations: int
    step_tolerance: float
    retain_history: bool

class BrentSearchResult(TypedDict):
    """Report strict decrease independently of interval convergence."""
    step_size: float
    converged: bool
    interval_converged: bool
    final_interval: tuple[float, float]
    iterations: list[LineSearchIteration]
    accepted_trial: LineSearchIteration | None
    accepted_evaluation: ObjectiveEvaluation | None
    last_rejected_trial: LineSearchIteration | None
    n_evaluations: int

class PowellConjugateDirectionsOptions(TypedDict, total=False):
    """Control Powell cycles, line searches, row limits and merit evaluation."""
    max_iterations: int
    max_evaluations: int
    objective_tolerance: float
    line_search: BrentOptions
    history_stride: int
    history_limit: int | None
    evaluation: EvaluationOptions

class PowellConjugateDirectionsIteration(TypedDict):
    """Record a full cycle and the basis used at its start."""
    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation
    starting_point: FloatArray
    starting_objective_value: float
    directions: FloatArray
    line_searches: list[BrentSearchResult]
    extrapolated_objective: float | None
    replaced_direction: int | None
    counts: EvaluationCounts
    elapsed_seconds: float

class PowellConjugateDirectionsResult(TypedDict):
    """Return the last accepted observation and completed Powell cycles."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[PowellConjugateDirectionsIteration]

class SubplexOptions(TypedDict, total=False):
    """Override cycle limits, normalized step controls, merit policy and retention."""
    max_iterations: int
    max_evaluations: int
    initial_step: float
    step_tolerance: float
    simplex_reduction: float
    step_reduction: float
    history_stride: int
    history_limit: int | None
    retain_evaluations: bool
    evaluation: EvaluationOptions

class SubplexIteration(TypedDict):
    """One completed cycle with zero-based coordinate groups and normalized steps."""
    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    subspaces: list[list[int]]
    displacement: FloatArray
    steps: FloatArray
    step_norm: float
    counts: EvaluationCounts
    elapsed_seconds: float

class SubplexResult(TypedDict):
    """Return the best observation, its constraint evidence and complete cycle records."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[SubplexIteration]

class _InterpolationOptions(TypedDict, total=False):
    """Set the initial and final resolution, evaluation policy, limits and history."""
    initial_radius: float
    final_radius: float
    max_iterations: int
    max_evaluations: int
    evaluation: EvaluationOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None

class CobylaOptions(_InterpolationOptions, total=False):
    """Keep the simplex vertices before each decision when requested."""
    retain_simplex: bool

class UobyqaOptions(_InterpolationOptions, total=False):
    """Keep the full quadratic model and its samples when requested."""
    retain_model: bool

class _MinimumChangeOptions(_InterpolationOptions, total=False):
    """Select the sample count and retain each model when requested."""
    n_interpolation_points: int | None
    retain_model: bool

class NewuoaOptions(_MinimumChangeOptions):
    """Fit the unconstrained model with a minimum change in curvature."""

class BobyqaOptions(_MinimumChangeOptions):
    """Select the interpolation set inside the finite box."""

class LincoaOptions(_MinimumChangeOptions):
    """Fit the model used for the linearly constrained step."""

class _InterpolationDecision(TypedDict):
    """Keep the center after the decision and the resolution before it."""
    iteration: int
    point: FloatArray
    objective_value: float
    radius: float
    counts: EvaluationCounts
    elapsed_seconds: float

class CobylaIteration(_InterpolationDecision):
    """Keep the penalty, trial decision and optional simplex."""
    constraints: ConstraintResiduals | None
    penalty: float
    step_type: str
    accepted: bool
    simplex: FloatArray | None

class _QuadraticDecision(_InterpolationDecision):
    """Describe the trial, replacement and model before the decision."""
    trust_radius: float
    step_kind: str
    trial_point: FloatArray | None
    trial_objective_value: float | None
    reduction_ratio: float | None
    replaced_index: int | None
    denominator: float | None
    model_center: FloatArray
    interpolation_points: FloatArray | None
    interpolation_values: FloatArray | None
    model_gradient: FloatArray | None
    model_hessian: FloatArray | None

class UobyqaIteration(_QuadraticDecision):
    """Record a full quadratic fit and the resulting decision."""

class NewuoaIteration(_QuadraticDecision):
    """Record a minimum-change fit and the resulting decision."""

class BobyqaIteration(_QuadraticDecision):
    """Count the new objective samples needed to rebuild a degenerate model."""
    rescue_evaluations: int

class LincoaIteration(_QuadraticDecision):
    """Record the residuals and the changes to the working set."""
    constraints: ConstraintResiduals | None
    active_set_changes: int

class _InterpolationResult(TypedDict):
    """Return the accepted observation, feasibility evidence and work counts."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float

class CobylaResult(_InterpolationResult):
    """Return the COBYLA result with its retained decisions."""
    history: list[CobylaIteration]

class UobyqaResult(_InterpolationResult):
    """Return the UOBYQA result with its retained decisions."""
    history: list[UobyqaIteration]

class NewuoaResult(_InterpolationResult):
    """Return the NEWUOA result with its retained decisions."""
    history: list[NewuoaIteration]

class BobyqaResult(_InterpolationResult):
    """Return the BOBYQA result with its retained decisions."""
    history: list[BobyqaIteration]

class LincoaResult(_InterpolationResult):
    """Return the LINCOA result with its retained decisions."""
    history: list[LincoaIteration]

class ImplicitFilteringOptions(TypedDict, total=False):
    """Set stencil scales as fractions of bound widths and control the projected line search."""
    initial_scale: float
    minimum_scale: float
    max_backtracks: int
    max_iterations: int
    max_evaluations: int
    evaluation: EvaluationOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_stencil: bool

class ImplicitFilteringIteration(TypedDict):
    """Keep the difference gradient at the starting point and the resulting center."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    scale: float
    gradient: FloatArray
    update_applied: bool
    line_search_evaluations: int
    step_size: float
    stencil_failure: bool
    stencil_points: FloatArray | None
    stencil_objectives: FloatArray | None
    counts: EvaluationCounts
    elapsed_seconds: float

class ImplicitFilteringResult(TypedDict):
    """Return the accepted observation, its feasibility evidence and selected stencil history."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[ImplicitFilteringIteration]

class TrustRegionReflectiveOptions(TypedDict, total=False):
    """Set the radius and subproblem for strictly interior least-squares steps."""
    common: LeastSquaresOptions
    initial_radius: float
    maximum_radius: float
    acceptance_threshold: float
    subproblem: Literal['exact', 'two-dimensional']


class TrustRegionReflectiveIteration(TypedDict):
    """Inspect one reflective trial and its agreement with the scaled model."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    residuals: FloatArray
    jacobian: FloatArray | None
    gradient: FloatArray | None
    search_direction: FloatArray | None
    step_size: float
    gradient_norm: float
    trial_point: FloatArray
    trial_objective: float
    trust_radius: float
    next_trust_radius: float
    step_kind: Literal['direct', 'shortened', 'reflected', 'cauchy']
    predicted_reduction: float
    actual_reduction: float
    bound_penalty: float
    agreement_ratio: float
    step_accepted: bool
    jacobian_record: StencilDerivativeResult | None
    counts: EvaluationCounts
    elapsed_seconds: float


_LeastIterationT = TypeVar('_LeastIterationT')

class DogboxOptions(TypedDict, total=False):
    """Control the box size and acceptance of rectangular dogleg trials."""
    common: LeastSquaresOptions
    initial_radius: float
    maximum_radius: float
    acceptance_threshold: float

class DogboxIteration(TypedDict):
    """Describe the residual model, free coordinates and agreement of a dogbox trial."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    residuals: FloatArray
    jacobian: FloatArray | None
    jacobian_record: StencilDerivativeResult | None
    gradient: FloatArray | None
    gradient_norm: float
    free_variables: BoolArray
    jacobian_rank: int
    search_direction: FloatArray | None
    step_size: float
    trial_point: FloatArray
    trial_objective: float
    trust_radius: float
    next_trust_radius: float
    predicted_reduction: float
    actual_reduction: float
    agreement_ratio: float
    step_accepted: bool
    counts: EvaluationCounts
    elapsed_seconds: float

class LinearLeastSquaresOptions(TypedDict, total=False):
    """Control the active-set steps, absolute gradient tolerance and retained history."""
    max_iterations: int
    tolerance: float
    history_stride: int
    history_limit: int | None

class LinearLeastSquaresIteration(TypedDict):
    """Record a free-set solve and any bound contact at the accepted point."""
    iteration: int
    point: FloatArray
    objective_value: float
    entering_variable: int | None
    blocking_variable: int | None
    step_fraction: float
    kkt_violation: float
    counts: EvaluationCounts
    elapsed_seconds: float

class LinearLeastSquaresResult(TypedDict):
    """Describe the fit, final residuals and checked optimality evidence."""
    model: LinearLeastSquares
    initial_point: FloatArray
    initial_objective_value: float
    point: FloatArray
    objective_value: float
    final_residuals: FloatArray
    kkt_violation: float | None
    kkt_satisfied: bool
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[LinearLeastSquaresIteration]

class EquationOptions(TypedDict, total=False):
    """Set equation tolerances, work limits, finite differences and history controls."""

    max_iterations: int
    max_evaluations: int | None
    residual_tolerance: float
    gradient_tolerance: float
    step_tolerance: float
    jacobian_step: float
    evaluation_batch_size: int | None
    history_stride: int
    history_limit: int | None
    retain_derivatives: bool


_EquationIterationT = TypeVar("_EquationIterationT")


class EquationResult(TypedDict, Generic[_EquationIterationT]):
    """Return the last accepted design and the evidence for the stopping decision.

    Only a checked root succeeds. A stationary non-root needs a fresh Jacobian.
    The objective value is the largest absolute residual.
    """

    point: FloatArray
    final_residuals: FloatArray | None
    residual_norm: float | None
    gradient_norm: float | None
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    feasible: bool | None
    constraint_violation: float | None
    history: list[_EquationIterationT]
    elapsed_seconds: float


class PowellHybridOptions(TypedDict, total=False):
    """Set the scaled trust radius, acceptance threshold and Jacobian refresh interval."""

    common: EquationOptions
    initial_radius: float
    maximum_radius: float
    acceptance_threshold: float
    restart_after: int


class PowellHybridIteration(TypedDict):
    """Describe one dogleg trial and the design retained after the acceptance test."""

    iteration: int
    point: FloatArray
    objective_value: float
    starting_point: FloatArray
    residuals: FloatArray
    jacobian: FloatArray | None
    jacobian_refreshed: bool
    scale: FloatArray
    trust_radius: float
    next_trust_radius: float
    trial_point: FloatArray
    trial_residuals: FloatArray
    agreement_ratio: float | None
    trial_gradient_norm: float | None
    step_accepted: bool
    counts: EvaluationCounts
    elapsed_seconds: float

class BroydenOptions(TypedDict, total=False):
    """Select a secant model and control the nonmonotone line search."""
    common: EquationOptions
    update: Literal["good", "bad"]
    initial_allowance: float
    sufficient_decrease: float
    max_backtracks: int
    update_tolerance: float

class BroydenIteration(TypedDict):
    """Describe a completed search and its Jacobian or inverse model."""
    iteration: int
    starting_point: FloatArray
    point: FloatArray
    objective_value: float
    residuals: FloatArray
    update: Literal["good", "bad"]
    model: FloatArray | None
    search_direction: FloatArray
    step_size: float
    trials: int
    allowance: float
    updated: bool
    restarted: bool
    counts: EvaluationCounts
    elapsed_seconds: float

class LeastSquaresResult(TypedDict, Generic[_LeastIterationT]):
    """Describe native LeastSquaresResult controls or retained numerical evidence."""
    method: Literal['gauss-newton', 'levenberg-marquardt', 'dogbox', 'trust-region-reflective']
    point: FloatArray
    final_residuals: FloatArray | None
    inlier_count: int | None
    outlier_count: int | None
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
    history: list[_LeastIterationT]
    solver_status: OptimizationStatus
    feasible: bool | None
    final_damping: float | None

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
    lambda_: float | None
    hard_case: bool | None
    secular_iterations: int
    ball_optimal: bool | None
    gltr_iterations: int
    gltr_stop_reason: Literal['not_run', 'dimension_limit', 'breakdown', 'residual_tolerance']
    subspace_converged: bool | None
    subproblem_fallback: bool
    hessian_update_skipped: bool | None
    hessian_inertia: tuple[int, int, int] | None
    used_cauchy_step: bool
    projected_gradient_norm: float | None
    counts: EvaluationCounts
    elapsed_seconds: float
    gradient_record: StencilDerivativeResult | None
    hessian_record: StencilDerivativeResult | None

class TrustRegionResult(TypedDict):
    """Describe native TrustRegionResult controls or retained numerical evidence."""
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
    """Describe native NelderMeadTrial controls or retained numerical evidence."""
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None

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
    evaluation: ObjectiveEvaluation | None

class NelderMeadResult(TypedDict):
    """Return simplex evidence and residuals observed with the retained vertex, when available."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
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
    constraint_violation: float | None
    initial_simplex: FloatArray | None
    initial_simplex_objectives: FloatArray | None
    initial_simplex_evaluations: list[ObjectiveEvaluation] | None

ScalarDerivativeProvider: TypeAlias = Callable[[FloatArray], ArrayLike | Generator[FloatArray, float, ArrayLike]]
ConstraintJacobianProvider: TypeAlias = 'Callable[[FloatArray], tuple[ArrayLike, ArrayLike] | Generator[FloatArray, ConstraintResiduals, tuple[ArrayLike, ArrayLike]]]'

class CustomInnerSelection(TypedDict):
    """Endpoint that a custom inner optimizer returns: the design, its status, and a message."""
    point: ArrayLike
    status: OptimizationStatus
    n_iterations: int | None
    message: str
CountedInnerOptimizer: TypeAlias = 'Callable[[FloatArray, PointBounds, int | None], CustomInnerSelection | Generator[FloatArray, float, CustomInnerSelection]]'

class ConstrainedCallbacks(TypedDict, total=False):
    """Optional analytic providers and policy hooks of the constrained methods."""
    gradient: ScalarDerivativeProvider | None
    jacobian: ConstraintJacobianProvider | None
    hessian: ScalarDerivativeProvider | None
    lagrangian_hessian: Callable[[FloatArray, FloatArray, FloatArray], ArrayLike] | None
    hessian_model: Literal['lagrangian', 'objective'] | None
    linear_solver: Callable[[LinearProgram, SimplexOptions], ProgramResult] | None
    quadratic_solver: Callable[[QuadraticProgram, FloatArray, ActiveSetOptions], ProgramResult] | None
    line_search: MeritLineSearch | None
    move_limits: Callable[[FloatArray, float, PointBounds], PointBounds | DesignBox] | None
    convergence: ConvergenceCallback | None
    convergence_tolerance: float | None
    inner_optimizer: CountedInnerOptimizer | None
    penalty_update: Callable[[float, float, int], float] | None
    mma_solver: MmaSubproblemSolver | None

class ConstrainedPatternSearchOptions(TypedDict, total=False):
    """Use a shared row budget for feasibility-first polling or a progressive barrier."""
    search: PatternSearchOptions
    skip_ruled_out_constraints: bool

class ConstrainedPollEvaluation(TypedDict):
    """Retain actual native ConstrainedPollEvaluation physical evidence."""
    point: FloatArray
    objective_value: float
    constraints: ConstraintResiduals | None
    violation: float | None
    feasible: bool | None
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
    frame_size: float
    h_max: float | None
    infeasible_point: FloatArray | None
    next_mesh_size: float
    poll_complete: bool
    n_poll_evaluations: int
    n_reused_values: int
    poll_evaluations: list[ConstrainedPollEvaluation]
    accepted: bool
    counts: EvaluationCounts
    elapsed_seconds: float

class ConstrainedPatternSearchResult(TypedDict):
    """Retain physical observations. Feasibility is unavailable without a complete initial endpoint."""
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

if TYPE_CHECKING:
    from ._native import BayesianSurrogate, FeasibilityModel

SolverName: TypeAlias = Literal['sqp', 'slp', 'augmented-lagrangian', 'mma', 'pattern-search', 'nelder-mead', 'differential-evolution', 'particle-swarm', 'genetic-algorithm', 'covariance-matrix-adaptation', 'sampling', 'bayesian', 'steepest-descent', 'conjugate-gradient', 'quasi-newton', 'modified-newton', 'limited-memory-bfgs', 'trust-region', 'truncated-newton', 'spectral-projected-gradient', 'powell-conjugate-directions', 'subplex', 'cobyla', 'uobyqa', 'newuoa', 'bobyqa', 'lincoa', 'implicit-filtering', 'feasible-directions', 'gradient-projection', 'interior-point', 'trust-region-sqp', 'filter-sqp', 'reduced-hessian-sqp', 'generalized-reduced-gradient', 'cobyqa', 'nonlinear-branch-and-bound', 'outer-approximation', 'spatial-branch-and-bound', 'dividing-rectangles', 'simulated-annealing', 'stogo', 'basin-hopping', 'multistart', 'simplicial-homology', 'radial-basis', 'tree-parzen', 'random-forest', 'esch', 'controlled-random-search', 'stochastic-ranking-evolution-strategy', 'natural-evolution-strategy', 'artificial-bee-colony', 'ant-colony']

class PopulationSolverOptions(TypedDict, total=False):
    """Options record of a population solver of solve: method options, domain policies, and the seed (default 0)."""
    options: EschOptions | ControlledRandomSearchOptions | StochasticRankingEvolutionStrategyOptions | NaturalEvolutionStrategyOptions | ArtificialBeeColonyOptions | AntColonyOptions | DifferentialEvolutionOptions | ParticleSwarmOptions | GeneticAlgorithmOptions | CovarianceMatrixAdaptationOptions
    feasibility: PopulationFeasibilityOptions
    seed: int

class SamplingSolverOptions(TypedDict, total=False):
    """Options record of sampling in solve; explicit points replace the start rows."""
    options: BruteForceOptions
    direct: DirectSamplingOptions
    feasibility: PopulationFeasibilityOptions
    points: ArrayLike | None
    seed: int

class BayesianSolverOptions(TypedDict, total=False):
    """Options record of bayesian in solve: the BayesianOptions and the seed (default 0); solve passes no callbacks."""
    options: BayesianOptions
    seed: int

class GradientSolverOptions(TypedDict, total=False):
    """Options record of a gradient method in solve: the method options without evaluation, and the merit record."""
    options: LocalOptions | ConjugateGradientOptions | QuasiNewtonOptions | ModifiedNewtonOptions | LimitedMemoryBfgsOptions | TrustRegionOptions | TruncatedNewtonOptions | SpectralProjectedGradientOptions
    evaluation: EvaluationOptions

SolveOptions: TypeAlias = 'NonlinearBranchAndBoundOptions | OuterApproximationOptions | SpatialBranchAndBoundOptions | DividingRectanglesOptions | SimulatedAnnealingOptions | StogoOptions | BasinHoppingOptions | MultistartOptions | SimplicialHomologyOptions | RadialBasisOptimizationOptions | TreeParzenEstimatorOptions | RandomForestOptions | SqpOptions | SlpOptions | AugmentedLagrangianOptions | MovingAsymptotesOptions | ConstrainedPatternSearchOptions | NelderMeadOptions | FeasibleDirectionsOptions | GradientProjectionOptions | InteriorPointOptions | TrustRegionSqpOptions | FilterSqpOptions | ReducedHessianSqpOptions | GeneralizedReducedGradientOptions | CobyqaOptions | SubplexOptions | CobylaOptions | UobyqaOptions | NewuoaOptions | BobyqaOptions | LincoaOptions | ImplicitFilteringOptions | PowellConjugateDirectionsOptions | PopulationSolverOptions | SamplingSolverOptions | BayesianSolverOptions | GradientSolverOptions'

class ObjectiveLog(TypedDict):
    """Retained objective calls of solve: one design matrix and one value vector per call, in call order."""
    inputs: list[FloatArray]
    values: list[FloatArray]
    number_of_calls: int
    number_of_evaluations: int
    truncated: bool

class ConstraintLog(TypedDict):
    """Retained constraint calls of solve: one design matrix and one residual list per call, in call order."""
    inputs: list[FloatArray]
    values: list[list[ConstraintResiduals]]
    number_of_calls: int
    number_of_evaluations: int
    truncated: bool

class LocalRunRecord(TypedDict):
    """Keep one start and its local solve evidence. The outer counts already include the callback rows."""
    start: FloatArray
    result: SolveResult
    counts: EvaluationCounts

class DividingRectanglesOptions(TypedDict, total=False):
    """Control DIRECT selection, global gap checks and retained observations."""
    max_iterations: int
    max_evaluations: int
    epsilon: float
    locally_biased: bool
    lipschitz_constant: float | None
    gap_tolerance: float
    constraint_handling: Literal['barrier', 'auxiliary-function']
    evaluation: EvaluationOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_trials: bool

class DividingRectanglesIteration(TypedDict):
    """Identify the selected rectangles before the cuts and the best sample afterward."""
    iteration: int
    point: FloatArray
    objective_value: float
    rectangle_count: int
    potentially_optimal_centers: FloatArray
    potentially_optimal_sizes: FloatArray
    trial_points: FloatArray | None
    trial_objectives: FloatArray | None
    lower_bound: float | None
    gap: float | None
    counts: EvaluationCounts
    elapsed_seconds: float

class DividingRectanglesResult(TypedDict):
    """Return the best observation and a global gap when its evidence is available."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    rectangle_count: int
    lower_bound: float | None
    gap: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[DividingRectanglesIteration]

class SimulatedAnnealingOptions(TypedDict, total=False):
    """Choose trial steps, cooling, local refinement, row limits and block retention."""
    visiting: Literal['gaussian', 'cauchy', 'tsallis']
    schedule: Literal['geometric', 'logarithmic', 'tsallis']
    initial_temperature: float
    step_scale: float
    visiting_q: float
    acceptance_q: float
    cooling_rate: float
    block_size: int
    reanneal_ratio: float
    max_reanneals: int
    max_iterations: int
    max_evaluations: int
    evaluation: EvaluationOptions
    local_solver: SolverName | None
    local_options: SolveOptions | None
    seed: int
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_evaluations: bool

class SimulatedAnnealingIteration(TypedDict):
    """One block with its temperature, accepted fraction, best observation and current state.

    A true reannealed flag marks the first block after a temperature reset.
    """
    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    temperature: float
    acceptance_rate: float
    reannealed: bool
    current_point: FloatArray
    current_objective: float
    counts: EvaluationCounts
    elapsed_seconds: float

class SimulatedAnnealingResult(TypedDict):
    """Return the best outer observation and separate local solver records.

    Annealing never certifies convergence. Its success flag stays false even after a successful local run.
    The evaluations_completed status means cooling finished before either budget ran out.
    """
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[SimulatedAnnealingIteration]
    local_runs: list[LocalRunRecord]
    initial_rng_state: ChaChaGeneratorState

class StogoOptions(TypedDict, total=False):
    """Control box visits and projected searches in stochastic global optimization (StoGO)."""
    max_iterations: int
    max_evaluations: int
    starts_per_box: int
    local_max_iterations: int
    gradient_tolerance: float
    gradient_step: CoordinateControl
    seed: int
    retain_history: bool
    history_stride: int
    history_limit: int | None

class StogoIteration(TypedDict):
    """Record a visited box and the best observation so far.

    The estimated lower bound ranks boxes. It gives no optimality certificate.
    Each row in starts matches one zero-based entry in local_run_indices.
    """
    iteration: int
    point: FloatArray
    objective_value: float
    bounds: PointBounds
    parent_iteration: int | None
    split_dimension: int | None
    sample: FloatArray
    sample_value: float
    sample_gradient: FloatArray
    gradient_limits: FloatArray
    estimated_lower_bound: float | None
    starts: FloatArray
    local_run_indices: list[int]
    counts: EvaluationCounts
    elapsed_seconds: float

class StogoResult(TypedDict):
    """Return the best observation and all local runs in call order.

    Each entry in local_bounds gives the box of the corresponding local run.
    Local convergence never sets the outer success flag. A denied initial
    observation leaves objective_value and initial_rng_state unset.
    """
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    initial_rng_state: ChaChaGeneratorState | None
    history: list[StogoIteration]
    local_runs: list[LocalRunRecord]
    local_bounds: list[PointBounds]


class BasinHoppingOptions(TypedDict, total=False):
    """Choose a local solver and control random displacements and uphill acceptance."""
    local_solver: SolverName
    local_options: SolveOptions | None
    max_iterations: int
    max_evaluations: int
    step_size: float
    temperature: float
    target_acceptance_rate: float
    adaptation_interval: int
    step_factor: float
    constraint_selection: ConstraintSelection
    evaluation: EvaluationOptions
    seed: int
    retain_evaluations: bool
    retain_history: bool
    history_stride: int
    history_limit: int | None

class BasinHoppingIteration(TypedDict):
    """Record the trial score and the current endpoint after the acceptance decision."""
    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    trial_objective_value: float
    acceptance_probability: float
    accepted: bool
    step_size: float
    acceptance_rate: float
    best_run_index: int | None
    counts: EvaluationCounts
    elapsed_seconds: float

class BasinHoppingResult(TypedDict):
    """Return the best outer observation and each local solve with its own status."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    initial_rng_state: ChaChaGeneratorState
    history: list[BasinHoppingIteration]
    local_runs: list[LocalRunRecord]
    best_run_index: int | None
    best_run: LocalRunRecord | None

StartSelection: TypeAlias = Literal['all', 'mlsl', 'scatter-search']

class MultistartOptions(TypedDict, total=False):
    """Select starts, configure a local solver and limit the combined evaluation cost."""
    start_selection: StartSelection
    local_solver: SolverName
    local_options: SolveOptions | None
    batch_size: int
    max_iterations: int
    max_evaluations: int
    sigma: float
    penalty_weight: float
    distance_factor: float
    wait_cycle: int
    threshold_factor: float
    candidate_tolerance: float
    estimate_unseen: bool
    constraint_selection: ConstraintSelection
    evaluation: EvaluationOptions
    seed: int
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_evaluations: bool

class MultistartIteration(TypedDict):
    """Report one sample batch, the starts it triggered and the best outer observation."""
    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    samples: FloatArray
    sample_objectives: FloatArray
    starts: FloatArray
    critical_distance: float | None
    merit_threshold: float | None
    counts: EvaluationCounts
    elapsed_seconds: float

class MultistartResult(TypedDict):
    """Keep the outer incumbent and all local runs. Candidate indices are zero-based."""
    point: FloatArray
    objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    initial_point: FloatArray
    initial_objective_value: float | None
    initial_rng_state: ChaChaGeneratorState
    history: list[MultistartIteration]
    local_runs: list[LocalRunRecord]
    candidate_indices: list[int]
    candidates: list[LocalRunRecord]
    estimated_unseen_minima: float | None
    elapsed_seconds: float

class MultiFidelityCounts(EvaluationCounts):
    """Count callback work and the full resource charge for each evaluated row."""
    resource: float

class SimplicialHomologyOptions(TypedDict, total=False):
    """Choose the first grid, local search and optional pool stability stop."""
    initial_subdivisions: int
    stable_iterations: int | None
    max_iterations: int
    max_evaluations: int
    local_solver: SolverName
    local_options: SolveOptions | None
    candidate_tolerance: float
    constraint_selection: ConstraintSelection
    evaluation: EvaluationOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_evaluations: bool

class SimplicialHomologyIteration(TypedDict):
    """Record the grid resolution, candidate count and actual local starts."""
    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None
    subdivisions: int
    vertex_count: int
    pool_size: int
    stable_iterations: int
    starts: FloatArray
    counts: EvaluationCounts
    elapsed_seconds: float

class SimplicialHomologyResult(TypedDict):
    """Keep the best outer observation and the local runs grouped by endpoint."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[SimplicialHomologyIteration]
    local_runs: list[LocalRunRecord]
    candidate_indices: list[int]
    candidates: list[LocalRunRecord]

class RadialBasisOptimizationOptions(TypedDict, total=False):
    """Choose the candidate pool and the size of the initial sample."""
    candidates: Literal['global-local', 'dycors']
    initial_evaluations: int
    candidate_count: int
    perturbation_scale: float
    max_iterations: int
    max_evaluations: int
    seed: int
    evaluation: EvaluationOptions
    retain_history: bool
    history_stride: int
    history_limit: int | None

class RadialBasisIteration(TypedDict):
    """Compare interpolation errors and the weight given to predicted merit."""
    iteration: int
    point: FloatArray
    objective_value: float
    trial_point: FloatArray
    trial_value: float
    loo_errors: FloatArray
    prediction_weight: float
    perturbation_probability: float
    counts: EvaluationCounts
    elapsed_seconds: float

class RadialBasisResult(TypedDict):
    """Keep observed merits and radial basis model selection evidence."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    observed_points: FloatArray
    observed_values: FloatArray
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    model_fits: int
    acquisition_rows: int
    elapsed_seconds: float
    history: list[RadialBasisIteration]
    initial_rng_state: ChaChaGeneratorState

class TreeParzenEstimatorOptions(TypedDict, total=False):
    """Set the rank split and choose joint or independent density kernels."""
    gamma: float
    n_startup: int
    n_candidates: int
    multivariate: bool
    max_evaluations: int
    max_iterations: int
    evaluation: EvaluationOptions
    seed: int
    retain_history: bool
    history_stride: int
    history_limit: int | None
    retain_candidates: bool

class TreeParzenEstimatorIteration(TypedDict):
    """Identify the split, trial index and optional candidate log ratios."""
    iteration: int
    point: FloatArray
    objective_value: float
    ranked_indices: list[int]
    split_index: int
    candidate_points: FloatArray | None
    log_ratios: FloatArray | None
    trial_index: int
    trial_point: FloatArray
    trial_value: float
    counts: EvaluationCounts
    elapsed_seconds: float

class TreeParzenEstimatorResult(TypedDict):
    """Keep observed merits and the history of density comparisons."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    observed_points: FloatArray
    observed_values: FloatArray
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    model_fits: int
    acquisition_rows: int
    elapsed_seconds: float
    history: list[TreeParzenEstimatorIteration]
    initial_rng_state: ChaChaGeneratorState

class RandomForestOptions(TypedDict, total=False):
    """Control the forest size, local search and frequency of uniform trials."""
    initial_evaluations: int
    n_trees: int
    random_candidates: int
    local_starts: int
    local_steps: int
    random_interval: int
    max_iterations: int
    max_evaluations: int
    evaluation: EvaluationOptions
    seed: int
    retain_history: bool
    history_stride: int
    history_limit: int | None

class RandomForestIteration(TypedDict):
    """Identify the winning proposal and any forest predictions used to choose it."""
    iteration: int
    point: FloatArray
    objective_value: float
    trial_point: FloatArray
    trial_value: float
    source: Literal['pool', 'local', 'random']
    predicted_mean: float | None
    predicted_standard_deviation: float | None
    expected_improvement: float | None
    acquisition_rows: int
    counts: EvaluationCounts
    elapsed_seconds: float

class RandomForestResult(TypedDict):
    """Keep observed merits and distinguish model fits from random draws."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    observed_points: FloatArray
    observed_values: FloatArray
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    model_fits: int
    acquisition_rows: int
    elapsed_seconds: float
    history: list[RandomForestIteration]
    initial_rng_state: ChaChaGeneratorState

class SuccessiveHalvingOptions(TypedDict, total=False):
    """Configure all Hyperband brackets or one successive halving schedule."""
    brackets: Literal['single', 'hyperband']
    reduction_factor: int
    n_designs: int | None
    max_iterations: int | None
    max_evaluations: int | None
    seed: int
    history_stride: int
    history_limit: int | None

class SuccessiveHalvingIteration(TypedDict):
    """Compare the planned and evaluated designs at one resource level."""
    iteration: int
    bracket: int
    rung: int
    resource: float
    planned_size: int
    designs: FloatArray
    values: FloatArray
    point: FloatArray
    objective_value: float
    counts: MultiFidelityCounts
    elapsed_seconds: float

class SuccessiveHalvingResult(TypedDict):
    """Keep every evaluated rung and the selected design at the highest resource reached."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    budget_exhausted: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: MultiFidelityCounts
    elapsed_seconds: float
    rungs: list[SuccessiveHalvingIteration]
    history: list[SuccessiveHalvingIteration]
    initial_rng_state: ChaChaGeneratorState | None

class MultiobjectiveBayesianOptions(TypedDict, total=False):
    """Select ParEGO or expected hypervolume improvement for a multiobjective search."""
    acquisition: Literal['parego', 'ehvi']
    initial_evaluations: int
    trial_batch_size: int
    max_iterations: int
    max_evaluations: int | None
    evaluation_budget: EvaluationBudget | None
    augmentation: float
    hypervolume_reference_point: ArrayLike | None
    monte_carlo_samples: int | None
    fit_hyperparameters: bool
    retain_surrogates: bool
    history_stride: int
    history_limit: int | None

class MultiobjectiveBayesianIteration(TypedDict):
    """Keep predicted gains and the observed tradeoffs after one trial."""
    iteration: int
    counts: EvaluationCounts
    elapsed_seconds: float
    front_change: float
    stall_iterations: int
    offspring: FloatArray
    offspring_objectives: FloatArray
    population: FloatArray
    population_objectives: FloatArray
    population_violations: FloatArray
    nondominated: BoolArray
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    hypervolume: float | None
    acquisition: Literal['parego', 'ehvi']
    weights: FloatArray | None
    trial_points: FloatArray
    predicted_improvement: FloatArray
    surrogates: list[BayesianSurrogate]
    log_marginal_likelihoods: FloatArray
    training_sample_count: int

class MultiobjectiveBayesianResult(TypedDict):
    """Report the final population, feasible front and model work."""
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    budget_exhausted: bool
    qualification_available: bool
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[MultiobjectiveBayesianIteration]
    final_population: FloatArray
    final_population_objectives: FloatArray
    final_population_constraints: list[ConstraintResiduals] | None
    initial_rng_state: ChaChaGeneratorState | None
    hypervolume_reference_point: FloatArray | None
    final_hypervolume: float | None
    model_fits: int
    acquisition_rows: int
    method: Literal['multiobjective-bayesian-optimization']
    seed: int
    random_algorithm: str

class ConicInteriorPointOptions(TypedDict, total=False):
    """Control conic predictor-corrector steps and history retention.

    The nonnegative step limit defaults to 100. The relative gap tolerance
    defaults to 1e-9 and the boundary step fraction to 0.99. Both lie in (0, 1).
    History defaults to every step without a limit. The stride must be positive.
    A zero limit or retain_history=False discards history. Progress output defaults off.
    """
    max_iterations: int
    tolerance: float
    step_fraction: float
    history_stride: int
    history_limit: int | None
    retain_history: bool
    print_progress: bool

class ConicInteriorPointIteration(TypedDict):
    """Record a completed predictor-corrector pair and its embedding scalars."""
    iteration: int
    point: FloatArray
    objective_value: float
    primal_residual: float
    dual_residual: float
    tau: float
    kappa: float
    complementarity: float
    centering: float
    step_length: float
    counts: EvaluationCounts
    elapsed_seconds: float

class ConicInfeasibilityCertificate(TypedDict):
    """Report separating multipliers y and z with positive contradiction -(b @ y + h @ z)."""
    equality_multipliers: FloatArray
    cone_multipliers: FloatArray
    contradiction: float

class ConicProgrammingResult(TypedDict):
    """Report the conic solution candidate and verified evidence.

    Only optimal is a success. It requires verified primal and dual witnesses
    and a closed objective gap. Unavailable bounds and certificates are None.
    A dual infeasibility ray lacks a verified feasible origin for unboundedness.
    """
    initial_point: FloatArray
    initial_objective_value: float
    point: FloatArray
    objective_value: float
    status: OptimizationStatus
    success: bool
    feasible: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[ConicInteriorPointIteration]
    slack_values: FloatArray
    cone_multipliers: FloatArray
    equality_multipliers: FloatArray
    primal_residual: float
    dual_residual: float
    dual_lower_bound: float | None
    duality_gap: float | None
    infeasibility_certificate: ConicInfeasibilityCertificate | None
    unbounded_ray: FloatArray | None
    dual_infeasibility_ray: FloatArray | None

class BranchAndBoundOptions(TypedDict, total=False):
    """Choose nodes, branching variables, Gomory cuts, gap limits and history retention."""
    node_selection: Literal['best-bound', 'depth-first']
    branching: Literal['most-fractional', 'pseudo-costs']
    cuts: Literal['none', 'gomory']
    cut_rounds: int
    absolute_gap: float
    relative_gap: float
    max_nodes: int
    max_pivots: int
    integrality_tolerance: float
    history_stride: int
    history_limit: int | None

class BranchAndBoundIteration(TypedDict):
    """Report one completed node, its relaxation and the best checked design so far."""
    iteration: int
    point: FloatArray
    objective_value: float | None
    depth: int
    node_bound: float | None
    lower_bound: float | None
    incumbent: float | None
    open_nodes: int
    branch_variable: int | None
    global_cuts: int
    local_cuts: int
    relaxation_status: OptimizationStatus | None
    counts: EvaluationCounts
    elapsed_seconds: float

class BranchAndBoundResult(TypedDict):
    """Return the checked incumbent, gap, remaining nodes, cut counts and history."""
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
    elapsed_seconds: float
    history: list[BranchAndBoundIteration]
    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None
    infeasible_leaves: int
    unresolved_nodes: int
    open_nodes: int
    global_cuts: int
    local_cuts: int
    improving_ray: FloatArray | None

class _IntegerSearchOptions(TypedDict, total=False):
    """Choose a continuous solver and set gap limits, combined work and history retention."""
    local_solver: Literal['sqp', 'interior-point']
    local_options: SqpOptions | InteriorPointOptions | None
    absolute_gap: float
    relative_gap: float
    max_iterations: int
    max_evaluations: int
    retain_history: bool
    history_stride: int
    history_limit: int | None

class NonlinearBranchAndBoundOptions(_IntegerSearchOptions, total=False):
    """Enable convex lower bounds only with exact derivatives and a convex model."""
    assume_convex: bool

class OuterApproximationOptions(NonlinearBranchAndBoundOptions, total=False):
    """Set the linear master controls independently of the continuous subproblem."""
    master_options: BranchAndBoundOptions | None

class SpatialBranchAndBoundOptions(_IntegerSearchOptions, total=False):
    """Control spatial subdivision and its continuous solves."""

class _IntegerSearchStep(TypedDict):
    """Keep the original design, residuals and cumulative work at the end of one step."""
    iteration: int
    point: FloatArray
    objective_value: float
    constraints: ConstraintResiduals
    lower_bound: float | None
    counts: EvaluationCounts
    elapsed_seconds: float

class NonlinearBranchAndBoundIteration(_IntegerSearchStep):
    """Report the current node and remaining work."""
    depth: int
    open_nodes: int
    node_bound: float | None
    excluded: bool

class OuterApproximationIteration(_IntegerSearchStep):
    """Inspect one linear master solve and the need for a feasibility search."""
    master: BranchAndBoundResult
    feasibility_search: bool

class SpatialBranchAndBoundIteration(NonlinearBranchAndBoundIteration):
    """Inspect the current box and curvature corrections."""
    bounds: PointBounds
    alpha: FloatArray

class _IntegerSearchResult(TypedDict):
    """Keep the outer evidence separate from the local solver status of each run."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None
    local_runs: list[LocalRunRecord]

class NonlinearBranchAndBoundResult(_IntegerSearchResult):
    """Separate the certified gap from an estimate based on local solutions."""
    history: list[NonlinearBranchAndBoundIteration]
    heuristic_gap: float | None
    stationarity_evidence: StationarityEvidence | None

class OuterApproximationResult(_IntegerSearchResult):
    """Identify feasibility searches by their indices in local_runs."""
    history: list[OuterApproximationIteration]
    heuristic_gap: float | None
    stationarity_evidence: StationarityEvidence | None
    feasibility_runs: list[int]

class SpatialBranchAndBoundResult(_IntegerSearchResult):
    """Report whether the box bounds were rigorous and retain each relaxation solve."""
    history: list[SpatialBranchAndBoundIteration]
    relaxation_runs: list[LocalRunRecord]
    bound_rigorous: bool

SolverDetailsKind: TypeAlias = Literal['constrained', 'pattern-search', 'unconstrained-pattern-search', 'nelder-mead', 'population', 'bayesian', 'gradient', 'limited-memory-bfgs', 'trust-region', 'sequential', 'custom', 'truncated-newton', 'spectral-projected-gradient', 'powell-conjugate-directions', 'subplex', 'cobyla', 'uobyqa', 'newuoa', 'bobyqa', 'lincoa', 'implicit-filtering', 'nonlinear-branch-and-bound', 'outer-approximation', 'spatial-branch-and-bound', 'dividing-rectangles', 'simulated-annealing', 'stogo', 'basin-hopping', 'multistart', 'simplicial-homology', 'radial-basis', 'tree-parzen', 'random-forest']

class SolverDetails(TypedDict):
    """Native record of the solver of one solve phase; result is None for a two-phase solve (sequential)."""
    kind: SolverDetailsKind
    result: NonlinearBranchAndBoundResult | OuterApproximationResult | SpatialBranchAndBoundResult | DividingRectanglesResult | SimulatedAnnealingResult | StogoResult | BasinHoppingResult | MultistartResult | SimplicialHomologyResult | RadialBasisResult | TreeParzenEstimatorResult | RandomForestResult | ConstrainedOptimizationResult | ConstrainedPatternSearchResult | PatternSearchResult | NelderMeadResult | FeasiblePopulationResult | BayesianOptimizationResult | GradientOptimizationResult | PointOptimizationResult | TrustRegionResult | TruncatedNewtonResult | SpectralProjectedGradientResult | PowellConjugateDirectionsResult | SubplexResult | CobylaResult | UobyqaResult | NewuoaResult | BobyqaResult | LincoaResult | ImplicitFilteringResult | None

class SolveResult(TypedDict):
    """Return one solve envelope. Success requires a feasible design and a successful solver status.

    constraint_violation is None exactly when feasible is None. A returned earlier design
    (best_feasible_selected) is never a convergence certificate.
    """
    point: FloatArray
    objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    initial_point: FloatArray
    initial_objective_value: float | None
    final_constraints: ConstraintResiduals | None
    objective_threshold: float | None
    elapsed_seconds: float
    objective_log: ObjectiveLog | None
    constraint_log: ConstraintLog | None
    search_result: SolveResult | None
    refinement_result: SolveResult | None
    returned_phase: Literal['search', 'refinement'] | None
    feasibility_result: FeasibleStartResult | None
    details: SolverDetails

QuantityMapper: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]
CombinedQuantityMapper: TypeAlias = Callable[[FloatArray, FloatArray], tuple[ArrayLike | None, ArrayLike | None]]
ResponseRetention: TypeAlias = Literal['none', 'metrics', 'all']

class QuantityEvaluationOptions(EvaluationOptions, total=False):
    """Merit record of optimize_quantities_of_interest; scalarizer reduces two or more objective columns to one value per row."""
    scalarizer: Callable[[FloatArray], ArrayLike] | None

class ParetoQuantitySolverOptions(TypedDict, total=False):
    """Options record of the mapped Pareto workflow: pareto_search_domain options, domain policies, and the seed."""
    options: ParetoSearchOptions
    feasibility: PopulationFeasibilityOptions
    seed: int

class ResponseRecord(TypedDict):
    """One uncached mapping call: full design rows and their performance and physical-feasibility measures."""
    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray

class MappedOptimizationResult(TypedDict):
    """Return a mapped scalar result; objective is None without an evaluated design and +inf for a rejected design."""
    design: FloatArray
    objective: float | None
    optimization: SolveResult
    evaluations: list[ResponseRecord]
    number_of_evaluations: int
    response_retention: ResponseRetention
    responses_truncated: bool
    final_evaluation: ResponseRecord | None

class MappedParetoResult(TypedDict):
    """Return the reconstructed mapped Pareto archive. Success does not certify a complete Pareto front."""
    designs: FloatArray
    objectives: FloatArray
    rejected: BoolArray
    final_feasible: BoolArray
    status: OptimizationStatus
    success: bool
    feasible: bool | None
    final_hypervolume: float | None
    message: str
    optimization: FeasibleParetoResult
    evaluations: list[ResponseRecord]
    final_evaluation: ResponseRecord | None
    number_of_evaluations: int
    response_retention: ResponseRetention
    responses_truncated: bool

class BayesianOptions(TypedDict, total=False):
    """Override Bayesian optimization controls; the call owns the run ledger, and max_evaluations caps every row."""
    max_iterations: int
    initial_evaluations: int
    trial_batch_size: int
    evaluate_from_batch: int
    initial_exploration: float
    objective_threshold: float
    constraint_tolerance: float | None
    allow_repeated_evaluations: bool
    use_surrogate_constraints: bool
    kernel: Literal['squared_exponential', 'exponential', 'matern32', 'matern52', 'rational_quadratic']
    basis: Literal['zero', 'constant', 'linear', 'quadratic']
    rational_quadratic_alpha: float | None
    kernel_length_scale: float | None
    signal_variance: float | None
    noise: float | None
    fit_hyperparameters: bool
    noise_standard_deviation_lower_bound: float | None
    hyperparameter_max_iterations: int
    acquisition_max_iterations: int
    max_training_samples: int | None
    reevaluate_final_candidate: bool
    retain_surrogates: bool
    retain_trial_points: bool
    history_stride: int
    history_limit: int | None
    max_evaluations: int | None
    modeled_feasibility: bool
    max_model_fits: int | None
    max_acquisition_rows: int | None
    warm_start_hyperparameters: bool

UncertaintyKind: TypeAlias = Literal['response', 'latent']
BayesianAcquisitionKind: TypeAlias = Literal['acquisition', 'feasibility_weighted', 'feasibility']

class BayesianPrediction(TypedDict):
    """Predictive mean and nonnegative standard deviation of each design row."""
    mean: FloatArray
    standard_deviation: FloatArray
    uncertainty_kind: UncertaintyKind

class SurrogatePredictionLike(Protocol):
    """Any prediction object with one mean and one standard deviation per design row."""

    @property
    def mean(self) -> ArrayLike:
        """Return one predictive mean per design row."""
        ...

    @property
    def standard_deviation(self) -> ArrayLike:
        """Return one nonnegative predictive standard deviation per design row."""
        ...

class BayesianModel(Protocol):
    """Structural type of a caller model: an object with predict(points, *, uncertainty_kind)."""

    def predict(self, points: FloatArray, *, uncertainty_kind: UncertaintyKind = 'response') -> BayesianPrediction | SurrogatePredictionLike:
        """Return one mean and one standard deviation per design row."""
        ...

class AcquisitionOptimizerOutput(TypedDict):
    """One acquisition search from one trial start; unreported evidence stays None."""
    design: FloatArray
    negative_acquisition: NotRequired[float | None]
    converged: NotRequired[bool | None]
    termination: NotRequired[str | None]
    iterations: NotRequired[int | None]
    acquisition_evaluations: NotRequired[int | None]

class BayesianConstraintTolerances(TypedDict):
    """Feasibility tolerances of a Bayesian run, one per inequality and per equality residual."""
    inequality: FloatArray
    equality: FloatArray

class BayesianIteration(TypedDict):
    """One retained Bayesian iteration; scores come from previous_surrogate, surrogate is the refit."""
    iteration: int
    point: FloatArray
    objective_value: float
    exploration: float
    trial_points: FloatArray
    candidate_points: FloatArray
    predicted_improvement: FloatArray
    acquisition_optimizer_outputs: list[AcquisitionOptimizerOutput]
    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    surrogate: BayesianSurrogate | BayesianModel | None
    previous_surrogate: BayesianSurrogate | BayesianModel | None
    previous_best_value: float
    evaluation_offset: int
    acquisition_uncertainty_kind: Literal['latent'] | None
    training_sample_count: int | None
    acquisition_kind: BayesianAcquisitionKind
    predicted_feasibility: FloatArray | None
    previous_feasibility_model: FeasibilityModel | None

class BayesianOptimizationResult(TypedDict):
    """Return the best feasible observation. success needs a feasible objective-threshold stop."""
    point: FloatArray
    objective_value: float | None
    initial_point: FloatArray
    initial_objective_value: float | None
    status: OptimizationStatus
    solver_status: OptimizationStatus
    success: bool
    useful_completion: bool
    feasible: bool | None
    constraint_violation: float | None
    message: str
    n_iterations: int
    counts: EvaluationCounts
    elapsed_seconds: float
    history: list[BayesianIteration]
    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: list[ConstraintResiduals]
    constraint_tolerances: BayesianConstraintTolerances | None
    selected_observation_index: int | None
    surrogate: BayesianSurrogate | BayesianModel | None
    initial_surrogate: BayesianSurrogate | BayesianModel | None
    initial_points: FloatArray | None
    objective_threshold: float
    constraint_tolerance: float | None
    training_sample_count: int | None
    final_reevaluated: bool | None
    initial_rng_state: ChaChaGeneratorState | None
    model_fits: int
    acquisition_rows: int

BayesianSampler: TypeAlias = Callable[[FloatArray, FloatArray, int, int, Literal['initial', 'trial']], ArrayLike]
BayesianAcquisition: TypeAlias = 'Callable[[FloatArray, BayesianSurrogate | BayesianModel, float, float], ArrayLike]'
AcquisitionRequest: TypeAlias = "FloatArray | tuple[Literal['constraints'], FloatArray]"
AcquisitionOptimizer: TypeAlias = 'Callable[[FloatArray, DesignBox, BayesianConstraintTolerances | None], ArrayLike | AcquisitionOptimizerOutput | Generator[AcquisitionRequest, float | ConstraintResiduals, ArrayLike | AcquisitionOptimizerOutput]]'
ExplorationUpdate: TypeAlias = Callable[[float, float, int], float]
class BayesianResponse(TypedDict):
    """Response of one model fit: kind 'objective', 'inequality', or 'equality'; column is the zero-based constraint column (None for the objective)."""
    kind: Literal['objective', 'inequality', 'equality']
    column: int | None

class BayesianFitContext(TypedDict):
    """Context of one model_trainer call: the response, and with warm starts the object that the trainer returned at the previous fit of it (else None)."""
    response: BayesianResponse
    previous: BayesianSurrogate | BayesianModel | None

ModelTrainer: TypeAlias = 'Callable[[FloatArray, FloatArray, BayesianOptions, BayesianFitContext], BayesianSurrogate | BayesianModel]'

class LinearConstraintsEvidence(TypedDict):
    """Linear inequality and equality rows, as new arrays."""
    inequality_matrix: FloatArray
    inequality_rhs: FloatArray
    equality_matrix: FloatArray
    equality_rhs: FloatArray
BooleanArray: TypeAlias = NDArray[np.bool_]
CountSchedule: TypeAlias = int | Sequence[int] | dict[Literal['fixed'], int] | dict[Literal['values'], list[int]]

class RegionDefinition(TypedDict):
    """Retained region evidence: sample rows with aligned inside and shape labels."""
    samples: FloatArray
    is_inside: BooleanArray
    is_shape: BooleanArray

class RegionClassification(TypedDict):
    """Inclusive membership labels and aligned signed ranking scores."""
    is_inside: BooleanArray
    score: FloatArray

class GeometryWorkPolicy(TypedDict, total=False):
    """Work limits and the solver tolerance of exact geometry calculations.

    planar_vertex_method='enumeration' (default) solves every boundary row choice of a planar region.
    'incremental' is the opt-in double description method: its work follows the vertex count, and it can
    complete where 'enumeration' reports work-limit or arithmetic-unavailable.
    """
    precision_digits: int
    maximum_combinations: int | None
    planar_vertex_method: Literal['enumeration', 'incremental']
    maximum_facets: int | None
    maximum_cells: int | None
    maximum_linear_programs: int | None
    maximum_linear_program_iterations: int
    linear_program_tolerance: float

class RegionSamplingOptions(TypedDict, total=False):
    """Limits and optional diagnostics of rejection sampling inside regions, as in `sample_region`."""
    maximum_evaluations: int | None
    maximum_batches: int | None
    maximum_refill_batch_size: int | None
    adaptive_batch_size: bool
    maximum_padding: int
    retain_history: bool

class HitAndRunOptions(TypedDict, total=False):
    """Work and retention options of an exact-chord hit-and-run Markov chain."""
    burn_in: int
    thinning: int
    maximum_direction_attempts: int
    maximum_seed_proposals: int
    initial_point: FloatArray | None
    maximum_proposals: int | None
    maximum_transitions: int | None
    retain_history: bool

class RegionSamplingRecord(TypedDict):
    """Cumulative sampler counts after one batch or one completed chain transition."""
    accepted: int
    proposals: int
    batches: int

class RegionSamplingResult(TypedDict):
    """Rows inside the region, optional rejected padding, and the sampler work."""
    samples: FloatArray
    padding_samples: FloatArray
    requested: int
    attempted_count: int
    batches: int
    direction_draws: int
    termination: Literal['complete', 'proposal-limit', 'batch-limit', 'no-seed', 'direction-limit']
    history: list[RegionSamplingRecord] | None
    elapsed_seconds: float

class MeasureOptions(TypedDict, total=False):
    """Sample count, seed, and work cap of a Monte Carlo measure estimate."""
    number_samples: int | None
    seed: int
    prefer_exact: bool
    refresh: bool
    confidence_level: float
    maximum_membership_rows: int | None
    evaluation_batch_size: int | None

class MeasureEstimate(TypedDict):
    """Exact or estimated measure with its actual sampling evidence."""
    value: float | None
    sample_count: int
    evaluations: int
    seed: int
    standard_error: float | None
    exact: bool
    inside_count: int | None
    confidence_level: float
    fraction_interval: list[float] | None
    measure_interval: list[float] | None
    cache_hit: bool
    evaluation_batch_size: int | None

class PlanarTrimmingOptions(TypedDict, total=False):
    """Options of the planar cut proposals of a region trim."""
    reference_designs: Literal['all', 'keep', 'boundary', 'center']
    trimming_slack: float
    consider_only_keep_in_slack: bool
    normalize_variables: bool
    tolerance: float | None
    maximum_candidates: int | None
    workers: int

class CornerTrimmingOptions(TypedDict, total=False):
    """Options of the corner-removal cut proposals of a region trim."""
    corners_to_test: Literal['all', 'away']
    trimming_slack: float
    consider_only_keep_in_slack: bool
    normalize_variables: bool
    maximum_candidates: int | None

class DesignLabels(TypedDict):
    """Per-row scores and labels. The labels derive from deficits, not from score signs."""
    score: FloatArray
    is_good_performance: BooleanArray
    is_physically_feasible: BooleanArray
    is_acceptable: BooleanArray
    is_useful: BooleanArray

class RandomProvenance(TypedDict):
    """Generator algorithm and seed of a seeded box run."""
    algorithm: str
    seed: int

class ComponentTrimmingOptions(TypedDict, total=False):
    """Options of the greedy component trimming search and of leanness."""
    ranking: Literal['sample-counts', 'viable-then-measure']
    passes: Literal['single', 'full', 'reduced']
    order: Literal['score-ascending', 'score-descending', 'score-ascending-then-descending', 'random']
    maximum_passes: int | None
    planar: PlanarTrimmingOptions
    corner: CornerTrimmingOptions
    geometry_work: GeometryWorkPolicy
    measure: MeasureOptions
    retain_diagnostics: bool
    workers: int
    defer_leanness_updates: bool
    leanness_order: Literal['score-ascending', 'score-descending', 'random']

class ComponentSsoOptions(TypedDict, total=False):
    """Options of `optimize_components`.

    Only performance rows get a ranking score. Physical rows get only labels from their deficit
    signs, so there are no physical scoring keys, and an unknown key raises ValueError.
    """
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
    do_not_adapt_on_full_purity: bool
    minimum_purity_for_adaptation: float
    maximum_purity_for_adaptation: float
    minimum_growth_factor: float
    maximum_growth_factor: float
    growth_adaptation: Literal['linear', 'volume', 'volume-conservative']
    minimum_growth_exponent: float
    apply_leanness: Literal['always', 'end-only', 'never']
    use_padding: bool
    minimum_padding: int
    maximum_padding: int | None
    shape_exploration: Literal['simple', 'advanced'] | None
    shape_consolidation: Literal['simple', 'advanced'] | None
    shape_samples_useful_exploration: bool
    shape_samples_useful_consolidation: bool
    reuse_previous_samples: bool
    maximum_reused_samples: int | None
    retain_padding_samples: bool
    retain_shape_samples: bool
    retain_trimming_samples: bool
    requirement_space: Literal['Omega0', 'Omega1', 'Omega2', 'Omega3']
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
    save_geometry_change: bool
    performance_scoring: DeficitScoringOptions
    performance_weights: ArrayLike | None

class ComponentCutRecord(TypedDict):
    """One selected cut with its full-product evidence after the region rule applies."""
    component: int
    target: int
    anchor: int | None
    retained_viable: int
    residual_exclusions: int
    weighted_measure: float | None
    measure_status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    viable_volume: float | None

class ComponentTrimResult(TypedDict):
    """Describe selected component geometry, completion evidence, and optional native timings.

    Native timings remain available without diagnostics. Opaque trimmer timings remain None.
    candidates_evaluated counts actual construction attempts.
    unavailable_trials counts proposals dropped because their trial geometry was unavailable.
    shortcut_trials counts trials whose hull membership came from a fast_trial_membership shortcut.
    A positive count with search_complete=True states that the completion relies on the shortcuts.
    rank_deficient_trials counts hull trials rejected because their inside rows cannot span a
    full-dimensional hull. Such a trial has zero measure. It is not unavailable, so search_complete stays True.
    """
    timings: TrimmingTimings | None
    candidate_regions: list[CandidateRegion]
    is_inside: BooleanArray
    measure: float | None
    retained_viable: int
    residual_exclusions: int
    residual_exclusion_indices: list[int]
    all_requested_exclusions_removed: bool
    stopped_at_pass_cap: bool | None
    passes_completed: int
    candidates_evaluated: int
    search_complete: bool
    status: Literal['complete', 'work-limit', 'geometry-unavailable', 'completion-unavailable']
    geometry_status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    diagnostics: list[ComponentCutRecord] | None
    viable_volume: float | None
    unavailable_trials: int
    shortcut_trials: int
    rank_deficient_trials: int

class ComponentTrimData(TypedDict):
    """Aligned trimming evidence. Synthetic shape and padding rows stay marked apart from evaluated rows."""
    samples: FloatArray
    acceptable: BooleanArray
    useful: BooleanArray
    score: FloatArray
    is_auxiliary: BooleanArray

class ComponentLeannessResult(TypedDict):
    """Result of `make_components_lean`."""
    candidate_regions: list[CandidateRegion]
    is_inside: BooleanArray
    protected_rows: int
    residual_removals: int
    candidates_evaluated: int
    cuts_applied: int
    search_complete: bool
    status: Literal['complete', 'work-limit', 'geometry-unavailable', 'completion-unavailable']
    geometry_status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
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
    """Result of one geometry comparison, with its actual work."""
    change: float | None
    complete: bool
    status: Literal['complete', 'work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance']
    metric: Literal['box-endpoints', 'convex-hausdorff', 'corner-exposed-faces', 'empty-set-convention', 'provider-defined']
    planned_linear_programs: int
    linear_programs: int
    linear_program_iterations: int
    geometry_cells: int
    numerical_tolerance: float | None
    native_work_applicable: bool
    provider_metric: str | None
    provider_work: DynamicWorkEvidence | None

class ComponentIterationRecord(TypedDict):
    """Describe one completed component iteration and independently optional evidence.

    Trimming timings remain available to progress when iteration and trimming history are disabled.
    They remain None when trimming did not run or an opaque trimmer supplied no internal timings.
    all_requested_exclusions_removed is True when no requested exclusion remains after the trim, and None
    when trimming did not run. evaluation_metadata is the metadata of the batch evaluation when
    save_evaluation_metadata (or retain_evaluations) is True, else None; a Python metadata object keeps its identity.
    """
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
    phase: Literal['exploration', 'consolidation']
    number_samples: int
    number_acceptable: int
    number_good: int
    number_physically_feasible: int
    number_useful: int
    number_joint: int
    purity: float
    growth_rate: float | None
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
    trimming_status: Literal['complete', 'work-limit', 'geometry-unavailable', 'completion-unavailable'] | None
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
    growth_rate_update: GrowthRateUpdate | None
    growth_rate_after_rollback: float | None

class ComponentOptimizationResult(TypedDict):
    """Result of a component run: the last accepted regions and all requested run evidence."""
    trimming_strategy_work: list[ComponentStrategyWork]
    final_leanness_status: Literal['complete', 'work-limit', 'geometry-unavailable', 'completion-unavailable'] | None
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
    geometry_status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    final_measure: float | None
    final_component_measures: list[MeasureEstimate]
    elapsed_seconds: float
    random_provenance: RandomProvenance | None
    termination_reasons: list[SsoTerminationReason]
    has_useful_retained_evidence: bool
    provider_geometry_work: list[DynamicWorkEvidence | None]
    effective_options: ComponentSsoOptions
    evaluator_snapshot: object | None
    operation_summary: SsoOperationSummary
    finalization_timings: FinalizationTimings
    initial_rng_state: ChaChaGeneratorState | None

class BoxOptimizationResult(TypedDict):
    """Candidate box and run evidence. No field certifies feasibility at unsampled designs."""
    initial_design: DesignBox
    design_space: DesignBox
    candidate_box: DesignBox
    options: BoxSsoOptions
    iterations: list[BoxIteration]
    n_iterations: int
    evaluated_rows: int
    evaluation_batches: int
    termination_reason: SsoTerminationReason
    final_measure: float
    domain_measure: float | None
    elapsed_seconds: float
    random_provenance: RandomProvenance | None
    termination_reasons: list[SsoTerminationReason]
    has_useful_retained_evidence: bool
    effective_options: BoxSsoOptions
    evaluator_snapshot: object | None
    operation_summary: SsoOperationSummary
    finalization_timings: FinalizationTimings
    initial_rng_state: ChaChaGeneratorState | None

class ScorerCallbacks(TypedDict, total=False):
    """Rank both deficit groups in compensation scoring. Labels still come from deficit signs."""
    performance_good: Callable[[FloatArray, FloatArray], ArrayLike] | None
    performance_bad: Callable[[FloatArray, FloatArray], ArrayLike] | None
    physical_good: Callable[[FloatArray, FloatArray], ArrayLike] | None
    physical_bad: Callable[[FloatArray, FloatArray], ArrayLike] | None

class PerformanceScorerCallbacks(TypedDict, total=False):
    """Rank the performance rows of a box run. Labels still come from deficit signs.

    A box run keeps no physical score, so there are no physical scorer keys,
    and any other key raises ValueError.
    """
    performance_good: Callable[[FloatArray, FloatArray], ArrayLike] | None
    performance_bad: Callable[[FloatArray, FloatArray], ArrayLike] | None

class MinkowskiParameters(TypedDict):
    """Power of a Minkowski metric."""
    power: float

class MinkowskiMetric(TypedDict):
    """Minkowski metric with its power."""
    minkowski: MinkowskiParameters

class StandardizedParameters(TypedDict):
    """Per-coordinate variances of a standardized Euclidean metric."""
    variance: FloatArray

class StandardizedMetric(TypedDict):
    """Standardized Euclidean metric with its variances."""
    seuclidean: StandardizedParameters

class MahalanobisParameters(TypedDict):
    """Inverse covariance matrix of a Mahalanobis metric."""
    inverse_covariance: FloatArray

class MahalanobisMetric(TypedDict):
    """Mahalanobis metric with its inverse covariance matrix."""
    mahalanobis: MahalanobisParameters
DistanceMetric: TypeAlias = Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation'] | MinkowskiMetric | StandardizedMetric | MahalanobisMetric

class SuppliedDistance(TypedDict):
    """Compensation distance with a supplied metric."""
    supplied: DistanceMetric

class PooledDistanceParameters(TypedDict, total=False):
    """Metric whose parameters are pooled from the compensation samples."""
    metric: Literal['seuclidean', 'mahalanobis']

class PooledDistance(TypedDict):
    """Compensation distance with parameters pooled from the samples."""
    pooled: PooledDistanceParameters
CompensationDistancePolicy: TypeAlias = SuppliedDistance | PooledDistance

class NearestNeighborParameters(TypedDict, total=False):
    """Start count and normalization of the nearest-neighbor path through the A-space rows."""
    starts: int | None
    maximum_starts: int
    normalize: bool

NearestNeighborPath = TypedDict('NearestNeighborPath', {'nearest-neighbor': NearestNeighborParameters})
CompensationPathPolicy: TypeAlias = Literal['input-order'] | NearestNeighborPath

class CompensationScoring(TypedDict, total=False):
    """Score policies of compensation ranking and constrained search."""
    performance_weights: FloatArray | None
    physical_weights: FloatArray | None
    performance_policy: DeficitScoringOptions
    physical_policy: DeficitScoringOptions

class CompensationRetention(TypedDict, total=False):
    """Independent optional compensation diagnostics. A disabled field is None, also on empty input."""
    path: bool
    designs: bool
    scores: bool
    searches: bool
    evaluations: bool
    base_evaluations: bool

class CompensationOptions(TypedDict, total=False):
    """Compensation work, start sources, search, selection, and retention choices."""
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
    noisy_repeats: bool
    accept_full_space_samples: bool
    requirement_widths: tuple[int, int] | None
    scoring: CompensationScoring
    selection_policy: Literal['performance-score', 'physical-violation-then-performance']
    path: CompensationPathPolicy
    distance: CompensationDistancePolicy
    component_index: list[list[int]] | None
    retention: CompensationRetention
    normalize_witness_dimensions: bool

class MultiFidelityDiagnostics(TypedDict):
    """Row counts and optional row evidence of the latest multi-fidelity call."""
    elapsed_seconds: float
    completed: bool
    physical_policy: Literal['verify-all', 'trust-low-fidelity']
    performance_selected: BooleanArray | None
    high_evaluated: BooleanArray | None
    low_evaluation: DesignEvaluation | None
    high_evaluation: DesignEvaluation | None
    low_rows: int
    high_rows: int

class CompensationSearchResult(TypedDict):
    """B-space design that a solver proposed; the evaluator resolves its model evidence separately."""
    design: FloatArray
    termination: Literal['fixed-coordinates', 'custom-returned', 'native-constrained']
    iterations: int

class CompensationSolverEvidence(TypedDict):
    """Retain qualified and nominal solver stops. Feasibility remains unavailable without required physical evidence."""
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
    """Counts, status, and optional data of one A-space row, in input order."""
    number_of_evaluations: int
    status: Literal['not-processed', 'complete', 'incomplete']
    b_space_selected: FloatArray | None
    performance_score: float | None
    search_outputs: list[CompensationSearchResult] | None
    solver_evidence: list[CompensationSolverEvidence | None] | None
    selected_evaluation: DesignEvaluation | None
    base_evaluation_records_optimization: list[CompensationBaseEvaluationRecord] | None
    termination: Literal['valid-start', 'valid-refinement', 'refinement-limit', 'starts-exhausted'] | None
    attempted_starts: int
    attempted_refinements: int
    skipped_starts: int
    skipped_refinements: int

class CompensationDiagnostics(TypedDict):
    """Evidence of the latest compensation call. Counts stay available when array retention is off."""
    elapsed_seconds: float
    completed: bool
    selection_policy: Literal['performance-score', 'physical-violation-then-performance']
    distance_policy: CompensationDistancePolicy
    path_metric: DistanceMetric | None
    closest_metric: DistanceMetric | None
    custom_distance: bool
    samples: list[CompensationSampleDiagnostics]
    a_space_path_order: list[int] | None
    a_space_path_distance: list[float] | None
    number_of_evaluations: int

class ScoreThreshold(TypedDict, total=False):
    """Inclusive uncertainty score band of one deficit group."""
    interval: tuple[float, float] | None
    weights: FloatArray | None
    scoring: DeficitScoringOptions
    calibration: Literal['unspecified', 'observed-errors', 'no-errors-conservative', 'no-errors-empirical', 'insufficient-evidence']

class FastForwardDiagnostics(TypedDict):
    """Retain predicted measures and optional trust masks. Skipped model rows retain positive infinity."""
    performance_measure: FloatArray
    physical_feasibility_measure: FloatArray
    performance_prediction_range_valid: BooleanArray | None
    physical_prediction_range_valid: BooleanArray | None
    elapsed_seconds: float

class DynamicWorkEvidence(TypedDict):
    """Optional actual provider work. None means unreported or inapplicable, never zero work."""
    geometry_cells: int | None
    candidates: int | None
    membership_evaluations: int | None
    callback_calls: int | None
    elapsed_seconds: float | None

class RegionGeometryEvidence(TypedDict):
    """Result of `CandidateRegion.geometry_change`: the normalized change, its status, and the work."""
    change: float | None
    complete: bool
    status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    metric: Literal['box-endpoints', 'convex-hausdorff', 'corner-exposed-faces', 'empty-set-convention', 'provider-defined']
    planned_linear_programs: int
    linear_programs: int
    linear_program_iterations: int
    geometry_cells: int
    numerical_tolerance: float | None
    native_work_applicable: bool
    provider_metric: str | None
    provider_work: DynamicWorkEvidence | None

class PlanarCutData(TypedDict):
    """Planar cut: an anchor point, the inward normal, and the coordinate normalization."""
    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray

class CornerCutData(TypedDict):
    """Corner cut: an anchor point and the orthant direction that it removes."""
    anchor: FloatArray
    direction: BooleanArray

class PlanarCutTag(TypedDict):
    """Tagged planar cut."""
    planar: PlanarCutData

class CornerCutTag(TypedDict):
    """Tagged corner cut."""
    corner: CornerCutData

class TrimmingProposal(TypedDict):
    """A complete removal mask and the cut that produced it."""
    removal: BooleanArray
    cut: PlanarCutTag | CornerCutTag
FamilyTermination: TypeAlias = Literal['complete', 'assignment-limit', 'pattern-limit', 'common-design-limit', 'evaluation-limit', 'cancelled', 'witness-found', 'sampling-exhausted']
SearchOutcome: TypeAlias = Literal['feasible', 'certified-infeasible', 'finder-infeasible', 'search-miss']
FamilyFinalStatus: TypeAlias = Literal['feasible', 'certified-infeasible', 'finder-infeasible', 'search-miss', 'empty-family']
VariantScoreCallback: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]

class GeneticAssignmentSearch(TypedDict):
    """Built-in genetic search over canonical assignments, with its options."""
    genetic: AssignmentGeneticOptions
FamilyAssignmentSearch: TypeAlias = Literal['exhaustive', 'custom'] | GeneticAssignmentSearch

class FamilyMetaheuristicReport(TypedDict):
    """Report the labels that a caller outer assignment search selected and its optional text output."""
    assignment_values: list[int]
    output: NotRequired[str | None]

FamilyMetaheuristic: TypeAlias = Callable[[list[int], list[int]], FamilyMetaheuristicReport | Generator[Sequence[int], float, FamilyMetaheuristicReport]]

class ContinuousSearchOptions(TypedDict, total=False):
    """Options of a built-in continuous search on a finite box."""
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

MembershipOptionT = TypeVar('MembershipOptionT')
CommonOptimizerOptionT = TypeVar('CommonOptimizerOptionT')
ConstraintOptionT = TypeVar('ConstraintOptionT')
FamilyConstraintOptionT = TypeVar('FamilyConstraintOptionT')
FamilyOptimizerOptionT = TypeVar('FamilyOptimizerOptionT')
_KeywordOptionT_contra = TypeVar('_KeywordOptionT_contra', contravariant=True)
MetaheuristicOptionT = TypeVar('MetaheuristicOptionT')

class LinearInequalities(TypedDict):
    """Rows matrix @ x <= rhs: hard linear requirements, or the physical description of the linear-program test."""
    matrix: ArrayLike
    rhs: ArrayLike

class LinearEqualities(TypedDict):
    """Rows matrix @ x = rhs: hard linear equality requirements, each within the feasibility tolerance."""
    matrix: ArrayLike
    rhs: ArrayLike

class PolyhedralEvidence(TypedDict):
    """Linear-program intersection evidence: a program-point witness candidate (Chebyshev center or minimax-residual point) or a checked Farkas certificate."""
    outcome: Literal['interior', 'empty', 'undecided', 'not-applicable']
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
    """Options of a common-design search."""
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
    """Options of a grouping call, separate from the options of each common-design search."""
    retain_history: bool
    evaluation_budget: int | None
    auto_repeat_search_maximum_variants: int
    auto_depth_level_maximum_variants: int
    trust_finder_infeasibility: bool

class RandomGroupingOptions(TypedDict, total=False):
    """Options of random grouping."""
    number_samples: int
    maximum_sampling_attempts: int
    retain_history: bool
    sample_ranking: SampleRanking
    feasibility_tolerance: float

class AssignmentGeneticOptions(TypedDict, total=False):
    """Options of the built-in genetic search over canonical assignments."""
    population_size: int
    generations: int
    crossover_fraction: float
    mutation_probability: float | None
    tournament_size: int
    elite_count: int
    stall_generations: int | None
    function_tolerance: float

class PerAssignmentStreamOptions(TypedDict):
    """Seed of the per-entry random streams; requested entry k solves with ChaCha8 stream k of this seed."""
    seed: int
PerAssignmentStreams = TypedDict('PerAssignmentStreams', {'per-assignment': PerAssignmentStreamOptions})
AssignmentStreams: TypeAlias = Literal['shared'] | PerAssignmentStreams

class FamilyOptimizationOptions(TypedDict, Generic[MembershipOptionT, CommonOptimizerOptionT], total=False):
    """Options of a family optimization. One tolerance governs every residual check."""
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
    trust_finder_infeasibility: bool
    assignment_streams: AssignmentStreams

class FamilyDiagnostics(TypedDict):
    """Actual work of one family operation, counted also when no history is kept."""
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
    requested_method: CliqueMethod | None
    selected_method: CliqueMethod | None
    number_product_variants: int | None
    number_component_variants: int | None

class FamilyTrial(TypedDict):
    """One evaluated continuous-search trial."""
    design: FloatArray
    objective: float
    feasible: bool
    violation: float
    inequality: list[float]
    equality: list[float]

class ContinuousSearchResult(TypedDict):
    """Result of a continuous search. Feasible trials and the best proposal are kept apart."""
    best: FamilyTrial | None
    best_proposal: FamilyTrial | None
    evaluations: int
    iterations: int
    termination: FamilyTermination
    history: list[FamilyTrial] | None

class ContinuousOptimizerOutput(TypedDict):
    """Final proposal and diagnostics of a caller solver. A reported value never decides a check."""
    proposal: FloatArray | None
    reported_iterations: int | None
    detail: str | None

class CommonDesignResult(TypedDict):
    """Result of a common-design search: a verified witness, a proof of emptiness, or a search miss."""
    outcome: SearchOutcome
    design: FloatArray | None
    score: float | None
    bounds: DesignBox | None
    termination: FamilyTermination
    diagnostics: FamilyDiagnostics
    search: ContinuousSearchResult | None
    adapter_output: ContinuousOptimizerOutput | None
    evidence: SubproblemEvidence | None
    reason: CommonDesignReason
    linear_program: PolyhedralEvidence | None

class BoxGrouping(TypedDict):
    """A complete grouping of product boxes and the exact intersection of each group."""
    assignment: AssignmentScheme
    shared_boxes: list[DesignBox]
    minimum_group_count_certified: bool

class GroupingResult(TypedDict):
    """Cover of the variants by groups with verified witnesses; a variant without a witnessed group stays unresolved."""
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
    """One evaluated commonality pattern and its search evidence."""
    pattern: list[bool]
    evidence: CommonDesignResult

class CommonalityValidationResult(TypedDict):
    """Result of commonality validation, in evaluation order. A stopped validation keeps its prefix."""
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
    """Result of one requested assignment entry."""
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
    """Family search result; without a feasible assignment the genetic final_status is certified-infeasible only when every processed entry is, and finder-infeasible when every processed entry is certified or finder infeasible and one is finder infeasible."""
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
    """Summary of one retained box iteration. Counts describe evaluated samples only."""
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
    """Box run summary. Scalar totals stay available when iteration history was off."""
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
    """Summary of one retained component iteration."""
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
    """Component run summary. Scalar totals stay available when iteration history was off."""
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
    """Descriptive statistics of finite scalar observations. Missing observations are counted separately."""
    count: int
    missing: int
    mean: float | None
    sample_variance: float | None
    standard_error: float | None
    minimum: float | None
    maximum: float | None

class BoxBatchCase(TypedDict):
    """One box batch case: its identifier, optional reference case, and option overrides."""
    id: str
    reference_id: NotRequired[str | None]
    options: NotRequired[BoxSsoOptions]

class ComponentBatchCase(TypedDict):
    """One component batch case: its identifier, optional reference case, and option overrides."""
    id: str
    reference_id: NotRequired[str | None]
    options: NotRequired[ComponentSsoOptions]

class LiteralBatchCase(TypedDict):
    """One batch case row with literal text options, as `write_batch_cases` writes it."""
    id: str
    reference_id: NotRequired[str | None]
    options: NotRequired[dict[str, str]]

class BoxBatchOutput(TypedDict):
    """Output of one box batch case: the solution space, the run metrics, and the executed options."""
    solution_space: DesignBox
    metrics: BoxRunMetrics
    optimization_result: BoxOptimizationResult | None
    executed_options: BoxSsoOptions

class ComponentBatchOutput(TypedDict):
    """Output of one component batch case: the component regions, the run metrics, and the executed options."""
    solution_space: list[CandidateRegion]
    metrics: ComponentRunMetrics
    optimization_result: ComponentOptimizationResult | None
    executed_options: ComponentSsoOptions

class BoxBatchRun(TypedDict):
    """One case of `run_box_batch` and its output."""
    case: BoxBatchCase
    result: BoxBatchOutput

class ComponentBatchRun(TypedDict):
    """One case of `run_component_batch` and its output."""
    case: ComponentBatchCase
    result: ComponentBatchOutput

class TrussEvaluationDiagnostics(TypedDict):
    """Optional evidence of a truss batch evaluation."""
    elapsed_seconds: float
    responses: list[TrussResult | None]
    rejection_reasons: list[str | None]

class IndexBaseConversion(TypedDict):
    """Report converted positions (NaN where unavailable) and the destination mask of one index conversion."""
    positions: FloatArray
    mask: BoolArray

class TubeSectionProperties(TypedDict):
    """Report the section area, second moment of area, and wall deficit; area and moment are NaN for an invalid section."""
    area: FloatArray
    moment_of_inertia: FloatArray
    geometry_deficit: FloatArray

class TrussTopology(TypedDict):
    """Describe one library topology: definition with NaN movable coordinates, start, design space, and figure settings."""
    name: str
    definition: TrussApplicationDefinition
    initial_design: FloatArray
    design_space: DesignBox | None
    figure_size_multiplier: float
    camera_position: tuple[float, float, float] | None

class BarPropertyTrussStudy(TypedDict):
    """Describe one fixed-node topology of the bar-property teaching study and its SSO settings."""
    name: str
    definition: TrussApplicationDefinition
    maximum_iterations_per_phase: int
    growth_rate: float
    trimming_passes: Literal['single', 'reduced']

class TrussUnits(TypedDict):
    """Name the units of the study values."""
    length: str
    force: str
    mass: str
    stress: str
    density: str
    area: str
    inertia: str

class MovableNodeTrussStudy(TypedDict):
    """Describe one movable-node teaching study: bar properties, units, design spaces, and SSO settings."""
    name: str
    definition: TrussApplicationDefinition
    cross_section_area: float
    young_modulus: float
    density: float
    units: TrussUnits
    initial_design: FloatArray
    displacement_design_space: DesignBox
    mass_design_space: DesignBox
    number_samples: int
    displacement_maximum_iterations_per_phase: int
    mass_maximum_iterations_per_phase: int
    displacement_and_mass_maximum_iterations_per_phase: int
    displacement_growth_rate: float
    mass_growth_rate: float
    trimming_passes: Literal['single', 'reduced']
    random_truss_count: int
    camera_position: tuple[float, float, float] | None
    figure_size_multiplier: float

class TrussMappingResult(TypedDict):
    """Performance measures and physical feasibility deficits of a batch, one design per row."""
    performance: FloatArray
    physical_feasibility: FloatArray
    performance_names: list[str]
    diagnostics: TrussEvaluationDiagnostics | None
RegionJson: TypeAlias = None | bool | int | float | str | list['RegionJson'] | dict[str, 'RegionJson']

class RegionMetadataOnly(TypedDict):
    """Restore rule: the metadata cannot rebuild the region."""
    kind: Literal['metadata-only']

class RegionRegistryRestore(TypedDict):
    """Restore rule: a `RegionRegistry` entry with this key and version rebuilds the region."""
    kind: Literal['requires-registry']
    key: str
    version: int

class RegionDescriptor(TypedDict):
    """Declared custom implementation and configuration. Equal descriptors need not mean equal sets."""
    implementation: str
    schema_version: int
    configuration: RegionJson
    restore: NotRequired[RegionMetadataOnly | RegionRegistryRestore]

class RegionCapabilities(TypedDict, total=False):
    """Optional operations that a custom region provides. Every operation is absent by default."""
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
    """Copied geometry metadata of a custom region."""
    descriptor: RegionDescriptor
    bounds: DesignBox
    sampling_box: DesignBox
    membership_box: DesignBox | None
    definition: NotRequired[RegionDefinition | None]
    capabilities: RegionCapabilities
    complete_dependency_key: NotRequired[str | None]

class DynamicProviderProposal(TypedDict):
    """One cut that a region provider proposes: the removal mask, its metadata, and its payload."""
    removal: ArrayLike
    metadata: RegionJson
    payload: RegionJson

class DynamicGeometryEvidence(TypedDict):
    """Normalized geometric change that a provider defines, with its completion evidence."""
    change: float | None
    complete: bool
    status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    metric: str
    work: DynamicWorkEvidence | None
    numerical_tolerance: float | None

class DynamicSubsetEvidence(TypedDict):
    """Whole-set containment evidence that a provider defines. Sample agreement alone is not sufficient."""
    is_subset: bool | None
    complete: bool
    status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
    method: str
    work: DynamicWorkEvidence | None

class DynamicRegionProvider(Protocol):
    """Python object that defines the geometry of a `dynamic_region`."""

    def config_snapshot(self) -> DynamicRegionSnapshot:
        """Return the copied geometry metadata of the region."""
        ...

    def classify(self, samples: FloatArray) -> RegionClassification:
        """Return the inclusive membership and the signed scores of finite rows."""
        ...

class SnapshotRegionProvider(DynamicRegionProvider, Protocol):
    """Region provider that makes its own detached copy for each query."""

    def clone_region_snapshot(self) -> DynamicRegionProvider:
        """Return a detached copy of this provider."""
        ...

class DynamicRegionOperations(DynamicRegionProvider, Protocol):
    """Region provider with the optional operations of a custom region."""

    def sample(self, count: int, seed: int, options: RegionSamplingOptions) -> RegionSamplingResult:
        """Return `count` rows inside the region from the seeded stream."""
        ...

    def exact_measure(self, geometry_work: GeometryWorkPolicy) -> float | None:
        """Return the exact measure, or None when only an estimate is available."""
        ...

    def measure(self, options: MeasureOptions, geometry_work: GeometryWorkPolicy) -> MeasureEstimate:
        """Return the exact or estimated measure with its sampling evidence."""
        ...

    def initialize_from_box(self, initial: DesignBox, geometry_work: GeometryWorkPolicy) -> DynamicRegionProvider:
        """Return a new provider initialized from the box `initial`."""
        ...

    def expanded(self, rate: float, geometry_work: GeometryWorkPolicy) -> DynamicRegionProvider:
        """Return a new provider grown by `rate`, a nonnegative fraction of the domain widths."""
        ...

    def propose_trimming(self, samples: FloatArray, target: int, keep: BooleanArray, geometry_work: GeometryWorkPolicy) -> Sequence[DynamicProviderProposal]:
        """Return cuts that remove the row `target` and keep the rows marked in `keep`."""
        ...

    def apply_trimmings(self, samples: FloatArray, retained: BooleanArray, payloads: list[RegionJson], trial: bool, geometry_work: GeometryWorkPolicy) -> DynamicRegionProvider:
        """Return a new provider with the selected cut payloads applied."""
        ...

    def geometry_change(self, current: CandidateRegion, geometry_work: GeometryWorkPolicy) -> DynamicGeometryEvidence:
        """Return the normalized geometric change from the region `current`."""
        ...

    def geometry_subset_evidence(self, container: CandidateRegion, geometry_work: GeometryWorkPolicy) -> DynamicSubsetEvidence:
        """Return the evidence that this region lies inside `container`."""
        ...
RegionSnapshotCallback: TypeAlias = Callable[[DynamicRegionProvider], DynamicRegionProvider]
AnalyticalScore: TypeAlias = Callable[[FloatArray], ArrayLike]
AnalyticalSnapshotCallback: TypeAlias = Callable[[AnalyticalScore], AnalyticalScore]

class RegionMetadataData(TypedDict):
    """All fields of a `RegionMetadata`, as copied data."""
    format_version: int
    source_snapshot: int
    snapshot: DynamicRegionSnapshot
    executable_in_export: bool
    portable_restore: bool

class DynamicTrimmingProposal(TypedDict):
    """One provider cut with its removal mask."""
    removal: BooleanArray
    cut: DynamicRegionCut

class FamilyOptimizerRequest(TypedDict):
    """Input of a custom family optimizer: the box, the starts, the search options, and the tolerance."""
    bounds: DesignBox
    initial_designs: list[FloatArray]
    options: ContinuousSearchOptions
    feasibility_tolerance: float

class FamilyOptimizerReport(TypedDict, total=False):
    """Output of a custom family optimizer: the final proposal and optional diagnostics."""
    proposal: ArrayLike | None
    reported_iterations: int | None
    detail: str | None
FamilyOptimizer: TypeAlias = Callable[[FamilyOptimizerRequest, int], FamilyOptimizerReport | None | Generator[ArrayLike, list[FamilyTrial], FamilyOptimizerReport | None]]

class PreparedFamilyAssignment(TypedDict):
    """Caller bounds, start, and hard linear rows of one canonical assignment."""
    assignment: AssignmentScheme | Sequence[int]
    bounds: NotRequired[DesignBox | None]
    initial_design: NotRequired[ArrayLike | None]
    linear_inequalities: NotRequired[LinearInequalities | None]
    linear_equalities: NotRequired[LinearEqualities | None]

class ComponentExternalWork(TypedDict, total=False):
    """Work facts that a whole trimmer reports. None is unavailable, never zero work."""
    passes_completed: int | None
    candidates_evaluated: int | None
    search_complete: bool | None
    provider_work: DynamicWorkEvidence | None

class ComponentStrategyWork(TypedDict):
    """Work counts of one trimming call. These are records: no count stops the search."""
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
    unavailable: list[Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance']]

class ComponentStrategyOutcome(TypedDict):
    """Checked outcome of `trim_components_with_strategies`."""
    trimming: ComponentTrimResult | None
    component_measures: list[MeasureEstimate] | None
    work: ComponentStrategyWork

class DynamicCutMetadata(TypedDict):
    """Data-only metadata of a custom region cut."""
    source_snapshot: int
    descriptor: RegionDescriptor
    metadata: RegionJson
    executable_in_export: bool
    portable_restore: bool

class DynamicCutTag(TypedDict):
    """Tagged custom region cut."""
    dynamic: DynamicCutMetadata
ComponentCutDescription: TypeAlias = PlanarCutTag | CornerCutTag | DynamicCutTag

class ComponentCutDiagnostic(TypedDict):
    """Sample counts of one cut proposal, passed to a cut ranker."""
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
    """An accepted cut in one complete pass."""
    component: int
    target: int
    anchor: int | None
    cut: ComponentStrategyCut

class ComponentPassDiagnostic(TypedDict):
    """Sample counts and geometry of one complete pass, passed to a pass ranker."""
    pass_index: int
    anchor: int | None
    viable_inside: int
    excluded_inside: int
    nonexcluded_inside: int
    is_inside: BooleanArray
    regions: list[CandidateRegion]
    cuts: list[ComponentPassCut]

class ComponentMeasureReply(TypedDict):
    """Measure that a ranker receives: a value, or None with the status that makes it unavailable."""
    value: float | None
    status: Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance'] | None
ComponentCutMeasureQuery: TypeAlias = Literal['viable-volume', 'component-measure', 'total-measure', 'weighted-measure']
ComponentCutRanker: TypeAlias = Callable[[ComponentCutDiagnostic], ArrayLike | Generator[ComponentCutMeasureQuery, ComponentMeasureReply, ArrayLike]]
ComponentPassRanker: TypeAlias = 'Callable[[ComponentPassDiagnostic], ArrayLike | Generator[ComponentPassMeasureQuery, ComponentMeasureReply, ArrayLike]]'

class ComponentTrimmerRequest(TypedDict):
    """Input of a whole trimmer. Orders and numerical controls are checked before the call."""
    regions: list[CandidateRegion]
    layout: ComponentLayout
    samples: FloatArray
    acceptable: BooleanArray
    useful: BooleanArray
    scores: FloatArray
    protected: BooleanArray | None
    orders: list[list[int]]

class ComponentTrimmingControls(TypedDict):
    """Controls of a whole trimmer: the trimming options of the call."""
    options: ComponentTrimmingOptions

class ComponentTrimmerOutput(TypedDict):
    """Regions that a whole trimmer returns, with its optional work report."""
    candidate_regions: Sequence[CandidateRegion]
    work: NotRequired[ComponentExternalWork]
ComponentWholeTrimmer: TypeAlias = Callable[[ComponentTrimmerRequest, ComponentTrimmingControls, int], ComponentTrimmerOutput | Generator[Literal['run_builtin'], ComponentTrimmerOutput, ComponentTrimmerOutput]]

class LearningSnapshotOptions(TypedDict, total=False):
    """Select independent pre-update state retention and a positive one-based cadence."""
    mode: Literal['metrics-only', 'parameters', 'checkpoints', 'full-models']
    cadence: int
    retain_final: bool

class EffectiveLearningSnapshotOptions(TypedDict):
    """Complete native snapshot policy after defaults."""
    mode: Literal['metrics-only', 'parameters', 'checkpoints', 'full-models']
    cadence: int
    retain_final: bool

class LearningWorkflowOptions(TypedDict, total=False):
    """Independent scientific budgets, model lifecycle, proposal batching, and snapshots."""
    run: LearningRunOptions
    fit_policy: Literal['fresh-fit', 'append-update']
    batch_policy: Literal['configured-batch', 'all-proposals']
    snapshot: LearningSnapshotOptions
    retain_empty_rounds: bool
    stop_without_progress: bool
    retain_accepted_training_rows: bool

class EffectiveLearningWorkflowOptions(TypedDict):
    """Complete native lifecycle controls after default resolution."""
    run: EffectiveLearningRunOptions
    fit_policy: Literal['fresh-fit', 'append-update']
    batch_policy: Literal['configured-batch', 'all-proposals']
    snapshot: EffectiveLearningSnapshotOptions
    retain_empty_rounds: bool
    stop_without_progress: bool
    retain_accepted_training_rows: bool

class LearningWorkflowStrategyOptions(TypedDict, total=False):
    """Native uncertainty/distance pools or scheduled top-down controls; unrelated keys are rejected."""
    candidate_count: int | None
    retain_candidates: bool
    region: PredictedRegion | None
    individual_limit_cadence: Literal['disabled', 'combined-only'] | int
    exploration_cadence: int | None
    exploration_factor: float
    model_type: TopDownModelType

class LearningFitStage(TypedDict):
    """Native fit operation and one-based active iteration; initialization iteration is None."""
    operation: Literal['initial', 'replace', 'append']
    iteration: int | None

class LearningPredictionWork(TypedDict):
    """Actual request prediction calls and evaluated rows."""
    calls: int
    rows: int

class LearningSamplingEvidence(TypedDict):
    """Complete optional native sampler evidence identified by its generating method."""
    kind: Literal['two-ray', 'regional-pool', 'optimal']
    diagnostics: LineSearchSamplingDiagnostics | RegionalSamplingDiagnostics | OptimalSamplingDiagnostics

class LearningWorkflowSelection(TypedDict):
    """One pre-round native request result with optional aligned membership and sampler evidence."""
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    evidence: LearningSamplingEvidence | None

class LearningWorkflowSnapshot(TypedDict):
    """Independent parameters or fitted model; the unused payload is None."""
    kind: Literal['parameters', 'model']
    parameters: FloatArray | None
    model: Surrogate | CallbackSurrogate | None

class LearningWorkflowIteration(TypedDict):
    """One completed requested round with copied pre-update state and cumulative scientific counts."""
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
    training_weight_function: TrainingWeightFunction | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[LearningWorkflowIteration], None] | None
EstimatorT = TypeVar('EstimatorT')
EstimatorFactory: TypeAlias = Callable[[], EstimatorT]
EstimatorFitAdapter: TypeAlias = Callable[[EstimatorT, FloatArray, FloatArray, FloatArray | None], None]
EstimatorPredictionAdapter: TypeAlias = 'Callable[[EstimatorT, FloatArray, bool], Prediction]'
EstimatorGeneralizedFitAdapter: TypeAlias = Callable[[EstimatorT, FloatArray, FloatArray, FloatArray], None]

class ClassifierBoundaryOptions(TypedDict, total=False):
    """Configure positive classifier candidate counts and one bounded retry."""
    candidate_count: int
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
    proposal_decisions: FloatArray | None

class ClassifierWorkflowSnapshot(TypedDict):
    """Independent parameters or a complete retained-label classifier checkpoint."""
    kind: Literal['parameters', 'model']
    parameters: FloatArray | None
    model: WorkflowClassifier | None

class ClassifierWorkflowIteration(TypedDict):
    """One native requested round; measures contain exact zero/one labels."""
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
    predicate: ClassificationPredicate | None

class ClassifierWorkflowCallbacks(TypedDict, total=False):
    """Copied retained-label classifier lifecycle collaborators and independent checkpoint providers."""
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[WorkflowClassifier, FloatArray, FloatArray, LearningFitStage], None] | None
    parameter_snapshotter: Callable[[WorkflowClassifier], ArrayLike] | None
    model_snapshotter: Callable[[WorkflowClassifier], WorkflowClassifier] | None
    trace_sink: Callable[[ClassifierWorkflowIteration], None] | None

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
    predicate: ClassificationPredicate | None

class MappingLearningCallbacks(TypedDict, total=False):
    """Shared model lifecycle callbacks; enriched traces and scheduled updaters have separate named arguments."""
    initial_sampler: Callable[[FloatArray, int], ArrayLike] | None
    fitter: Callable[[Surrogate | CallbackSurrogate, FloatArray, FloatArray, LearningFitStage], None] | None
    training_weight_function: TrainingWeightFunction | None
    parameter_snapshotter: Callable[[Surrogate | CallbackSurrogate], ArrayLike] | None
    model_snapshotter: Callable[[Surrogate | CallbackSurrogate], Surrogate | CallbackSurrogate] | None
    trace_sink: Callable[[LearningWorkflowIteration], None] | None

class BayesianWorkflowOptions(TypedDict, total=False):
    """Per-output starts and native bounded optimizer controls, separate from physical budgets."""
    starts_per_output: int
    optimizer: AcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_diagnostics: bool

class EffectiveBayesianWorkflowOptions(TypedDict):
    """Resolved native Bayesian strategy controls."""
    starts_per_output: int
    optimizer: EffectiveAcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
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
BayesianBatchOptimizer: TypeAlias = 'Callable[[FloatArray, DesignBox, EffectiveAcquisitionOptimizerOptions], BayesianOptimizationReport | Generator[ArrayLike, FloatArray, BayesianOptimizationReport]]'

class GaussianLogCoordinate(TypedDict):
    """Identify one unconstrained log coordinate; only length scales have an input index."""
    kind: Literal['length-scale', 'rational-quadratic-shape', 'signal-standard-deviation', 'noise-standard-deviation-offset']
    coordinate: int | None

class GaussianCovarianceProblem(TypedDict):
    """Copy one likelihood start and its controls without exposing borrowed native callbacks."""
    initial: FloatArray
    coordinates: list[GaussianLogCoordinate]
    noise_standard_deviation_lower_bound: float
    analytic_gradient: bool
    start_index: int
    start_count: int
    maximum_iterations: int
    step_tolerance: float

class GaussianCovarianceSolution(TypedDict, total=False):
    """Explicit provider completion and optional reported evidence; the native driver validates candidates independently."""
    status: Required[Literal['converged', 'line-search-stopped', 'nonconverged']]
    log_parameters: ArrayLike | None
    reported_objective: float | None
    reported_objective_calls: int | None
    iterations: int | None
    message: str | None

class EffectiveGaussianCovarianceSolution(TypedDict):
    """Complete provider report after missing optional evidence becomes None."""
    status: Literal['converged', 'line-search-stopped', 'nonconverged']
    log_parameters: FloatArray | None
    reported_objective: float | None
    reported_objective_calls: int | None
    iterations: int | None
    message: str | None

class GaussianCovarianceOptimizerTrial(TypedDict):
    """Retain actual provider work and independently recomputed acceptance evidence."""
    start_index: int
    initial_log_parameters: FloatArray
    solution: EffectiveGaussianCovarianceSolution
    actual_objective_calls: int
    actual_gradient_calls: int
    accepted: bool
    recomputed_objective: float | None
    numerical_rejection: str | None

class GaussianCovarianceOptimizerDiagnostics(TypedDict):
    """Separate actual native optimizer work from optional provider reports."""
    name: str
    coordinates: list[GaussianLogCoordinate]
    trials: list[GaussianCovarianceOptimizerTrial]
    accepted_start: int | None
    actual_optimizer_calls: int
    actual_objective_calls: int
    actual_gradient_calls: int
    validated_candidates: int

# Native callback identity of a covariance optimizer, without its code or captured state. The native
# serializer names the variant in kebab case, so the key is 'native-callback'.
GaussianCallbackOptimizerProvenance = TypedDict('GaussianCallbackOptimizerProvenance', {'native-callback': 'GaussianNativeCallbackName'})
GaussianCovarianceOptimizerProvenance: TypeAlias = Literal['fixed', 'native-bfgs'] | GaussianCallbackOptimizerProvenance
class GaussianCovarianceGradientQuery(TypedDict, total=False):
    """Request a likelihood value and optional analytic gradient at log parameters."""
    parameters: Required[ArrayLike]
    gradient: bool

class GaussianCovarianceGradientEvaluation(TypedDict):
    """Return a likelihood value and its available requested analytic gradient."""
    value: float
    gradient: FloatArray | None

GaussianCovarianceOptimizer: TypeAlias = Callable[[GaussianCovarianceProblem], GaussianCovarianceSolution | Generator[ArrayLike | GaussianCovarianceGradientQuery, float | GaussianCovarianceGradientEvaluation, GaussianCovarianceSolution]]

class ValidationSplit(TypedDict):
    """Literal zero-based accepted-row training and held-out indices for one fit."""
    training_indices: Sequence[int]
    validation_indices: Sequence[int]
ModelSelectionLoss: TypeAlias = Callable[[FloatArray, FloatArray], float]
SurrogateKind: TypeAlias = Literal['linear', 'polynomial', 'gaussian-process', 'radial-basis', 'kernel-ridge', 'support-vector-regression', 'regression-tree', 'ensemble-tree', 'neural-network', 'nonlinear', 'stepwise-linear', 'random-feature-kernel', 'regression-factory']
RegressionKernel: TypeAlias = Literal['linear', 'radial-basis', 'polynomial', 'sigmoid']
GaussianCovariance: TypeAlias = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]
GaussianTrend: TypeAlias = Callable[[FloatArray], ArrayLike]
NonlinearResponse: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]
NonlinearJacobian: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]

class KernelRidgeOptions(TypedDict, total=False):
    """Options of the kernel ridge regression surrogate."""
    kernel: RegressionKernel
    alpha: float
    gamma: float | None
    degree: int
    coefficient: float
    standardize: bool

class SupportVectorRegressionOptions(TypedDict, total=False):
    """Options of the support vector regression surrogate."""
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

class TreeGrowthOptions(TypedDict, total=False):
    """Split and leaf options of one tree of the regression tree or tree ensemble surrogate."""
    maximum_depth: int | None
    minimum_samples_split: int
    minimum_samples_leaf: int
    maximum_features: int | None
    minimum_impurity_decrease: float

class RegressionTreeOptions(TreeGrowthOptions, total=False):
    """Options of the regression tree surrogate: the split and leaf options and the seed."""
    seed: int

class EnsembleTreeOptions(TypedDict, total=False):
    """Options of the tree ensemble surrogate. The trees draw from ``seed``."""
    trees: int
    bootstrap: bool
    tree: TreeGrowthOptions
    seed: int
    streams: Literal['shared', 'per-tree']
    workers: int

class NeuralNetworkOptions(TypedDict, total=False):
    """Options of the neural network surrogate."""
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
    """Options of damped nonlinear least squares with Levenberg-Marquardt steps."""
    initial_parameters: Sequence[float] | Sequence[Sequence[float]]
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
    """Control hierarchical partial F-tests with 0 < p_enter < p_remove < 1 and how each step scores candidates."""
    p_enter: float
    p_remove: float
    upper: Literal['linear', 'interactions']
    retain_history: bool
    workers: int
    screening: Literal['refit', 'projection']

SurrogateOptions: TypeAlias = 'LinearSurrogateOptions | PolynomialSurrogateOptions | GaussianProcessOptions | RadialBasisOptions | KernelRidgeOptions | SupportVectorRegressionOptions | RegressionTreeOptions | EnsembleTreeOptions | NeuralNetworkOptions | NonlinearOptions | StepwiseLinearOptions | RandomFeatureKernelOptions | RegressionFactoryOptions'

class KernelRidgeFitDiagnostics(TypedDict):
    """Fit diagnostics of a kernel ridge surrogate: the numerical rank."""
    kind: Literal['kernel-ridge']
    numerical_rank: int

class TreeFitDiagnostics(TypedDict):
    """Fit diagnostics of a regression tree surrogate: the node count of each output."""
    kind: Literal['regression-tree']
    node_counts: list[int]

class EnsembleFitDiagnostics(TypedDict):
    """Fit diagnostics of a tree ensemble surrogate."""
    kind: Literal['ensemble-tree']
    trees_per_output: int

class SupportVectorOutputDiagnostics(TypedDict):
    """Solver evidence of one support vector regression output."""
    converged: bool
    iterations: int
    maximum_violation: float
    dual_objective: float
    equality_residual: float
    support_vectors: int
    violation_history: list[float] | None

class SupportVectorFitDiagnostics(TypedDict):
    """Fit diagnostics of a support vector regression surrogate, one entry per output."""
    kind: Literal['support-vector-regression']
    outputs: list[SupportVectorOutputDiagnostics]

class NeuralTrainingStep(TypedDict):
    """One accepted training step."""
    iteration: int
    loss: float
    gradient_norm: float
    step_length: float

class NeuralFitDiagnostics(TypedDict):
    """Fit diagnostics of a neural network surrogate."""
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
    """Fit evidence of one response output."""
    used_fallback: bool
    primary_failure: str | None
    termination: Literal['gradient-tolerance', 'step-tolerance', 'loss-tolerance', 'linear-fallback']
    iterations: int
    response_evaluations: int
    squared_error: float
    objective_history: list[float] | None

class NonlinearFitDiagnostics(TypedDict):
    """Fit diagnostics of a nonlinear regression surrogate, one entry per output."""
    kind: Literal['nonlinear']
    outputs: list[NonlinearOutputDiagnostics]
    elapsed_seconds: float | None

class StepwiseTrial(TypedDict):
    """Record an accepted main-effect or interaction change and its partial F-test p-value."""
    action: Literal['add', 'remove']
    term: list[int]
    p_value: float

class StepwiseOutputDiagnostics(TypedDict):
    """Describe one output's selected terms, least-squares and screening work, and optional accepted changes."""
    selected_terms: list[list[int]]
    accepted_moves: int
    least_squares_fits: int
    screening_projections: int
    rank: int
    squared_error: float
    history: list[StepwiseTrial] | None

class StepwiseFitDiagnostics(TypedDict):
    """Count retained rows, all actual scalar least-squares fits, and all screening projections across independent outputs."""
    kind: Literal['stepwise-linear']
    accepted_rows: int
    discarded_rows: int
    least_squares_fits: int
    screening_projections: int
    outputs: list[StepwiseOutputDiagnostics]
    elapsed_seconds: float

class GaussianNativeCallbackName(TypedDict):
    """Name of a callback component of a Gaussian process."""
    name: str
# Component provenance records. The native serializer names the variants in kebab case, so each key
# holds hyphens: a built-in covariance family, a built-in trend family, or the name of a covariance or
# trend callback (caller intent, without its code).
GaussianBuiltinCovarianceProvenance = TypedDict('GaussianBuiltinCovarianceProvenance', {'builtin-covariance': GaussianKernel})
GaussianBuiltinTrendProvenance = TypedDict('GaussianBuiltinTrendProvenance', {'builtin-trend': Literal['zero', 'constant', 'linear', 'quadratic']})
GaussianCallbackComponentProvenance = TypedDict('GaussianCallbackComponentProvenance', {'native-callback': GaussianNativeCallbackName})

GaussianComponentProvenance: TypeAlias = GaussianBuiltinCovarianceProvenance | GaussianBuiltinTrendProvenance | GaussianCallbackComponentProvenance

class GaussianProcessProvenance(TypedDict):
    """Components of a configured or fitted Gaussian process."""
    covariance: GaussianComponentProvenance
    trend: GaussianComponentProvenance
    callbacks_serializable: bool
    covariance_optimizer: GaussianCovarianceOptimizerProvenance

class GaussianProvenance(TypedDict):
    """Separate configured components from each output's actual fitted components."""
    configured: GaussianProcessProvenance
    fitted: list[GaussianProcessProvenance] | None

GaussianHyperparameterTermination: TypeAlias = Literal['fixed', 'numerical-failure', 'optimizer-converged', 'optimizer-nonconvergence']

class GaussianFamilyScore(TypedDict):
    """Record one family's held-out loss and any fit failure."""
    kernel: GaussianComponentProvenance
    basis: GaussianComponentProvenance
    loss: float
    failure: str | None

class GaussianOutputFitDiagnostics(TypedDict):
    """Retain one output's selected family, actual recovery, optimization, and profiled trend evidence."""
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

class GaussianProcessFitDiagnostics(TypedDict):
    """Count paired-row filtering once and retain independent per-output Gaussian fits."""
    kind: Literal['gaussian-process']
    accepted_rows: int
    discarded_rows: int
    outputs: list[GaussianOutputFitDiagnostics]
    elapsed_seconds: float

OptimizationDirection: TypeAlias = Literal['minimize', 'maximize']
BatchAcquisition: TypeAlias = Callable[[FloatArray], ArrayLike]

class AcquisitionOptimizerOptions(TypedDict, total=False):
    """Options of the coordinate pattern search of `optimize_acquisition`."""
    maximum_iterations: int
    initial_step: float
    step_tolerance: float
    retain_history: bool
    refined_starts: int | None

class AcquisitionOptimizationResult(TypedDict):
    """Result of `optimize_acquisition`: one row per start, in start order."""
    designs: FloatArray
    acquisition: FloatArray
    converged: bool
    terminations: list[Literal['step-tolerance', 'iteration-limit', 'fixed-domain', 'not-refined']]
    predictor_rows: int
    optimizer_iterations: int
    objective_history: list[list[float]] | None
    trials: list[SamplingOptimizationTrial]

class CandidateSelection(TypedDict):
    """Selected query designs, their acquisition scores, and optional candidate and search evidence."""
    designs: FloatArray
    acquisition: FloatArray | None
    candidates: FloatArray | None
    candidate_acquisition: FloatArray | None
    optimizer_result: AcquisitionOptimizationResult | None
    used_region_fallback: bool | None

class RegressionMetrics(TypedDict):
    """Weighted regression metrics, one value per response output."""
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
    """Options of `cross_validate` and of the folds of `select_model`."""
    folds: int
    partition: list[int] | None
    shuffle: bool
    seed: int
    retain_folds: bool
    training_weights: ArrayLike | None
    diagnostic_weights: ArrayLike | None
    refit_all_rows: bool

class CrossValidationFold(TypedDict):
    """Evidence of one held-out fold. Row indices refer to accepted finite rows."""
    training_indices: list[int]
    validation_indices: list[int]
    predictions: Prediction
    metrics: RegressionMetrics | None
    model: Surrogate | CallbackSurrogate

class CrossValidationResult(TypedDict):
    """Result of `cross_validate`. Row-aligned arrays follow the accepted rows in their input order."""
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

class ModelSelectionValidation(TypedDict, total=False):
    """Folds and weights of `select_model`: the cross-validation options without `retain_folds` and `refit_all_rows`."""
    folds: int
    partition: list[int] | None
    shuffle: bool
    seed: int
    training_weights: ArrayLike | None
    diagnostic_weights: ArrayLike | None

class ModelSelectionOptions(TypedDict, total=False):
    """Options of `select_model`."""
    validation: ModelSelectionValidation
    output_weights: ArrayLike | None
    plan: ValidationPlan | None

class ModelSelectionScore(TypedDict):
    """Validation evidence of one model-selection candidate."""
    name: str
    loss: float | None
    numerical_failure: str | None

class ModelSelectionResult(TypedDict):
    """The selected model, fitted on all accepted rows, and the evidence of the selection."""
    model: SelectedSurrogate
    selected_index: int
    scores: list[ModelSelectionScore]
    model_fits: int
    elapsed_seconds: float
ResponseEvaluator: TypeAlias = Callable[[FloatArray], ArrayLike]
LearningAcquisition: TypeAlias = 'Callable[[Prediction, FloatArray], ArrayLike]'
LearningStrategy: TypeAlias = Literal['uncertainty', 'distance', 'limit', 'top-down', 'bayesian-uncertainty', 'custom']
LearningStopReason: TypeAlias = Literal['iterations-completed', 'evaluation-budget', 'no-novel-designs']

class LearningRunOptions(TypedDict, total=False):
    """Budgets and retained diagnostics of a learning run."""
    iterations: int
    initial_evaluations: int
    batch_size: int
    max_evaluations: int | None
    allow_repeated_evaluations: bool
    retain_history: bool
    retain_training_snapshots: bool

class PredictedRegion(TypedDict, total=False):
    """Interval of one predicted response that restricts the exploration candidates."""
    output: int
    lower: float
    upper: float
    inside: bool
    allow_region_fallback: bool

class ActiveLearningOptions(LearningRunOptions, total=False):
    """Options of `train_active`: the run options and the strategy options.

    ``exploration_factor`` applies to the limit and top-down strategies and defaults to 0.
    A zero factor ranks boundary proximity alone. ``batch_size`` does not apply to
    ``bayesian-uncertainty``: that strategy evaluates one novel proposal per output in each round.
    """
    candidate_count: int
    retain_candidates: bool
    exploration_factor: float
    region: PredictedRegion | None
    limit_count: int
    starts_per_output: int
    optimizer: AcquisitionOptimizerOptions
    use_nonconverged_candidates: bool

class ClassifierActiveLearningOptions(LearningRunOptions, total=False):
    """Options of `train_classifier_active`."""
    candidate_count: int
    retain_candidates: bool

class EffectiveLearningRunOptions(TypedDict):
    """Run options that a learning run applied, with every default resolved."""
    iterations: int
    initial_evaluations: int
    batch_size: int
    max_evaluations: int | None
    allow_repeated_evaluations: bool
    retain_history: bool
    retain_training_snapshots: bool

class EffectiveClassifierLearningOptions(EffectiveLearningRunOptions):
    """Options that a classifier learning run applied, with every default resolved."""
    candidate_count: int
    retain_candidates: bool

class LearningIteration(TypedDict):
    """Record of one proposal round. A round without a new design has an empty selection."""
    iteration: int
    selection: CandidateSelection
    evaluated_measures: FloatArray
    evaluated_rows: int
    model_fits: int
    training_samples_before_update: FloatArray | None
    training_measures_before_update: FloatArray | None
    elapsed_seconds: float

class ActiveLearningResult(TypedDict):
    """Result of a learning run: the final model, all observations, and the work done."""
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
    """One proposal round of classifier learning. A round without a new candidate evaluates nothing and fits nothing."""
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
    """Result of `train_classifier_active`: the final classifier, all labeled data, and the work done."""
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

class BoundaryBandSelection(TypedDict):
    """Record which training designs a boundary-band refit selects; largest_deficit is None without a selected design."""
    band: float
    minimum_count: int
    absolute_deficit: FloatArray
    is_selected: BoolArray
    design_count: int
    largest_deficit: float | None
    is_widened: bool

UncertaintyValidationStatus: TypeAlias = Literal['observed-errors', 'no-errors-observed']

class FrozenConversionPolicy(TypedDict):
    """Measure-to-deficit conversion that a threshold check applied, fixed for the whole check."""
    lower_limit: FloatArray | None
    upper_limit: FloatArray | None
    normalization_factor: FloatArray | None
    weight: FloatArray | None
    weight_lower_limit: FloatArray | None
    weight_upper_limit: FloatArray | None
    normalize_with_measure: bool

class UncertaintyThresholdResult(TypedDict):
    """Classification errors of `validate_uncertainty_threshold` and their absolute predicted-score envelope."""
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
    """Budgets and settings of `find_uncertainty_score`."""
    candidate_count: int
    evaluation_budget: int | None
    evaluation_batch_size: int
    retain_history: bool
    measure_choice: Literal['performance', 'physical-feasibility']
    deficit_weight: ArrayLike | None

class UncertaintyValidationIteration(TypedDict):
    """Describe one physical validation batch; the unselected measure group is None when not returned."""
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
    """Checks of `find_uncertainty_score`, spread across the predicted-score ranks of a candidate pool."""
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

RayStartSelector: TypeAlias = Callable[[int, int], Sequence[int]]
RayDirectionSampler: TypeAlias = Callable[[int, int], ArrayLike]
DesignBoxSampler: TypeAlias = 'Callable[[DesignBox, int], ArrayLike]'

class SamplingDistanceOptions(TypedDict, total=False):
    """Distance metric and its parameters for the distance tests of a sampler."""
    metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation', 'minkowski', 'seuclidean', 'mahalanobis']
    power: float
    variance: ArrayLike
    inverse_covariance: ArrayLike

class LineSearchSamplingOptions(TypedDict, total=False):
    """Options of the two-ray samplers."""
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
    """Options of the random-pool samplers."""
    region_growth_rate: float
    minimum_tolerance_cutoff: float
    maximum_tolerance_cutoff: float
    distance_metric: SamplingDistanceOptions
    retain_candidates: bool

class SamplingTarget(TypedDict):
    """Response column and limits that define the region of a boundary or exploration sampler."""
    output: int
    lower: float | None
    upper: float | None

class SamplingRayIteration(TypedDict):
    """One batched predictor query of the ray search. Row indices refer to the ray batch."""
    phase: Literal['initial', 'probe', 'refinement']
    ray_indices: list[int]
    steps: FloatArray
    designs: FloatArray
    membership: BoolArray

class SamplingRayResult(TypedDict):
    """Result of the search along one direction of every ray."""
    initial_membership: BoolArray
    same_state_steps: FloatArray
    changed_state_steps: list[float | None]
    box_boundary_steps: FloatArray
    termination: list[Literal['no-sampled-change', 'refinement-limit', 'step-tolerance', 'floating-point-resolution']]
    history: list[SamplingRayIteration] | None

class TwoRaySamplingEvidence(TypedDict):
    """Starts, directions, and search results of both ray directions."""
    starts: FloatArray
    directions: FloatArray
    positive: SamplingRayResult
    negative: SamplingRayResult
    chord_fractions: FloatArray | None

class LineSearchSamplingDiagnostics(TypedDict):
    """Work and optional evidence of one two-ray sampler call."""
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
    """Selection and diagnostics of one two-ray sampler call."""
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    diagnostics: LineSearchSamplingDiagnostics

class EffectiveRegionalPoolOptions(TypedDict):
    """Random-pool options that a sampler applied, with every default resolved."""
    region_growth_rate: float
    minimum_tolerance_cutoff: float
    maximum_tolerance_cutoff: float
    distance_metric: SamplingDistanceOptions
    retain_candidates: bool

class RegionalSamplingDiagnostics(TypedDict):
    """Work and optional evidence of one random-pool sampler call."""
    target: SamplingTarget
    mode: Literal['limit', 'exploration']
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
    """Selection and diagnostics of one random-pool sampler call."""
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    diagnostics: RegionalSamplingDiagnostics

class OptimalSamplingOptions(TypedDict, total=False):
    """Multistart options of the optimal-acquisition samplers. Fewer trials reduce the search coverage."""
    trial_count: int
    exploration_factor: float
    optimizer: AcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_candidates: bool

class EffectiveAcquisitionOptimizerOptions(TypedDict):
    """Acquisition optimizer options that a call applied, with every default resolved."""
    maximum_iterations: int
    initial_step: float
    step_tolerance: float
    retain_history: bool
    refined_starts: int | None

class EffectiveOptimalSamplingOptions(TypedDict):
    """Optimal-sampling options that a call applied, with every default resolved."""
    trial_count: int
    exploration_factor: float
    optimizer: EffectiveAcquisitionOptimizerOptions
    nonconvergence: Literal['use-candidate', 'error']
    retain_candidates: bool

class SamplingOptimizationIteration(TypedDict):
    """State of the search after one iteration."""
    iteration: int
    design: FloatArray
    acquisition: float
    constraint_residual: float | None
    relative_step: float

class SamplingOptimizationReport(TypedDict, total=False):
    """Report of a custom acquisition optimizer: the final design, its objective, and optional evidence."""
    design: Required[ArrayLike]
    objective: Required[float]
    converged: bool | None
    termination: str | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    history: list[SamplingOptimizationIteration] | None

class SamplingOptimizationTrial(TypedDict):
    """Result of one local acquisition search, from the built-in optimizer or a custom one."""
    design: FloatArray
    objective: float
    converged: bool | None
    termination: str | None
    reported_query_rows: int | None
    iterations: int | None
    status_codes: list[int]
    history: list[SamplingOptimizationIteration] | None

class SamplingOptimizationQuery(TypedDict):
    """Query of a custom acquisition optimizer: acquisition or constraint values of sample rows."""
    kind: Literal['acquisition', 'constraint']
    samples: ArrayLike
SamplingAcquisition: TypeAlias = 'Callable[[Prediction, ResponseLimits, float], ArrayLike]'
SamplingOptimizer: TypeAlias = 'Callable[[FloatArray, DesignBox, EffectiveAcquisitionOptimizerOptions], SamplingOptimizationReport | Generator[SamplingOptimizationQuery, FloatArray, SamplingOptimizationReport]]'

class OptimalSamplingDiagnostics(TypedDict):
    """Prediction counts and the reported local-search evidence of all trial starts."""
    target: SamplingTarget
    mode: Literal['limit', 'exploration']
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
    """Selected designs, their predicted regional membership, and the work and convergence evidence."""
    selection: CandidateSelection
    is_in_requested_region: BoolArray | None
    diagnostics: OptimalSamplingDiagnostics

class SurrogateCallback(Protocol):
    """Python model that a `CallbackSurrogate` fits and predicts with."""

    def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None=None) -> None:
        """Fit the model to finite paired rows with optional nonnegative row weights."""
        ...

    def predict(self, samples: FloatArray, *, latent: bool=False) -> Prediction:
        """Return the prediction of finite rows; `latent=True` asks for the deviation without observation noise."""
        ...
SurrogateCallbackFactory: TypeAlias = Callable[[], SurrogateCallback]
SurrogateTemplate: TypeAlias = 'Surrogate | CallbackSurrogate'
CallbackModelT = TypeVar('CallbackModelT', bound='SurrogateCallback')
GeneralizedSurrogateFit: TypeAlias = Callable[[CallbackModelT, FloatArray, FloatArray, FloatArray], None]
MetadataScalar: TypeAlias = None | bool | int | float | str
StagedOutputT = TypeVar('StagedOutputT')
WorkbookCellKind: TypeAlias = Literal['empty', 'number', 'text', 'bool', 'error', 'date-time']
SpreadsheetKind: TypeAlias = Literal['number', 'bool', 'text', 'matrix', 'cells']

class ZipLimits(TypedDict, total=False):
    """Upper bounds for one ZIP container: its compressed length, its expanded entries, and its entry count."""
    max_file_bytes: int
    max_entry_bytes: int
    max_total_bytes: int
    max_entries: int

class ArchiveLimits(TypedDict, total=False):
    """Limits that the archive encoder and decoder apply before they parse metadata or allocate arrays."""
    zip: ZipLimits
    max_manifest_bytes: int
    max_arrays: int
    max_metadata: int

class WorkbookLimits(TypedDict, total=False):
    """Resource bounds for reading and writing workbooks. All counts must be positive."""
    zip: ZipLimits
    max_sheets: int
    max_rows: int
    max_columns: int
    max_cells: int
    max_text_bytes: int
    decode_markers: bool

class CsvOptions(TypedDict, total=False):
    """Separator and resource bounds of the CSV readers and writers."""
    delimiter: str
    max_bytes: int
    max_rows: int
    max_columns: int
    max_field_bytes: int

class LiteralLimits(TypedDict, total=False):
    """Work limits for one literal and all values nested in it, on parsing and on formatting."""
    max_text_bytes: int
    max_depth: int
    max_elements: int

class OutputLimits(TypedDict, total=False):
    """Bounds on one batch of staged output files and on the backups of existing files. Every bound must be positive."""
    max_files: int
    max_output_bytes: int
    max_backup_bytes: int

class WorkbookModelData(TypedDict):
    """Numerical training tables. Row i of both matrices is data row i: one design and its responses."""
    design_samples: FloatArray
    measure_samples: FloatArray
    design_variable_names: list[str]
    measure_names: list[str]
    invalid_design_rows: list[int]
    invalid_measure_rows: list[int]
    complete_rows: list[int]
    invalid_design_rows_by_column: list[list[int]]
    invalid_measure_rows_by_column: list[list[int]]

Color: TypeAlias = Sequence[int]
CoordinateOrder: TypeAlias = Literal['as-provided', 'strictly-increasing', 'nondecreasing']
AxisScaleName: TypeAlias = Literal['linear', 'log', 'symlog']
TextInterpreterName: TypeAlias = Literal['tex', 'none']
LengthUnitName: TypeAlias = Literal['px', 'pt', 'in', 'cm', 'mm']
HistoryLineName: TypeAlias = Literal['line', 'stairs', 'stem']
HistoryRendererName: TypeAlias = Literal['line', 'stairs', 'stem', 'semilogx', 'semilogy', 'loglog']
LinePatternName: TypeAlias = Literal['solid', 'dashed', 'dotted']

class FigureOptions(TypedDict, total=False):
    """Set the native figure title, width class, size, text sizes in pixels, markup, and item limit."""
    column: FigureColumnName
    title: str
    width: int
    height: int
    max_points: int
    text_font_size: float
    axes_font_size: float
    label_font_size: float
    title_font_size: float
    legend_font_size: float
    interpreter: TextInterpreterName
    figure_size: tuple[float, float]
    figure_size_units: LengthUnitName

class AxesOptions(TypedDict, total=False):
    """Set the labels, limits, aspect, and scales of one native axes area."""
    x_label: str
    y_label: str
    x_limits: tuple[float, float] | None
    y_limits: tuple[float, float] | None
    equal_aspect: bool | None
    x_scale: AxisScaleName
    y_scale: AxisScaleName
    x_linear_threshold: float
    y_linear_threshold: float
    legend_columns: int | None

class ColorCategory(TypedDict):
    """Name of one caller-defined sample color, for the legend of a colored scatter."""
    color: Color
    label: str

class FieldLimits(TypedDict, total=False):
    """Bounds on sampled-field work and generated boundary primitives."""
    max_nodes: int
    max_cell_levels: int
    max_primitives: int

class Series2d(TypedDict, total=False):
    """One numerical series with explicit coordinates, color, and legend text."""
    points: Required[ArrayLike]
    label: str
    color: Color
    style: Literal['line', 'scatter', 'line-and-markers', 'bar']
    order: CoordinateOrder
    dashed: bool
    marker: MarkerShapeName

class Band2d(TypedDict, total=False):
    """A shaded numerical envelope. The bounds are supplied values, without probability interpretation."""
    values: Required[ArrayLike]
    label: str
    color: Color
    order: CoordinateOrder

class ReferenceLine(TypedDict, total=False):
    """A labeled reference line, such as a phase transition or a target response."""
    axis: Required[Literal['x', 'y']]
    value: Required[float]
    label: str
    color: Color

class ContourSegment(TypedDict):
    """One two-dimensional level segment."""
    level: float
    points: list[list[float]]

class LevelTriangle(TypedDict):
    """One three-dimensional level triangle."""
    level: float
    points: list[list[float]]

class Camera3d(TypedDict, total=False):
    """Camera orientation and axis scaling of a three-dimensional scene."""
    azimuth: float
    elevation: float
    normalize_axes: bool
    axis_labels: Sequence[str]
    z_axis_left: bool

class Point3d(TypedDict, total=False):
    """One three-dimensional colored marker; the count note counts the "design" points only."""
    position: Required[Sequence[float]]
    color: Color
    radius: float
    opacity: float
    marker: Literal['disc', 'ring', 'cross']
    role: Literal['design', 'mark']

class Line3d(TypedDict, total=False):
    """One three-dimensional polyline, such as a structural member or a trajectory step."""
    points: Required[Sequence[Sequence[float]]]
    color: Color
    width: float
    pattern: Literal['solid', 'dashed', 'dotted']
    opacity: float
    layer: Literal['data', 'reference', 'reference-shape']

class Triangle3d(TypedDict, total=False):
    """One triangle with a constant face color."""
    points: Required[Sequence[Sequence[float]]]
    color: Color
    opacity: float

class Label3d(TypedDict):
    """A text label anchored in the three-dimensional coordinate system."""
    position: Sequence[float]
    text: str

class SceneLegendEntry(TypedDict, total=False):
    """One legend entry of a scene: a label, its color, and the symbol of its primitives."""
    label: Required[str]
    color: Color
    symbol: Literal['surface', 'point', 'line', 'dashed-line', 'dotted-line', 'hollow-line']
    count: bool

class SceneDefinition(TypedDict):
    """Primitives, legend, axis limits, and title of a `Scene3d`."""
    points: list[Point3d]
    lines: list[Line3d]
    triangles: list[Triangle3d]
    labels: list[Label3d]
    legend: list[SceneLegendEntry]
    axis_limits: list[list[float]] | None
    title: str

class TrussLineStyle(TypedDict, total=False):
    """Style one truss layer; an omitted or None field keeps the shared style or the layer default."""
    color: Color | None
    linewidth: float | None
    linestyle: LinePatternName | None

class TrussTextStyle(TypedDict, total=False):
    """Style the member numbers: font size in pixels, text color, and the white chip behind the text."""
    fontsize: float | None
    color: Color | None
    bbox: bool

class TrussPlotOptions(TypedDict, total=False):
    """Drawing choices of `truss_diagnostic_svg`. They change the display, never the supplied results."""
    deformation_scale: float
    minimum_linewidth: float | None
    maximum_linewidth: float
    show_bar_numbers: bool
    show_node_numbers: bool
    node_markers: bool
    response_label: str
    area_label: str
    response_limits: tuple[float, float] | None
    camera: Camera3d | None
    truss_options: TrussLineStyle
    undeformed_options: TrussLineStyle
    deformed_options: TrussLineStyle
    bar_number_options: TrussTextStyle
    key_room: Sequence[tuple[tuple[float, float], str]]
    compression_style: Literal['hollow', 'dashed', 'solid']

class PointResultPlotOptions(TypedDict, total=False):
    """Set the panels, names, levels, renderer, and layout of the point-optimization result dashboard."""
    design_variable_names: Sequence[str] | None
    scalar_name: str
    show_contour: bool
    show_surface: bool | None
    show_surface_scatter: bool
    show_constraints: bool
    contour_levels: int | Sequence[float]
    use_design_space_as_axis_limits: bool
    line_type: HistoryRendererName
    subplot_structure: Literal['grid', 'horizontal', 'vertical']
    gradient_arrow_scale: float
    make_individual_design_variable_plots: bool
    make_normalized_design_variable_plots: bool
    pairwise_projections: bool
    selected_pairs: Sequence[Sequence[int]] | None
    maximum_history_ticks: int | None
    equal_aspect: bool | None

class PointResultLandscape(TypedDict, total=False):
    """Hold the grid nodes, objective grid, and residual grids of a two-variable dashboard."""
    x: Required[ArrayLike]
    y: Required[ArrayLike]
    objective: ArrayLike | None
    inequality: Sequence[ArrayLike] | None
    equality: Sequence[ArrayLike] | None

class GradientArrow(TypedDict, total=False):
    """Place a schematic gradient arrow at the design where the gradient was evaluated."""
    origin: Required[Sequence[float]]
    gradient: Required[Sequence[float]]
    label: str

ResultPanelKind: TypeAlias = Literal['design-history', 'objective-history', 'normalized', 'normalized-error', 'individual', 'individual-error', 'pairwise', 'contour', 'surface']

class ResultPanel(TypedDict):
    """Name one drawn dashboard panel and its zero-based design columns."""
    kind: ResultPanelKind
    columns: list[int]

class PointResultFigure(TypedDict):
    """Hold the composed result dashboard and its panels in drawing order."""
    figure: SvgPlot
    panels: list[ResultPanel]

class ParetoArchivePlotOptions(TypedDict, total=False):
    """Set the names, population rings, front renderer, and design axes of the Pareto archive view."""
    design_variable_names: Sequence[str] | None
    objective_value_names: Sequence[str] | None
    show_population: bool
    line_type: HistoryRendererName
    use_design_space_as_axis_limits: bool
    equal_aspect: bool | None

class ScalarizedObjectivePlotOptions(TypedDict, total=False):
    """Set the names, renderer, and objective ranges of the scalarized-objective views."""
    objective_value_names: Sequence[str] | None
    scalar_name: str
    line_type: HistoryRendererName
    fit_objective_axis_limits: bool
    equal_aspect: bool | None

class DesignVariableSummaryPlotOptions(TypedDict, total=False):
    """Set the names, axis rule, renderer, and iteration ticks of the per-variable summaries."""
    design_variable_names: Sequence[str] | None
    use_design_space_as_axis_limits: bool
    line_type: HistoryRendererName
    maximum_history_ticks: int | None

class GradientStep(TypedDict):
    """Hold one retained gradient step: the iteration, both designs, the gradient, and the direction."""
    iteration: int
    starting_point: ArrayLike
    point: ArrayLike
    gradient: ArrayLike
    search_direction: ArrayLike

class LineSearchTrial(TypedDict):
    """Hold one line-search trial: the step size, the observed objective or None, and the phase."""
    step_size: float
    objective_value: float | None
    phase: str

class ConstraintRecord(TypedDict):
    """Hold the largest raw violation and the feasibility verdict of one path row."""
    path_row: int
    violation: float
    feasible: bool

class ConstraintSlice(TypedDict, total=False):
    """Hold constraint residuals sampled on the background grid of a two-variable run."""
    x: Required[ArrayLike]
    y: Required[ArrayLike]
    inequality: Sequence[ArrayLike] | None
    equality: Sequence[ArrayLike] | None

class PopulationFrame(TypedDict):
    """Hold one retained generation: its number, the start population, and the produced population."""
    iteration: int
    current: ArrayLike
    next: ArrayLike

LandscapeObjective: TypeAlias = Callable[[FloatArray], ArrayLike]

class FrameSequence(TypedDict):
    """Describe a written frame sequence: folder, written frames and files, first frame, and counts."""
    folder: str
    frames: list[int]
    files: list[str]
    initial_position: int
    plotted: int
    skipped: int

class GifSummary(TypedDict):
    """Describe a written GIF file: path, frame count, raster size, delay, fonts, and counts."""
    path: str
    frame_count: int
    width: int
    height: int
    delay_centiseconds: int
    font_faces: int
    plotted: int
    skipped: int

TolPaletteName: TypeAlias = Literal['bright', 'high-contrast', 'vibrant', 'muted', 'medium-contrast', 'pale', 'dark', 'light', 'sunset', 'nightfall', 'burd', 'prgn', 'ylorbr', 'iridescent', 'incandescent', 'discrete-rainbow', 'discrete-rainbow-23', 'smooth-rainbow']
PaletteRequest: TypeAlias = int | str

class AzimuthRotationOptions(TypedDict, total=False):
    """Describe one full azimuth turn: start angles or a viewing direction, duration in seconds, and frame rate."""
    initial_azimuth: float | None
    elevation: float | None
    camera_position: Sequence[float] | None
    duration: float
    frames_per_second: float

class AzimuthRotationFrame(TypedDict):
    """Describe one rendered frame of an azimuth turn: its zero-based index, its camera, and its SVG view."""
    index: int
    camera: Camera3d
    plot: SvgPlot

class RotationGifOptions(TypedDict, total=False):
    """Describe the GIF options of an azimuth turn: loop count, frame delay in milliseconds, comment, raster scale (None for the default of write_gif), quantization speed, and thread count (None uses every available thread)."""
    loop: int
    duration: float | None
    comment: str | None
    scale: float | None
    quantization_speed: int
    workers: int | None

class TrussDeformationOptions(TypedDict, total=False):
    """Describe the drawing choices of one truss of the structure figure; truss_options merges over the default shared style."""
    deformation_scale: float
    minimum_linewidth: float | None
    maximum_linewidth: float
    truss_options: TrussLineStyle
    undeformed_options: TrussLineStyle
    deformed_options: TrussLineStyle
    show_bar_numbers: bool
    show_node_numbers: bool
    bar_number_options: TrussTextStyle
    node_markers: bool

class TrussStructureOptions(TypedDict, total=False):
    """Describe the trusses, wall, loads, supports, axes, legend, and camera of the truss structure figure."""
    initial_options: TrussDeformationOptions
    optimized_options: TrussDeformationOptions
    sample_options: TrussDeformationOptions
    sample_colors: Sequence[Color]
    show_wall: bool
    wall_position: float
    wall_margin_fraction: float | None
    show_loads: bool
    load_length: float | None
    show_supports: bool
    show_axes: bool
    show_legend: bool
    camera: Camera3d | None
    fit_height: bool
    key_room: Sequence[tuple[tuple[float, float], str]]
    show_node_movement: bool

class ComponentPlotOptions(TypedDict, total=False):
    """Describe the arrangement of the component figures: one overlay or tile panels with columns, titles, and a camera."""
    overlay: bool
    columns: int | None
    titles: Sequence[str]
    camera: Camera3d | None
XRayJsonValue: TypeAlias = None | bool | int | float | str | list['XRayJsonValue'] | dict[str, 'XRayJsonValue']
XRayJobKind: TypeAlias = Literal['projections', 'optimization', 'relabel']

class XRayResourceLimits(TypedDict, total=False):
    """Set the cooperative job deadline; input and archive byte limits use separate policies."""
    maximum_wall_time_seconds: float

class XRayInputRecord(TypedDict):
    """Input declaration of an evaluator or sampler: its version, inputs, and completeness claim."""
    version: str
    inputs: dict[str, XRayJsonValue]
    complete: bool

class XRayPredictionWork(TypedDict):
    """Prediction rows and batches that a sampler reported."""
    rows: int
    batches: int

class XRaySamplingDiagnostics(TypedDict):
    """Sampler calls, returned rows, and reported prediction work."""
    calls: int
    returned_rows: int
    prediction_work: XRayPredictionWork | None

class XRaySamplingPolicy(TypedDict):
    """Projection sampling policy: its identifier, version, and options."""
    id: str
    version: str
    options: dict[str, XRayJsonValue]

class XRayConfigurationStamp(TypedDict):
    """Inputs that produced an X-Ray result, for the freshness check of retained evidence."""
    domain_identity: int
    domain_revision: int
    configuration: str
    numerical_configuration: str
    evaluator_inputs: XRayInputRecord | None
    sampler_inputs: XRayInputRecord | None

class XRayConfigurationStatus(TypedDict):
    """Freshness of retained X-Ray evidence compared with the live inputs."""
    producing_inputs_available: bool
    inputs_match: bool
    inputs_changed: bool
    provenance_verifiable: bool
    evaluator_inputs_verifiable: bool
    sampler_inputs_verifiable: bool
    results_are_stale: bool

class XRayProgress(TypedDict):
    """Completed work of an X-Ray job."""
    evaluated_rows: int
    completed_pairs: int
    completed_iterations: int
    elapsed_seconds: float
    sampling: XRaySamplingDiagnostics

class XRayRelabelRecord(TypedDict):
    """Name the model run whose samples a relabeled projection result keeps.

    ``scope`` is the widest edit class used. ``seed`` drives only Random markers.
    ``model_numerical_configuration`` and ``model_elapsed_seconds`` describe the model run.
    """
    scope: Literal['labels', 'labels-and-limits']
    seed: int
    model_numerical_configuration: str
    model_elapsed_seconds: float

class XRayReuseSource(TypedDict):
    """Name one earlier model run that drew pairs which a projection result copies.

    ``pairs`` holds the indices of the copied projections, ascending. ``seed`` and
    ``numerical_configuration`` describe the run that drew them.
    """
    pairs: list[int]
    seed: int
    numerical_configuration: str

class XRayReuseRecord(TypedDict):
    """List the earlier model runs whose pairs a projection result copies after a box-bound edit.

    The sampling, batch, and evaluation counts of the result count only the evaluated pairs.
    """
    sources: list[XRayReuseSource]

class XRayProjectionResult(TypedDict, Generic[MetadataT]):
    """Result of `compute_xray_projections`: the projections and their producing inputs and work."""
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
    """Projection evidence of a `CheckedXRayResult`."""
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
    """Planned iterations and evaluations of an X-Ray box optimization."""
    exploration_iterations: int
    consolidation_iterations: int
    evaluation_count: int
    largest_batch_size: int

class XRayOptimizationIteration(TypedDict):
    """Summary of one iteration of an X-Ray box optimization."""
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

class XRayOptimizationEvidence(TypedDict):
    """Optimization evidence of a `CheckedXRayResult`."""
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
    """Retained sample selected in one projection, with its deficits and optional measures."""
    projection_index: int
    sample_index: int
    values: FloatArray
    performance_deficit: FloatArray
    physical_deficit: FloatArray
    performance_measure: FloatArray | None
    physical_measure: FloatArray | None
XRaySampler: TypeAlias = Callable[['DesignBox', int, int, XRaySamplingPolicy, 'XRayJobControl'], 'XRaySamplingOutcome']
XRayInputProvider: TypeAlias = Callable[[], 'XRayInputSnapshot']
XRayEvaluatorFactory: TypeAlias = Callable[[], XRayEvaluator[MetadataT]]
XRayInputEvaluatorFactory: TypeAlias = Callable[['XRayInputSnapshot'], XRayEvaluator[MetadataT]]
XRaySamplerFactory: TypeAlias = Callable[[XRaySamplingPolicy], XRaySampler]
XRayInputSamplerFactory: TypeAlias = Callable[[XRaySamplingPolicy, 'XRayInputSnapshot'], XRaySampler]

class BfgsUpdateRecord(TypedDict):
    """Describe Powell damping and whether a direct Hessian update was skipped."""
    skipped: bool
    damping: float
    curvature: float
    model_curvature: float

BfgsSkipReason: TypeAlias = Literal['no-change', 'curvature', 'nonfinite']

class BfgsInverseUpdateRecord(TypedDict):
    """Describe one guarded inverse BFGS update; each term is None when not requested or when the update arithmetic did not run."""
    applied: bool
    skip_reason: BfgsSkipReason | None
    curvature: float
    curvature_threshold: float
    first_term: FloatArray | None
    second_term: FloatArray | None
    third_term: FloatArray | None

class RandomFeatureKernelOptions(TypedDict, total=False):
    """Configure Gaussian random features and epsilon-insensitive regression, with optional data-based defaults."""
    kernel_scale: float
    n_components: int | None
    regularization: float | None
    epsilon: float | None
    maximum_iterations: int
    tolerance: float
    seed: int
    retain_history: bool

class RandomFeatureOutputDiagnostics(TypedDict):
    """Retain one output's fitted settings and actual bounded-dual solver evidence."""
    regularization: float
    epsilon: float
    offset: float
    termination: Literal['optimality-tolerance', 'iteration-limit']
    converged: bool
    iterations: int
    coordinate_updates: int
    maximum_optimality_residual: float
    objective: float
    objective_history: list[float] | None

class RandomFeatureKernelDiagnostics(TypedDict):
    """Retain paired-row ownership, input standardization, and independent output diagnostics."""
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
    """Select per-output automatic search, one fit, or ordered complete estimator configurations."""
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

class RegressionFactoryTreeParameters(TypedDict):
    """Retain the tunable tree setting selected by a regression factory."""
    minimum_samples_leaf: int

class RegressionFactoryEnsembleParameters(TypedDict):
    """Retain the tunable ensemble settings selected by a regression factory."""
    trees: int
    minimum_samples_leaf: int

class RegressionFactoryKernelParameters(TypedDict):
    """Retain random-feature kernel settings, including unset data-based controls."""
    kernel_scale: float
    regularization: float | None
    epsilon: float | None

class RegressionFactoryNetworkParameters(TypedDict):
    """Retain tunable neural network architecture, penalty, and activation settings."""
    hidden_layer_sizes: list[int]
    l2_regularization: float
    activation: Literal['relu', 'tanh', 'logistic', 'identity']

class RegressionFactoryTreeEvidence(TypedDict):
    """Identify native tree settings in serialized factory evidence."""
    Tree: RegressionFactoryTreeParameters

class RegressionFactoryEnsembleEvidence(TypedDict):
    """Identify native ensemble settings in serialized factory evidence."""
    Ensemble: RegressionFactoryEnsembleParameters

class RegressionFactoryKernelEvidence(TypedDict):
    """Identify native random-feature settings in serialized factory evidence."""
    Kernel: RegressionFactoryKernelParameters

class RegressionFactoryNetworkEvidence(TypedDict):
    """Identify native neural network settings in serialized factory evidence."""
    Network: RegressionFactoryNetworkParameters

RegressionFactoryParameters: TypeAlias = RegressionFactoryTreeEvidence | RegressionFactoryEnsembleEvidence | RegressionFactoryKernelEvidence | RegressionFactoryNetworkEvidence

class RegressionFactoryTrial(TypedDict):
    """Record one candidate's arithmetic mean held-out mean squared error."""
    parameters: RegressionFactoryParameters
    mean_squared_error: float

class RegressionFactoryOutputDiagnostics(TypedDict):
    """Retain selected settings and actual validation work for one fitted output."""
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
    """Count actual per-output factory fits and retain selected-model evidence."""
    kind: Literal['regression-factory']
    accepted_rows: int
    discarded_rows: int
    model_fits: int
    outputs: list[RegressionFactoryOutputDiagnostics]
    elapsed_seconds: float

class StationarityOptions(TypedDict, total=False):
    """Control final feasible-direction linear-program verification and its acceptance threshold."""
    tolerance: float | None
    active_set_tolerance: float | None
    radius: float
    simplex_options: SimplexOptions

class ObservationWitness(TypedDict):
    """Keep accepted objective and physical feasibility evidence attached to its observed point."""
    point: FloatArray
    objective_value: float | None
    feasible: bool
    constraint_violation: float | None

class SlpDiagnostics(TypedDict):
    """Retain sequential linear programming's merit trial and move-box adaptation."""
    move_limit: float
    penalty_weight: float
    merit_value: float
    predicted_merit_reduction: float
    actual_merit_reduction: float
    rejected_trials: int
    step: FloatArray

class SqpDiagnostics(TypedDict):
    """Retain sequential quadratic programming's curvature, damping, and accepted scalar-search evidence."""
    starting_point: FloatArray
    search_direction: FloatArray
    step_size: float
    curvature_shift: float
    inequality_weights: FloatArray
    equality_weights: FloatArray
    bfgs_update: BfgsUpdateRecord | None
    line_search: LineSearchResult | None
    curvature_matrix: FloatArray | None

class MmaSubproblemOptions(TypedDict, total=False):
    """Set positive artificial-variable costs and barrier-solver limits for a reciprocal model."""
    artificial_linear_cost: float
    artificial_quadratic_cost: float
    tolerance: float
    max_iterations: int

class MmaSubproblemResult(TypedDict):
    """Keep the model candidate and optimality residuals. Quadratic models have no barrier parameter."""
    point: FloatArray
    artificial_variables: FloatArray
    objective_value: float
    success: bool | None
    message: str
    iterations: int | None
    residual_norm: float | None
    barrier_parameter: float | None
    multipliers: FloatArray | None

MmaSubproblemSolver: TypeAlias = 'Callable[[Callable[[ArrayLike], FloatArray], FloatArray, PointBounds, Callable[[ArrayLike], FloatArray]], tuple[ArrayLike, bool | None]]'

class EvaluationBudget(TypedDict, total=False):
    """Limit total objective and nonlinear-constraint callback design rows; None removes the added limit."""
    total: int | None

class PopulationConvergenceOptions(TypedDict, total=False):
    """Override the default population convergence criterion with a finite nonnegative tolerance."""
    tolerance: float

PopulationStop: TypeAlias = Literal['population_spread', 'best_objective_change', 'sampling_spread', 'fixed_bounds', 'objective_threshold', 'archive_stall', 'max_iterations', 'max_evaluations', 'samples_exhausted', 'stopped', 'no_valid_objective', 'no_finite_candidate', 'insufficient_valid_offspring', 'numerical_error']
FeasiblePopulationStop: TypeAlias = Literal['population_spread', 'best_objective_change', 'sampling_spread', 'custom_convergence', 'archive_stall', 'fixed_domain', 'objective_threshold', 'max_iterations', 'max_constraint_evaluations', 'max_evaluations', 'samples_exhausted', 'stopped', 'numerical_error', 'no_finite_candidate', 'insufficient_valid_offspring']
VelocityOptionT = TypeVar('VelocityOptionT')
ConvergenceOptionT = TypeVar('ConvergenceOptionT', contravariant=True)
PopulationVelocitySampler: TypeAlias = Callable[[FloatArray, FloatArray, int, int, dict[str, VelocityOptionT]], ArrayLike]

class PopulationConvergenceCallback(Protocol[ConvergenceOptionT]):
    """Accept a copied convergence state and caller-selected keyword options."""

    def __call__(self, state: PopulationConvergenceState, /, **options: ConvergenceOptionT) -> bool:
        """Return whether the completed population state satisfies the caller's convergence rule."""
        ...

XRayNumericArray: TypeAlias = NDArray[np.bool_ | np.int8 | np.int16 | np.int32 | np.int64 | np.uint8 | np.uint16 | np.uint32 | np.uint64 | np.float32 | np.float64]

class XRaySessionInputLimits(TypedDict, total=False):
    """Limit untrusted session input bytes independently from numerical and export limits."""
    maximum_bytes: int

class XRayUnavailableMetadata(TypedDict):
    """Expose a portable declaration when restored caller metadata cannot be reconstructed."""
    retained_payload_available: Literal[False]
    portable: XRayJsonValue

class XRayChunkedMetadata(TypedDict, Generic[MetadataT]):
    """Retain batch lengths and metadata; named numeric channels also appear in the runtime mapping."""
    chunk_lengths: tuple[int, ...]
    batch_metadata: tuple[MetadataT | XRayJsonValue | XRayUnavailableMetadata, ...]

class CandidateSliceMembership(TypedDict):
    """Return authoritative row labels and real interpolation scores for candidate plotting."""
    is_inside: ArrayLike
    score: ArrayLike

class CandidateSliceMembershipRecord(Protocol):
    """Expose candidate plotting evidence through read-only row-aligned properties."""

    @property
    def is_inside(self) -> ArrayLike:
        """Return one authoritative Boolean membership label per design row."""
        ...

    @property
    def score(self) -> ArrayLike:
        """Return real interpolation scores; a matrix contributes its first column."""
        ...

CandidateSliceClassifier: TypeAlias = Callable[[FloatArray], tuple[ArrayLike, ArrayLike] | CandidateSliceMembership | CandidateSliceMembershipRecord]

SsoTerminationReason: TypeAlias = Literal['not-run', 'no-valid-sample', 'consolidation-complete', 'exploration-converged', 'work-limit', 'geometry-unavailable', 'geometry-incomplete', 'evaluation-limit', 'consolidation-evaluation-limit', 'exploration-evaluation-limit', 'iteration-limit', 'stopped']
GrowthRateUpdate: TypeAlias = Literal['not-adaptive', 'reduced-after-rollback', 'adapted', 'skipped-full-purity', 'skipped-unavailable-measure', 'skipped-no-measured-increase']
ComponentPassMeasureQuery: TypeAlias = Literal['viable-volume', 'total-measure']

class FittedCoordinateStencil(TypedDict):
    """Retain applied coordinate nodes, weights, physical step, and global response-row indices."""
    relative_points: FloatArray
    nodes: FloatArray
    first_coefficients: FloatArray
    second_coefficients: FloatArray | None
    step_size: float
    evaluation_rows: list[int]
    reciprocal_condition: float
    ill_conditioned: bool

class StencilSampleLayout(TypedDict):
    """Describe the actual evaluation block and applied coordinate stencils for one base sample."""
    offset: int
    size: int
    base_row: int | None
    coordinates: list[FittedCoordinateStencil | None]

class CallbackProgramQualification(TypedDict):
    """Retain the real constraint observation that qualified a coefficient candidate."""
    inequality: FloatArray
    equality: FloatArray
    feasible: bool
    counts: CoefficientEvaluationCounts

class XRayNumericChannelLayout(TypedDict):
    """Describe a retained evaluator channel's exact dtype and row width."""
    name: str
    columns: int
    element_bytes: int
    dtype: str

FamilyStopReason: TypeAlias = Literal['completed', 'evaluation-budget', 'cancelled', 'sampling-exhausted']
SampleRanking: TypeAlias = Literal['worst-case', 'cumulative']
FamilyRejectionReason: TypeAlias = Literal['invalid-design', 'bounds', 'nonfinite-linear-residual', 'linear-inequality', 'linear-equality', 'membership', 'invalid-nonlinear-residual', 'nonlinear-inequality', 'nonlinear-equality', 'invalid-cost']

class SubproblemCheck(TypedDict):
    """Retain an independently checked design and the first failed physical decision."""
    design: FloatArray | None
    accepted: bool
    rejection_reason: FamilyRejectionReason | None
    cost: float | None
    inequality: list[float] | None
    equality: list[float] | None
    linear_inequality: list[float] | None
    linear_equality: list[float] | None

class SubproblemEvidence(TypedDict):
    """Compare independently checked incumbent and solver candidates, including exact cost ties."""
    source: Literal['candidate', 'incumbent', 'none']
    candidate: SubproblemCheck | None
    incumbent: SubproblemCheck | None
    reason: SubproblemStopReason | None

class SubsetResult(TypedDict):
    """Retain conclusive common-design evidence for sorted original variant indices."""
    members: list[int]
    result: CommonDesignResult

class AssignmentResult(TypedDict):
    """Retain one processed assignment's checked cost and search outcome."""
    assignment: AssignmentScheme
    cost: float | None
    status: SearchOutcome

class AssignmentSchemeData(TypedDict):
    """Describe serialized canonical group labels in restricted enumeration results."""
    groups: list[int]

class AssignmentEnumeration(TypedDict):
    """Retain the found partitions of one budgeted enumeration and the exact entered search-state count."""
    schemes: list[AssignmentSchemeData]
    complete: bool
    stop_reason: FamilyStopReason
    visited_states: int

class RestrictedAssignmentEnumeration(TypedDict):
    """Retain complete assignment prefixes and the exact admitted search-state count."""
    schemes_by_component: list[list[AssignmentSchemeData]]
    complete: bool
    stop_reason: FamilyStopReason
    visited_states: int

class CommonDesignFinderReport(TypedDict, total=False):
    """Report a subset search; native code checks every claimed witness and reports certified-infeasible as finder-infeasible."""
    outcome: Required[SearchOutcome]
    design: ArrayLike | None
    score: float | None
    evaluations: int

CommonDesignFinder: TypeAlias = 'Callable[[list[CandidateRegion]], CommonDesignFinderReport]'

class RegionScoringOptions(TypedDict, total=False):
    """Select positive facet weights and ranking policies without changing region membership labels."""
    enabled: bool
    weights: ArrayLike | None
    score_good: Literal['geometric-mean', 'worst-case']
    score_bad: Literal['euclidean-norm', 'worst-case']

class PlanarRegionOptions(TypedDict, total=False):
    """Control plane movement, evidence sizing, and optional duplicate or redundant-cut removal.

    redundancy_rule='exact' (default) removes a cut without a witness only with a linear-program proof.
    'witness' removes older cuts without a witness with no proof and solves no linear program, but it can remove a cut that
    still bounds the region, so the region can accept bad designs.
    """
    tolerance: float | None
    shape_definition: Literal['none', 'extremes', 'extremes-and-anchors']
    measure_samples: int | None
    measure_estimation_factor: int
    normalize_growth_direction: bool
    check_redundant_trimming_growth: bool
    check_redundant_trimming_update: bool
    check_duplicate_points_growth: bool
    check_duplicate_points_update: bool
    check_redundancy_cadence: int
    perform_detailed_redundancy_check: bool
    redundancy_margin: float
    redundancy_rule: Literal['exact', 'witness']
    witness_source: Literal['evidence', 'anchors']
    growth_direction_type: Literal['plane-direction', 'away-from-center']

class CornerRegionOptions(TypedDict, total=False):
    """Control open-orthant growth, evidence retention, and bounded redundancy proofs."""
    measure_samples: int | None
    measure_estimation_factor: int
    detach_tolerance: float
    shape_definition: Literal['none', 'extremes', 'extremes-and-anchors']
    normalize_growth_direction: bool
    check_redundant_trimming_growth: bool
    check_redundant_trimming_update: bool
    check_duplicate_points_growth: bool
    check_duplicate_points_update: bool
    check_redundancy_cadence: int
    redundancy_maximum_cells: int
    redundancy_neighbor_count: int
    sampling_box_maximum_points: int
    perform_detailed_redundancy_check: bool
    growth_direction_type: Literal['proportional', 'isotropic', 'corner-direction', 'diagonal']

class HullRegionOptions(TypedDict, total=False):
    """Control hull projection units, growth scaling, classification tolerance, optional facet ranking, trial shortcuts, and evidence size.

    fast_trial_membership=True lets component trimming take a trial membership from a guarded or a single-fit
    shortcut. The default False runs the exact full update for every trial. The shortcuts skip fits, so failures
    of skipped fits are not recorded, and the trimming results count these trials in shortcut_trials.
    keep_defining_rows_only=True keeps, after each refit, only the vertices, the inside coordinate extrema, and the
    rows that place the classification planes. That refit keeps its hull and membership. Later refits see fewer
    earlier rows and can differ (solution quality). The default False keeps every row.
    """
    normalize_variables: bool
    normalize_growth_direction: bool
    classification_tolerance: float | None
    fast_trial_membership: bool
    keep_defining_rows_only: bool
    compute_variant_score: bool
    variant_score_policy: RegionScoringOptions
    sampling_box_slack: float

class BoxRegionOptions(TypedDict, total=False):
    """Control the evidence size of a bounding-box region.

    keep_defining_rows_only=True keeps, after each full update, only the inside coordinate extrema and the face
    support rows, at most 6 rows per coordinate. That update keeps its box and membership. Later updates see fewer
    earlier rows and can differ (solution quality). The default False keeps every row.
    sampling_box_slack (default 0, in [0, 1]) widens the proposal box toward the outside evidence; membership stays.
    """
    keep_defining_rows_only: bool
    sampling_box_slack: float

class FamilyMembershipResidual(Protocol[_KeywordOptionT_contra]):
    """Accept one sample row, selected regions, and caller-typed guidance keyword values."""

    def __call__(self, samples: FloatArray, regions: list[CandidateRegion], /, **options: _KeywordOptionT_contra) -> ArrayLike:
        """Return additional solver inequalities; authoritative region membership remains independently checked."""
        ...

class FamilyVariantConstraint(Protocol[_KeywordOptionT_contra]):
    """Accept one shared component design and caller-typed physical constraint keyword values."""

    def __call__(self, point: FloatArray, /, **options: _KeywordOptionT_contra) -> ArrayLike:
        """Return one-dimensional raw inequalities that satisfy the configured feasibility tolerance."""
        ...

class FamilyCompleteConstraint(Protocol[_KeywordOptionT_contra]):
    """Accept a packed family design, its assignment, and caller-typed keyword values."""

    def __call__(self, point: FloatArray, assignment: AssignmentScheme, /, **options: _KeywordOptionT_contra) -> ArrayLike | tuple[ArrayLike, ArrayLike]:
        """Return raw inequalities, or separate raw inequality and equality residual vectors."""
        ...

class FamilyMetaheuristicWithOptions(Protocol[_KeywordOptionT_contra]):
    """Accept the label bounds and caller-typed keyword values of a caller outer assignment search."""

    def __call__(self, lower_bounds: list[int], upper_bounds: list[int], /, **options: _KeywordOptionT_contra) -> FamilyMetaheuristicReport | Generator[Sequence[int], float, FamilyMetaheuristicReport]:
        """Return the selected labels, or yield label vectors and receive each native assignment cost through send."""
        ...

class FamilyOptimizerWithOptions(Protocol[_KeywordOptionT_contra]):
    """Accept copied optimizer controls, a native seed, and caller-typed keyword values."""

    def __call__(self, request: FamilyOptimizerRequest, seed: int, /, **options: _KeywordOptionT_contra) -> FamilyOptimizerReport | None | Generator[ArrayLike, list[FamilyTrial], FamilyOptimizerReport | None]:
        """Return a candidate report, or exchange finite in-bound query batches for actual native trial evidence."""
        ...

CommonDesignReason: TypeAlias = Literal['no-regions', 'disjoint-bounds', 'score-search-disabled', 'cancelled', 'existing-design', 'score-search-proposal', 'score-search-start', 'score-search-miss', 'evaluation-budget', 'certified-infeasible-subset', 'finder-infeasible-subset', 'sampled-witness', 'configured-finder', 'linear-program', 'linear-program-certificate']
CliqueMethod: TypeAlias = Literal['auto', 'repeat-search', 'depth-level', 'pure-backtracking']
SubproblemStopReason: TypeAlias = Literal['cancelled', 'evaluation-budget', 'certified-infeasible-group', 'finder-infeasible-group', 'search-miss-group']

# Region geometry, point hulls, evaluator metadata, and surrogate controls.

GeometryDescriptionKind: TypeAlias = Literal['box', 'convex', 'corner']
GeometryUnavailableStatus: TypeAlias = Literal['work-limit', 'degenerate', 'arithmetic-unavailable', 'hull-consistency', 'capability-unavailable', 'membership-tolerance']
PlanarHullStatus: TypeAlias = Literal['complete', 'undefined', 'work-limit', 'arithmetic-unavailable']

class GeometryDescription(TypedDict):
    """Normalized region description that the geometry comparisons use; arrays are None when incomplete."""
    kind: GeometryDescriptionKind
    bounds: FloatArray | None
    boundary: FloatArray | None
    complete: bool
    status: GeometryUnavailableStatus | None

class PlanarHullEvidence(TypedDict):
    """Vertices, facets, and measure of a planar region or slice, or None arrays with an explicit status."""
    vertices: FloatArray | None
    simplices: RegionIndexArray | None
    measure: float | None
    complete: bool
    status: PlanarHullStatus

class ConvexHullFacets(TypedDict):
    """Zero-based facet row indices (one facet per row) and the hull measure in [0, +inf]."""
    facet_indices: RegionIndexArray
    measure: float

class FacetReferences(TypedDict):
    """One reference point and one unit normal of arbitrary sign per supplied facet."""
    reference_points: FloatArray
    normals: FloatArray

class InwardHullFacets(TypedDict):
    """Hull facets with centers, inward unit normals, the measure, and nonnegative outward plane shifts."""
    facet_points: FloatArray
    inward_normals: FloatArray
    facet_indices: RegionIndexArray
    measure: float
    facet_offsets: FloatArray

class FacetMembershipOptions(TypedDict, total=False):
    """Tolerance, plane shifts, tolerance width, variant scoring, and row batches of the facet membership test."""
    tolerance: float | None
    facet_offset: ArrayLike | None
    coordinate_range: ArrayLike | None
    scoring: RegionScoringOptions
    membership_batch_size: int | None

class LinearProgrammingMembershipOptions(TypedDict, total=False):
    """Feasibility tolerance and the faster hull-vertex columns of the linear-program membership test."""
    tolerance: float
    hull_vertices_only: bool

class LinearProgrammingMembership(TypedDict):
    """Labels, categorical scores (-1 feasible, 1 infeasible, NaN inconclusive), and work counts."""
    is_inside: BoolArray
    score: FloatArray
    linear_programs: int
    pivots: int
    elapsed_seconds: float

class MultiFidelityEvaluationMetadata(TypedDict):
    """Metadata of one multi-fidelity evaluation: the performance selection and the member metadata of both fidelities."""
    is_uncertain: BoolArray
    low_fidelity_evaluation_metadata: object | None
    high_fidelity_evaluation_metadata: object | None

StartBatchRowMetadata: TypeAlias = Callable[[object, int], object | None]

TopDownModelType: TypeAlias = Literal['gaussian', 'point-prediction']
TrainingWeightFunction: TypeAlias = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]
UncertaintyCandidateSampler: TypeAlias = 'Callable[[DesignBox, int, int], ArrayLike]'

class SvmKFoldValidation(TypedDict, total=False):
    """Stratified k-fold search validation with at most fold_count folds (default 5, dealt once)."""
    method: Literal['k-fold']
    fold_count: int
    repartition: bool

class SvmHoldoutValidation(TypedDict):
    """Stratified holdout search validation: the fraction in (0, 1) of each label validates."""
    method: Literal['holdout']
    fraction: float
    repartition: NotRequired[bool]

class SvmPartitionValidation(TypedDict):
    """Caller partition of the search validation: one zero-based fold per training row."""
    method: Literal['partition']
    folds: Sequence[int]

SvmSearchValidation: TypeAlias = SvmKFoldValidation | SvmHoldoutValidation | SvmPartitionValidation

# SSO run-history views, region-state evolution, box scenes, styled projections, and batch figures.
if TYPE_CHECKING:
    from ._native import CandidateSliceData

SsoRunKindName: TypeAlias = Literal['box', 'component']
SsoPhaseName: TypeAlias = Literal['exploration', 'consolidation']
SsoStageName: TypeAlias = Literal['adapt_growth_rate', 'grow', 'generate', 'evaluate', 'label', 'count', 'shape', 'prepare', 'trimming_order', 'trim', 'leanness', 'measure', 'convergence']
FigureColumnName: TypeAlias = Literal['full', 'single']
MarkerShapeName: TypeAlias = Literal['dot', 'circle', 'square', 'diamond', 'thin-diamond', 'triangle-up', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'hexagon', 'plus', 'cross', 'filled-plus', 'filled-cross']
RegionStateName: TypeAlias = Literal['initial', 'grown', 'before-trim', 'trimmed']
EvolutionSampleClassName: TypeAlias = Literal['acceptable', 'not-acceptable', 'outside-trimmed', 'excluded-by-other-component', 'inside-every-trimmed']
OptionValueSourceName: TypeAlias = Literal['executed', 'declared']

class SsoBoxBounds(TypedDict):
    """Hold the normalized candidate-box bounds of every iteration: one row per iteration, one column per variable."""
    lower_before: ArrayLike
    upper_before: ArrayLike
    lower_after: ArrayLike
    upper_after: ArrayLike

class SsoRunHistory(TypedDict, total=False):
    """Hold the per-iteration history of one box or component SSO run; an omitted key keeps the empty native default."""
    kind: SsoRunKindName
    phase: Sequence[SsoPhaseName]
    evaluations: Sequence[int]
    cumulative_evaluations: Sequence[int]
    purity: ArrayLike
    measure_before_trim: ArrayLike
    measure_after_trim: ArrayLike
    normalized_measure: ArrayLike | None
    normalized_measure_before_trim: ArrayLike | None
    growth_rate: ArrayLike
    cumulative_time: ArrayLike
    final_measure: float | None
    is_using_requirement_spaces: bool
    number_good_designs: Sequence[int] | None
    number_acceptable_designs: Sequence[int] | None
    number_useful_designs: Sequence[int] | None
    number_acceptable_and_useful_designs: Sequence[int] | None
    normalized_interval_size_before_trim: ArrayLike | None
    normalized_interval_size_after_trim: ArrayLike | None
    component_measure_before_trim: ArrayLike | None
    component_measure_after_trim: ArrayLike | None
    normalized_component_measure_before_trim: ArrayLike | None
    normalized_component_measure_after_trim: ArrayLike | None
    padding_ratio: ArrayLike | None
    stage_times: dict[SsoStageName, ArrayLike]
    time_elapsed_iteration: ArrayLike | None
    box_bounds: SsoBoxBounds | None
    growth_target: float | Literal['unrecorded', 'not-adapted']

class SsoMetricOptions(TypedDict, total=False):
    """Set the target purity, the reference measure and its label, the width class, and the record limit of the single-run views."""
    target_accepted_fraction: float | None
    reference_measure: float | None
    reference_label: str
    column: FigureColumnName
    max_points: int

class NamedPlot(TypedDict):
    """Hold one named view: the save name without extension and its SVG plot."""
    name: str
    plot: SvgPlot

class SsoComparisonRun(TypedDict, total=False):
    """Hold one run of the comparison views and its optional style; None keeps the family default of the run position."""
    history: Required[SsoRunHistory]
    label: str | None
    color: Color | None
    marker: MarkerShapeName | None
    line_dash: Sequence[float] | None

class SsoComparisonOptions(TypedDict, total=False):
    """Set the width class and the record limit of the comparison views."""
    column: FigureColumnName
    max_points: int

class RegionStyle(TypedDict, total=False):
    """Style one region state; an omitted key keeps the native style of the state."""
    fill: Color
    fill_alpha: float
    edge: Color
    edge_width: float
    dashed: bool

class EvolutionRegion(TypedDict, total=False):
    """Hold one region state of an evolution panel: the state, its candidate slice, and its style."""
    state: Required[RegionStateName]
    slice: Required[CandidateSliceData]
    style: RegionStyle | None

class EvolutionPanel(TypedDict, total=False):
    """Hold one component in one iteration: texts, design-space limits, region states, and classified samples."""
    axis_labels: Required[Sequence[str]]
    limits: Required[Sequence[Sequence[float]]]
    point_size: Required[float]
    phase: Required[SsoPhaseName]
    first_iteration: Required[bool]
    title: str | None
    regions: Sequence[EvolutionRegion] | None
    sample_points: ArrayLike | None
    sample_classes: Sequence[EvolutionSampleClassName] | None
    sample_colors: Sequence[Color] | None

class EvolutionLegend(TypedDict, total=False):
    """Set the legend of an evolution figure; the native default draws none."""
    show: bool
    title: str
    states: Sequence[RegionStateName] | None
    classes: Sequence[EvolutionSampleClassName] | None
    region_labels: Sequence[str]
    class_labels: Sequence[tuple[EvolutionSampleClassName, str]]
    notes: Sequence[str]

class BoxSceneStyle(TypedDict, total=False):
    """Set the color, the face opacity, and the edge width in pixels of a box scene."""
    color: Color
    alpha: float
    line_width: float

class ProjectionData(TypedDict):
    """Hold the rows of one projection pair with their labels and the design-space and solution-box bounds."""
    points: ArrayLike
    is_good: ArrayLike
    is_physically_feasible: ArrayLike
    model_rejected: ArrayLike
    violated_requirement: Sequence[int | None]
    design_lower: Sequence[float]
    design_upper: Sequence[float]
    box_lower: Sequence[float]
    box_upper: Sequence[float]
    physical_feasibility_required: bool

class MarkerOptions(TypedDict, total=False):
    """Override one marker layer of the projection figure; None keeps the layer default, sizes are in points."""
    color: Color | None
    shape: MarkerShapeName | None
    filled: bool | None
    outline: bool | None
    size: float | None
    area: float | None
    edge_width: float | None
    opacity: float | None
    edge_shade: float | None
    label: str | None

class LineOptions(TypedDict, total=False):
    """Override one line style of the projection figure; None keeps the line default, the width is in points."""
    color: Color | None
    width: float | None
    dash: Sequence[float] | None
    opacity: float | None

class TextOptions(TypedDict, total=False):
    """Override the size in points and the color of the projection axis labels; None keeps the figure text."""
    font_size: float | None
    color: Color | None

class LegendOptions(TypedDict, total=False):
    """Override the size in points of the projection legend entries; None keeps the legend size of the figure options."""
    font_size: float | None

class ProjectionStyle(TypedDict, total=False):
    """Set every marker, color, label, line, text size, and switch of the projection figure; an omitted key keeps the default."""
    axes_labels: Sequence[str] | None
    requirement_colors: Sequence[Color]
    requirement_labels: Sequence[str]
    rejected_color: Color
    plot_intervals: bool
    plot_solution_box: bool
    valid_options: MarkerOptions
    bad_options: MarkerOptions
    infeasible_options: MarkerOptions
    interval_options: LineOptions
    box_options: LineOptions
    axis_label_options: TextOptions
    legend_options: LegendOptions
    requirement_shapes: Sequence[str]
    engineering_ticks: bool
    outside_color: Color | None
    interval_label: str
    box_label: str
    items: Literal["rows", "samples", "points"]
    notes: Sequence[str]
    outside_label: str
    legend_beside: bool
    grid: bool
    box_shares: str | None

class BatchFigureRun(TypedDict):
    """Hold one run of the batch comparison views: the case ID, its reference family, its history, and the reference flag."""
    id: str
    family: str
    history: SsoRunHistory
    is_reference: bool

class BatchMeasureScale(TypedDict, total=False):
    """Set the measure divisor, the axis labels, the caption lines, and the guide line of the batch views."""
    normalization: float | None
    history_label: str
    final_label: str
    notes: Sequence[str]
    measure_reference: tuple[float, str] | None

class BatchViewOptions(TypedDict, total=False):
    """Set the width class and the record limit of the batch views."""
    column: FigureColumnName
    max_points: int

class SensitivityPoint(TypedDict, total=False):
    """Hold the last values of one run in a sensitivity view; a nonfinite value is unavailable."""
    option_value: Required[float]
    measure: Required[float]
    evaluations: Required[float]
    purity: Required[float]
    started_rate: float | None

class SensitivityView(TypedDict):
    """Hold one one-option sensitivity selection: the option, the reference, the value source, and the runs."""
    option_name: str
    reference_id: str
    value_source: OptionValueSourceName
    reference: SensitivityPoint
    individual: Sequence[SensitivityPoint]
    others: Sequence[SensitivityPoint]


# Population stage views, Bayesian progress figures, and surrogate figures.
PopulationStageName: TypeAlias = Literal['differential_evolution', 'genetic_algorithm', 'particle_swarm']
RingRoleName: TypeAlias = Literal['target', 'member', 'donor', 'trial', 'child', 'candidate', 'now', 'next']

class DifferentialEvolutionStageRecord(TypedDict):
    """Hold a differential evolution generation with three source indices per target or five for SaDE."""
    stage: Literal['differential_evolution']
    iteration: int
    starting_population: ArrayLike
    donor_indices: Sequence[Sequence[int]] | ArrayLike
    donor_vectors: ArrayLike
    trial_vectors: ArrayLike
    accepted: Sequence[bool] | ArrayLike
    strategy_indices: NotRequired[Sequence[int] | ArrayLike | None]
    starting_best_index: NotRequired[int | None]
    donor_coordinates: NotRequired[ArrayLike | None]
    forced_coordinates: NotRequired[Sequence[int | None] | None]
    adaptation: NotRequired[DifferentialEvolutionAdaptation | None]

class GeneticAlgorithmStageRecord(TypedDict):
    """Hold one genetic-algorithm generation: start population, parent rows per couple, offspring, mutated designs, and the three masks."""
    stage: Literal['genetic_algorithm']
    iteration: int
    starting_population: ArrayLike
    parent_indices: Sequence[Sequence[int]] | ArrayLike
    offspring: ArrayLike
    mutated: ArrayLike
    crossover_is_offspring: Sequence[bool] | ArrayLike
    mutation_is_mutated: Sequence[bool] | ArrayLike
    survivor_is_new: Sequence[bool] | ArrayLike

class ParticleSwarmStageRecord(TypedDict):
    """Hold one particle-swarm generation: positions before and after the move, velocities, and the best positions used."""
    stage: Literal['particle_swarm']
    iteration: int
    starting_population: ArrayLike
    population: ArrayLike
    velocities: ArrayLike
    starting_personal_best_positions: ArrayLike
    starting_global_best_position: NotRequired[ArrayLike | None]

PopulationStageRecord: TypeAlias = DifferentialEvolutionStageRecord | GeneticAlgorithmStageRecord | ParticleSwarmStageRecord

class PopulationStageHistory(TypedDict):
    """Hold the bounds, the retained initial and final populations, and the stage records of one population run."""
    lower: ArrayLike
    upper: ArrayLike
    initial_population: NotRequired[ArrayLike | None]
    final_population: NotRequired[ArrayLike | None]
    records: Sequence[PopulationStageRecord]

class ObjectiveGrid(TypedDict):
    """Hold finite objective values on a grid of a two-variable problem, indexed [y, x]."""
    x: ArrayLike
    y: ArrayLike
    values: ArrayLike

class PopulationStageOptions(TypedDict, total=False):
    """Set the names, axis limits, grid lines, legends, swarm panel grid, and pair selection of a stage view."""
    variable_names: Sequence[str] | None
    use_design_space_as_axis_limits: bool
    show_grid: bool
    include_legend: bool
    number_of_rows: int | None
    number_of_columns: int | None
    selected_pairs: Sequence[Sequence[int]] | None

class StageLayer(TypedDict):
    """Hold the projected markers of one role in one stage panel, shape (n, 2)."""
    role: str
    points: FloatArray

class StageConnectors(TypedDict):
    """Hold the connector polylines of one role in one stage panel, each of shape (k, 2)."""
    role: str
    dashed: bool
    polylines: list[FloatArray]

class StageArrows(TypedDict):
    """Hold the [start, end] arrows of one role in one stage panel, shape (n, 2, 2)."""
    role: str
    arrows: FloatArray

class HighlightRing(TypedDict):
    """Hold one ring of the highlighted decision: its position, role, and optional name."""
    point: tuple[float, float]
    role: RingRoleName
    name: str | None

class StageHighlight(TypedDict):
    """Hold the dark links, the optional step arrow of shape (2, 2), and the rings of the highlighted decision."""
    links: list[FloatArray]
    dashed_links: bool
    step: FloatArray | None
    rings: list[HighlightRing]

class StackNote(TypedDict):
    """Hold the count and position of one stack of projected designs."""
    text: str
    at: tuple[float, float]

class StageLegendEntry(TypedDict):
    """Hold one legend entry of a stage panel and whether a marker of it is drawn in this frame."""
    text: str
    present: bool

class StagePanel(TypedDict):
    """Hold the geometry of one stage panel: cell, pair, layers, connectors, arrows, highlight, notes, legend, and limits."""
    cell: int
    pair: list[int]
    heading: str | None
    layers: list[StageLayer]
    connectors: list[StageConnectors]
    arrows: list[StageArrows]
    highlight: StageHighlight
    stack_notes: list[StackNote]
    legend: list[StageLegendEntry]
    x_limits: tuple[float, float]
    y_limits: tuple[float, float]
    equal_aspect: bool
    zoomed: bool
    outside: FloatArray

class PopulationStageData(TypedDict):
    """Hold the inspectable geometry of one population stage view: the numbers that population_stage_svg draws."""
    stage: PopulationStageName
    iteration: int
    population_size: int
    pairs: list[list[int]]
    grid: list[int]
    panels: list[StagePanel]
    title: list[str]
    notes: list[str]
    footnote: str | None
    zoomed_variables: list[int]
    outside_markers: int

class BayesianCurve(TypedDict):
    """Hold one labeled curve of [design, value] rows over the design axis of a Bayesian frame."""
    label: str
    points: ArrayLike

class AcquisitionZeroTest(TypedDict):
    """Hold the scale and the scale name of the numerically-zero test of an acquisition."""
    scale: float
    scale_label: str

class BayesianAcquisitionPanel(TypedDict):
    """Hold the acquisition name, optional abbreviation, optional values on the grid, optional zero test, and score kind of a frame."""
    name: str
    abbreviation: NotRequired[str | None]
    values: NotRequired[ArrayLike | None]
    zero_test: NotRequired[AcquisitionZeroTest | None]
    acquisition_kind: NotRequired[BayesianAcquisitionKind | None]

class BayesianFrame(TypedDict):
    """Hold one Bayesian progress frame: grid, mean, deviation, labels, optional objective curve, designs, and acquisition."""
    title: str
    design: ArrayLike
    mean: ArrayLike
    standard_deviation: ArrayLike
    mean_label: str
    objective_curve: NotRequired[BayesianCurve | None]
    earlier_designs: ArrayLike
    earlier_label: str
    new_designs: ArrayLike
    acquisition: BayesianAcquisitionPanel

class BayesianHistoryRecord(TypedDict):
    """Hold one retained Bayesian iteration as the history view reads it: number, incumbent, candidate scores, and score kind."""
    iteration: int
    objective_value: float
    predicted_improvement: ArrayLike
    acquisition_kind: NotRequired[BayesianAcquisitionKind | None]

class BayesianHistory(TypedDict):
    """Hold the initial incumbent, the retained records, and the completed iteration count of a Bayesian run."""
    initial_objective_value: float | None
    records: Sequence[BayesianHistoryRecord | BayesianIteration]
    n_iterations: int

class SectionPrediction(TypedDict):
    """Hold the mean, optional standard deviations, and optional noise statement that a section predict callable returns."""
    mean: ArrayLike
    standard_deviation: NotRequired[ArrayLike | None]
    includes_observation_noise: NotRequired[bool | None]

SectionPredictor: TypeAlias = Callable[[FloatArray], 'Prediction | SectionPrediction']

class SectionPlotOptions(TypedDict, total=False):
    """Set the point count, names, band, variable and measure selection, panel size, and point limit of a section figure."""
    interpolation_points: int
    design_variable_names: Sequence[str] | None
    measure_names: Sequence[str] | None
    show_uncertainty: bool
    variable_indices: Sequence[int] | None
    measure_indices: Sequence[int] | None
    panel_width: int
    panel_height: int
    max_points: int

PlotDomainName: TypeAlias = Literal['training', 'design_space']
ProgressPredictor: TypeAlias = Callable[[FloatArray], ArrayLike]

class ProgressSnapshot(TypedDict):
    """Hold the pre-update training data and the mean predict callable of one learning round."""
    training_designs: ArrayLike
    training_measures: NotRequired[ArrayLike | None]
    predict: ProgressPredictor

class ProgressRound(TypedDict):
    """Hold one retained top-down learning round: its iteration number, its selected designs, and its optional snapshot."""
    iteration: int
    selected_designs: ArrayLike
    snapshot: NotRequired[ProgressSnapshot | None]

class ProgressHistory(TypedDict):
    """Hold a top-down learning history: the design space, the limits, the optional initial designs, and the rounds."""
    design_space: DesignBox
    lower_limits: ArrayLike
    upper_limits: ArrayLike
    initial_designs: NotRequired[ArrayLike | None]
    rounds: Sequence[ProgressRound]

class ProgressPlotOptions(TypedDict, total=False):
    """Set the grids, domain, selections, names, slices, budgets, prediction batches, and size of the progress figures."""
    interpolation_points: int
    isosurface_points: int
    plot_domain: PlotDomainName
    measure_indices: Sequence[int] | None
    iterations: Sequence[int] | None
    design_variable_names: Sequence[str] | None
    measure_names: Sequence[str] | None
    equal_aspect: bool | None
    slices: int | None
    max_columns: int
    maximum_figures: int
    prediction_batch_size: int | None
    width: int
    height: int
    slice_width: int
    max_points: int

class ProgressFigure(TypedDict):
    """Hold one drawn progress figure: its round, its measure, whether a model snapshot was drawn, and the plot."""
    iteration: int
    measure_index: int
    model_available: bool
    plot: SvgPlot

class RegressionMetricsView(TypedDict):
    """Hold the two displayed metrics of a cross-validation figure, one value per measure."""
    r_squared: ArrayLike
    rmse: ArrayLike

CrossValidationPanelsName: TypeAlias = Literal['pooled', 'per-fold']

class CrossValidationPlotOptions(TypedDict, total=False):
    """Set the panel layout, names, reference lines, metric titles, residual panels, and size of a cross-validation figure."""
    panels: CrossValidationPanelsName
    measure_names: Sequence[str] | None
    show_reference_line: bool
    show_metrics: bool
    show_residuals: bool
    max_columns: int
    panel_width: int
    panel_height: int
    max_points: int

ClassLabel: TypeAlias = bool | int | float | str
