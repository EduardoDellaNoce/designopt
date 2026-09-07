"""Typed optimizer option dataclasses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.evaluation import EvaluationOptions
from designopt.point.line_search import GoldenSectionOptions
from designopt.point.problem import FloatArray
from designopt.point.results import ParetoStopCallback, StopCallback


def _validate_integer(value: object, name: str, minimum: int) -> None:
    """Validate one non-boolean integer control."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        qualifier = "nonnegative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}.")


@dataclass(frozen=True, slots=True)
class LocalOptions(ImmutableArrayRecord):
    """Shared controls for local derivative-based methods.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration.
    max_iterations : int
        Maximum number of algorithm iterations.
    objective_tolerance : float
        Absolute objective-change convergence tolerance.
    gradient_step : float
        Finite-difference step size used when estimating gradients numerically.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    line_search : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    evaluation : EvaluationOptions
        Scalarization, constraint penalties, barriers, and merit weights.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_stride: int = 1
    max_iterations: int = 100
    objective_tolerance: float = 1e-6
    gradient_step: float = np.sqrt(np.finfo(np.float64).eps)
    normalize_direction: bool = False
    line_search: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.history_stride, "history_stride", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")
        if self.gradient_step <= 0.0 or not np.isfinite(self.gradient_step):
            raise ValueError("gradient_step must be finite and positive.")
        if not isinstance(self.line_search, GoldenSectionOptions):
            raise TypeError("line_search must be GoldenSectionOptions.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.normalize_direction, bool):
            raise TypeError("normalize_direction must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class ModifiedNewtonOptions(LocalOptions):
    """Modified-Newton controls.

    Attributes
    ----------
    check_positive_definite : bool
        Whether the Hessian is checked for positive definiteness before use as a
        descent-direction operator.
    gradient_fallback : bool
        Whether the step falls back to steepest descent when the Hessian is not
        usable (singular or not positive definite).
    """

    check_positive_definite: bool = True
    gradient_fallback: bool = True

    def __post_init__(self) -> None:
        LocalOptions.__post_init__(self)
        if not isinstance(self.check_positive_definite, bool):
            raise TypeError("check_positive_definite must be a boolean.")
        if not isinstance(self.gradient_fallback, bool):
            raise TypeError("gradient_fallback must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class PopulationOptions(ImmutableArrayRecord):
    """Shared controls for population methods.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration.
    max_iterations : int
        Maximum number of algorithm iterations.
    population_size : int
        Number of candidate solutions maintained in the population.
    population_tolerance : float
        Convergence tolerance on the spread of objective values across the population.
    evaluation : EvaluationOptions
        Scalarization, constraint penalties, barriers, and merit weights.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_stride: int = 1
    max_iterations: int = 100
    population_size: int = 40
    population_tolerance: float = 1e-5
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.history_stride, "history_stride", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.population_size, "population_size", 1)
        if self.population_tolerance < 0.0 or not np.isfinite(self.population_tolerance):
            raise ValueError("population_tolerance must be finite and nonnegative.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class GeneticAlgorithmOptions(PopulationOptions):
    """Genetic algorithm controls.

    Attributes
    ----------
    crossover_rate : float
        Probability that a pair of parents produces offspring by crossover
        rather than being copied through unchanged.
    mutation_rate : float
        Per-individual probability of random mutation applied to offspring.
    maximum_population_age : int
        Number of consecutive generations an individual may survive before
        it is forced out of the population.
    """

    crossover_rate: float = 1.0
    mutation_rate: float = 0.5
    maximum_population_age: int = 10

    def __post_init__(self) -> None:
        PopulationOptions.__post_init__(self)
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must lie in [0, 1].")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must lie in [0, 1].")
        _validate_integer(self.maximum_population_age, "maximum_population_age", 0)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class DifferentialEvolutionOptions(PopulationOptions):
    """Differential evolution controls.

    Attributes
    ----------
    mutation_factor : float
        Scale factor applied to the difference vector when generating mutants.
    crossover_probability : float
        Per-individual probability that the complete donor row replaces the target
        row. This is whole-row crossover, not binomial component crossover.
    """

    mutation_factor: float = 0.8
    crossover_probability: float = 0.5

    def __post_init__(self) -> None:
        PopulationOptions.__post_init__(self)
        if self.population_size < 3:
            raise ValueError("differential evolution requires at least three candidates.")
        if not 0.0 < self.mutation_factor < 1.0:
            raise ValueError("mutation_factor must lie in (0, 1).")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError("crossover_probability must lie in [0, 1].")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class ParticleSwarmOptions(PopulationOptions):
    """Particle swarm controls.

    Attributes
    ----------
    population_size : int
        Number of particles in the swarm.
    inertia : float
        Weight applied to a particle's previous velocity when updating its velocity.
    cognitive : float
        Weight applied to the pull toward a particle's own best-known position.
    social : float
        Weight applied to the pull toward the swarm's best-known position.
    normalize_coefficients : bool
        Whether the inertia/cognitive/social vector is rescaled to unit
        Euclidean norm before use.
    velocity_bounds : FloatArray | float
        Per-dimension (or scalar) absolute velocity magnitude in design-coordinate
        units, or an explicit two-row [lower; upper] matrix.
    randomize_coefficients : bool
        Whether the cognitive/social weights are redrawn per particle per
        iteration instead of held fixed.
    """

    population_size: int = 10
    inertia: float = 0.5
    cognitive: float = 0.5
    social: float = 0.5
    normalize_coefficients: bool = False
    velocity_bounds: FloatArray | float = 0.3
    randomize_coefficients: bool = False

    def __post_init__(self) -> None:
        PopulationOptions.__post_init__(self)
        for name, value in (
            ("inertia", self.inertia),
            ("cognitive", self.cognitive),
            ("social", self.social),
        ):
            if value < 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and nonnegative.")
        velocity = np.asarray(self.velocity_bounds, dtype=np.float64)
        if velocity.size == 0 or not np.all(np.isfinite(velocity)):
            raise ValueError("velocity_bounds must contain finite values.")
        if velocity.ndim > 2:
            raise ValueError("velocity_bounds must be a scalar, vector, or two-row matrix.")
        if velocity.ndim == 2 and (velocity.shape[0] != 2 or np.any(velocity[0] > velocity[1])):
            raise ValueError("matrix velocity_bounds must contain ordered lower and upper rows.")
        if velocity.ndim < 2 and np.any(velocity < 0.0):
            raise ValueError("scalar or vector velocity_bounds must be nonnegative.")
        if not isinstance(self.normalize_coefficients, bool):
            raise TypeError("normalize_coefficients must be a boolean.")
        if not isinstance(self.randomize_coefficients, bool):
            raise TypeError("randomize_coefficients must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class SamplingOptions(ImmutableArrayRecord):
    """Brute-force/random sampling controls.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration.
    max_evaluations : int
        Maximum objective rows for generated sampling. Explicit points override this budget.
    batch_size : int | None
        Number of points evaluated per batch, or ``None`` to evaluate all
        points in a single batch.
    objective_threshold : float
        Objective value at or below which sampling stops early.
    points : FloatArray | None
        Explicit evaluation sweep. Continuous points bypass projection and
        override max_evaluations; integer designs are projected to the feasible
        integer lattice. The initial result record is the first evaluated row.
    sampling_function : Callable[..., object] | None
        Custom function generating candidate points, used in place of the
        default sampler when supplied.
    sampling_options : Mapping[str, object] | None
        Keyword arguments forwarded to ``sampling_function``.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_stride: int = 1
    max_evaluations: int = 1000
    batch_size: int | None = None
    objective_threshold: float = -np.inf
    points: FloatArray | None = None
    sampling_function: Callable[..., object] | None = None
    sampling_options: Mapping[str, object] | None = None
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.history_stride, "history_stride", 1)
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if self.batch_size is not None:
            _validate_integer(self.batch_size, "batch_size", 1)
        if self.points is not None:
            points = np.asarray(self.points, dtype=np.float64)
            if points.ndim not in (1, 2) or points.size == 0 or not np.all(np.isfinite(points)):
                raise ValueError("points must be a nonempty finite vector or matrix.")
        if self.sampling_function is not None and not callable(self.sampling_function):
            raise TypeError("sampling_function must be callable when supplied.")
        if self.sampling_options is not None:
            if not isinstance(self.sampling_options, Mapping):
                raise TypeError("sampling_options must be a mapping when supplied.")
            if any(not isinstance(key, str) for key in self.sampling_options):
                raise TypeError("sampling_options keys must be strings.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class PatternSearchOptions(ImmutableArrayRecord):
    """Bounded coordinate pattern-search controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    max_evaluations : int
        Maximum number of objective evaluations.
    initial_mesh_size : float
        Starting step size of the coordinate poll mesh, relative to the
        bounded search-space extent.
    mesh_expansion : float
        Factor by which the mesh size grows after a successful poll.
    mesh_contraction : float
        Factor by which the mesh size shrinks after an unsuccessful poll.
    mesh_tolerance : float
        Mesh size below which the search is considered converged.
    objective_tolerance : float
        Absolute objective-change convergence tolerance.
    complete_poll : bool
        Whether every poll direction is evaluated before choosing the best,
        instead of stopping at the first improving direction.
    randomize_poll : bool
        Whether the order in which poll directions are tried is randomized
        each iteration.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    max_iterations: int = 100
    max_evaluations: int = 10_000
    initial_mesh_size: float = 0.1
    mesh_expansion: float = 2.0
    mesh_contraction: float = 0.5
    mesh_tolerance: float = 1e-6
    objective_tolerance: float = 0.0
    complete_poll: bool = False
    randomize_poll: bool = False
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
        if self.initial_mesh_size <= 0.0 or not np.isfinite(self.initial_mesh_size):
            raise ValueError("initial_mesh_size must be finite and positive.")
        if self.mesh_expansion <= 1.0 or not np.isfinite(self.mesh_expansion):
            raise ValueError("mesh_expansion must be finite and greater than one.")
        if not 0.0 < self.mesh_contraction < 1.0:
            raise ValueError("mesh_contraction must lie in (0, 1).")
        if self.mesh_tolerance <= 0.0 or not np.isfinite(self.mesh_tolerance):
            raise ValueError("mesh_tolerance must be finite and positive.")
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")
        if not isinstance(self.complete_poll, bool) or not isinstance(self.randomize_poll, bool):
            raise TypeError("complete_poll and randomize_poll must be booleans.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class ParetoSearchOptions(ImmutableArrayRecord):
    """Bounded nondominated population-search controls.

    Attributes
    ----------
    history_stride : int
        Retain first/latest and every stride-th iteration; defaults to the full trace.
    archive_size_limit : int | None
        Optional maximum representative nondominated archive size, selected
        by crowding distance. None retains every nondominated point.
    max_iterations : int
        Maximum number of algorithm iterations.
    population_size : int
        Number of candidate solutions maintained in the population.
    offspring_size : int | None
        Number of offspring generated per iteration, or ``None`` to match
        ``population_size``.
    crossover_rate : float
        Probability that a pair of parents produces offspring by crossover
        rather than being copied through unchanged.
    mutation_rate : float
        Per-coordinate probability of random mutation applied to offspring.
    mutation_scale : float
        Standard deviation (relative to the search-space extent) used when
        drawing mutation perturbations.
    max_stall_iterations : int
        Number of consecutive iterations without front improvement allowed
        before the search stops.
    front_tolerance : float
        Minimum improvement in the nondominated front considered significant
        for the stall count.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    stop_callback : ParetoStopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_stride: int = 1
    archive_size_limit: int | None = None
    max_iterations: int = 100
    population_size: int = 100
    offspring_size: int | None = None
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    mutation_scale: float = 0.1
    max_stall_iterations: int = 10
    front_tolerance: float = 1e-6
    generator: Generator | None = None
    stop_callback: ParetoStopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.archive_size_limit is not None:
            _validate_integer(self.archive_size_limit, "archive_size_limit", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.population_size, "population_size", 2)
        if self.offspring_size is not None:
            _validate_integer(self.offspring_size, "offspring_size", 1)
        _validate_integer(self.max_stall_iterations, "max_stall_iterations", 1)
        for name in ("crossover_rate", "mutation_rate"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1].")
        if self.mutation_scale < 0.0 or not np.isfinite(self.mutation_scale):
            raise ValueError("mutation_scale must be finite and nonnegative.")
        if self.front_tolerance < 0.0 or not np.isfinite(self.front_tolerance):
            raise ValueError("front_tolerance must be finite and nonnegative.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class SimplexOptions(ImmutableArrayRecord):
    """Dense two-phase simplex controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Pivot/feasibility tolerance used to detect optimality and degeneracy.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class ActiveSetOptions(ImmutableArrayRecord):
    """Active-set quadratic programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Feasibility tolerance used to detect optimality and constraint activity.
    lagrange_tolerance : float
        Tolerance below which a Lagrange multiplier is treated as nonnegative
        when checking KKT optimality.
    save_tableau : bool
        Whether the final simplex tableau is retained in the result.
    print_tableau : bool
        Whether the tableau is printed at each iteration for diagnostics.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10
    lagrange_tolerance: float = 1e-10
    save_tableau: bool = True
    print_tableau: bool = False

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if self.lagrange_tolerance < 0.0 or not np.isfinite(self.lagrange_tolerance):
            raise ValueError("lagrange_tolerance must be finite and nonnegative.")
        if not isinstance(self.save_tableau, bool) or not isinstance(self.print_tableau, bool):
            raise TypeError("save_tableau and print_tableau must be booleans.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class SlpOptions(ImmutableArrayRecord):
    """Sequential linear programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    move_limit : float
        Initial per-variable trust-region move limit, relative to the design
        variable's bounded range.
    move_limit_update : float
        Factor applied to shrink the move limit after a rejected step.
    minimum_move_limit : float
        Smallest move limit allowed before the search is considered stalled.
    max_feasibility_retries : int
        Number of times the move limit is shrunk to recover feasibility of
        the linearized subproblem before giving up on an iteration.
    line_search : bool
        Whether a golden-section line search is performed along each accepted
        step direction.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    line_search_options : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    linear_program_options : SimplexOptions
        Controls for the simplex solver used on each linearized subproblem.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    max_iterations: int = 100
    tolerance: float = 1e-6
    move_limit: float = 0.5
    move_limit_update: float = 0.9
    minimum_move_limit: float = 0.05
    max_feasibility_retries: int = 10
    line_search: bool = True
    normalize_direction: bool = False
    line_search_options: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    linear_program_options: SimplexOptions = field(default_factory=SimplexOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        _validate_integer(self.max_feasibility_retries, "max_feasibility_retries", 1)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.move_limit <= 0.0 or not np.isfinite(self.move_limit):
            raise ValueError("move_limit must be finite and positive.")
        if not 0.0 < self.move_limit_update <= 1.0:
            raise ValueError("move_limit_update must lie in (0, 1].")
        if self.minimum_move_limit <= 0.0 or not np.isfinite(self.minimum_move_limit):
            raise ValueError("minimum_move_limit must be finite and positive.")
        if self.minimum_move_limit > self.move_limit:
            raise ValueError("minimum_move_limit must not exceed move_limit.")
        if not isinstance(self.line_search, bool) or not isinstance(self.normalize_direction, bool):
            raise TypeError("line_search and normalize_direction must be booleans.")
        if not isinstance(self.line_search_options, GoldenSectionOptions):
            raise TypeError("line_search_options must be GoldenSectionOptions.")
        if not isinstance(self.linear_program_options, SimplexOptions):
            raise TypeError("linear_program_options must be SimplexOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class SqpOptions(ImmutableArrayRecord):
    """Sequential quadratic programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    use_lagrangian_quadratic_formulation : bool
        Whether the quadratic subproblem's Hessian approximates the
        Lagrangian (including constraint curvature) rather than the
        objective alone.
    use_bfgs : bool
        Whether the Hessian approximation is updated via BFGS between
        iterations instead of being recomputed from scratch.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    initial_inequality_multipliers : FloatArray | None
        Starting Lagrange multipliers for the inequality constraints, or
        ``None`` to initialize them at zero.
    initial_equality_multipliers : FloatArray | None
        Starting Lagrange multipliers for the equality constraints, or
        ``None`` to initialize them at zero.
    line_search_options : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    quadratic_program_options : ActiveSetOptions
        Controls for the active-set solver used on each quadratic subproblem.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    max_iterations: int = 100
    tolerance: float = 1e-6
    use_lagrangian_quadratic_formulation: bool = True
    use_bfgs: bool = False
    normalize_direction: bool = False
    initial_inequality_multipliers: FloatArray | None = None
    initial_equality_multipliers: FloatArray | None = None
    line_search_options: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    quadratic_program_options: ActiveSetOptions = field(default_factory=ActiveSetOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        for name in (
            "use_lagrangian_quadratic_formulation",
            "use_bfgs",
            "normalize_direction",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name in ("initial_inequality_multipliers", "initial_equality_multipliers"):
            value = getattr(self, name)
            if value is not None:
                array = np.asarray(value, dtype=np.float64)
                if array.ndim > 1 or not np.all(np.isfinite(array)):
                    raise ValueError(f"{name} must be a finite scalar or vector.")
        if not isinstance(self.line_search_options, GoldenSectionOptions):
            raise TypeError("line_search_options must be GoldenSectionOptions.")
        if not isinstance(self.quadratic_program_options, ActiveSetOptions):
            raise TypeError("quadratic_program_options must be ActiveSetOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class MmaOptions(ImmutableArrayRecord):
    """Method of Moving Asymptotes controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    initial_asymptote_fraction : float
        Initial distance of the moving asymptotes from the current design
        point, as a fraction of the variable's bounded range.
    asymptote_update : float
        Factor by which the asymptote distance shrinks (oscillating) or
        grows (monotone) between iterations.
    asymptote_relaxation_exponent : float
        Exponent controlling how aggressively the asymptote distance is
        relaxed based on the sign-change history of the design variables.
    move_limit_fraction : float
        Per-variable move limit relative to the current asymptote distance.
    subproblem_max_iterations : int
        Maximum number of iterations allowed when solving the convex,
        separable MMA subproblem at each outer iteration.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    max_iterations: int = 1000
    tolerance: float = 1e-6
    initial_asymptote_fraction: float = 1.0
    asymptote_update: float = 0.7
    asymptote_relaxation_exponent: float = 0.5
    move_limit_fraction: float = 0.1
    subproblem_max_iterations: int = 200
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        _validate_integer(self.subproblem_max_iterations, "subproblem_max_iterations", 1)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.initial_asymptote_fraction <= 0.0 or not np.isfinite(
            self.initial_asymptote_fraction
        ):
            raise ValueError("initial_asymptote_fraction must be finite and positive.")
        if not 0.0 < self.asymptote_update < 1.0:
            raise ValueError("asymptote_update must lie in (0, 1).")
        if self.asymptote_relaxation_exponent <= 0.0 or not np.isfinite(
            self.asymptote_relaxation_exponent
        ):
            raise ValueError("asymptote_relaxation_exponent must be finite and positive.")
        if not 0.0 < self.move_limit_fraction < 1.0:
            raise ValueError("move_limit_fraction must lie in (0, 1).")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class PenaltyOptions(ImmutableArrayRecord):
    """Outer penalty/barrier method controls.

    Attributes
    ----------
    initial_penalty_factor : float
        Starting weight applied to the constraint-violation penalty term.
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    update : Callable[[float, float, int], float] | None
        Custom function computing the next penalty factor from
        ``(initial_factor, current_factor, iteration)``, used in place
        of the default update rule when supplied.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    initial_penalty_factor: float = 1.0
    max_iterations: int = 100
    tolerance: float = 1e-6
    update: Callable[[float, float, int], float] | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.initial_penalty_factor <= 0.0 or not np.isfinite(self.initial_penalty_factor):
            raise ValueError("initial_penalty_factor must be finite and positive.")
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.update is not None and not callable(self.update):
            raise TypeError("update must be callable when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class BayesianOptions(ImmutableArrayRecord):
    """Compact Gaussian-process Bayesian optimization controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    initial_evaluations : int
        Number of design points sampled to initialize the Gaussian-process
        surrogate before the acquisition loop begins.
    trial_batch_size : int
        Number of candidate points drawn per iteration when maximizing the
        acquisition function.
    evaluate_from_batch : int
        Number of top-ranked candidates from each trial batch that are
        actually evaluated on the objective.
    initial_exploration : float
        Exploration weight in the acquisition function (e.g. upper-confidence
        bound), balancing predicted mean against predictive uncertainty.
    objective_threshold : float
        Objective value at or below which the search stops early.
    constraint_tolerance : float
        Maximum constraint violation considered feasible.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    kernel_length_scale : float
        Initial length scale of the Gaussian-process kernel.
    noise : float
        Observation noise variance added to the Gaussian-process kernel
        diagonal for numerical stability.
    use_surrogate_constraints : bool
        Whether constraints are also modeled by Gaussian-process surrogates
        and enforced probabilistically during acquisition, rather than
        evaluated directly.
    fit_hyperparameters : bool
        Whether the kernel length scale and noise are refit by maximizing
        the marginal likelihood after each batch of evaluations.
    length_scale_bounds : tuple[float, float]
        Lower and upper bounds enforced on the kernel length scale during
        hyperparameter fitting.
    noise_bounds : tuple[float, float]
        Lower and upper bounds enforced on the observation noise during
        hyperparameter fitting.
    hyperparameter_max_iterations : int
        Maximum number of optimizer iterations used when fitting kernel
        hyperparameters.
    acquisition_max_iterations : int
        Maximum number of optimizer iterations used when maximizing the
        acquisition function.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    max_iterations: int = 30
    initial_evaluations: int = 10
    trial_batch_size: int = 100
    evaluate_from_batch: int = 1
    initial_exploration: float = 0.2
    objective_threshold: float = -np.inf
    constraint_tolerance: float = 1e-6
    generator: Generator | None = None
    kernel_length_scale: float = 1.0
    noise: float = 1e-8
    use_surrogate_constraints: bool = False
    fit_hyperparameters: bool = False
    length_scale_bounds: tuple[float, float] = (1e-3, 1e3)
    noise_bounds: tuple[float, float] = (1e-12, 1.0)
    hyperparameter_max_iterations: int = 100
    acquisition_max_iterations: int = 100
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.initial_evaluations, "initial_evaluations", 1)
        _validate_integer(self.trial_batch_size, "trial_batch_size", 1)
        _validate_integer(self.evaluate_from_batch, "evaluate_from_batch", 1)
        _validate_integer(
            self.hyperparameter_max_iterations,
            "hyperparameter_max_iterations",
            1,
        )
        _validate_integer(
            self.acquisition_max_iterations,
            "acquisition_max_iterations",
            1,
        )
        if self.evaluate_from_batch > self.trial_batch_size:
            raise ValueError("evaluate_from_batch must not exceed trial_batch_size.")
        if self.initial_exploration < 0.0 or not np.isfinite(self.initial_exploration):
            raise ValueError("initial_exploration must be finite and nonnegative.")
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if self.constraint_tolerance < 0.0 or not np.isfinite(self.constraint_tolerance):
            raise ValueError("constraint_tolerance must be finite and nonnegative.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.kernel_length_scale <= 0.0 or not np.isfinite(self.kernel_length_scale):
            raise ValueError("kernel_length_scale must be finite and positive.")
        if self.noise < 0.0 or not np.isfinite(self.noise):
            raise ValueError("noise must be finite and nonnegative.")
        if (
            len(self.length_scale_bounds) != 2
            or not np.all(np.isfinite(self.length_scale_bounds))
            or not 0.0 < self.length_scale_bounds[0] <= self.length_scale_bounds[1]
        ):
            raise ValueError("length_scale_bounds must be positive and ordered.")
        if (
            len(self.noise_bounds) != 2
            or not np.all(np.isfinite(self.noise_bounds))
            or not 0.0 < self.noise_bounds[0] <= self.noise_bounds[1]
        ):
            raise ValueError("noise_bounds must be positive and ordered.")
        if not isinstance(self.use_surrogate_constraints, bool) or not isinstance(
            self.fit_hyperparameters, bool
        ):
            raise TypeError("use_surrogate_constraints and fit_hyperparameters must be booleans.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)
