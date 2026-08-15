"""Typed optimizer option dataclasses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
from designopt.point.evaluation import EvaluationOptions
from designopt.point.line_search import GoldenSectionOptions
from designopt.point.problem import FloatArray
from designopt.point.results import ParetoStopCallback, StopCallback
from numpy.random import Generator


def _validate_integer(value: object, name: str, minimum: int) -> None:
    """Validate one non-boolean integer control."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        qualifier = "nonnegative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}.")


@dataclass(frozen=True, slots=True)
class LocalOptions:
    """Shared controls for local derivative-based methods.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    objective_tolerance : float
        Absolute objective-change convergence tolerance.
    gradient_step : float
        Configured gradient step.
    normalize_direction : bool
        Configured normalize direction.
    line_search : GoldenSectionOptions
        Configured line search.
    evaluation : EvaluationOptions
        Configured evaluation.
    stop_callback : StopCallback | None
        Configured stop callback.
    """

    max_iterations: int = 100
    objective_tolerance: float = 1e-6
    gradient_step: float = np.sqrt(np.finfo(np.float64).eps)
    normalize_direction: bool = False
    line_search: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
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


@dataclass(frozen=True, slots=True)
class ModifiedNewtonOptions(LocalOptions):
    """Modified-Newton controls.

    Attributes
    ----------
    check_positive_definite : bool
        Configured check positive definite.
    gradient_fallback : bool
        Configured gradient fallback.
    """

    check_positive_definite: bool = True
    gradient_fallback: bool = True

    def __post_init__(self) -> None:
        LocalOptions.__post_init__(self)
        if not isinstance(self.check_positive_definite, bool):
            raise TypeError("check_positive_definite must be a boolean.")
        if not isinstance(self.gradient_fallback, bool):
            raise TypeError("gradient_fallback must be a boolean.")


@dataclass(frozen=True, slots=True)
class PopulationOptions:
    """Shared controls for population methods.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    population_size : int
        Configured population size.
    population_tolerance : float
        Configured population tolerance.
    evaluation : EvaluationOptions
        Configured evaluation.
    generator : Generator | None
        Random seed or generator controlling stochastic operations.
    stop_callback : StopCallback | None
        Configured stop callback.
    """

    max_iterations: int = 100
    population_size: int = 40
    population_tolerance: float = 1e-5
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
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


@dataclass(frozen=True, slots=True)
class GeneticAlgorithmOptions(PopulationOptions):
    """Genetic algorithm controls.

    Attributes
    ----------
    crossover_rate : float
        Configured crossover rate.
    mutation_rate : float
        Configured mutation rate.
    maximum_population_age : int
        Configured maximum population age.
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


@dataclass(frozen=True, slots=True)
class DifferentialEvolutionOptions(PopulationOptions):
    """Differential evolution controls.

    Attributes
    ----------
    mutation_factor : float
        Configured mutation factor.
    crossover_probability : float
        Configured crossover probability.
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


@dataclass(frozen=True, slots=True)
class ParticleSwarmOptions(PopulationOptions):
    """Particle swarm controls.

    Attributes
    ----------
    population_size : int
        Configured population size.
    inertia : float
        Configured inertia.
    cognitive : float
        Configured cognitive.
    social : float
        Configured social.
    normalize_coefficients : bool
        Configured normalize coefficients.
    velocity_bounds : FloatArray | float
        Configured velocity bounds.
    randomize_coefficients : bool
        Configured randomize coefficients.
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


@dataclass(frozen=True, slots=True)
class SamplingOptions:
    """Brute-force/random sampling controls.

    Attributes
    ----------
    max_evaluations : int
        Maximum number of objective evaluations.
    batch_size : int | None
        Configured batch size.
    objective_threshold : float
        Configured objective threshold.
    points : FloatArray | None
        Sample-major design points.
    sampling_function : Callable[..., object] | None
        Configured sampling function.
    sampling_options : Mapping[str, object] | None
        Configured sampling options.
    generator : Generator | None
        Random seed or generator controlling stochastic operations.
    stop_callback : StopCallback | None
        Configured stop callback.
    """

    max_evaluations: int = 1000
    batch_size: int | None = None
    objective_threshold: float = -np.inf
    points: FloatArray | None = None
    sampling_function: Callable[..., object] | None = None
    sampling_options: Mapping[str, object] | None = None
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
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


@dataclass(frozen=True, slots=True)
class PatternSearchOptions:
    """Bounded coordinate pattern-search controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    max_evaluations : int
        Maximum number of objective evaluations.
    initial_mesh_size : float
        Configured initial mesh size.
    mesh_expansion : float
        Configured mesh expansion.
    mesh_contraction : float
        Configured mesh contraction.
    mesh_tolerance : float
        Configured mesh tolerance.
    objective_tolerance : float
        Absolute objective-change convergence tolerance.
    complete_poll : bool
        Configured complete poll.
    randomize_poll : bool
        Configured randomize poll.
    generator : Generator | None
        Random seed or generator controlling stochastic operations.
    stop_callback : StopCallback | None
        Configured stop callback.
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


@dataclass(frozen=True, slots=True)
class ParetoSearchOptions:
    """Bounded nondominated population-search controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    population_size : int
        Configured population size.
    offspring_size : int | None
        Configured offspring size.
    crossover_rate : float
        Configured crossover rate.
    mutation_rate : float
        Configured mutation rate.
    mutation_scale : float
        Configured mutation scale.
    max_stall_iterations : int
        Configured max stall iterations.
    front_tolerance : float
        Configured front tolerance.
    generator : Generator | None
        Random seed or generator controlling stochastic operations.
    stop_callback : ParetoStopCallback | None
        Configured stop callback.
    """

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


@dataclass(frozen=True, slots=True)
class SimplexOptions:
    """Dense two-phase simplex controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Configured tolerance.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")


@dataclass(frozen=True, slots=True)
class ActiveSetOptions:
    """Active-set quadratic programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Configured tolerance.
    lagrange_tolerance : float
        Configured lagrange tolerance.
    save_tableau : bool
        Configured save tableau.
    print_tableau : bool
        Configured print tableau.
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


@dataclass(frozen=True, slots=True)
class SlpOptions:
    """Sequential linear programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Configured tolerance.
    move_limit : float
        Configured move limit.
    move_limit_update : float
        Configured move limit update.
    minimum_move_limit : float
        Configured minimum move limit.
    max_feasibility_retries : int
        Configured max feasibility retries.
    line_search : bool
        Configured line search.
    normalize_direction : bool
        Configured normalize direction.
    line_search_options : GoldenSectionOptions
        Configured line search options.
    linear_program_options : SimplexOptions
        Configured linear program options.
    stop_callback : StopCallback | None
        Configured stop callback.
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


@dataclass(frozen=True, slots=True)
class SqpOptions:
    """Sequential quadratic programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Configured tolerance.
    use_lagrangian_quadratic_formulation : bool
        Configured use lagrangian quadratic formulation.
    use_bfgs : bool
        Configured use bfgs.
    normalize_direction : bool
        Configured normalize direction.
    initial_inequality_multipliers : FloatArray | None
        Configured initial inequality multipliers.
    initial_equality_multipliers : FloatArray | None
        Configured initial equality multipliers.
    line_search_options : GoldenSectionOptions
        Configured line search options.
    quadratic_program_options : ActiveSetOptions
        Configured quadratic program options.
    stop_callback : StopCallback | None
        Configured stop callback.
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


@dataclass(frozen=True, slots=True)
class MmaOptions:
    """Method of Moving Asymptotes controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Configured tolerance.
    initial_asymptote_fraction : float
        Configured initial asymptote fraction.
    asymptote_update : float
        Configured asymptote update.
    asymptote_relaxation_exponent : float
        Configured asymptote relaxation exponent.
    move_limit_fraction : float
        Configured move limit fraction.
    subproblem_max_iterations : int
        Configured subproblem max iterations.
    stop_callback : StopCallback | None
        Configured stop callback.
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


@dataclass(frozen=True, slots=True)
class PenaltyOptions:
    """Outer penalty/barrier method controls.

    Attributes
    ----------
    initial_penalty_factor : float
        Configured initial penalty factor.
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Configured tolerance.
    update : Callable[[float, float, int], float] | None
        Configured update.
    stop_callback : StopCallback | None
        Configured stop callback.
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


@dataclass(frozen=True, slots=True)
class BayesianOptions:
    """Compact Gaussian-process Bayesian optimization controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    initial_evaluations : int
        Configured initial evaluations.
    trial_batch_size : int
        Configured trial batch size.
    evaluate_from_batch : int
        Configured evaluate from batch.
    initial_exploration : float
        Configured initial exploration.
    objective_threshold : float
        Configured objective threshold.
    constraint_tolerance : float
        Maximum constraint violation considered feasible.
    generator : Generator | None
        Random seed or generator controlling stochastic operations.
    kernel_length_scale : float
        Configured kernel length scale.
    noise : float
        Configured noise.
    use_surrogate_constraints : bool
        Configured use surrogate constraints.
    fit_hyperparameters : bool
        Configured fit hyperparameters.
    length_scale_bounds : tuple[float, float]
        Configured length scale bounds.
    noise_bounds : tuple[float, float]
        Configured noise bounds.
    hyperparameter_max_iterations : int
        Configured hyperparameter max iterations.
    acquisition_max_iterations : int
        Configured acquisition max iterations.
    stop_callback : StopCallback | None
        Configured stop callback.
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
