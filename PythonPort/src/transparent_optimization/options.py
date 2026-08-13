"""Typed optimizer option dataclasses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator

from transparent_optimization.evaluation import EvaluationOptions
from transparent_optimization.line_search import GoldenSectionOptions
from transparent_optimization.problem import FloatArray
from transparent_optimization.results import StopCallback


@dataclass(frozen=True, slots=True)
class LocalOptions:
    """Shared controls for local derivative-based methods."""

    max_iterations: int = 100
    objective_tolerance: float = 1e-6
    gradient_step: float = np.sqrt(np.finfo(np.float64).eps)
    normalize_direction: bool = False
    line_search: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be nonnegative.")
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")


@dataclass(frozen=True, slots=True)
class ModifiedNewtonOptions(LocalOptions):
    """Modified-Newton controls."""

    check_positive_definite: bool = True
    gradient_fallback: bool = True


@dataclass(frozen=True, slots=True)
class PopulationOptions:
    """Shared controls for population methods."""

    max_iterations: int = 100
    population_size: int = 40
    population_tolerance: float = 1e-5
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be nonnegative.")
        if self.population_size < 1:
            raise ValueError("population_size must be positive.")
        if self.population_tolerance < 0.0 or not np.isfinite(self.population_tolerance):
            raise ValueError("population_tolerance must be finite and nonnegative.")


@dataclass(frozen=True, slots=True)
class GeneticAlgorithmOptions(PopulationOptions):
    """Genetic algorithm controls."""

    crossover_rate: float = 1.0
    mutation_rate: float = 0.5
    maximum_population_age: int = 10

    def __post_init__(self) -> None:
        PopulationOptions.__post_init__(self)
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must lie in [0, 1].")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must lie in [0, 1].")
        if self.maximum_population_age < 0:
            raise ValueError("maximum_population_age must be nonnegative.")


@dataclass(frozen=True, slots=True)
class DifferentialEvolutionOptions(PopulationOptions):
    """Differential evolution controls."""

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
    """Particle swarm controls."""

    population_size: int = 10
    inertia: float = 0.5
    cognitive: float = 0.5
    social: float = 0.5
    normalize_coefficients: bool = False
    velocity_bounds: FloatArray | float = 0.3
    randomize_coefficients: bool = False


@dataclass(frozen=True, slots=True)
class SamplingOptions:
    """Brute-force/random sampling controls."""

    max_evaluations: int = 1000
    batch_size: int | None = None
    objective_threshold: float = -np.inf
    points: FloatArray | None = None
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        if self.max_evaluations < 1:
            raise ValueError("max_evaluations must be positive.")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive when supplied.")


@dataclass(frozen=True, slots=True)
class SimplexOptions:
    """Dense two-phase simplex controls."""

    max_iterations: int = 100
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")


@dataclass(frozen=True, slots=True)
class ActiveSetOptions:
    """Active-set quadratic programming controls."""

    max_iterations: int = 100
    tolerance: float = 1e-10
    lagrange_tolerance: float = 1e-10


@dataclass(frozen=True, slots=True)
class SlpOptions:
    """Sequential linear programming controls."""

    max_iterations: int = 100
    tolerance: float = 1e-6
    move_limit: float = 0.5
    move_limit_update: float = 0.9
    minimum_move_limit: float = 0.05
    max_feasibility_retries: int = 10
    line_search: bool = True
    normalize_direction: bool = False
    stop_callback: StopCallback | None = None


@dataclass(frozen=True, slots=True)
class SqpOptions:
    """Sequential quadratic programming controls."""

    max_iterations: int = 100
    tolerance: float = 1e-6
    use_bfgs: bool = False
    normalize_direction: bool = False
    stop_callback: StopCallback | None = None


@dataclass(frozen=True, slots=True)
class MmaOptions:
    """Method of Moving Asymptotes controls."""

    max_iterations: int = 1000
    tolerance: float = 1e-6
    initial_asymptote_fraction: float = 1.0
    asymptote_update: float = 0.7
    asymptote_relaxation_exponent: float = 0.5
    move_limit_fraction: float = 0.1
    stop_callback: StopCallback | None = None


@dataclass(frozen=True, slots=True)
class PenaltyOptions:
    """Outer penalty/barrier method controls."""

    initial_penalty_factor: float = 1.0
    max_iterations: int = 100
    tolerance: float = 1e-6
    update: Callable[[float, float, int], float] | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        if self.initial_penalty_factor <= 0.0 or not np.isfinite(self.initial_penalty_factor):
            raise ValueError("initial_penalty_factor must be finite and positive.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")


@dataclass(frozen=True, slots=True)
class BayesianOptions:
    """Compact Gaussian-process Bayesian optimization controls."""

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
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be nonnegative.")
        if self.initial_evaluations < 1 or self.trial_batch_size < 1:
            raise ValueError("sample counts must be positive.")
        if not 1 <= self.evaluate_from_batch <= self.trial_batch_size:
            raise ValueError("evaluate_from_batch must not exceed trial_batch_size.")
        if self.kernel_length_scale <= 0.0 or not np.isfinite(self.kernel_length_scale):
            raise ValueError("kernel_length_scale must be finite and positive.")
        if self.noise < 0.0 or not np.isfinite(self.noise):
            raise ValueError("noise must be finite and nonnegative.")
        if (
            len(self.length_scale_bounds) != 2
            or not 0.0 < self.length_scale_bounds[0] <= self.length_scale_bounds[1]
        ):
            raise ValueError("length_scale_bounds must be positive and ordered.")
        if len(self.noise_bounds) != 2 or not 0.0 < self.noise_bounds[0] <= self.noise_bounds[1]:
            raise ValueError("noise_bounds must be positive and ordered.")
        if self.hyperparameter_max_iterations < 1:
            raise ValueError("hyperparameter_max_iterations must be positive.")
