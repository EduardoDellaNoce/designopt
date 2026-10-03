"""Positive-weight CMA-ES with cumulative step-size adaptation and box mirroring.

Sample a Gaussian population m + sigma*C**(1/2)*z, rank the objective values,
and recombine the best half with logarithmic positive weights. Cumulated
whitened mean steps control sigma (CSA); a second evolution path supplies the
rank-one covariance update, combined with a rank-mu update from selected steps.
The learning rates are the usual dimension/effective-parent-size defaults.
This implements the positive-weight variant, without active negative weights,
restarts, or elitist parent selection. The result retains the best observation.

Work in normalized free coordinates [0, 1], removing fixed coordinates. Mirror
offspring repeatedly at box faces and use their repaired displacements for all
updates. This is a bounded educational variant: repair changes the Gaussian
sampling distribution and classical CMA-ES invariance near faces. Covariance
eigenvalues are floored relative to the largest to keep whitening well-defined.
Convergence requires small normalized sampling scale and objective spread;
it does not certify stationarity. Nonlinear constraints are unsupported.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: np.sum((points - 0.3)**2, axis=1),
...     initial_design=[0.8, 0.8], lower=[0.0, 0.0], upper=[1.0, 1.0])
>>> result = covariance_matrix_adaptation(problem,
...     options=CovarianceMatrixAdaptationOptions(generator=np.random.default_rng(5)))
>>> bool(result.objective_value < 1e-8)
True
>>> result.history[0].covariance.flags.writeable
False

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator, default_rng

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    FloatArray,
    IntArray,
    OptimizationProblem,
    _normalize_real_fields,
)
from designopt.point.results import (
    EvaluationCounts,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class CovarianceMatrixAdaptationOptions(ImmutableArrayRecord):
    """CMA-ES population, termination, randomness, and trace controls.

    ``population_size=None`` uses 4 + floor(3*log(d)) for d free coordinates;
    an explicit population size must be at least four. ``initial_step_size``
    is sigma in normalized bound-width coordinates. ``point_tolerance``
    bounds sigma times the largest covariance standard deviation, while
    ``objective_tolerance`` bounds offspring objective spread; convergence
    requires both. ``max_evaluations`` includes the initial design; a generation
    is only started when its entire population fits in the remaining budget.
    ``history_stride`` keeps first, latest, and stride-aligned generations.
    ``stop_callback`` observes every completed generation. ``generator`` accepts
    a NumPy Generator, and ``evaluation`` configures objective scalarization.
    """

    max_iterations: int = 300
    max_evaluations: int = 100_000
    population_size: int | None = None
    initial_step_size: float = 0.2
    point_tolerance: float = 1e-7
    objective_tolerance: float = 1e-10
    history_stride: int = 1
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        """Validate controls before sampling or evaluating the objective."""
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.population_size is not None:
            _validate_integer(self.population_size, "population_size", 4)
        if not np.isfinite(self.initial_step_size) or self.initial_step_size <= 0.0:
            raise ValueError("initial_step_size must be finite and positive.")
        for name in ("point_tolerance", "objective_tolerance"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CovarianceMatrixAdaptationIteration(PopulationIteration):
    """Offspring and before/after sampling distributions for one generation.

    ``population`` contains evaluated, repaired physical designs, and the base
    ``point`` is the best design observed over the whole run. ``mean`` and
    ``starting_mean`` are physical designs; covariance matrices, evolution paths,
    and step sizes use normalized free coordinates selected by ``free_indices``.
    ``starting_covariance``/``starting_step_size`` generated this population;
    ``covariance``/``step_size`` describe the next distribution. ``selected_indices``
    and positive ``recombination_weights`` explain mean and covariance updates.
    The mean is a distribution parameter and need not have been evaluated.
    """

    free_indices: IntArray
    starting_mean: FloatArray
    mean: FloatArray
    starting_covariance: FloatArray
    covariance: FloatArray
    starting_step_size: float
    step_size: float
    covariance_path: FloatArray
    step_size_path: FloatArray
    selected_indices: IntArray
    recombination_weights: FloatArray


@account_evaluations
def covariance_matrix_adaptation(
    problem: OptimizationProblem,
    *,
    options: CovarianceMatrixAdaptationOptions | None = None,
) -> PopulationOptimizationResult:
    """Minimize an objective with positive-weight, mirrored-box CMA-ES.

    Parameters
    ----------
    problem : OptimizationProblem
        One initial mean in a finite continuous box, without constraints.
    options : CovarianceMatrixAdaptationOptions | None
        Population, step-size, evaluation, and history controls.

    Returns
    -------
    PopulationOptimizationResult
        Best evaluated design (including the initial mean), actual evaluation
        counts, and immutable distribution/population history. The initial
        population is the single evaluated initial mean; the final population
        is the last evaluated offspring batch, or that same initial mean when
        no generation was evaluated.
    """
    options = CovarianceMatrixAdaptationOptions() if options is None else options
    problem.require_continuous("covariance_matrix_adaptation")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("covariance_matrix_adaptation requires exactly one initial design.")
    if problem.constraints is not None:
        raise ValueError("covariance_matrix_adaptation does not support nonlinear constraints.")
    lower, width = problem.bounds.lower, problem.bounds.width
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(width)):
        raise ValueError("covariance_matrix_adaptation requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    dimension = len(free)
    initial_point = problem.initial_design[0].copy()
    generator = default_rng() if options.generator is None else options.generator
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    initial_values, _ = evaluator.evaluate(initial_point)
    initial_value = float(initial_values[0])
    best_point, best_value = initial_point.copy(), initial_value
    initial_population = initial_point.reshape(1, -1)
    population, values = initial_population.copy(), initial_values.copy()
    history: list[CovarianceMatrixAdaptationIteration] = []
    status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum generations reached."
    completed = 0
    if dimension == 0:
        status, message = OptimizationStatus.CONVERGED, "All coordinates are fixed."
    else:
        population_size = options.population_size or 4 + int(3 * np.log(dimension))
        parent_count = population_size // 2
        weights = np.log(parent_count + 0.5) - np.log(np.arange(1, parent_count + 1))
        weights /= np.sum(weights)
        effective_parents = 1.0 / np.sum(weights**2)
        covariance_cumulation = (4 + effective_parents / dimension) / (
            dimension + 4 + 2 * effective_parents / dimension
        )
        step_cumulation = (effective_parents + 2) / (dimension + effective_parents + 5)
        rank_one_rate = 2 / ((dimension + 1.3) ** 2 + effective_parents)
        rank_mu_rate = min(
            1 - rank_one_rate,
            2
            * (effective_parents - 2 + 1 / effective_parents)
            / ((dimension + 2) ** 2 + effective_parents),
        )
        damping = (
            1
            + step_cumulation
            + 2 * max(0.0, np.sqrt((effective_parents - 1) / (dimension + 1)) - 1)
        )
        expected_norm = np.sqrt(dimension) * (1 - 1 / (4 * dimension) + 1 / (21 * dimension**2))
        mean = (initial_point[free] - lower[free]) / width[free]
        covariance = np.eye(dimension)
        covariance_path = np.zeros(dimension)
        step_path = np.zeros(dimension)
        step_size = options.initial_step_size
        for iteration in range(1, options.max_iterations + 1):
            if evaluator.objective_evaluations + population_size > options.max_evaluations:
                status, message = (
                    OptimizationStatus.MAX_EVALUATIONS,
                    "Full generation budget reached.",
                )
                break
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
            inverse_root = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
            starting_mean = initial_point.copy()
            starting_mean[free] = lower[free] + mean * width[free]
            starting_covariance = covariance.copy()
            starting_step_size = step_size
            normal_draws = generator.standard_normal((population_size, dimension))
            normalized_population = mean + step_size * (normal_draws @ root.T)
            if not np.all(np.isfinite(normalized_population)):
                status, message = OptimizationStatus.NUMERICAL_ERROR, "Sampling scale overflowed."
                break
            normalized_population = 1 - np.abs(np.remainder(normalized_population, 2.0) - 1)
            population = np.tile(initial_point, (population_size, 1))
            population[:, free] = lower[free] + normalized_population * width[free]
            values, _ = evaluator.evaluate(population)
            ordering = np.argsort(values, kind="stable")
            if values[ordering[0]] < best_value:
                best_point, best_value = population[ordering[0]].copy(), float(values[ordering[0]])
            selected = ordering[:parent_count]
            selected_steps = (normalized_population[selected] - mean) / step_size
            mean_step = np.sum(weights[:, None] * selected_steps, axis=0)
            mean = np.sum(weights[:, None] * normalized_population[selected], axis=0)
            step_path = (1 - step_cumulation) * step_path + np.sqrt(
                step_cumulation * (2 - step_cumulation) * effective_parents
            ) * (inverse_root @ mean_step)
            corrected_path_norm = np.linalg.norm(step_path) / np.sqrt(
                1 - (1 - step_cumulation) ** (2 * iteration)
            )
            use_covariance_path = corrected_path_norm / expected_norm < 1.4 + 2 / (dimension + 1)
            covariance_path = (1 - covariance_cumulation) * covariance_path
            if use_covariance_path:
                covariance_path += (
                    np.sqrt(covariance_cumulation * (2 - covariance_cumulation) * effective_parents)
                    * mean_step
                )
            rank_mu = np.zeros((dimension, dimension))
            for weight, selected_step in zip(weights, selected_steps, strict=True):
                rank_mu += weight * np.outer(selected_step, selected_step)
            old_covariance_weight = 1 - rank_one_rate - rank_mu_rate
            if not use_covariance_path:
                old_covariance_weight += (
                    rank_one_rate * covariance_cumulation * (2 - covariance_cumulation)
                )
            covariance = (
                old_covariance_weight * covariance
                + rank_one_rate * np.outer(covariance_path, covariance_path)
                + rank_mu_rate * rank_mu
            )
            eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
            eigenvalues = np.maximum(eigenvalues, max(float(eigenvalues[-1]), 1e-300) * 1e-14)
            covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
            exponent = step_cumulation / damping * (np.linalg.norm(step_path) / expected_norm - 1)
            step_size *= float(np.exp(np.clip(exponent, -50.0, 50.0)))
            physical_mean = initial_point.copy()
            physical_mean[free] = lower[free] + mean * width[free]
            history.append(
                CovarianceMatrixAdaptationIteration(
                    iteration=iteration,
                    point=best_point,
                    objective_value=best_value,
                    population=population,
                    population_objectives=values,
                    free_indices=free,
                    starting_mean=starting_mean,
                    mean=physical_mean,
                    starting_covariance=starting_covariance,
                    covariance=covariance,
                    starting_step_size=starting_step_size,
                    step_size=step_size,
                    covariance_path=covariance_path,
                    step_size_path=step_path,
                    selected_indices=selected,
                    recombination_weights=weights,
                )
            )
            _retain_history(history, options.history_stride)
            completed = iteration
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            sampling_scale = step_size * np.sqrt(eigenvalues[-1])
            if (
                sampling_scale <= options.point_tolerance
                and np.ptp(values) <= options.objective_tolerance
            ):
                status, message = (
                    OptimizationStatus.CONVERGED,
                    "Sampling spread is within tolerance.",
                )
                break
            if not np.isfinite(step_size) or step_size <= np.finfo(float).tiny:
                status, message = (
                    OptimizationStatus.NUMERICAL_ERROR,
                    "Step size lost numerical range.",
                )
                break
    return PopulationOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(objective=evaluator.objective_evaluations),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        initial_population=initial_population,
        initial_population_objectives=initial_values,
        final_population=population,
        final_population_objectives=values,
    )
