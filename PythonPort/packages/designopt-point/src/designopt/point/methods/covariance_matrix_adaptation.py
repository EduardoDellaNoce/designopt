"""Search a finite box with covariance matrix adaptation evolution strategy (CMA-ES).

Accept one continuous initial design, finite bounds, and no general constraints. Return the best
evaluated design, actual row counts, and retained population/distribution records. Normalize free
coordinates to [0, 1] and remove fixed coordinates from the sampling distribution. Mirror each
proposed coordinate repeatedly at the box faces. Start a generation only when the entire population
fits the remaining evaluation budget. A batch that the problem ``evaluation_budget`` denies also
stops the run with MAX_EVALUATIONS instead of raising: a denied initial evaluation returns the
initial design with a NaN objective, and a denied generation keeps the best evaluated design.
Require both small normalized sampling scale and small objective spread for convergence. These
checks do not certify stationarity or a global optimum. Stationarity requires no first-order
objective decrease in a feasible direction.

Sample m + sigma*C**(1/2)*z from a Gaussian distribution and rank its observed objectives. Recombine
the best half with positive logarithmic weights. Cumulative step-size adaptation (CSA) uses whitened
mean steps to update sigma. A second evolution path supplies the rank-one covariance update. A
rank-mu update adds covariance information from selected repaired steps. Learning rates use the free
dimension and effective parent count. Floor covariance eigenvalues relative to the largest so
whitening remains defined. Mirroring changes the Gaussian distribution and classical CMA-ES
invariance near bounds. This variant has no active negative weights, automatic restarts, or elitist
parent selection. The reported best observation remains available even when later populations are
worse.

Whitening multiplies a step by the inverse covariance square root to remove its current directional
scaling. An evolution path is a weighted accumulation of successive mean steps. The rank-one update
uses one path outer product; the rank-mu update sums selected step outer products. Elitist parent
selection would keep earlier parents in the next selection pool.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: np.sum((points - 0.3)**2, axis=1),
...     initial_design=[0.8, 0.8], lower=[0.0, 0.0], upper=[1.0, 1.0])
>>> result = covariance_matrix_adaptation(problem,
...     options=CovarianceMatrixAdaptationOptions(rng=5))
>>> bool(result.objective_value < 1e-8)
True
>>> result.history[0].covariance.flags.writeable
False

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.options import _validate_rng
from designopt.point.problem import OptimizationProblem, _normalize_real_fields
from designopt.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class CovarianceMatrixAdaptationOptions(ImmutableArrayRecord):
    """Configure covariance matrix adaptation evolution strategy (CMA-ES) search and retention.

    Default to 300 generations, 100000 objective rows, and initial_step_size=0.2 in normalized
    coordinates. population_size=None uses 4 + floor(3*log(d)) for d free variables; explicit sizes
    require at least four. point_tolerance=1e-7 bounds sigma times the largest covariance standard
    deviation. objective_tolerance=1e-10 bounds offspring objective spread; require both checks for
    convergence. max_evaluations includes the initial design, and each generation must fit
    completely in the remaining budget. history_stride retains the first, latest, and stride-aligned
    generations. history_limit (None or positive) keeps only the most recent retained generations.
    stop_callback still receives every completed generation. rng is the random generator of the
    normal draws: a NumPy Generator, a nonnegative integer seed, or None for fresh operating-system
    entropy. The solver converts it with ``numpy.random.default_rng`` and records the state before
    the first draw in ``initial_rng_state`` of the result. evaluation configures objective
    scalarization. These sampling-spread checks measure a contracted search distribution rather than
    checking whether any feasible first-order objective decrease remains.
    """

    max_iterations: int = 300
    max_evaluations: int = 100_000
    population_size: int | None = None
    initial_step_size: float = 0.2
    point_tolerance: float = 1e-7
    objective_tolerance: float = 1e-10
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate sampling controls and freeze the configuration before objective work.

        Require a positive initial scale and nonnegative spread tolerances.
        Validate row and generation budgets, callbacks, and the random generator control.
        These controls keep the sampling distribution and stopping comparisons defined.

        Raises
        ------
        TypeError, ValueError
            A sampling control has an unsupported type or value.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.population_size is not None:
            validate_integer(self.population_size, "population_size", minimum=4)
        if not np.isfinite(self.initial_step_size) or self.initial_step_size <= 0.0:
            raise ValueError("initial_step_size must be finite and positive.")
        for name in ("point_tolerance", "objective_tolerance"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CovarianceMatrixAdaptationIteration(PopulationIteration):
    """Record one repaired population and the sampling distribution before and after its update.

    population contains evaluated physical designs, and point is the best observation over the
    complete run. starting_mean and mean use physical coordinates. Covariance matrices, evolution
    paths, and step sizes use normalized coordinates selected by free_indices. starting_covariance
    and starting_step_size generated this population; covariance and step_size define the next
    distribution. selected_indices and positive recombination_weights describe the update inputs.
    The distribution mean need not be an evaluated design.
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
    """Minimize over a finite box with covariance matrix adaptation evolution strategy (CMA-ES).

    Use positive parent weights and repeatedly mirrored Gaussian offspring. Exclude fixed
    coordinates and require no general constraints. Return the best evaluated design and read-only
    distribution/population records. The initial population contains only the evaluated initial
    mean. The final population is the last offspring batch or that initial row when no generation
    ran. Covariance and step-size adaptation model promising search directions from selected
    population displacements.

    Covariance describes directional spread and correlation in the sampled designs.
    Evolution paths accumulate successive mean changes to guide covariance and step-size updates.
    Mirroring reflects an outside coordinate back through a box face.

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
        counts, and read-only distribution/population history. The initial
        population is the single evaluated initial mean; the final population
        is the last evaluated offspring batch, or that same initial mean when
        no generation was evaluated. When the problem ``evaluation_budget``
        denies the initial evaluation, the result holds the initial design,
        NaN objective values, and MAX_EVALUATIONS. A denied generation returns
        the best evaluated design with MAX_EVALUATIONS; the final population
        stays the last evaluated batch.
    """
    options = CovarianceMatrixAdaptationOptions() if options is None else options
    problem.require_continuous("covariance_matrix_adaptation")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("covariance_matrix_adaptation requires exactly one initial design.")
    if problem.has_constraints:
        raise ValueError("covariance_matrix_adaptation does not support constraints.")
    lower, width = problem.bounds.lower, problem.bounds.width
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(width)):
        raise ValueError("covariance_matrix_adaptation requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    dimension = len(free)
    initial_point = problem.initial_design[0].copy()
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    try:
        initial_values = evaluator.values(initial_point)
    except EvaluationBudgetExceededError as error:
        # The problem budget denied the initial mean, so no design has a value.
        unavailable = np.array([np.nan])
        return PopulationOptimizationResult(
            problem=problem,
            point=initial_point,
            objective_value=float("nan"),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=f"Evaluation budget denied the initial {error.channel} batch.",
            n_iterations=0,
            counts=EvaluationCounts(objective=evaluator.objective_evaluations),
            initial_point=initial_point,
            initial_objective_value=float("nan"),
            initial_population=initial_point.reshape(1, -1),
            initial_population_objectives=unavailable,
            final_population=initial_point.reshape(1, -1),
            final_population_objectives=unavailable,
            initial_rng_state=initial_rng_state,
        )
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
            offspring = np.tile(initial_point, (population_size, 1))
            offspring[:, free] = lower[free] + normalized_population * width[free]
            try:
                offspring_values = evaluator.values(offspring)
            except EvaluationBudgetExceededError as error:
                # Keep the last evaluated population; the denied generation has no values.
                status = OptimizationStatus.MAX_EVALUATIONS
                message = f"Evaluation budget denied a {error.channel} batch."
                break
            population, values = offspring, offspring_values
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
            _retain_history(history, options.history_stride, options.history_limit)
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
        initial_rng_state=initial_rng_state,
    )
