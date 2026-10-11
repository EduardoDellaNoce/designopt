"""Minimize a bounded scalar objective with particle motion and remembered best designs.

The solver fills the initial population, moves every particle, and evaluates the resulting designs.
It updates personal bests only after strict scalar improvements.
It returns the best remembered design, initial and final populations, status, counts, and retained
generations.
The default convergence test measures the current population objective range.

Update each velocity as v = w*v + a*(pbest-x) + b*(gbest-x).
The inertia term preserves motion. The cognitive and social terms pull toward personal and global
best designs.
By default, a and b are fixed weights.
Optional randomization draws signed weights uniformly from [-cognitive, cognitive] and [-social,
social] for each particle.
Each weight is shared across that particle's coordinates. Coefficient normalization is optional.
The solver clips velocity components, shortens each ray to remain inside the box, and projects the
design domain.
The recorded velocity is the actual displacement after projection.

Each retained ParticleSwarmIteration stores the moved population, displacement, and updated personal
bests.
It also stores the remembered designs used to calculate movement.
The global best comes from personal memories and can lie outside the current population.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[[0.0], [0.5], [1.5], [2.0]], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import particle_swarm, ParticleSwarmOptions
>>> result = particle_swarm(problem, options=ParticleSwarmOptions(
...     population_size=4, max_iterations=3, generator=np.random.default_rng(7),
... ))
>>> bool(result.objective_value <= 0.25 + 1e-12)
True
>>> first_generation = result.history[0]
>>> bool(np.all(problem.bounds.contains(first_generation.population)))
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._population import (
    PopulationConvergence,
    PopulationSampler,
    _generator,
    _initialize_population,
    _population_has_converged,
    _population_result,
)
from designopt.point.options import PopulationOptions
from designopt.point.problem import (
    BoolArray,
    FloatArray,
    OptimizationProblem,
    _as_real_array,
    _normalize_real_fields,
)
from designopt.point.results import (
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ParticleSwarmOptions(PopulationOptions):
    """Particle swarm controls.

    These controls set the population size, velocity limits, and weights for inertia, personal
    memory, and global memory. Positive cognitive and social weights pull toward remembered designs.
    Optional signed randomization can reverse these contributions for a particle.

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
        """Validate swarm weights and velocity limits, then freeze their arrays.

        Accept symmetric scalar/vector magnitudes or ordered two-row velocity limits.
        These limits bound coordinate movement before the solver shortens each feasible ray.
        The solver checks velocity width against the problem dimension.

        Raises
        ------
        TypeError, ValueError
            A swarm control has an unsupported type, shape, or value.
        """
        _normalize_real_fields(self)
        PopulationOptions.__post_init__(self)
        for name, value in (
            ("inertia", self.inertia),
            ("cognitive", self.cognitive),
            ("social", self.social),
        ):
            if value < 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and nonnegative.")
        velocity = _as_real_array(self.velocity_bounds, name="velocity_bounds")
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParticleSwarmIteration(PopulationIteration):
    """Particle-swarm velocity and personal-best trace.

    The record describes movement from starting_population to population. Starting memories explain
    the cognitive and social terms. Updated memories retain earlier designs when the new scalar
    value does not strictly improve them.

    Attributes
    ----------
    starting_personal_best_positions : FloatArray
        Personal best positions used when computing this movement.
    starting_global_best_position : FloatArray
        Global best position used when computing this movement.
    velocities : FloatArray
        Actual displacement from the preceding population after clipping and projection.
    personal_best : FloatArray
        Best design remembered by each particle after evaluating this movement.
    personal_best_objectives : FloatArray
        Scalar objective for each updated personal best, shape (n_population,).
    improved : BoolArray
        Per-particle mask indicating a strict improvement to its personal best.
    """

    velocities: FloatArray
    starting_personal_best_positions: FloatArray
    starting_global_best_position: FloatArray
    personal_best: FloatArray
    personal_best_objectives: FloatArray
    improved: BoolArray


@account_evaluations
def particle_swarm(
    problem: OptimizationProblem,
    *,
    options: ParticleSwarmOptions | None = None,
    sampling_function: PopulationSampler | None = None,
    sampling_options: Mapping[str, object] | None = None,
    convergence_function: PopulationConvergence | None = None,
    convergence_options: Mapping[str, object] | None = None,
) -> PopulationOptimizationResult:
    """Minimize a bounded problem using particle swarm optimization.

    Use finite bounds and fill missing initial rows with the selected sampler. Velocity combines
    inertia with displacement toward personal and global best designs. Projection keeps moved
    particles inside the design domain, while the returned best design comes from remembered values.

    A particle is one candidate design.
    Its velocity is a displacement in design coordinates.
    The cognitive term uses its own remembered best design; the social term uses the swarm best.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ParticleSwarmOptions | None
        Swarm/generation budgets, inertia and cognitive/social coefficients,
        velocity bounds, evaluation policy, and generator;
        :class:`ParticleSwarmOptions` defaults are used when omitted.
    sampling_function : PopulationSampler | None
        Optional ``(problem, missing_count, generator, sampling_options) -> samples``
        callback. Keep supplied initial rows and request only missing rows.
        Return finite real samples with shape ``(missing_count, n_variables)``.
        The method projects all initial designs to box and integer restrictions.
        If no rows are missing, the sampler is not called.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as one argument to the sampling callback.
    convergence_function : PopulationConvergence | None
        Optional callback returning true to request convergence. The compact form
        is ``(values, tolerance, iteration, convergence_options) -> bool``.
        values contains current evaluator scalars; iteration starts at one.
        The full form receives eight positional arguments in this order:
        current best design, previous best design, current best scalar, previous
        best scalar, current population, previous population, current population
        scalars, and previous population scalars. Arrays are copies; unavailable
        previous states are None. Full-form options are expanded as keywords.
        Select the full form when the signature has at least eight positional
        parameters or a parameter named optimum_candidate. Otherwise, use the
        compact form. A convergence decision remains subject to final feasibility.
    convergence_options : Mapping[str, object] | None
        Dictionary-like settings passed as the compact callback's fourth argument.
        Expand them as keywords for the eight-state callback. Omission uses an
        empty mapping. Neither callback receives the method's option record.

    Returns
    -------
    PopulationOptimizationResult
        Global-best design/objective, initial and final swarm states,
        termination status, evaluation counts, and particle-best history.
    """

    options = ParticleSwarmOptions() if options is None else options
    generator = _generator(options.generator)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    population = _initialize_population(
        problem,
        options.population_size,
        generator,
        sampling_function,
        {} if sampling_options is None else sampling_options,
    )
    initial_population = population.copy()
    values, _ = evaluator.evaluate(population)
    initial_values = values.copy()
    personal_best = population.copy()
    personal_values = values.copy()
    best_index = int(np.argmin(personal_values))
    best_point, best_objective_value = (
        personal_best[best_index].copy(),
        float(personal_values[best_index]),
    )
    initial_point, initial_objective_value = best_point.copy(), best_objective_value
    velocity_lower, velocity_upper = _velocity_bounds(options.velocity_bounds, problem)
    velocities = generator.uniform(velocity_lower, velocity_upper, size=population.shape)
    history: list[ParticleSwarmIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    for iteration in range(1, options.max_iterations + 1):
        previous_personal_best = personal_best.copy()
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_objective_value = best_objective_value
        if options.randomize_coefficients:
            cognitive = generator.uniform(
                -options.cognitive, options.cognitive, (options.population_size, 1)
            )
            social = generator.uniform(
                -options.social, options.social, (options.population_size, 1)
            )
        else:
            cognitive = np.full((options.population_size, 1), options.cognitive)
            social = np.full((options.population_size, 1), options.social)
        inertia = np.full((options.population_size, 1), options.inertia)
        if options.normalize_coefficients:
            norm = np.sqrt(inertia**2 + cognitive**2 + social**2)
            norm[norm == 0.0] = 1.0
            inertia, cognitive, social = inertia / norm, cognitive / norm, social / norm
        velocities = (
            inertia * velocities
            + cognitive * (personal_best - population)
            + social * (best_point - population)
        )
        velocities = np.clip(velocities, velocity_lower, velocity_upper)
        maximum = problem.bounds.maximum_step(population, velocities)
        velocities *= np.minimum(maximum, 1.0)[:, None]
        population = problem.project(population + velocities)
        velocities = population - previous_population
        values, _ = evaluator.evaluate(population)
        improved = values < personal_values
        personal_best[improved] = population[improved]
        personal_values[improved] = values[improved]
        best_index = int(np.argmin(personal_values))
        best_point, best_objective_value = (
            personal_best[best_index].copy(),
            float(personal_values[best_index]),
        )
        history.append(
            ParticleSwarmIteration(
                starting_population=previous_population,
                iteration=iteration,
                point=best_point,
                objective_value=best_objective_value,
                population=population,
                population_objectives=values,
                starting_personal_best_positions=previous_personal_best,
                starting_global_best_position=previous_best_point,
                velocities=velocities,
                personal_best=personal_best,
                personal_best_objectives=personal_values,
                improved=improved,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _population_has_converged(
            values,
            options.population_tolerance,
            iteration,
            convergence_function,
            {} if convergence_options is None else convergence_options,
            optimum_candidate=best_point,
            optimum_candidate_previous=previous_best_point,
            optimum_objective_value=best_objective_value,
            optimum_objective_value_previous=previous_best_objective_value,
            population=population,
            population_previous=previous_population,
            objective_value_population_previous=previous_values,
        ):
            status = OptimizationStatus.CONVERGED
            break
    return _population_result(
        problem,
        best_point,
        best_objective_value,
        status,
        evaluator,
        initial_point,
        initial_objective_value,
        history,
        initial_population,
        initial_values,
        population,
        values,
    )


def _velocity_bounds(
    value: FloatArray | float, problem: OptimizationProblem
) -> tuple[FloatArray, FloatArray]:
    """Convert particle velocity limits to per-variable lower and upper arrays.

    Expand a scalar or vector magnitude into symmetric lower and upper velocity limits. Preserve an
    explicit ordered two-row matrix. These limits constrain individual coordinate displacements
    before the feasible-ray step is shortened.
    """
    array = _as_real_array(value, name="velocity_bounds")
    if array.ndim == 0:
        magnitude = np.full(problem.bounds.dimension, abs(float(array)))
        return -magnitude, magnitude
    if array.shape == (problem.bounds.dimension,):
        magnitude = np.abs(array)
        return -magnitude, magnitude
    if array.shape == (2, problem.bounds.dimension) and np.all(array[0] <= array[1]):
        return array[0].copy(), array[1].copy()
    raise ValueError("velocity_bounds must be scalar, dimension-vector, or 2-by-dimension.")
