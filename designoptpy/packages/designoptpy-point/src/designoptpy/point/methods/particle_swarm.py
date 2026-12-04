# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Particle swarm optimization: particles that move toward remembered best designs.

In particle swarm optimization (PSO), each particle is one design that moves through the design
space. Its velocity is a displacement in design coordinates. The shared population rules
(comparison of designs, convergence, objective skip, and exact-design reuse) are in
:mod:`designoptpy.point.methods.population`, and the result signals in
:class:`~designoptpy.point.PopulationOptimizationResult`.

Each particle i has a position x_i, a velocity v_i, and its best observed position p_i (its
personal best). The swarm best g is the best p_i. Each iteration applies the canonical
inertia-weight update:

1. Velocity: v_i = w*v_i + c1*R1*(p_i - x_i) + c2*R2*(g - x_i), with the inertia w and the
   cognitive and social coefficients c1 and c2. R1 and R2 hold independent uniform draws in
   [0, 1), one per particle and coordinate.
2. Velocity clamping: each velocity coordinate is limited to its velocity bounds, which are
   fractions of the design width upper - lower.
3. Motion: x_i = x_i + v_i. A coordinate that leaves the box is clipped to its bound, and that
   velocity coordinate becomes zero (an absorbing bound). Each integer coordinate is rounded to
   an integer inside its bounds.
4. Evaluation and memory: the method evaluates the new positions. A new position replaces p_i
   when it ranks strictly before p_i, and g becomes the best p_i. Every position is evaluated,
   also an unchanged rounded position, unless ``reuse_evaluated_designs`` is set.

The inertia term keeps a particle moving. The cognitive term pulls it toward its own best
position and the social term toward the swarm best. Independent factors per coordinate make each
pull a random fraction of the distance in that coordinate, so the search does not collapse onto
the line through x_i, p_i, and g. With the constriction coefficients of Clerc and Kennedy, the
swarm converges without velocity clamping. A negative coefficient turns attraction into repulsion
and voids that analysis. Velocity limits relative to the box width make the limits independent
of the problem scale.

Bounds act on each coordinate separately. A particle that leaves the box stops at the bound in
that coordinate only and keeps moving in the others. Its velocity in that coordinate becomes
zero, so it does not keep pressing on the bound. Rounding changes only the position: the stored
velocity keeps its continuous value, so small contributions can add up over iterations. The swarm
best comes from the personal bests, so it can lie outside the current population. Population
agreement does not prove a global minimum.

Reference: M. Clerc and J. Kennedy, The particle swarm - explosion, stability, and convergence in a
multidimensional complex space, IEEE Transactions on Evolutionary Computation 6 (2002) 58-73.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[[0.0], [0.5], [1.5], [2.0]], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import particle_swarm, ParticleSwarmOptions
>>> result = particle_swarm(problem, options=ParticleSwarmOptions(
...     population_size=4, max_iterations=3, rng=7,
... ))
>>> bool(result.objective_value <= 0.25 + 1e-12)
True
>>> first_generation = result.history[0]
>>> bool(np.all(problem.bounds.contains(first_generation.population)))
True
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods.population import (
    PopulationConvergence,
    PopulationSampler,
    _best_index,
    _denied_initial_population_result,
    _DesignObservationStore,
    _fixed_domain_status,
    _initialize_population,
    _objective_threshold_reached,
    _population_has_converged,
    _population_result,
    _ranks_before,
    _validate_skipped_objectives,
    _values_and_excess,
)
from designoptpy.point.options import PopulationOptions
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ParticleSwarmOptions(PopulationOptions):
    """Options of :func:`particle_swarm`.

    The class inherits the fields of :class:`~designoptpy.point.PopulationOptions` and changes the
    default ``population_size``. The default coefficients are the constriction values of Clerc and
    Kennedy.

    Attributes
    ----------
    population_size : int, default=10
        Number of particles, at least 1.
    inertia : float, default=0.7298
        Inertia w, finite and at least 0: the fraction of the previous velocity that
        a particle keeps.
    cognitive : float, default=1.49618
        Cognitive coefficient c1, finite and at least 0: the scale of the
        attraction toward the personal best.
    social : float, default=1.49618
        Social coefficient c2, finite and at least 0: the scale of the attraction
        toward the swarm best.
    velocity_bounds : FloatArray | float, default=0.2
        Velocity limits as fractions of the design width. A scalar or a vector r of
        shape (n_variables,), at least 0, gives ``|v_j| <= r_j * (upper_j - lower_j)``. A matrix of
        shape (2, n_variables) with rows [lower; upper], lower <= upper, gives
        ``lower_j * (upper_j - lower_j) <= v_j <= upper_j * (upper_j - lower_j)``; its entries can
        have either sign. The initial velocities are uniform inside these limits unless
        :func:`particle_swarm` receives a ``velocity_sampling_function``.
    """

    population_size: int = 10
    inertia: float = 0.7298
    cognitive: float = 1.49618
    social: float = 1.49618
    velocity_bounds: FloatArray | float = 0.2

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains.

        The width of ``velocity_bounds`` is checked against the problem dimension at solve time.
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
        velocity = as_float_array(self.velocity_bounds, name="velocity_bounds")
        if velocity.size == 0 or not np.all(np.isfinite(velocity)):
            raise ValueError("velocity_bounds must contain finite values.")
        if velocity.ndim > 2:
            raise ValueError("velocity_bounds must be a scalar, vector, or two-row matrix.")
        if velocity.ndim == 2 and (velocity.shape[0] != 2 or np.any(velocity[0] > velocity[1])):
            raise ValueError("matrix velocity_bounds must contain ordered lower and upper rows.")
        if velocity.ndim < 2 and np.any(velocity < 0.0):
            raise ValueError("scalar or vector velocity_bounds must be nonnegative.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParticleSwarmIteration(PopulationIteration):
    """One particle swarm update: the movement and the updated memories.

    The record describes the movement from ``starting_population`` to ``population``. The starting
    memories explain the cognitive and social terms.

    Attributes
    ----------
    starting_personal_best_positions : FloatArray
        Personal bests used to compute this movement, shape (n_population, n_variables).
    starting_global_best_position : FloatArray
        Swarm best used to compute this movement, shape (n_variables,).
    velocities : FloatArray
        Displacement of each particle, ``population - starting_population``: the clamped velocity,
        shortened to the bound in clipped coordinates and changed by rounding in integer
        coordinates. The velocity of the next update differs: clipped coordinates are zero there,
        and integer coordinates keep their continuous value.
    personal_best : FloatArray
        Personal best of each particle after this update, shape (n_population, n_variables).
    personal_best_objectives : FloatArray
        Evaluator scalar of each personal best, shape (n_population,). Under feasible-first
        selection, the best personal best has the best rank, which need not be the lowest value.
    improved : BoolArray
        Particles whose personal best was replaced, shape (n_population,).
    evaluation_is_reused : BoolArray | None
        With ``reuse_evaluated_designs=True``: positions that the exact-design store served from an
        earlier observation. None without the store.
    evaluation_origin : IntArray | None
        With ``reuse_evaluated_designs=True``: generation and row of the observation of each
        position, shape (n_population, 2). Generation 0 is the initial population; the row indexes
        the ``population`` of that generation. A position evaluated in this generation names this
        generation and its own row. None without the store.
    """

    velocities: FloatArray
    starting_personal_best_positions: FloatArray
    starting_global_best_position: FloatArray
    personal_best: FloatArray
    personal_best_objectives: FloatArray
    improved: BoolArray
    evaluation_is_reused: BoolArray | None = None
    evaluation_origin: IntArray | None = None


# Initial-velocity sampler called as (velocity_box, count, rng, options) -> velocity rows.
# velocity_box is the (2, n_variables) matrix [lower; upper] of the velocity limits.
VelocitySampler = Callable[[FloatArray, int, Generator, Mapping[str, object]], FloatArray]


@account_evaluations
def particle_swarm(
    problem: OptimizationProblem,
    *,
    options: ParticleSwarmOptions | None = None,
    sampling_function: PopulationSampler | None = None,
    sampling_options: Mapping[str, object] | None = None,
    velocity_sampling_function: VelocitySampler | None = None,
    velocity_sampling_options: Mapping[str, object] | None = None,
    convergence_function: PopulationConvergence | None = None,
    convergence_options: Mapping[str, object] | None = None,
) -> PopulationOptimizationResult:
    """Minimize a bounded scalar objective with particle swarm optimization.

    The module docstring explains the update and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        Objective, optional constraints, finite bounds, and at most ``population_size`` initial
        designs.
    options : ParticleSwarmOptions | None
        None uses ``ParticleSwarmOptions()``.
    sampling_function : PopulationSampler | None
        ``sampling_function(problem, n_missing, rng, sampling_options)`` returns finite rows for the
        missing initial designs, shape (n_missing, n_variables). None draws uniform rows inside the
        bounds. It is not called when no row is missing.
    sampling_options : Mapping[str, object] | None
        Fourth argument of ``sampling_function``. None passes an empty mapping.
    velocity_sampling_function : VelocitySampler | None
        ``velocity_sampling_function(velocity_box, count, rng, velocity_sampling_options)`` returns
        the initial velocities: finite rows of shape (count, n_variables) inside the limits, with
        ``count == population_size``. ``velocity_box`` is the matrix [lower; upper] of the velocity
        limits in design units, shape (2, n_variables). Examples are zero velocities or a
        Latin-hypercube sample. None draws uniform velocities inside the limits. The function runs
        only when an update can run: ``max_iterations`` is positive, the domain is not fixed, and
        the initial population did not reach ``objective_threshold``.
    velocity_sampling_options : Mapping[str, object] | None
        Fourth argument of ``velocity_sampling_function``. None passes an empty mapping.
    convergence_function : PopulationConvergence | None
        ``convergence_function(state, **convergence_options)`` returns True to request convergence
        after an update; ``state`` is a :class:`PopulationState`. None uses the default criterion of
        :mod:`designoptpy.point.methods.population`. With ``options.skip_infeasible_objectives``,
        only the default, :func:`population_objective_range`, and :func:`best_objective_change` are
        accepted.
    convergence_options : Mapping[str, object] | None
        Keyword arguments of the criterion. The default criterion accepts only ``tolerance``, which
        replaces ``population_tolerance`` (and the best-objective-change tolerance of one particle).

    Returns
    -------
    PopulationOptimizationResult
        The swarm best, the initial and final swarms, the counts, and the update records.
        :class:`~designoptpy.point.PopulationOptimizationResult` states the result signals. A
        denied update has no record, and the swarm keeps its last evaluated positions and
        memories.

    Raises
    ------
    TypeError
        ``velocity_sampling_function`` is not callable, ``velocity_sampling_options`` is not a
        mapping with string keys, or the default criterion receives another option than
        ``tolerance``.
    ValueError
        An option or a sampler output is invalid, for example initial velocities outside the
        velocity limits, or ``velocity_bounds`` does not match the problem dimension.
    """

    options = ParticleSwarmOptions() if options is None else options
    _validate_skipped_objectives(options, convergence_function)
    if velocity_sampling_function is not None and not callable(velocity_sampling_function):
        raise TypeError("velocity_sampling_function must be callable when supplied.")
    if velocity_sampling_options is not None and (
        not isinstance(velocity_sampling_options, Mapping)
        or any(not isinstance(key, str) for key in velocity_sampling_options)
    ):
        raise TypeError("velocity_sampling_options must be a mapping with string keys.")
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    population = _initialize_population(
        problem,
        options.population_size,
        generator,
        sampling_function,
        {} if sampling_options is None else sampling_options,
    )
    initial_population = population.copy()
    # Convert the fractions to design units before any model evaluation, so a shape error
    # costs no callback rows.
    velocity_lower, velocity_upper = _velocity_bounds(options.velocity_bounds, problem)
    # The optional exact-design store serves repeated rows from their first observation.
    store = _DesignObservationStore(options) if options.reuse_evaluated_designs else None
    try:
        if store is None:
            values, excess, violation, records = _values_and_excess(evaluator, population, options)
        else:
            values, excess, violation, _, _, records = store.evaluate(evaluator, population, 0)
    except EvaluationBudgetExceededError as error:
        return _denied_initial_population_result(
            problem, initial_population, error, evaluator, initial_rng_state
        )
    initial_values = values.copy()
    # With retain_evaluations, the current positions and the personal bests carry the records of
    # the observations of their values.
    initial_records = None if records is None else list(records)
    personal_records = None if records is None else list(records)
    personal_best = population.copy()
    personal_values = values.copy()
    personal_excess = excess.copy()
    personal_violation = violation.copy()
    best_index = _best_index(personal_values, personal_excess)
    best_point, best_objective_value = (
        personal_best[best_index].copy(),
        float(personal_values[best_index]),
    )
    initial_point, initial_objective_value = best_point.copy(), best_objective_value
    # No generation can change a design of a fixed domain.
    fixed_status = _fixed_domain_status(
        problem,
        best_objective_value,
        objective_skipped=options.skip_infeasible_objectives and personal_excess[best_index] > 0.0,
    )
    generations = options.max_iterations if fixed_status is None else 0
    threshold_at_start = fixed_status is None and _objective_threshold_reached(
        best_objective_value, float(personal_violation[best_index]), options
    )
    if threshold_at_start:
        # A feasible initial best member already reaches the threshold: no generation runs.
        generations = 0
    # Initial velocities inside the velocity limits: uniform by default, or the supplied
    # sampler. They are drawn only when an update follows.
    velocities = np.zeros(population.shape)
    if generations > 0:
        if velocity_sampling_function is None:
            velocities = generator.uniform(velocity_lower, velocity_upper, size=population.shape)
        else:
            velocities = as_float_array(
                velocity_sampling_function(
                    np.vstack((velocity_lower, velocity_upper)),
                    population.shape[0],
                    generator,
                    {} if velocity_sampling_options is None else velocity_sampling_options,
                ),
                name="velocity_sampling_function",
            )
            if (
                velocities.shape != population.shape
                or not np.all(np.isfinite(velocities))
                or np.any(velocities < velocity_lower)
                or np.any(velocities > velocity_upper)
            ):
                raise ValueError(
                    "velocity_sampling_function must return one finite row per particle inside "
                    "the velocity limits."
                )
    history: list[ParticleSwarmIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS if fixed_status is None else fixed_status
    if threshold_at_start:
        status = OptimizationStatus.OBJECTIVE_THRESHOLD
    lower, upper = problem.bounds.lower, problem.bounds.upper
    for iteration in range(1, generations + 1):
        previous_personal_best = personal_best.copy()
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_objective_value = best_objective_value

        # Step 1: Velocity update with independent uniform factors R1 and R2 for each particle
        # and coordinate.
        cognitive_factor = generator.random(population.shape)
        social_factor = generator.random(population.shape)
        velocities = (
            options.inertia * velocities
            + options.cognitive * cognitive_factor * (personal_best - population)
            + options.social * social_factor * (best_point - population)
        )

        # Step 2: Clamp each velocity coordinate to its velocity bounds.
        velocities = np.clip(velocities, velocity_lower, velocity_upper)

        # Step 3: Move, then clip each coordinate that leaves the box. A clipped coordinate
        # stops at its bound and loses its velocity (absorbing bound). Integer coordinates are
        # rounded; their stored velocity stays continuous.
        trial = previous_population + velocities
        clipped = (trial < lower) | (trial > upper)
        moved = problem.project(trial)
        velocities[clipped] = 0.0
        displacement = moved - previous_population

        # Step 4: Evaluate the new positions; the optional store evaluates only the new distinct
        # positions. A denied batch ends the run, and the swarm keeps its last evaluated
        # positions and memories.
        is_reused: BoolArray | None = None
        origins: IntArray | None = None
        try:
            if store is None:
                values, excess, violation, records = _values_and_excess(evaluator, moved, options)
            else:
                values, excess, violation, is_reused, origins, records = store.evaluate(
                    evaluator, moved, iteration
                )
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        population = moved
        improved = _ranks_before(values, excess, personal_values, personal_excess)
        personal_best[improved] = population[improved]
        personal_values[improved] = values[improved]
        personal_excess[improved] = excess[improved]
        personal_violation[improved] = violation[improved]
        if personal_records is not None and records is not None:
            for row in np.flatnonzero(improved):
                personal_records[row] = records[row]
        best_index = _best_index(personal_values, personal_excess)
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
                population_constraint_excess=excess,
                starting_personal_best_positions=previous_personal_best,
                starting_global_best_position=previous_best_point,
                velocities=displacement,
                personal_best=personal_best,
                personal_best_objectives=personal_values,
                improved=improved,
                evaluation_is_reused=is_reused,
                evaluation_origin=origins,
                evaluation=None if personal_records is None else personal_records[best_index],
                population_evaluations=None if records is None else tuple(records),
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _objective_threshold_reached(
            best_objective_value, float(personal_violation[best_index]), options
        ):
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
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
            constraint_excess=excess,
            skip_infeasible_objectives=options.skip_infeasible_objectives,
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
        initial_rng_state,
        None if store is None else store.reused_rows,
        initial_population_evaluations=initial_records,
        final_evaluation=None if personal_records is None else personal_records[best_index],
    )


def _velocity_bounds(
    value: FloatArray | float, problem: OptimizationProblem
) -> tuple[FloatArray, FloatArray]:
    """Convert velocity fractions of the design width to lower and upper limits in design units.

    A scalar or vector fraction r gives the symmetric fractions [-r; r]; a two-row matrix gives its
    rows. Both rows are multiplied by the design width of each coordinate.

    Parameters
    ----------
    value : FloatArray | float
        Fractions that :class:`ParticleSwarmOptions` validated: a scalar, a vector of shape
        (n_variables,), or a matrix of shape (2, n_variables).
    problem : OptimizationProblem
        Problem whose bounds give n_variables and the design widths.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Lower and upper velocity limits, shape (n_variables,) each, lower <= upper.

    Raises
    ------
    ValueError
        The value has another shape, or the limits are not finite.
    """
    array = as_float_array(value, name="velocity_bounds")
    dimension = problem.bounds.dimension
    if array.ndim == 0 or array.shape == (dimension,):
        fraction_upper = np.broadcast_to(array, (dimension,)).astype(np.float64)
        fraction_lower = -fraction_upper
    elif array.shape == (2, dimension):
        fraction_lower, fraction_upper = array[0], array[1]
    else:
        raise ValueError("velocity_bounds must be scalar, dimension-vector, or 2-by-dimension.")
    width = problem.bounds.upper - problem.bounds.lower
    lower, upper = fraction_lower * width, fraction_upper * width
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("velocity_bounds need finite design bounds to give finite limits.")
    return lower, upper
