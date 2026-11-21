# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with particle motion and remembered best designs.

The solver fills the initial population, moves every particle, and evaluates the resulting designs.
It updates personal bests only after strict improvements. It returns the best remembered
design, initial and final populations, status, counts, and retained generations. The default
convergence test measures the current population objective range (one particle: the change of the
best objective). A population with an infeasible member does not converge. A fixed box stops after
the initial evaluation, with success and zero generations.

Selection compares designs by the default ``constraint_selection="feasible-first"`` rule of
:mod:`designoptpy.point.methods.population`, or by the scalar merit under ``"scalar-merit"``.

Each particle i has a position x_i, a velocity v_i, and its best observed position p_i. The swarm
best position g is the best p_i. The initial velocities are uniform inside the velocity limits by
default; ``velocity_sampling_function`` replaces that draw.
Each iteration applies the canonical inertia-weight update:

1. Velocity: v_i = w*v_i + c1*R1*(p_i - x_i) + c2*R2*(g - x_i). Here R1 and R2 hold independent
   uniform draws in [0, 1), one per particle and coordinate. The coefficients w, c1, c2 are the
   inertia, cognitive, and social coefficients.
2. Velocity clamping: the solver limits each velocity coordinate to its velocity bounds. The
   bounds are fractions of the design width upper - lower of each coordinate.
3. Motion: x_i = x_i + v_i. The solver clips each coordinate that leaves the box to its bound
   and sets that velocity coordinate to zero (an absorbing bound). It rounds each integer
   coordinate of the new position to an integer inside its bounds.
4. Evaluation and memory: the solver evaluates the new positions. It updates p_i when the new
   position ranks strictly before it, and g as the best p_i. A feasible position ranks before an
   infeasible one. Feasible pairs compare the objective. Infeasible pairs compare the largest
   constraint excess, then the objective. By default every position is evaluated, also an
   unchanged rounded position. With ``reuse_evaluated_designs=True`` a position that the run
   evaluated before takes its first observation (see :mod:`designoptpy.point.methods.population`).

Theory. The inertia term keeps a particle moving. The cognitive and social terms pull it toward
the best positions observed so far. Independent uniform factors per coordinate make each pull a
random fraction of the distance in that coordinate. This keeps the search from collapsing onto
the line through x_i, p_i, and g.

The default coefficients w=0.7298 and c1=c2=1.49618 are the constriction values of Clerc and
Kennedy. They keep the swarm convergent without velocity clamping. Velocity limits relative to
the box width make the default independent of the problem scale. A negative coefficient turns
attraction into repulsion and voids the constriction analysis, so the options reject it.

Bound handling acts on each coordinate separately. A particle that leaves the box stops at the
bound in that coordinate only and keeps moving in its other coordinates. Its velocity in that
coordinate becomes zero, so it does not keep pressing on the bound. Rounding an integer
coordinate is the Euclidean projection onto the integers inside its bounds. It changes only the
position, so the stored velocity keeps its continuous value and small contributions can add up
over iterations. Population agreement does not prove a global minimum.

Each retained ParticleSwarmIteration stores the moved population, the displacement of each
particle, and the updated personal bests. It also stores the remembered designs used to calculate
movement. The global best comes from personal memories and can lie outside the current population.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Particle swarm controls.

    These controls set the population size, the velocity limits, and the coefficients of inertia,
    personal memory, and global memory. The defaults are the Clerc-Kennedy constriction values.
    Nonnegative cognitive and social coefficients pull toward remembered designs.

    Attributes
    ----------
    population_size : int
        Number of particles in the swarm. A positive integer, default 10.
    inertia : float
        Inertia weight w, default 0.7298: the fraction of the previous velocity that the
        particle keeps. Finite and nonnegative.
    cognitive : float
        Cognitive coefficient c1, default 1.49618: the scale of the random attraction toward the
        particle's own best position. Finite and nonnegative.
    social : float
        Social coefficient c2, default 1.49618: the scale of the random attraction toward the
        swarm's best position. Finite and nonnegative.
    velocity_bounds : FloatArray | float
        Velocity limits as fractions of the design width, default 0.2. A nonnegative scalar or
        vector r of shape (n_variables,) limits each velocity coordinate j to
        ``|v_j| <= r_j * (upper_j - lower_j)``. A matrix of shape (2, n_variables) with rows
        [lower; upper], lower <= upper, gives the limits
        ``lower_j * (upper_j - lower_j) <= v_j <= upper_j * (upper_j - lower_j)``; its entries can
        have either sign. Initial velocities are uniform inside these limits unless
        :func:`particle_swarm` receives a ``velocity_sampling_function``.
    """

    population_size: int = 10
    inertia: float = 0.7298
    cognitive: float = 1.49618
    social: float = 1.49618
    velocity_bounds: FloatArray | float = 0.2

    def __post_init__(self) -> None:
        """Validate swarm coefficients and velocity limits, then freeze their arrays.

        The method rejects negative coefficients: they turn attraction into repulsion and void
        the constriction analysis. It accepts nonnegative scalar or vector fractions, or ordered
        two-row fraction limits. The solver checks the velocity width against the problem dimension
        and converts the fractions to design units.

        No explicit inputs. The initialized fields are documented on :class:`ParticleSwarmOptions`.

        Returns
        -------
        None
            The method validates and initializes this ParticleSwarmOptions instance in place. It
            returns no value.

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
    """Particle-swarm velocity and personal-best trace.

    The record describes movement from starting_population to population. Starting memories explain
    the cognitive and social terms. Updated memories retain earlier designs when the new design
    does not rank strictly before them.

    Attributes
    ----------
    starting_personal_best_positions : FloatArray
        Personal best positions used when computing this movement.
    starting_global_best_position : FloatArray
        Global best position used when computing this movement.
    velocities : FloatArray
        Displacement of each particle in this update, ``population - starting_population``: the
        clamped velocity, shortened to the bound in clipped coordinates and changed by rounding
        in integer coordinates. The velocity memory of the
        next update differs: clipped coordinates are zero there, and integer coordinates keep
        their continuous value.
    personal_best : FloatArray
        Best design remembered by each particle after evaluating this movement.
    personal_best_objectives : FloatArray
        Scalar objective for each updated personal best, shape (n_population,). Under
        feasible-first selection, the best personal memory has the best rank, which need not be
        the lowest objective.
    improved : BoolArray
        Per-particle mask indicating a strict improvement to its personal best.
    evaluation_is_reused : BoolArray | None
        With ``reuse_evaluated_designs=True``: per-particle mask of moved positions that the
        exact-design store served from an earlier observation instead of a new evaluation.
        None when the run kept no store (the default).
    evaluation_origin : IntArray | None
        With ``reuse_evaluated_designs=True``: generation and row of the observation of each
        moved position, shape (n_population, 2). Generation 0 is the initial population; the row
        indexes the ``population`` of that generation. A position evaluated in this generation
        names this generation and its own row. None when the run kept no store.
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
    """Minimize a bounded problem using particle swarm optimization.

    The function uses finite bounds and fills missing initial rows with the selected sampler.
    Velocity combines
    inertia with random attraction toward personal and global best designs. Per-coordinate
    projection keeps moved particles inside the design domain, while the returned best design comes
    from remembered values. The module docstring lists the four steps of an update and their
    theory.

    A particle is one candidate design.
    Its velocity is a displacement in design coordinates.
    The cognitive term uses its own remembered best design; the social term uses the swarm best.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ParticleSwarmOptions | None
        Swarm/generation budgets, inertia and cognitive/social coefficients,
        velocity bounds, evaluation policy, and random generator ``rng``;
        :class:`ParticleSwarmOptions` defaults are used when omitted.
    sampling_function : PopulationSampler | None
        Optional ``(problem, missing_count, rng, sampling_options) -> samples``
        callback. The solver keeps supplied initial rows and requests only missing rows.
        The callback returns finite real samples with shape ``(missing_count, n_variables)``.
        The method projects all initial designs to box and integer restrictions.
        If no rows are missing, the sampler is not called.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as one argument to the sampling callback.
    velocity_sampling_function : VelocitySampler | None
        Optional ``(velocity_box, population_size, rng, velocity_sampling_options) ->
        velocities`` callback that sets the initial particle velocities. ``velocity_box`` is the
        matrix ``[lower; upper]`` of shape (2, n_variables) with the velocity limits in design
        units. The callback returns finite rows of shape (population_size, n_variables) inside
        those limits, for example zero velocities or a Latin-hypercube sample. None (default)
        draws uniform velocities inside the limits. Position and velocity sampling are
        independent. The callback runs only when a generation can run: ``max_iterations`` is
        positive and the domain is not fixed. No update uses the velocities otherwise.
    velocity_sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as the fourth argument of
        ``velocity_sampling_function``; omitted means an empty mapping.
    convergence_function : PopulationConvergence | None
        Optional criterion called after each generation as
        ``convergence_function(state, **convergence_options) -> bool``. ``state`` is a
        read-only :class:`PopulationState` with the generation index, the current and
        previous best designs and scalars, and the current and previous populations and
        their scalars. The criterion returns true to request convergence. Under
        ``constraint_selection="feasible-first"``, a true value counts only when every particle
        is feasible. A convergence decision remains subject to final feasibility. If omitted,
        the solver compares the objective
        range of the current population with ``options.population_tolerance``. A one-particle swarm
        has no range, so the default then compares successive best objectives with tolerance
        1e-6 (the rule of :func:`best_objective_change`).
        With ``options.skip_infeasible_objectives``, only the default criterion,
        :func:`population_objective_range`, and :func:`best_objective_change` are accepted;
        another criterion raises ValueError before any evaluation.
    convergence_options : Mapping[str, object] | None
        Dictionary-like keyword arguments for ``convergence_function``. Omission passes no
        keywords. The criterion does not receive the method's option record. Without
        ``convergence_function``, the default criterion receives them. Its only
        option, ``tolerance``, replaces ``population_tolerance`` or the 1e-6 change tolerance
        of one particle, and another name raises TypeError.

    Returns
    -------
    PopulationOptimizationResult
        Global-best design/objective, initial and final swarm states,
        termination status, evaluation counts, and particle-best history. ``status`` follows the
        result signals of :mod:`designoptpy.point.methods.population`: CONVERGED requires the
        convergence test and a feasible returned design; OBJECTIVE_THRESHOLD
        (``objective_threshold``) gives success with a feasible returned design. When
        ``problem.evaluation_budget`` denies a position batch, the run stops with status
        MAX_EVALUATIONS and keeps the last evaluated swarm; the denied update has no record. A
        denied initial population returns the first planned row with a NaN objective.

    Raises
    ------
    TypeError
        ``velocity_sampling_function`` is not callable, or ``velocity_sampling_options`` is not
        a mapping with string keys.
    ValueError
        An option or a sampler output is invalid, for example initial velocities outside the
        velocity limits.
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

    The function expands a nonnegative scalar or vector fraction r into the symmetric fractions
    [-r; r]. It keeps an ordered two-row fraction matrix. It multiplies both rows by the design
    width upper - lower of each coordinate. Fractions of the width make the limits independent of
    the problem scale.

    Parameters
    ----------
    value : FloatArray | float
        Nonnegative scalar fraction, nonnegative vector of fractions with shape (n_variables,),
        or fraction matrix of shape (2, n_variables) whose first row does not exceed its second
        row. ``ParticleSwarmOptions`` has validated the signs and the row order.
    problem : OptimizationProblem
        Problem with finite bounds that sets n_variables and the design widths.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Lower and upper velocity limits in design units, shape (n_variables,) each, with
        lower <= upper.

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
