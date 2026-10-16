"""Provide solver workflows with optional preparation and selection policies.

Apply optional evaluation logging, initial feasibility recovery, and selection of retained feasible
candidates.
Separate preparation and main solver policies while preserving problem constraints and design
metadata.
Evaluation logs only record callback calls. They do not change the returned design or the counts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np

from designopt.point._accounting import account_evaluations
from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designopt.point.methods.pareto_search import (
    ParetoSearchOptions,
    pareto_search,
)
from designopt.point.methods.pattern_search import (
    PatternSearchOptions,
    PatternSearchResult,
    pattern_search,
)
from designopt.point.options import FeasibleStartOptions
from designopt.point.problem import (
    ConstraintValues,
    FloatArray,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_array,
    _CombinedConstraints,
    as_points,
)
from designopt.point.results import (
    ConstrainedOptimizationResult,
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    SequentialOptimizationResult,
)
from designopt.point.workflow_logging import (
    ConstraintLogger,
    ObjectiveLogger,
    _merge_constraint_logs,
    _merge_objective_logs,
)


def optimization_constrained_local_wrapper(
    problem: OptimizationProblem,
    *,
    options: Mapping[str, object] | None = None,
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    find_feasible_initial_point: bool = True,
    feasible_start: FeasibleStartOptions | None = None,
    return_best_feasible: bool = True,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
) -> OptimizationResult:
    """Run SciPy constrained local optimization with the toolbox workflow rules.

    Run SciPy Sequential Least Squares Programming (SLSQP) with optional logging and initial
    feasibility recovery.
    Return a common scalar result with optional retained feasible candidate selection.
    The wrapper provides the toolbox workflow rules while the numerical solver remains SciPy
    SLSQP.

    Linear constraints may be supplied either on ``problem`` or through these
    convenience keywords. Evaluation logs, feasible-start recovery, and
    best-feasible return behavior use no persistent
    global state.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : Mapping[str, object] | None
        Dictionary-like option names and values forwarded to SciPy SLSQP; ``None`` uses SciPy
        defaults.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    log_history_limit : int | None
        Maximum retained callback calls in each result log; None retains all calls.
        Evaluation counters include discarded records.
    find_feasible_initial_point : bool
        Whether to attempt violation reduction before the main solve.
        The main solver uses the returned candidate even if recovery does not satisfy the original
        constraints.
    feasible_start : FeasibleStartOptions | None
        Scoped recovery settings and independent budget; omitted uses defaults.
        The main population generator is reused when recovery has no generator.
    return_best_feasible : bool
            Select the best retained feasible candidate when it improves the result or replaces an
        infeasible final candidate.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.

    Returns
    -------
    OptimizationResult
        SLSQP result with feasible-start result and optional objective/constraint
        call logs attached; may be replaced by the best retained feasible point.
    """

    augmented = _with_wrapper_metadata(
        problem,
        inequality_matrix=inequality_matrix,
        inequality_rhs=inequality_rhs,
        equality_matrix=equality_matrix,
        equality_rhs=equality_rhs,
    )
    return _run_scalar_wrapper(
        augmented,
        lambda current: scipy_minimize(
            current,
            method="SLSQP",
            options=None if options is None else dict(options),
        ),
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        find_feasible_initial_point=find_feasible_initial_point,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
    )


def optimization_genetic_algorithm_wrapper(
    problem: OptimizationProblem,
    *,
    options: GeneticAlgorithmOptions | None = None,
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    find_feasible_initial_point: bool = True,
    feasible_start: FeasibleStartOptions | None = None,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
    integer_variables: object | None = None,
) -> OptimizationResult:
    """Run the genetic-algorithm workflow.

    Run the Python genetic algorithm with optional logging, recovery, and integer coordinate
    metadata.
    Retain recovery evidence separately from the main population result.
    An initial matrix with shape ``(0, n_variables)`` requests a generated population.
    Such a request skips initial feasibility preparation and retains unavailable recovery evidence.
    Independently qualify the returned design against the original problem restrictions.
    Population operators explore several candidates while the shared wrapper controls prepare and
    record the solve.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : GeneticAlgorithmOptions | None
        Population size, convergence, crossover, mutation, random number generator, and stopping
        settings; Python defaults are constructed when omitted.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    log_history_limit : int | None
        Maximum retained callback calls in each result log; None retains all calls.
        Evaluation counters include discarded records.
    find_feasible_initial_point : bool
        Whether to attempt violation reduction before the main solve.
        The main solver uses the returned candidate even if recovery does not satisfy the original
        constraints.
    feasible_start : FeasibleStartOptions | None
        Scoped recovery settings and independent budget; omitted uses defaults.
        The main population generator is reused when recovery has no generator.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.
    integer_variables : object | None
        Unique zero-based (first index is 0) columns projected to integer values by the augmented
        problem.

    Returns
    -------
    OptimizationResult
        Genetic-algorithm population result with optional evaluation logs and
        a retained feasible-start recovery result.
    """

    augmented = _with_wrapper_metadata(
        problem,
        inequality_matrix=inequality_matrix,
        inequality_rhs=inequality_rhs,
        equality_matrix=equality_matrix,
        equality_rhs=equality_rhs,
        integer_variables=integer_variables,
    )
    return _run_scalar_wrapper(
        augmented,
        lambda current: genetic_algorithm(current, options=options),
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        find_feasible_initial_point=find_feasible_initial_point,
        feasible_start=feasible_start,
        return_best_feasible=False,
        recovery_generator=None if options is None else options.generator,
    )


def optimization_pattern_search_wrapper(
    problem: OptimizationProblem,
    *,
    options: PatternSearchOptions | None = None,
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    find_feasible_initial_point: bool = True,
    feasible_start: FeasibleStartOptions | None = None,
    return_best_feasible: bool = True,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
) -> OptimizationResult:
    """Run the bounded pattern-search workflow.

    Run Python bounded pattern search with optional logging, recovery, and retained feasible
    candidate selection.
    Forward linear metadata through the common problem representation.
    The polling algorithm remains independent of these workflow preparation policies.

    Linear constraints may be supplied either on ``problem`` or through these
    convenience keywords, as in the sibling
    ``optimization_constrained_local_wrapper``/``optimization_genetic_algorithm_wrapper`` convenience
    surface.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : PatternSearchOptions | None
        Mesh expansion/contraction, polling, convergence, random number generator, and stopping
        settings; Python defaults are used when omitted.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    log_history_limit : int | None
        Maximum retained callback calls in each result log; None retains all calls.
        Evaluation counters include discarded records.
    find_feasible_initial_point : bool
        Whether to attempt violation reduction before the main solve.
        The main solver uses the returned candidate even if recovery does not satisfy the original
        constraints.
    feasible_start : FeasibleStartOptions | None
        Scoped recovery settings and independent budget; omitted uses defaults.
        The main population generator is reused when recovery has no generator.
    return_best_feasible : bool
            Select the best retained feasible candidate when it improves the result or replaces an
        infeasible final candidate.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.

    Returns
    -------
    OptimizationResult
        Pattern-search result with optional evaluation logs and feasible-start
        recovery; may report the best retained feasible design when requested.
    """

    augmented = _with_wrapper_metadata(
        problem,
        inequality_matrix=inequality_matrix,
        inequality_rhs=inequality_rhs,
        equality_matrix=equality_matrix,
        equality_rhs=equality_rhs,
    )
    return _run_scalar_wrapper(
        augmented,
        lambda current: pattern_search(current, options=options),
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        find_feasible_initial_point=find_feasible_initial_point,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
    )


@account_evaluations
def optimization_pattern_search_local_wrapper(
    problem: OptimizationProblem,
    *,
    pattern_search_options: PatternSearchOptions | None = None,
    local_solver_options: Mapping[str, object] | None = None,
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    find_feasible_initial_point: bool = True,
    feasible_start: FeasibleStartOptions | None = None,
    return_best_feasible: bool = True,
) -> SequentialOptimizationResult:
    """Run pattern search and refine its result with Sequential Least Squares Programming (SLSQP).

    Run Python pattern search first, then use its returned design as the SLSQP refinement start.
    Retain both phase results and merge available counts and callback logs.
    The top-level candidate and status describe the final refinement phase.
    Offset refinement history identifiers by completed search iterations in the combined result.
    Each phase result keeps its original history identifiers, including sparse retained records.

    Both phase results are retained. The normalized top-level fields describe
    the local-refinement result.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    pattern_search_options : PatternSearchOptions | None
        Global mesh-search settings; Python defaults are used when omitted.
    local_solver_options : Mapping[str, object] | None
        Dictionary-like setting names and values. SciPy SLSQP settings for the local refinement
        phase.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    log_history_limit : int | None
        Maximum retained callback calls in each result log; None retains all calls.
        Evaluation counters include discarded records.
    find_feasible_initial_point : bool
        Whether to attempt violation reduction before the main solve.
        The main solver uses the returned candidate even if recovery does not satisfy the original
        constraints.
    feasible_start : FeasibleStartOptions | None
        Scoped recovery settings and independent budget; omitted uses defaults.
        The main population generator is reused when recovery has no generator.
    return_best_feasible : bool
            Select the best retained feasible candidate when it improves the result or replaces an
        infeasible final candidate.

    Returns
    -------
    SequentialOptimizationResult
        Combined result normalized to the refinement optimum/status, with
        summed counts, merged histories/logs, and both phase results retained.
    """

    search = optimization_pattern_search_wrapper(
        problem,
        options=pattern_search_options,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        find_feasible_initial_point=find_feasible_initial_point,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
    )
    refinement_problem = _problem_with_initial(problem, search.point)
    refinement = optimization_constrained_local_wrapper(
        refinement_problem,
        options=local_solver_options,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        find_feasible_initial_point=find_feasible_initial_point,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
    )
    return SequentialOptimizationResult(
        problem=problem,
        point=refinement.point.copy(),
        objective_value=refinement.objective_value,
        status=refinement.status,
        success=refinement.success,
        message=refinement.message,
        n_iterations=search.n_iterations + refinement.n_iterations,
        counts=EvaluationCounts(
            objective=search.counts.objective + refinement.counts.objective,
            constraints=search.counts.constraints + refinement.counts.constraints,
            gradient=_sum_available_counts(search.counts.gradient, refinement.counts.gradient),
            hessian=_sum_available_counts(search.counts.hessian, refinement.counts.hessian),
            subproblems=search.counts.subproblems + refinement.counts.subproblems,
        ),
        initial_point=search.initial_point.copy(),
        initial_objective_value=search.initial_objective_value,
        history=(
            *search.history,
            *(
                replace(item, iteration=search.n_iterations + item.iteration)
                for item in refinement.history
            ),
        ),
        objective_log=_merge_objective_logs(
            search.objective_log, refinement.objective_log, history_limit=log_history_limit
        ),
        constraint_log=_merge_constraint_logs(
            search.constraint_log, refinement.constraint_log, history_limit=log_history_limit
        ),
        search_result=search,
        refinement_result=refinement,
    )


@account_evaluations
def optimization_pareto_search_wrapper(
    problem: OptimizationProblem,
    *,
    options: ParetoSearchOptions | None = None,
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    find_feasible_initial_point: bool = True,
    feasible_start: FeasibleStartOptions | None = None,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
) -> MultiobjectiveOptimizationResult:
    """Run Pareto search over a bounded design space.

    Run Python Pareto search with optional callback logs and initial feasibility recovery.
    When requested, check every initial point and recover a start if any point is infeasible.
    An initial matrix with shape ``(0, n_variables)`` requests a generated population and skips
    initial feasibility preparation. The generated archive is qualified before return.
    Preserve the returned nondominated archive because multiple objectives do not define one
    selected optimum.

    Linear constraints may be carried by ``problem`` or supplied through the
    convenience keywords.  When requested, every initial point is checked and
    an aggregate-violation problem is solved before the Pareto phase if any
    initial point is infeasible.  The recovered point and complete feasibility
    result remain available on the returned typed result.
    Recovery is an attempt, not a feasibility certificate. The Pareto phase still uses its returned
    candidate.
    Check original residuals separately from the auxiliary recovery result feasibility flag.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ParetoSearchOptions | None
        Population, offspring, crossover/mutation, archive convergence, random number generator,
        and stopping settings; Python defaults are used when omitted.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    log_history_limit : int | None
        Maximum retained callback calls in each result log; None retains all calls.
        Evaluation counters include discarded records.
    find_feasible_initial_point : bool
        Whether to attempt violation reduction before the main solve.
        The main solver uses the returned candidate even if recovery does not satisfy the original
        constraints.
    feasible_start : FeasibleStartOptions | None
        Scoped recovery settings and independent budget; omitted uses defaults.
        The main population generator is reused when recovery has no generator.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Pareto archive, objective vectors, final population/constraints,
        iteration trace, optional call logs, and feasible-start recovery result.
    """

    if not isinstance(log_evaluations, bool) or not isinstance(find_feasible_initial_point, bool):
        raise TypeError("wrapper policy options must be booleans.")
    augmented = _with_wrapper_metadata(
        problem,
        inequality_matrix=inequality_matrix,
        inequality_rhs=inequality_rhs,
        equality_matrix=equality_matrix,
        equality_rhs=equality_rhs,
    )

    prepared, objective_logger, constraint_logger = _logged_problem(
        augmented, enabled=log_evaluations, history_limit=log_history_limit
    )
    feasibility: OptimizationResult | None = None
    if find_feasible_initial_point:
        prepared, feasibility = _find_feasible_initial(
            prepared,
            all_initial_points_must_be_feasible=True,
            options=feasible_start,
            generator=None if options is None else options.generator,
        )
    result = pareto_search(prepared, options=options)
    return replace(
        result,
        problem=augmented,
        initial_feasible_design=prepared.initial_design.copy(),
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        constraint_violation_feasible=(
            None if feasibility is None else feasibility.objective_value
        ),
        feasibility_result=feasibility,
    )


def nonlinear_constraint_violation(
    points: object,
    constraints: NonlinearConstraints,
    *,
    equality_penalty_factor: float = 1.0,
) -> FloatArray:
    """Return the positive inequality plus squared equality violation.

    Return positive inequality residual sums plus weighted squared equality residual sums for every
    design row.
    A nonnegative equality weight scales only the equality contribution.
    Feasible inequalities contribute zero, while squared equalities measure deviations of either
    sign.

    Parameters
    ----------
    points : object
        Design points with one sample per row to evaluate.
    constraints : NonlinearConstraints
        Constraint provider whose evaluate method calculates residuals for the supplied design rows.
    equality_penalty_factor : float
        Nonnegative multiplier applied to the sum of squared equality residuals.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of positive inequality residuals plus the weighted sum of squared
        equality residuals for each sample.
    """

    if equality_penalty_factor < 0.0 or not np.isfinite(equality_penalty_factor):
        raise ValueError("equality_penalty_factor must be finite and nonnegative.")
    values = constraints.evaluate(points)
    inequality = np.sum(np.maximum(values.inequality, 0.0), axis=1)
    equality = equality_penalty_factor * np.sum(values.equality**2, axis=1)
    return np.asarray(inequality + equality, dtype=np.float64)


def _with_wrapper_metadata(
    problem: OptimizationProblem,
    *,
    inequality_matrix: object | None,
    inequality_rhs: object | None,
    equality_matrix: object | None,
    equality_rhs: object | None,
    integer_variables: object | None = None,
) -> OptimizationProblem:
    """Add wrapper-style linear and integer metadata to a typed problem.

    Return the problem unchanged when no override is supplied; otherwise rebuild it with linear or
    integer metadata.
    Reject linear constraints supplied both in the problem and through named arguments to avoid
    duplicate
    residual sources.
    """

    has_linear_override = any(
        value is not None
        for value in (inequality_matrix, inequality_rhs, equality_matrix, equality_rhs)
    )
    if not has_linear_override and integer_variables is None:
        return problem
    if has_linear_override and problem.linear_constraints is not None:
        raise ValueError(
            "linear constraints must be supplied either on problem or through wrapper keywords."
        )
    linear = (
        problem.linear_constraints
        if not has_linear_override
        else LinearConstraints(
            dimension=problem.bounds.dimension,
            inequality_matrix=None
            if inequality_matrix is None
            else _as_real_array(inequality_matrix, name="inequality_matrix"),
            inequality_rhs=None
            if inequality_rhs is None
            else _as_real_array(inequality_rhs, name="inequality_rhs"),
            equality_matrix=None
            if equality_matrix is None
            else _as_real_array(equality_matrix, name="equality_matrix"),
            equality_rhs=None
            if equality_rhs is None
            else _as_real_array(equality_rhs, name="equality_rhs"),
        )
    )
    return OptimizationProblem(
        objective=problem.objective,
        initial_design=problem.initial_design,
        bounds=problem.bounds,
        constraints=problem.constraints,
        linear_constraints=linear,
        integer_variables=(
            problem.integer_variables
            if integer_variables is None
            else np.asarray(integer_variables)
        ),
        name=problem.name,
        evaluation_budget=problem.evaluation_budget,
    )


def _problem_with_initial(problem: OptimizationProblem, initial: object) -> OptimizationProblem:
    """Rebuild a problem with one initial point without duplicating linear residuals.

    Rebuild the problem with a supplied initial design and its existing objective, constraints,
    bounds, and metadata.
    The constructor preserves source separation so copied linear constraints are not added twice.
    """

    return OptimizationProblem(
        objective=problem.objective,
        initial_design=_as_real_array(initial, name="initial_design"),
        bounds=problem.bounds,
        constraints=problem.constraints,
        linear_constraints=problem.linear_constraints,
        integer_variables=problem.integer_variables,
        name=problem.name,
        evaluation_budget=problem.evaluation_budget,
    )


def _logged_problem(
    problem: OptimizationProblem, *, enabled: bool, history_limit: int | None = None
) -> tuple[OptimizationProblem, ObjectiveLogger | None, ConstraintLogger | None]:
    """Create an instance-local logged view of a problem when requested.

    Return the original problem when logging is disabled. Otherwise create independent objective and
    nonlinear constraint loggers.
    Keep affine (linear terms plus a constant) constraints as coefficient arithmetic and
    preserve the nonlinear source tolerance.
    """

    if not enabled:
        return problem, None, None
    objective_logger = ObjectiveLogger(problem.objective, history_limit=history_limit)
    original_constraints = problem.constraints
    if original_constraints is not None and isinstance(
        original_constraints.combined, _CombinedConstraints
    ):
        original_constraints = original_constraints.combined.nonlinear
    constraint_logger = (
        None
        if original_constraints is None
        else ConstraintLogger(original_constraints, history_limit=history_limit)
    )
    if constraint_logger is None or original_constraints is None:
        constraints = None
    else:
        constraints = NonlinearConstraints(
            combined=constraint_logger,
            tolerance=original_constraints.tolerance,
        )
    logged = OptimizationProblem(
        objective=objective_logger,
        initial_design=problem.initial_design,
        bounds=problem.bounds,
        constraints=constraints,
        linear_constraints=problem.linear_constraints,
        integer_variables=problem.integer_variables,
        name=problem.name,
        evaluation_budget=problem.evaluation_budget,
    )
    return logged, objective_logger, constraint_logger


def _find_feasible_initial(
    problem: OptimizationProblem,
    *,
    all_initial_points_must_be_feasible: bool = False,
    options: FeasibleStartOptions | None = None,
    generator: np.random.Generator | None = None,
) -> tuple[OptimizationProblem, OptimizationResult | None]:
    """Minimize aggregate violation when a start exceeds the configured tolerance.

    Use an accepted initial row when available under the requested initial-population policy.
    Otherwise choose the initial row with the smallest sum of positive inequalities
    and absolute equalities.
    Minimize positive inequalities plus squared equalities from that row during recovery.
    The initial ranking and the recovery objective therefore use distinct equality measures.
    Use Sequential Least Squares Programming (SLSQP) for continuous recovery.
    Use SciPy differential evolution for integer recovery.
    Return the original constrained problem with the selected recovery point as its new start.
    Also return the auxiliary violation problem result and its termination evidence.
    That result tests its bound domain; it does not certify the original residual constraints.
    The caller continues from the returned point even when recovery stops without finding
    feasibility.
    """

    controls = FeasibleStartOptions() if options is None else options
    if not isinstance(controls, FeasibleStartOptions):
        raise TypeError("feasible_start must be FeasibleStartOptions or None.")
    effective_generator = controls.generator if controls.generator is not None else generator
    controls = replace(controls, generator=effective_generator)
    if problem.initial_design.shape[0] == 0:
        return problem, None
    if problem.constraints is None:
        return problem, None
    initial_values = problem.constraints.evaluate(problem.initial_design)
    acceptance_limits = np.concatenate(
        (
            np.asarray(initial_values.inequality_tolerance).reshape(-1),
            np.asarray(initial_values.equality_tolerance).reshape(-1),
        )
    )
    tolerance = float(np.min(acceptance_limits)) if acceptance_limits.size else 1e-6
    feasible_indices = np.flatnonzero(initial_values.feasible())
    if all_initial_points_must_be_feasible and feasible_indices.size == len(problem.initial_design):
        return problem, None
    if not all_initial_points_must_be_feasible and feasible_indices.size:
        return _problem_with_initial(problem, problem.initial_design[feasible_indices[0]]), None

    constraints = problem.constraints

    def violation(points: FloatArray) -> FloatArray:
        """Evaluate the aggregate constraint violation.

        Return a nonnegative aggregate for each candidate by summing positive inequalities and
        squared equalities.
        The preparation problem minimizes this scalar to reduce original constraint violations.

        Parameters
        ----------
        points : FloatArray
            Design points with one sample per row to evaluate.

        Returns
        -------
        ndarray of shape (n_samples,)
            Sum of positive inequality residuals and squared equality residuals
            for each candidate point.
        """
        values = constraints.evaluate(points)
        inequality = np.sum(np.maximum(values.inequality, 0.0), axis=1)
        equality = np.sum(values.equality**2, axis=1)
        return np.asarray(inequality + equality, dtype=np.float64)

    initial_violation = initial_values.violation()
    best_initial = int(np.argmin(initial_violation))
    feasibility_problem = OptimizationProblem(
        objective=violation,
        initial_design=problem.initial_design[best_initial],
        bounds=problem.bounds,
        integer_variables=problem.integer_variables,
        name="initial_feasibility",
        evaluation_budget=controls.evaluation_budget,
    )
    if problem.has_integer_variables:
        feasibility = scipy_differential_evolution(
            feasibility_problem,
            options={
                "maxiter": controls.integer_max_iterations,
                "popsize": controls.integer_population_size,
                "polish": controls.integer_polish,
            },
            seed=effective_generator,
        )
    else:
        feasibility = scipy_minimize(
            feasibility_problem,
            method="SLSQP",
            options={
                "maxiter": controls.continuous_max_iterations,
                "ftol": max(tolerance, 1e-12),
                "disp": False,
            },
        )
    feasibility = replace(feasibility, feasibility_options=controls)
    return _problem_with_initial(problem, feasibility.point), feasibility


@account_evaluations
def _run_scalar_wrapper(
    problem: OptimizationProblem,
    solver: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    find_feasible_initial_point: bool,
    return_best_feasible: bool,
    feasible_start: FeasibleStartOptions | None = None,
    recovery_generator: np.random.Generator | None = None,
) -> OptimizationResult:
    """Apply common logging, feasible-start, and best-feasible wrapper behavior.

    Validate policy controls, prepare logging and optional recovery, then invoke the scalar solver.
    Attach logs and recovery evidence and optionally select a retained feasible candidate.
    A shared workflow keeps scalar wrappers consistent while their solver algorithms remain
    separate.
    """

    if (
        not isinstance(log_evaluations, bool)
        or not isinstance(find_feasible_initial_point, bool)
        or not isinstance(return_best_feasible, bool)
    ):
        raise TypeError("wrapper policy options must be booleans.")
    if feasible_start is not None and not isinstance(feasible_start, FeasibleStartOptions):
        raise TypeError("feasible_start must be FeasibleStartOptions or None.")
    prepared, objective_logger, constraint_logger = _logged_problem(
        problem, enabled=log_evaluations, history_limit=log_history_limit
    )
    feasibility: OptimizationResult | None = None
    if find_feasible_initial_point:
        prepared, feasibility = _find_feasible_initial(
            prepared, options=feasible_start, generator=recovery_generator
        )
    result = solver(prepared)
    result = replace(
        result,
        problem=problem,
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        feasibility_result=feasibility,
        feasibility_options=None if feasibility is None else feasibility.feasibility_options,
    )
    return _return_best_feasible(problem, result) if return_best_feasible else result


def _return_best_feasible(
    problem: OptimizationProblem, result: OptimizationResult
) -> OptimizationResult:
    """Select the best feasible design among the start, retained history, and final result.

    Compare the scalar objectives of these candidates and check their constraints and bounds.
    Choose a feasible candidate when it improves the result or replaces an infeasible result.
    Evaluate the candidate constraints in one batch. Reuse those residuals for the final-design
    check and for the residual record of a selected design.

    Evaluation logs are observations and add no candidates.
    Thus a logged run returns the same design, objective, and counts as an unlogged run.
    Retained history limits which earlier candidates remain available for selection.
    """

    points = [result.initial_point, *(item.point for item in result.history), result.point]
    values = [
        result.initial_objective_value,
        *(item.objective_value for item in result.history),
        result.objective_value,
    ]
    samples = as_points(_as_real_array(points, name="points"), dimension=problem.bounds.dimension)
    objectives = _as_real_array(values, name="values").reshape(-1)
    if objectives.size != samples.shape[0]:
        return result
    residuals = (
        ConstraintValues.empty(samples.shape[0])
        if problem.constraints is None
        else problem.constraints.evaluate(samples)
    )
    satisfies_constraints = residuals.feasible()
    feasible = satisfies_constraints & problem.bounds.contains(samples)
    if not np.any(feasible):
        return result
    indices = np.flatnonzero(feasible)
    best = int(indices[np.argmin(objectives[feasible])])
    # The final result is the last candidate row.
    if objectives[best] >= result.objective_value and satisfies_constraints[-1]:
        return result
    selected = replace(
        result,
        point=samples[best].copy(),
        objective_value=float(objectives[best]),
        message=result.message + " Selected the best retained feasible design.",
    )
    if isinstance(selected, (PatternSearchResult, ConstrainedOptimizationResult)):
        return replace(
            selected,
            final_constraints=ConstraintValues(
                residuals.inequality[best : best + 1],
                residuals.equality[best : best + 1],
                residuals.inequality_tolerance,
                residuals.equality_tolerance,
            ),
        )
    return selected


def _sum_available_counts(left: int | None, right: int | None) -> int | None:
    """Combine sequential work counts while preserving unavailable evidence.

    Add two known work counts, or return None if either count is unavailable.
    Missing evidence must not become a numeric estimate for the combined phases.
    """
    return None if left is None or right is None else left + right
