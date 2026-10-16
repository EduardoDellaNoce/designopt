"""Apply the workflow options of ``solve`` around one selected solver.

``solve`` calls these workflows when a caller requests evaluation logging, feasible-start recovery,
best-feasible selection, or a refinement phase. Each workflow runs the selected solver unchanged
and adds one policy before or after it:

- Evaluation logging wraps the objective and constraint callbacks with call recorders.
- Feasible-start recovery minimizes the constraint violation before the main solver starts.
- Best-feasible selection compares the start, the retained history, and the final design.
  When it returns an earlier design, the status describes that design and ``solver_status`` keeps
  the termination of the solver run.
- Refinement starts a second scalar solver from the design that the first solver returns.

Evaluation logs only record callback calls. They do not change the returned design or the counts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from designopt.point._accounting import account_evaluations
from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.methods.pattern_search import PatternSearchResult
from designopt.point.options import FeasibleStartOptions
from designopt.point.problem import (
    ConstraintValues,
    FloatArray,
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
    OptimizationStatus,
    SequentialOptimizationResult,
)
from designopt.point.workflow_logging import (
    ConstraintLogger,
    ObjectiveLogger,
    _merge_constraint_logs,
    _merge_objective_logs,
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


def _run_scalar_workflow(
    problem: OptimizationProblem,
    run: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    return_best_feasible: bool,
    recovery_generator: np.random.Generator | None,
) -> OptimizationResult:
    """Run one scalar solver with the requested logging, recovery, and selection policies.

    Without recovery and selection, wrap only the callbacks with loggers and call the solver.
    The solver counts its own callback work, so a logged run reports the same design and counts as
    a plain solver call.
    With recovery or selection, count recovery, the main solve, and selection as one solver call.
    """
    if feasible_start is None and not return_best_feasible:
        logged, objective_logger, constraint_logger = _logged_problem(
            problem, enabled=log_evaluations, history_limit=log_history_limit
        )
        return replace(
            run(logged),
            problem=problem,
            objective_log=None if objective_logger is None else objective_logger.history,
            constraint_log=None if constraint_logger is None else constraint_logger.history,
        )
    return _run_scalar_policies(
        problem,
        run,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        recovery_generator=recovery_generator,
    )


@account_evaluations
def _run_scalar_policies(
    problem: OptimizationProblem,
    run: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    return_best_feasible: bool,
    recovery_generator: np.random.Generator | None,
) -> OptimizationResult:
    """Recover a feasible start, run the solver, and select the best retained feasible design.

    The accounting decorator counts every callback row of these steps and qualifies the returned
    design. The loggers wrap the counted callbacks inside this call. Thus the logs record the
    recovery and main-solver calls but not the selection and final-check calls.
    Recovery evidence stays on the result. ``feasible_start=None`` skips recovery.
    """
    prepared, objective_logger, constraint_logger = _logged_problem(
        problem, enabled=log_evaluations, history_limit=log_history_limit
    )
    feasibility: OptimizationResult | None = None
    if feasible_start is not None:
        prepared, feasibility = _find_feasible_initial(
            prepared, options=feasible_start, generator=recovery_generator
        )
    result = replace(
        run(prepared),
        problem=problem,
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        feasibility_result=feasibility,
        feasibility_options=None if feasibility is None else feasibility.feasibility_options,
    )
    return _return_best_feasible(problem, result) if return_best_feasible else result


@account_evaluations
def _run_sequential_workflow(
    problem: OptimizationProblem,
    search_run: Callable[[OptimizationProblem], OptimizationResult],
    refinement_run: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    return_best_feasible: bool,
    search_generator: np.random.Generator | None,
    refinement_generator: np.random.Generator | None,
) -> SequentialOptimizationResult:
    """Run a search solver, then refine its returned design with a second scalar solver.

    Apply the same workflow policies to both phases. The refinement phase starts from the design
    that the search phase returns. Retain both phase results and merge available counts and
    callback logs. The top-level design and status describe the final refinement phase.
    Offset refinement history identifiers by completed search iterations in the combined result.
    Each phase result keeps its original history identifiers, including sparse retained records.
    """
    search = _run_scalar_workflow(
        problem,
        search_run,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        recovery_generator=search_generator,
    )
    refinement = _run_scalar_workflow(
        _problem_with_initial(problem, search.point),
        refinement_run,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        recovery_generator=refinement_generator,
    )
    return SequentialOptimizationResult(
        problem=problem,
        point=refinement.point.copy(),
        objective_value=refinement.objective_value,
        status=refinement.status,
        solver_status=refinement.solver_status,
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
def _run_pareto_workflow(
    problem: OptimizationProblem,
    run: Callable[[OptimizationProblem], MultiobjectiveOptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    recovery_generator: np.random.Generator | None,
) -> MultiobjectiveOptimizationResult:
    """Run a Pareto solver with optional callback logs and initial feasibility recovery.

    Recovery checks every initial point and recovers one start if any point is infeasible.
    An initial matrix with shape ``(0, n_variables)`` requests a generated population and skips
    recovery. The solver qualifies the generated archive before return.
    Keep the complete nondominated archive because multiple objectives do not define one selected
    optimum. The accounting decorator adds no final check for an archive, so logging changes no
    count. Recovery is an attempt, not a feasibility certificate: the Pareto phase starts from its
    returned candidate. Check original residuals separately from the auxiliary recovery result.
    """
    prepared, objective_logger, constraint_logger = _logged_problem(
        problem, enabled=log_evaluations, history_limit=log_history_limit
    )
    feasibility: OptimizationResult | None = None
    if feasible_start is not None:
        prepared, feasibility = _find_feasible_initial(
            prepared,
            all_initial_points_must_be_feasible=True,
            options=feasible_start,
            generator=recovery_generator,
        )
    return replace(
        run(prepared),
        problem=problem,
        initial_feasible_design=prepared.initial_design.copy(),
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        constraint_violation_feasible=(
            None if feasibility is None else feasibility.objective_value
        ),
        feasibility_result=feasibility,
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
    options: FeasibleStartOptions,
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

    effective_generator = options.generator if options.generator is not None else generator
    controls = replace(options, generator=effective_generator)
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


def _return_best_feasible(
    problem: OptimizationProblem, result: OptimizationResult
) -> OptimizationResult:
    """Select the best feasible design among the start, retained history, and final result.

    Compare the scalar objectives of these candidates and check their constraints and bounds.
    Choose a feasible candidate when it improves the result or replaces an infeasible result.
    Evaluate the candidate constraints in one batch. Reuse those residuals for the final-design
    check and for the residual record of a selected design.

    A selected design gets status BEST_FEASIBLE_SELECTED and success False. The solver did not
    stop at that design, so its termination is not a convergence certificate for it.
    ``solver_status`` keeps the termination of the solver run, for example INFEASIBLE when the
    solver converged to a design that violates the constraints. This separation keeps the
    backend output apart from the returned-design status.
    A result without selection keeps its status, success, and solver status.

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
        status=OptimizationStatus.BEST_FEASIBLE_SELECTED,
        solver_status=result.solver_status,
        success=False,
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
