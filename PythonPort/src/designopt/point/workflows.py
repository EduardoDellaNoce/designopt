"""High-level solver dispatch, evaluation logging, and mapped-design workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from inspect import Parameter, signature
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.evaluation import ScoreFunction, ScoreOptions, deficit_to_label_score
from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.bayesian import bayesian_optimization
from designopt.point.constrained import (
    method_of_moving_asymptotes,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from designopt.point.local import (
    conjugate_gradient,
    modified_newton,
    quasi_newton,
    steepest_descent,
)
from designopt.point.multiobjective import pareto_search
from designopt.point.options import (
    BayesianOptions,
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    LocalOptions,
    MmaOptions,
    ModifiedNewtonOptions,
    ParetoSearchOptions,
    ParticleSwarmOptions,
    PatternSearchOptions,
    SamplingOptions,
    SlpOptions,
    SqpOptions,
)
from designopt.point.pattern import pattern_search
from designopt.point.population import (
    differential_evolution,
    genetic_algorithm,
    particle_swarm,
)
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    LinearConstraints,
    NonlinearConstraints,
    ObjectiveFunction,
    OptimizationProblem,
    as_points,
)
from designopt.point.results import (
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    SequentialOptimizationResult,
)
from designopt.point.sampling import sampling_optimization

type SolverOptions = (
    LocalOptions
    | ModifiedNewtonOptions
    | GeneticAlgorithmOptions
    | DifferentialEvolutionOptions
    | ParticleSwarmOptions
    | SamplingOptions
    | BayesianOptions
    | SlpOptions
    | SqpOptions
    | MmaOptions
    | PatternSearchOptions
    | ParetoSearchOptions
    | Mapping[str, object]
)
type SolverResult = OptimizationResult | MultiobjectiveOptimizationResult
type SolverFunction = Callable[..., SolverResult]
type SolverCallStyle = Literal["auto", "problem", "unconstrained", "constrained", "custom"]


class ResponseMapping(Protocol):
    """Bottom-up mapping interface used by the mapped-design workflow."""

    def response(self, samples: FloatArray) -> object:
        """Return performance, physical feasibility, and optional metadata.

        Parameters
        ----------
        samples : FloatArray
            Sample-major design points or recorded evaluations.

        Returns
        -------
        object
            Two- or three-item ``(performance, physical_feasibility[, metadata])``
            response, or an object exposing equivalent measure/deficit fields.

        """


class DeficitEvaluator(Protocol):
    """Design-evaluator interface used by performance-score optimization."""

    def evaluate(self, samples: FloatArray) -> object:
        """Return an object or tuple containing performance and physical deficits.

        Parameters
        ----------
        samples : FloatArray
            Sample-major design points or recorded evaluations.

        Returns
        -------
        object
            Deficit response exposing performance and physical-feasibility
            arrays with one row per input sample, plus optional metadata.

        """


@runtime_checkable
class _DeficitResponse(Protocol):
    """Store normalized performance-deficit and physical-feasibility arrays."""

    performance_deficit: object
    physical_feasibility_deficit: object
    metadata: object | None


@runtime_checkable
class _MeasureResponse(Protocol):
    """Store normalized performance-measure and physical-feasibility arrays."""

    performance_measure: object
    physical_feasibility_measure: object
    metadata: object | None


@dataclass(frozen=True, slots=True)
class ObjectiveLog(ImmutableArrayRecord):
    """Exact and flattened objective-call history.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Stored inputs.
    values : tuple[FloatArray, ...]
        Responses corresponding to the recorded samples.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[FloatArray, ...]

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_dimensions)
            Inputs from all logged calls, concatenated in call order.

        """

        return _stack_history(self.inputs)

    @property
    def objectives(self) -> FloatArray:
        """All logged objective outputs concatenated with samples in rows.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_objectives)
            Objective rows normalized and concatenated in call order.

        """

        normalized: list[FloatArray] = []
        for inputs, values in zip(self.inputs, self.values, strict=True):
            samples = np.asarray(inputs)
            sample_count = 1 if samples.ndim == 1 else samples.shape[0]
            output = np.asarray(values, dtype=np.float64)
            if output.ndim == 0:
                output = output.reshape(1, 1)
            elif output.ndim == 1:
                output = (
                    output.reshape(sample_count, 1)
                    if output.size == sample_count
                    else output.reshape(1, -1)
                )
            normalized.append(output)
        return _stack_history(tuple(normalized))


class ObjectiveLogger:
    """Callable objective logger that keeps its call history in the instance."""

    def __init__(self, objective: ObjectiveFunction) -> None:
        if not callable(objective):
            raise TypeError("objective must be callable.")
        self.objective = objective
        self._inputs: list[FloatArray] = []
        self._values: list[FloatArray] = []

    def __call__(self, points: FloatArray) -> FloatArray | float:
        """Evaluate and retain one exact call without changing its layout."""

        samples = np.asarray(points, dtype=np.float64)
        values = np.asarray(self.objective(points), dtype=np.float64)
        self._inputs.append(samples.copy())
        self._values.append(values.copy())
        return float(values) if values.ndim == 0 else values

    @property
    def history(self) -> ObjectiveLog:
        """Return immutable copies of the exact and flattened history.

        Returns
        -------
        ObjectiveLog
            Immutable tuples preserving exact input/output call boundaries;
            flattened ``samples`` and ``objectives`` remain available as properties.

        """

        return ObjectiveLog(tuple(self._inputs), tuple(self._values))

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped objective."""

        self._inputs.clear()
        self._values.clear()


@dataclass(frozen=True, slots=True)
class ConstraintLog(ImmutableArrayRecord):
    """Exact constraint-call history.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Stored inputs.
    values : tuple[ConstraintValues, ...]
        Responses corresponding to the recorded samples.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[ConstraintValues, ...]

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_dimensions)
            Constraint inputs concatenated in call order.

        """

        return _stack_history(self.inputs)

    @property
    def inequality(self) -> FloatArray:
        """All logged inequality residuals concatenated by call.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_inequalities)
            Logged inequality residuals concatenated in call order.

        """

        return _stack_history(tuple(item.inequality for item in self.values))

    @property
    def equality(self) -> FloatArray:
        """All logged equality residuals concatenated by call.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_equalities)
            Logged equality residuals concatenated in call order.

        """

        return _stack_history(tuple(item.equality for item in self.values))


class ConstraintLogger:
    """Callable, instance-local constraint logger with exact call boundaries."""

    def __init__(self, constraints: NonlinearConstraints) -> None:
        if not isinstance(constraints, NonlinearConstraints):
            raise TypeError("constraints must be NonlinearConstraints.")
        self.constraints = constraints
        self._inputs: list[FloatArray] = []
        self._values: list[ConstraintValues] = []

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate and retain one constraint call."""

        samples = as_points(points)
        values = self.constraints.evaluate(samples)
        self._inputs.append(samples.copy())
        self._values.append(values)
        return values.inequality.copy(), values.equality.copy()

    @property
    def history(self) -> ConstraintLog:
        """Return immutable exact and flattened constraint history.

        Returns
        -------
        ConstraintLog
            Immutable tuples preserving exact input/residual call boundaries.

        """

        return ConstraintLog(tuple(self._inputs), tuple(self._values))

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped constraints."""

        self._inputs.clear()
        self._values.clear()


@dataclass(frozen=True, slots=True)
class ResponseRecord(ImmutableArrayRecord):
    """One mapped design evaluation retained by a high-level workflow.

    Attributes
    ----------
    designs : FloatArray
        Stored designs.
    performance : FloatArray
        Stored performance.
    physical_feasibility : FloatArray
        Stored physical feasibility.
    metadata : object | None
        Stored metadata.
    """

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True)
class MappedOptimizationResult(ImmutableArrayRecord):
    """Optimization result plus reconstructed design and mapping history.

    Attributes
    ----------
    design : FloatArray
        Stored design.
    objective : float
        Objective callback or evaluated objective data.
    optimization : OptimizationResult
        Stored optimization.
    evaluations : tuple[ResponseRecord, ...]
        Stored evaluations.
    """

    design: FloatArray
    objective: float
    optimization: OptimizationResult
    evaluations: tuple[ResponseRecord, ...]


def solve(
    problem: OptimizationProblem,
    solver: str | SolverFunction = "scipy-minimize",
    *,
    options: SolverOptions | None = None,
    call_style: SolverCallStyle = "problem",
    solver_arguments: tuple[object, ...] = (),
    solver_keyword_arguments: Mapping[str, object] | None = None,
) -> SolverResult:
    """Solve a problem through one normalized, explicitly dispatched contract.

    String names select bundled solvers. Custom callables default to the native
    ``solver(problem, *, options=...)`` contract, while ``call_style`` can expose
    function-based constrained/unconstrained arguments or fully custom argument
    lists without sacrificing the typed problem model.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    solver : str | SolverFunction
        Optimization backend invoked by the workflow.
    options : SolverOptions | None
        Option dataclass required by the selected bundled solver, or a mapping
        for SciPy/custom backends; ``None`` selects that solver's defaults.
    call_style : SolverCallStyle
        Custom-solver signature route: native problem, unconstrained arrays,
        constrained arrays, fully custom, or automatic inspection.
    solver_arguments : tuple[object, ...]
        Extra positional arguments used only with a custom solver route.
    solver_keyword_arguments : Mapping[str, object] | None
        Extra keyword arguments used only with a custom solver route.

    Returns
    -------
    SolverResult
        Scalar :class:`OptimizationResult` or Pareto result returned by the
        selected backend, including its native termination status and histories.

    """

    if callable(solver):
        return _call_custom_solver(
            solver,
            problem,
            options=options,
            call_style=call_style,
            solver_arguments=solver_arguments,
            solver_keyword_arguments=solver_keyword_arguments,
        )
    if call_style != "problem" or solver_arguments or solver_keyword_arguments:
        raise ValueError("call_style and solver argument forwarding apply only to custom solvers.")
    name = solver.casefold().replace("_", "-")
    aliases = {
        "optimization-constrained-local-wrapper": "scipy-minimize",
        "optimization-genetic-algorithm-wrapper": "genetic-algorithm",
        "optimization-pareto-search-wrapper": "pareto-search",
        "optimization-pattern-search-wrapper": "pattern-search",
    }
    name = aliases.get(name, name)
    if problem.has_integer_variables and name not in {
        "genetic-algorithm",
        "differential-evolution",
        "particle-swarm",
        "sampling",
        "scipy-differential-evolution",
    }:
        problem.require_continuous(name)
    if name == "steepest-descent":
        return steepest_descent(problem, options=_expect(options, LocalOptions))
    if name == "conjugate-gradient":
        return conjugate_gradient(problem, options=_expect(options, LocalOptions))
    if name == "quasi-newton":
        return quasi_newton(problem, options=_expect(options, LocalOptions))
    if name == "modified-newton":
        return modified_newton(problem, options=_expect(options, ModifiedNewtonOptions))
    if name == "genetic-algorithm":
        return genetic_algorithm(problem, options=_expect(options, GeneticAlgorithmOptions))
    if name == "differential-evolution":
        return differential_evolution(
            problem, options=_expect(options, DifferentialEvolutionOptions)
        )
    if name == "particle-swarm":
        return particle_swarm(problem, options=_expect(options, ParticleSwarmOptions))
    if name == "sampling":
        return sampling_optimization(problem, options=_expect(options, SamplingOptions))
    if name == "bayesian":
        return bayesian_optimization(problem, options=_expect(options, BayesianOptions))
    if name == "slp":
        return sequential_linear_programming(problem, options=_expect(options, SlpOptions))
    if name == "sqp":
        return sequential_quadratic_programming(problem, options=_expect(options, SqpOptions))
    if name == "mma":
        return method_of_moving_asymptotes(problem, options=_expect(options, MmaOptions))
    if name == "pattern-search":
        return pattern_search(problem, options=_expect(options, PatternSearchOptions))
    if name == "pareto-search":
        return pareto_search(problem, options=_expect(options, ParetoSearchOptions))
    if name == "scipy-minimize":
        return scipy_minimize(problem, options=_mapping_options(options))
    if name == "scipy-differential-evolution":
        return scipy_differential_evolution(problem, options=_mapping_options(options))
    supported = (
        "steepest-descent, conjugate-gradient, quasi-newton, modified-newton, "
        "genetic-algorithm, differential-evolution, particle-swarm, sampling, "
        "bayesian, slp, sqp, mma, pattern-search, pareto-search, scipy-minimize, "
        "scipy-differential-evolution"
    )
    raise ValueError(f"unknown solver {solver!r}; supported names are {supported}.")


def optimization_constrained_local_wrapper(
    problem: OptimizationProblem,
    *,
    options: Mapping[str, object] | None = None,
    log_evaluations: bool = False,
    find_feasible_initial_point: bool = True,
    return_best_feasible: bool = True,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
) -> OptimizationResult:
    """Run SciPy constrained local optimization with the toolbox workflow rules.

    Linear constraints may be supplied either on ``problem`` or through these
    convenience keywords. Evaluation logs, feasible-start recovery, and
    best-feasible return behavior use no persistent
    global state.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : Mapping[str, object] | None
        Options forwarded to SciPy SLSQP; ``None`` uses SciPy defaults.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    find_feasible_initial_point : bool
        Whether to repair an infeasible initial design before optimization.
    return_best_feasible : bool
        Return the best feasible history point when termination is unsuccessful.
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
        call logs attached; may be replaced by the best logged feasible point.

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
        find_feasible_initial_point=find_feasible_initial_point,
        return_best_feasible=return_best_feasible,
    )


def optimization_genetic_algorithm_wrapper(
    problem: OptimizationProblem,
    *,
    options: GeneticAlgorithmOptions | None = None,
    log_evaluations: bool = False,
    find_feasible_initial_point: bool = True,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
    integer_variables: object | None = None,
) -> OptimizationResult:
    """Run the native genetic algorithm with the toolbox workflow rules.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : GeneticAlgorithmOptions | None
        Population size, convergence, crossover, mutation, RNG, and stopping
        settings; native defaults are constructed when omitted.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    find_feasible_initial_point : bool
        Whether to repair an infeasible initial design before optimization.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.
    integer_variables : object | None
        Unique zero-based columns projected to integer values by the augmented problem.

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
        find_feasible_initial_point=find_feasible_initial_point,
        return_best_feasible=False,
    )


def optimization_pattern_search_wrapper(
    problem: OptimizationProblem,
    *,
    options: PatternSearchOptions | None = None,
    log_evaluations: bool = False,
    find_feasible_initial_point: bool = True,
    return_best_feasible: bool = True,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
) -> OptimizationResult:
    """Run native bounded pattern search with the toolbox workflow rules.

    Linear constraints may be supplied either on ``problem`` or through these
    convenience keywords, as in the sibling
    ``optimization_constrained_local_wrapper``/``optimization_genetic_algorithm_wrapper`` convenience
    surface.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : PatternSearchOptions | None
        Mesh expansion/contraction, polling, convergence, RNG, and stopping
        settings; native defaults are used when omitted.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    find_feasible_initial_point : bool
        Whether to repair an infeasible initial design before optimization.
    return_best_feasible : bool
        Return the best feasible history point when termination is unsuccessful.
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
        recovery; may report the best logged feasible design when requested.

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
        find_feasible_initial_point=find_feasible_initial_point,
        return_best_feasible=return_best_feasible,
    )


def optimization_pattern_search_local_wrapper(
    problem: OptimizationProblem,
    *,
    pattern_search_options: PatternSearchOptions | None = None,
    local_solver_options: Mapping[str, object] | None = None,
    log_evaluations: bool = False,
    find_feasible_initial_point: bool = True,
    return_best_feasible: bool = True,
) -> SequentialOptimizationResult:
    """Run pattern search and refine its result with constrained SLSQP.

    Both phase results are retained. The normalized top-level fields describe
    the local-refinement result.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    pattern_search_options : PatternSearchOptions | None
        Global mesh-search settings; native defaults are used when omitted.
    local_solver_options : Mapping[str, object] | None
        SciPy SLSQP settings for the local refinement phase.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    find_feasible_initial_point : bool
        Whether to repair an infeasible initial design before optimization.
    return_best_feasible : bool
        Return the best feasible history point when termination is unsuccessful.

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
        find_feasible_initial_point=find_feasible_initial_point,
        return_best_feasible=return_best_feasible,
    )
    refinement_problem = _problem_with_initial(problem, search.x)
    refinement = optimization_constrained_local_wrapper(
        refinement_problem,
        options=local_solver_options,
        log_evaluations=log_evaluations,
        find_feasible_initial_point=find_feasible_initial_point,
        return_best_feasible=return_best_feasible,
    )
    return SequentialOptimizationResult(
        problem=problem,
        x=refinement.x.copy(),
        fun=refinement.fun,
        status=refinement.status,
        success=refinement.success,
        message=refinement.message,
        n_iterations=search.n_iterations + refinement.n_iterations,
        counts=EvaluationCounts(
            objective=search.counts.objective + refinement.counts.objective,
            constraints=search.counts.constraints + refinement.counts.constraints,
            gradient=search.counts.gradient + refinement.counts.gradient,
            hessian=search.counts.hessian + refinement.counts.hessian,
            subproblems=search.counts.subproblems + refinement.counts.subproblems,
        ),
        initial_x=problem.initial_design[0].copy(),
        initial_fun=search.initial_fun,
        history=(*search.history, *refinement.history),
        objective_log=_merge_objective_logs(search.objective_log, refinement.objective_log),
        constraint_log=_merge_constraint_logs(search.constraint_log, refinement.constraint_log),
        search_result=search,
        refinement_result=refinement,
    )


def optimization_pareto_search_wrapper(
    problem: OptimizationProblem,
    *,
    options: ParetoSearchOptions | None = None,
    log_evaluations: bool = False,
    find_feasible_initial_point: bool = True,
    inequality_matrix: object | None = None,
    inequality_rhs: object | None = None,
    equality_matrix: object | None = None,
    equality_rhs: object | None = None,
) -> MultiobjectiveOptimizationResult:
    """Run native bounded Pareto search with the toolbox workflow rules.

    Linear constraints may be carried by ``problem`` or supplied through the
    convenience keywords.  When requested, every initial point is checked and
    an aggregate-violation problem is solved before the Pareto phase if any
    initial point is infeasible.  The recovered point and complete feasibility
    result remain available on the returned typed result.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ParetoSearchOptions | None
        Population, offspring, crossover/mutation, archive convergence, RNG,
        and stopping settings; native defaults are used when omitted.
    log_evaluations : bool
        Whether to retain evaluated samples and responses in the result history.
    find_feasible_initial_point : bool
        Whether to repair an infeasible initial design before optimization.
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
        augmented, enabled=log_evaluations
    )
    feasibility: OptimizationResult | None = None
    if find_feasible_initial_point:
        prepared, feasibility = _find_feasible_initial(
            prepared,
            all_initial_points_must_be_feasible=True,
        )
    result = pareto_search(prepared, options=options)
    return replace(
        result,
        problem=problem,
        initial_feasible_design=prepared.initial_design.copy(),
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        constraint_violation_feasible=(None if feasibility is None else feasibility.fun),
        feasibility_result=feasibility,
    )


def nonlinear_constraint_violation(
    points: object,
    constraints: NonlinearConstraints,
    *,
    equality_penalty_factor: float = 10.0,
) -> FloatArray:
    """Return the linear-inequality plus squared-equality violation.

    Parameters
    ----------
    points : object
        Sample-major design points to evaluate.
    constraints : NonlinearConstraints
        Constraint callbacks or evaluated constraint values.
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


def optimize_quantities_of_interest(
    mapping: ResponseMapping,
    initial_design: object,
    lower: object,
    upper: object,
    objective: Callable[[FloatArray, FloatArray], FloatArray | float],
    *,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
) -> MappedOptimizationResult:
    """Optimize arbitrary quantities derived from one cached bottom-up response.

    Parameters
    ----------
    mapping : ResponseMapping
        Bottom-up response provider returning performance, physical-feasibility,
        and optional metadata for full design rows.
    initial_design : object
        Initial design point or sample-major starting population.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.
    objective : Callable[[FloatArray, FloatArray], FloatArray | float]
        Objective callback evaluated at sample-major points.
    inequality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional response-to-inequality mapper; values ``<= 0`` are feasible.
    equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional response-to-equality mapper; zero values are feasible.
    fixed_variables : object | None
        Boolean mask or zero-based indices held at their initial values.
    solver : str | SolverFunction
        Optimization backend invoked by the workflow.
    options : SolverOptions | None
        Typed options for the selected solver, or a mapping for SciPy/custom
        backends; solver defaults are used when omitted.

    Returns
    -------
    MappedOptimizationResult
        Reconstructed full optimum, scalar objective, underlying free-variable
        solver result, and every uncached bottom-up evaluation record.

    """

    initial, bounds, fixed = _workflow_inputs(initial_design, lower, upper, fixed_variables)
    cache = _ResponseCache(mapping.response, initial, fixed)

    def mapped_objective(free_points: FloatArray) -> FloatArray | float:
        """Evaluate the objective through the configured mapping.

        Parameters
        ----------
        free_points : FloatArray
            Coordinates of unconstrained nodes in sample-major form.

        Returns
        -------
        FloatArray | float
            Objective value or sample-major objective array produced from the
            cached performance and physical-feasibility response.

        """
        response = cache.evaluate(free_points)
        return objective(response.performance, response.physical_feasibility)

    constraints = _mapped_constraints(cache, inequality, equality)
    free_problem = OptimizationProblem(
        objective=mapped_objective,
        initial_design=initial[:, ~fixed],
        bounds=Bounds(bounds.lower[~fixed], bounds.upper[~fixed]),
        constraints=constraints,
    )
    optimization = solve(free_problem, solver, options=options)
    if isinstance(optimization, MultiobjectiveOptimizationResult):
        raise ValueError("mapped scalar optimization cannot use pareto-search.")
    design = cache.expand(optimization.x.reshape(1, -1))[0]
    return MappedOptimizationResult(
        design=design,
        objective=optimization.fun,
        optimization=optimization,
        evaluations=tuple(cache.history),
    )


def optimize_performance_score(
    evaluator: DeficitEvaluator,
    initial_design: object,
    lower: object,
    upper: object,
    *,
    performance_weight: object = 1.0,
    physical_feasibility_weight: object = 1.0,
    fixed_variables: object | None = None,
    score_good: ScoreFunction | str | None = None,
    score_bad: ScoreFunction | str | None = None,
    score_good_options: ScoreOptions = None,
    score_bad_options: ScoreOptions = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
) -> MappedOptimizationResult:
    """Minimize performance-deficit score subject to physical feasibility.

    Parameters
    ----------
    evaluator : DeficitEvaluator
        Provider of sample-major performance and physical-feasibility deficits.
    initial_design : object
        Initial design point or sample-major starting population.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.
    performance_weight : object
        Nonnegative scalar or per-performance weight used in the deficit score.
    physical_feasibility_weight : object
        Nonnegative scalar or per-constraint multiplier for feasibility residuals.
    fixed_variables : object | None
        Boolean mask or zero-based indices held at their initial values.
    score_good, score_bad : callable or {"worst-case", "max"}, optional
        Custom scoring rule forwarded to
        :func:`designopt.core.evaluation.deficit_to_label_score` for
        satisfying and violating performance rows. The default score is the
        weighted Euclidean norm of violations for violating rows and the
        negative weighted geometric mean of margins for satisfying rows.
    score_good_options, score_bad_options : sequence or mapping, optional
        Positional or keyword arguments forwarded to the matching callback.
    solver : str | SolverFunction
        Optimization backend invoked by the workflow.
    options : SolverOptions | None
        Typed options for the selected solver, or a mapping for SciPy/custom
        backends; solver defaults are used when omitted.

    Returns
    -------
    MappedOptimizationResult
        Full optimum and weighted deficit score, underlying solver result, and
        all recorded evaluator responses.

    """

    class EvaluatorMapping:
        """Describe callbacks used to map workflow evaluations."""

        def response(self, samples: FloatArray) -> object:
            """Evaluate and normalize the mapped model response.

            Parameters
            ----------
            samples : FloatArray
                Sample-major design points or recorded evaluations.

            Returns
            -------
            object
                Evaluator response exposing performance and physical-feasibility
                deficit arrays and optional metadata.

            """
            return evaluator.evaluate(samples)

    def objective(performance: FloatArray, _physical: FloatArray) -> FloatArray:
        """Evaluate the locally defined scalar objective.

        Parameters
        ----------
        performance : FloatArray
            Sample-major performance-deficit matrix.
        _physical : FloatArray
            Physical deficits accepted for the shared callback signature but unused.

        Returns
        -------
        ndarray of shape (n_samples,)
            Weighted aggregate positive performance deficit per sample.

        """
        if score_good is None and score_bad is None:
            return _deficit_score(performance, performance_weight)
        _, score = deficit_to_label_score(
            performance,
            performance_weight,
            score_good=score_good,
            score_bad=score_bad,
            score_good_options=score_good_options,
            score_bad_options=score_bad_options,
        )
        return score

    def inequality(_performance: FloatArray, physical: FloatArray) -> FloatArray:
        """Evaluate the locally assembled inequality constraints.

        Parameters
        ----------
        _performance : FloatArray
            Performance deficits accepted for the shared callback signature but unused.
        physical : FloatArray
            Sample-major physical-feasibility deficit matrix.

        Returns
        -------
        ndarray of shape (n_samples, n_physical_constraints)
            Weighted physical-feasibility residuals.

        """
        weights = _weights(physical_feasibility_weight, physical.shape[1])
        return physical * weights

    return optimize_quantities_of_interest(
        EvaluatorMapping(),
        initial_design,
        lower,
        upper,
        objective,
        inequality=inequality,
        fixed_variables=fixed_variables,
        solver=solver,
        options=options,
    )


class _ResponseCache:
    """Exact-last-call cache shared by mapped objectives and constraints."""

    def __init__(
        self,
        response: Callable[[FloatArray], object],
        initial: FloatArray,
        fixed: np.ndarray,
    ) -> None:
        self.response = response
        self.initial = initial[0].copy()
        self.fixed = fixed
        self.last_free: FloatArray | None = None
        self.last_record: ResponseRecord | None = None
        self.history: list[ResponseRecord] = []

    def expand(self, free_points: object) -> FloatArray:
        """Expand unique evaluations back to the requested sample order.

        Parameters
        ----------
        free_points : object
            Coordinates of unconstrained nodes in sample-major form.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions)
            Full designs with fixed coordinates restored from the initial design.

        """
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        full = np.repeat(self.initial.reshape(1, -1), free.shape[0], axis=0)
        full[:, ~self.fixed] = free
        return full

    def evaluate(self, free_points: object) -> ResponseRecord:
        """Evaluate a full mapped response, reusing an exact last-call cache.

        Parameters
        ----------
        free_points : object
            Coordinates of unconstrained nodes in sample-major form.

        Returns
        -------
        ResponseRecord
            Expanded full designs, normalized performance and physical arrays,
            and optional metadata; repeated identical points return the cached record.

        """
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        if self.last_free is not None and np.array_equal(free, self.last_free):
            assert self.last_record is not None
            return self.last_record
        designs = self.expand(free)
        performance, physical, metadata = _response_parts(self.response(designs), designs.shape[0])
        record = ResponseRecord(designs, performance, physical, metadata)
        self.last_free = free.copy()
        self.last_record = record
        self.history.append(record)
        return record


def _response_parts(
    value: object, sample_count: int
) -> tuple[FloatArray, FloatArray, object | None]:
    """Split a response object or tuple into performance and feasibility parts."""
    if isinstance(value, _DeficitResponse):
        performance_raw = value.performance_deficit
        physical_raw = value.physical_feasibility_deficit
        metadata = value.metadata
    elif isinstance(value, _MeasureResponse):
        performance_raw = value.performance_measure
        physical_raw = value.physical_feasibility_measure
        metadata = value.metadata
    elif isinstance(value, tuple) and len(value) in (2, 3):
        performance_raw, physical_raw = value[:2]
        metadata = None if len(value) == 2 else value[2]
    else:
        raise TypeError(
            "mapping response must be a two/three-item tuple or expose "
            "performance and physical fields."
        )
    performance = _response_array(performance_raw, sample_count, "performance")
    physical = _response_array(physical_raw, sample_count, "physical_feasibility")
    return performance, physical, metadata


def _response_array(value: object, sample_count: int, name: str) -> FloatArray:
    """Normalize a workflow response component to sample-major array form."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(sample_count, -1)
    if array.ndim != 2 or array.shape[0] != sample_count:
        raise ValueError(f"{name} must return one row per design sample.")
    if np.any(np.isnan(array)) or np.any(array == np.inf):
        raise ValueError(f"{name} must not contain NaN or positive infinity.")
    return array.copy()


def _mapped_constraints(
    cache: _ResponseCache,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
) -> NonlinearConstraints | None:
    """Map raw responses to inequality and equality constraint arrays."""
    if inequality is None and equality is None:
        return None

    def combined(points: FloatArray) -> tuple[FloatArray | float, FloatArray | float]:
        """Evaluate and concatenate the configured constraint groups.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        tuple[FloatArray | float, FloatArray | float]
            Inequality and equality outputs mapped from the cached response;
            absent groups are empty sample-major matrices.

        """
        response = cache.evaluate(points)
        inequality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if inequality is None
            else inequality(response.performance, response.physical_feasibility)
        )
        equality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if equality is None
            else equality(response.performance, response.physical_feasibility)
        )
        return inequality_values, equality_values

    return NonlinearConstraints(combined=combined)


def _workflow_inputs(
    initial_design: object,
    lower: object,
    upper: object,
    fixed_variables: object | None,
) -> tuple[FloatArray, Bounds, np.ndarray]:
    """Validate workflow inputs and return normalized options and bounds."""
    initial = as_points(initial_design, name="initial_design")
    if initial.shape[0] != 1:
        raise ValueError("mapped optimization requires exactly one initial design.")
    dimension = initial.shape[1]
    fixed = (
        np.zeros(dimension, dtype=bool) if fixed_variables is None else np.asarray(fixed_variables)
    )
    if fixed.shape != (dimension,) or fixed.dtype != np.bool_:
        raise TypeError("fixed_variables must be one boolean per design variable.")
    if np.all(fixed):
        raise ValueError("at least one design variable must remain free.")
    lower_values = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper_values = np.asarray(upper, dtype=np.float64).reshape(-1)
    free_count = int(np.count_nonzero(~fixed))
    if lower_values.size == dimension and upper_values.size == dimension:
        bounds = Bounds(lower_values, upper_values)
    elif lower_values.size == free_count and upper_values.size == free_count:
        full_lower = initial[0].copy()
        full_upper = initial[0].copy()
        full_lower[~fixed] = lower_values
        full_upper[~fixed] = upper_values
        bounds = Bounds(full_lower, full_upper)
    else:
        raise ValueError(
            "bounds must contain either every variable or only the non-fixed variables."
        )
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    return initial, bounds, fixed


def _deficit_score(deficits: FloatArray, weight: object) -> FloatArray:
    """Aggregate positive normalized deficits into one score per sample."""
    weights = _weights(weight, deficits.shape[1])
    labels = np.max(deficits, axis=1) <= 0.0
    scores = np.empty(deficits.shape[0], dtype=np.float64)
    violated = np.maximum(deficits[~labels], 0.0) * weights
    scores[~labels] = np.sqrt(np.sum(violated**2, axis=1))
    if np.any(labels):
        finite = np.where(np.isneginf(deficits[labels]), np.nan, np.abs(deficits[labels]))
        exponents = weights / np.sum(weights)
        scores[labels] = -np.nanprod(finite**exponents, axis=1)
    if not np.all(np.isfinite(scores)):
        raise ValueError("deficit score calculation produced a non-finite value.")
    return scores


def _weights(value: object, size: int) -> FloatArray:
    """Broadcast and validate nonnegative objective aggregation weights."""
    weights = np.asarray(value, dtype=np.float64).reshape(-1)
    if weights.size == 1:
        weights = np.full(size, weights[0])
    if weights.size != size or np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
        raise ValueError("deficit weights must be positive finite scalars or matching vectors.")
    return weights


def _stack_history(values: tuple[FloatArray, ...]) -> FloatArray:
    """Stack logged sample-major arrays while preserving an empty history."""
    if not values:
        return np.empty((0, 0), dtype=np.float64)
    normalized = [np.asarray(value, dtype=np.float64) for value in values]
    normalized = [item.reshape(1, -1) if item.ndim < 2 else item for item in normalized]
    return np.vstack(normalized)


def _call_custom_solver(
    solver: SolverFunction,
    problem: OptimizationProblem,
    *,
    options: SolverOptions | None,
    call_style: SolverCallStyle,
    solver_arguments: tuple[object, ...],
    solver_keyword_arguments: Mapping[str, object] | None,
) -> SolverResult:
    """Invoke a custom solver through one explicit native call convention."""

    if call_style not in {"auto", "problem", "unconstrained", "constrained", "custom"}:
        raise ValueError(f"unknown custom solver call_style {call_style!r}.")
    keywords = {} if solver_keyword_arguments is None else dict(solver_keyword_arguments)
    if any(not isinstance(key, str) for key in keywords):
        raise TypeError("solver_keyword_arguments keys must be strings.")
    if options is not None:
        if "options" in keywords:
            raise ValueError("options was supplied twice for the custom solver.")
        keywords["options"] = options
    style = _infer_call_style(solver, problem) if call_style == "auto" else call_style
    if style == "problem":
        arguments: tuple[object, ...] = (problem, *solver_arguments)
    elif style == "unconstrained":
        if problem.constraints is not None:
            raise ValueError(
                "unconstrained custom solver call style cannot discard problem constraints."
            )
        arguments = (
            problem.objective,
            problem.initial_design.copy(),
            problem.bounds.lower.copy(),
            problem.bounds.upper.copy(),
            *solver_arguments,
        )
    elif style == "constrained":
        arguments = (
            problem.objective,
            problem.initial_design.copy(),
            problem.bounds.lower.copy(),
            problem.bounds.upper.copy(),
            problem.constraints,
            *solver_arguments,
        )
    else:
        arguments = solver_arguments
    result = solver(*arguments, **keywords)
    if not isinstance(result, (OptimizationResult, MultiobjectiveOptimizationResult)):
        raise TypeError("custom solver must return a normalized optimization result.")
    return result


def _infer_call_style(solver: SolverFunction, problem: OptimizationProblem) -> SolverCallStyle:
    """Infer legacy function-style custom solver calls from positional arity."""

    try:
        parameters = tuple(signature(solver).parameters.values())
    except (TypeError, ValueError):
        return "problem"
    positional = tuple(
        parameter
        for parameter in parameters
        if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    )
    if positional and positional[0].name.casefold() in {"problem", "optimization_problem"}:
        return "problem"
    if len(positional) >= 5 and problem.constraints is not None:
        return "constrained"
    if len(positional) >= 4:
        return "unconstrained"
    return "problem"


def _with_wrapper_metadata(
    problem: OptimizationProblem,
    *,
    inequality_matrix: object | None,
    inequality_rhs: object | None,
    equality_matrix: object | None,
    equality_rhs: object | None,
    integer_variables: object | None = None,
) -> OptimizationProblem:
    """Add wrapper-style linear and integer metadata to a typed problem."""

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
        None
        if not has_linear_override
        else LinearConstraints(
            dimension=problem.bounds.dimension,
            inequality_matrix=None
            if inequality_matrix is None
            else np.asarray(inequality_matrix, dtype=np.float64),
            inequality_rhs=None
            if inequality_rhs is None
            else np.asarray(inequality_rhs, dtype=np.float64),
            equality_matrix=None
            if equality_matrix is None
            else np.asarray(equality_matrix, dtype=np.float64),
            equality_rhs=None
            if equality_rhs is None
            else np.asarray(equality_rhs, dtype=np.float64),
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
    )


def _problem_with_initial(problem: OptimizationProblem, initial: object) -> OptimizationProblem:
    """Rebuild a problem with one initial point without duplicating linear residuals."""

    return OptimizationProblem(
        objective=problem.objective,
        initial_design=np.asarray(initial, dtype=np.float64),
        bounds=problem.bounds,
        constraints=problem.constraints,
        integer_variables=problem.integer_variables,
        name=problem.name,
    )


def _logged_problem(
    problem: OptimizationProblem, *, enabled: bool
) -> tuple[OptimizationProblem, ObjectiveLogger | None, ConstraintLogger | None]:
    """Create an instance-local logged view of a problem when requested."""

    if not enabled:
        return problem, None, None
    objective_logger = ObjectiveLogger(problem.objective)
    original_constraints = problem.constraints
    constraint_logger = (
        None if original_constraints is None else ConstraintLogger(original_constraints)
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
        integer_variables=problem.integer_variables,
        name=problem.name,
    )
    return logged, objective_logger, constraint_logger


def _find_feasible_initial(
    problem: OptimizationProblem,
    *,
    all_initial_points_must_be_feasible: bool = False,
) -> tuple[OptimizationProblem, OptimizationResult | None]:
    """Minimize aggregate violation when a start exceeds the wrapper's 1e-8 tolerance."""

    if problem.constraints is None:
        return problem, None
    tolerance = 1e-8
    initial_values = problem.constraints.evaluate(problem.initial_design)
    feasible_indices = np.flatnonzero(initial_values.feasible(tolerance))
    if all_initial_points_must_be_feasible and feasible_indices.size == len(problem.initial_design):
        return problem, None
    if not all_initial_points_must_be_feasible and feasible_indices.size:
        return _problem_with_initial(problem, problem.initial_design[feasible_indices[0]]), None

    constraints = problem.constraints

    def violation(points: FloatArray) -> FloatArray:
        """Evaluate the aggregate constraint violation.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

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

    initial_violation = initial_values.violation(tolerance)
    best_initial = int(np.argmin(initial_violation))
    feasibility_problem = OptimizationProblem(
        objective=violation,
        initial_design=problem.initial_design[best_initial],
        bounds=problem.bounds,
        integer_variables=problem.integer_variables,
        name="initial_feasibility",
    )
    if problem.has_integer_variables:
        feasibility = scipy_differential_evolution(
            feasibility_problem,
            options={"maxiter": 50, "popsize": 8, "polish": False},
        )
    else:
        feasibility = scipy_minimize(
            feasibility_problem,
            method="SLSQP",
            options={"maxiter": 200, "ftol": max(tolerance, 1e-12), "disp": False},
        )
    return _problem_with_initial(problem, feasibility.x), feasibility


def _run_scalar_wrapper(
    problem: OptimizationProblem,
    solver: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    find_feasible_initial_point: bool,
    return_best_feasible: bool,
) -> OptimizationResult:
    """Apply common logging, feasible-start, and best-feasible wrapper behavior."""

    if (
        not isinstance(log_evaluations, bool)
        or not isinstance(find_feasible_initial_point, bool)
        or not isinstance(return_best_feasible, bool)
    ):
        raise TypeError("wrapper policy options must be booleans.")
    prepared, objective_logger, constraint_logger = _logged_problem(
        problem, enabled=log_evaluations
    )
    feasibility: OptimizationResult | None = None
    if find_feasible_initial_point:
        prepared, feasibility = _find_feasible_initial(prepared)
    result = solver(prepared)
    result = replace(
        result,
        problem=problem,
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        feasibility_result=feasibility,
    )
    return _return_best_feasible(problem, result) if return_best_feasible else result


def _return_best_feasible(
    problem: OptimizationProblem, result: OptimizationResult
) -> OptimizationResult:
    """Select the best feasible point retained by logs or normalized history."""

    points = [result.initial_x, *(item.best_x for item in result.history), result.x]
    values = [result.initial_fun, *(item.best_fun for item in result.history), result.fun]
    if isinstance(result.objective_log, ObjectiveLog):
        logged_values = result.objective_log.objectives
        if logged_values.ndim == 2 and logged_values.shape[1] == 1:
            points.extend(result.objective_log.samples)
            values.extend(logged_values[:, 0])
    samples = as_points(np.asarray(points, dtype=np.float64), dimension=problem.bounds.dimension)
    objectives = np.asarray(values, dtype=np.float64).reshape(-1)
    if objectives.size != samples.shape[0]:
        return result
    feasible = (
        np.ones(samples.shape[0], dtype=bool)
        if problem.constraints is None
        else problem.constraints.evaluate(samples).feasible(problem.constraints.tolerance)
    )
    if not np.any(feasible):
        return result
    indices = np.flatnonzero(feasible)
    best = int(indices[np.argmin(objectives[feasible])])
    if objectives[best] >= result.fun and (
        problem.constraints is None
        or bool(problem.constraints.evaluate(result.x).feasible(problem.constraints.tolerance)[0])
    ):
        return result
    return replace(result, x=samples[best].copy(), fun=float(objectives[best]))


def _merge_objective_logs(left: object | None, right: object | None) -> ObjectiveLog | None:
    """Merge objective-evaluation logs from sequential workflow stages."""
    if not isinstance(left, ObjectiveLog):
        return right if isinstance(right, ObjectiveLog) else None
    if not isinstance(right, ObjectiveLog):
        return left
    return ObjectiveLog((*left.inputs, *right.inputs), (*left.values, *right.values))


def _merge_constraint_logs(left: object | None, right: object | None) -> ConstraintLog | None:
    """Merge constraint-evaluation logs from sequential workflow stages."""
    if not isinstance(left, ConstraintLog):
        return right if isinstance(right, ConstraintLog) else None
    if not isinstance(right, ConstraintLog):
        return left
    return ConstraintLog((*left.inputs, *right.inputs), (*left.values, *right.values))


def _expect[OptionT](value: SolverOptions | None, expected: type[OptionT]) -> OptionT | None:
    """Return a required mapping entry or raise a descriptive key error."""
    if value is None:
        return None
    if not isinstance(value, expected):
        raise TypeError(f"solver options must be {expected.__name__}.")
    return value


def _mapping_options(value: SolverOptions | None) -> dict[str, object] | None:
    """Return a defensive copy of optional workflow mapping settings."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("SciPy solver options must be a mapping.")
    return dict(value)
