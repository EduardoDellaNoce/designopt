"""Normalized solver dispatch for point optimization workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from inspect import Parameter, signature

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
from designopt.point.problem import OptimizationProblem
from designopt.point.results import MultiobjectiveOptimizationResult, OptimizationResult
from designopt.point.sampling import sampling_optimization
from designopt.point.workflow_contracts import (
    SolverCallStyle,
    SolverFunction,
    SolverOptions,
    SolverResult,
)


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
