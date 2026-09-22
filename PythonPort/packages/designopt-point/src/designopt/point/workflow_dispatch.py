"""Normalized solver dispatch for point optimization workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import Parameter, signature

from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.least_squares import LeastSquaresProblem
from designopt.point.methods.augmented_lagrangian import (
    AugmentedLagrangianOptions,
    augmented_lagrangian,
)
from designopt.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designopt.point.methods.conjugate_gradient import conjugate_gradient
from designopt.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designopt.point.methods.gauss_newton import GaussNewtonOptions, gauss_newton
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designopt.point.methods.levenberg_marquardt import (
    LevenbergMarquardtOptions,
    levenberg_marquardt,
)
from designopt.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designopt.point.methods.method_of_moving_asymptotes import (
    MmaOptions,
    method_of_moving_asymptotes,
)
from designopt.point.methods.modified_newton import ModifiedNewtonOptions, modified_newton
from designopt.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designopt.point.methods.pareto_search import (
    MultiobjectiveOptimizationResult,
    ParetoSearchOptions,
    pareto_search,
)
from designopt.point.methods.particle_swarm import ParticleSwarmOptions, particle_swarm
from designopt.point.methods.pattern_search import PatternSearchOptions, pattern_search
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designopt.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designopt.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.methods.trust_region import TrustRegionOptions, trust_region
from designopt.point.options import LocalOptions
from designopt.point.problem import OptimizationProblem
from designopt.point.results import OptimizationResult
from designopt.point.workflow_contracts import (
    SolverCallStyle,
    SolverFunction,
    SolverOptions,
    SolverResult,
)


@dataclass(frozen=True, slots=True)
class _SolverRegistration:
    """Bind a native solver's name, options and integer capability in one record."""

    name: str
    function: Callable[..., SolverResult]
    options_type: type[object] | None
    integers: bool = False
    aliases: tuple[str, ...] = ()


_SOLVERS = (
    _SolverRegistration("trust-region", trust_region, TrustRegionOptions),
    _SolverRegistration("limited-memory-bfgs", limited_memory_bfgs, LimitedMemoryBFGSOptions),
    _SolverRegistration("augmented-lagrangian", augmented_lagrangian, AugmentedLagrangianOptions),
    _SolverRegistration("nelder-mead", nelder_mead, NelderMeadOptions),
    _SolverRegistration(
        "covariance-matrix-adaptation",
        covariance_matrix_adaptation,
        CovarianceMatrixAdaptationOptions,
        aliases=("cma-es",),
    ),
    _SolverRegistration("steepest-descent", steepest_descent, LocalOptions),
    _SolverRegistration("conjugate-gradient", conjugate_gradient, LocalOptions),
    _SolverRegistration("quasi-newton", quasi_newton, LocalOptions),
    _SolverRegistration("modified-newton", modified_newton, ModifiedNewtonOptions),
    _SolverRegistration(
        "genetic-algorithm",
        genetic_algorithm,
        GeneticAlgorithmOptions,
        True,
        ("optimization-genetic-algorithm-wrapper",),
    ),
    _SolverRegistration(
        "differential-evolution", differential_evolution, DifferentialEvolutionOptions, True
    ),
    _SolverRegistration("particle-swarm", particle_swarm, ParticleSwarmOptions, True),
    _SolverRegistration("sampling", sampling_optimization, SamplingOptions, True),
    _SolverRegistration("bayesian", bayesian_optimization, BayesianOptions),
    _SolverRegistration("slp", sequential_linear_programming, SlpOptions),
    _SolverRegistration("sqp", sequential_quadratic_programming, SqpOptions),
    _SolverRegistration("mma", method_of_moving_asymptotes, MmaOptions),
    _SolverRegistration(
        "pattern-search",
        pattern_search,
        PatternSearchOptions,
        False,
        ("optimization-pattern-search-wrapper",),
    ),
    _SolverRegistration(
        "pareto-search",
        pareto_search,
        ParetoSearchOptions,
        True,
        ("optimization-pareto-search-wrapper",),
    ),
    _SolverRegistration(
        "scipy-minimize", scipy_minimize, None, False, ("optimization-constrained-local-wrapper",)
    ),
    _SolverRegistration("scipy-differential-evolution", scipy_differential_evolution, None, True),
)
_SOLVER_NAMES = {name: entry for entry in _SOLVERS for name in (entry.name, *entry.aliases)}
_LEAST_SQUARES_SOLVERS = {
    "gauss-newton": _SolverRegistration("gauss-newton", gauss_newton, GaussNewtonOptions),
    "levenberg-marquardt": _SolverRegistration(
        "levenberg-marquardt", levenberg_marquardt, LevenbergMarquardtOptions
    ),
}


def solve(
    problem: OptimizationProblem | LeastSquaresProblem,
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
    problem : OptimizationProblem | LeastSquaresProblem
        Objective/constraint problem, or an explicit residual problem for
        ``gauss-newton`` and ``levenberg-marquardt``. Residual solvers require
        LeastSquaresProblem; they never infer residuals from scalar objectives.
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

    if isinstance(problem, LeastSquaresProblem):
        if (
            callable(solver)
            or call_style != "problem"
            or solver_arguments
            or solver_keyword_arguments
        ):
            raise ValueError(
                "LeastSquaresProblem dispatch requires a named residual solver; "
                "call custom residual solvers directly."
            )
        residual_name = solver.casefold().replace("_", "-")
        residual_entry = _LEAST_SQUARES_SOLVERS.get(residual_name)
        if residual_entry is None:
            raise ValueError("LeastSquaresProblem requires gauss-newton or levenberg-marquardt.")
        if (
            options is not None
            and residual_entry.options_type is not None
            and not isinstance(options, residual_entry.options_type)
        ):
            raise TypeError(f"solver options must be {residual_entry.options_type.__name__}.")
        return residual_entry.function(problem, options=options)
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
    if name in _LEAST_SQUARES_SOLVERS:
        raise TypeError(f"{name} requires LeastSquaresProblem.")
    entry = _SOLVER_NAMES.get(name)
    if entry is None:
        supported = ", ".join(item.name for item in _SOLVERS)
        raise ValueError(f"unknown solver {solver!r}; supported names are {supported}.")
    if problem.has_integer_variables and not entry.integers:
        problem.require_continuous(entry.name)
    if entry.options_type is None:
        effective_options: object = _mapping_options(options)
    else:
        if options is not None and not isinstance(options, entry.options_type):
            raise TypeError(f"solver options must be {entry.options_type.__name__}.")
        effective_options = options
    return entry.function(problem, options=effective_options)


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


def _mapping_options(value: SolverOptions | None) -> dict[str, object] | None:
    """Return a defensive copy of optional workflow mapping settings."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("SciPy solver options must be a mapping.")
    return dict(value)
