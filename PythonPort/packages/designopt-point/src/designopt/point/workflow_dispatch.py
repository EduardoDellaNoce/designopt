"""Select a named or custom solver and call it with a validated problem and matching options.

Resolve bundled implementations only when used. Selecting an implementation from a name or
supplied function is dispatch.
Explicit problem families and call styles prevent passing scalar objectives to residual or Pareto
solver rules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from inspect import Parameter, signature
from typing import Literal, cast

from designopt.point._accounting import account_evaluations
from designopt.point.least_squares import LeastSquaresProblem
from designopt.point.problem import OptimizationProblem
from designopt.point.results import MultiobjectiveOptimizationResult, OptimizationResult
from designopt.point.workflow_contracts import (
    SolverCallStyle,
    SolverFunction,
    SolverOptions,
    SolverResult,
)


@dataclass(frozen=True, slots=True)
class SolverSpec:
    """Describe a named solver and load its implementation when selected.

    Store import paths, supported problem family, option type, and integer support for one solver.
    Load the implementation only when selected. This avoids importing every solver or changing a
    shared solver collection.

    Lazy loading imports a solver only when selected. A dataclass is a Python data record class.
    This frozen dataclass prevents callers from reassigning its fields after construction. These
    declared fields are immutable.

    Parameters
    ----------
    name : str
        Readable solver name.
    function : str
        Dotted public import path to the solver callable, loaded only on use.
    options_type : str | None
        Dotted data record class path. None selects a mapping of solver options.
    integers : bool
        Whether the solver accepts declared integer variables.
    aliases : tuple[str, ...]
        Additional bundled lookup names.
    problem_family : {"scalar", "multiobjective", "residual"}
        Input/output family. Residual solvers require LeastSquaresProblem.

    Notes
    -----
    A caller can pass a spec directly to :func:`solve` for a small extension;
    no modifiable global solver collection or immediate imports of every implementation are needed.
    """

    name: str
    function: str
    options_type: str | None
    integers: bool = False
    aliases: tuple[str, ...] = ()
    problem_family: Literal["scalar", "multiobjective", "residual"] = "scalar"

    def __post_init__(self) -> None:
        """Validate import paths and family declarations before dispatch.

        Validate dotted import paths, problem family, and integer support representation.
        Reject invalid specifications before importing or dispatching solver code.
        """
        for name in ("function", "options_type"):
            path = getattr(self, name)
            if path is not None and (not isinstance(path, str) or "." not in path):
                raise ValueError(f"{name} must be a dotted import path.")
        if self.problem_family not in {"scalar", "multiobjective", "residual"}:
            raise ValueError("problem_family must be scalar, multiobjective, or residual.")
        if not isinstance(self.integers, bool):
            raise TypeError("integers must be a boolean.")

    def load(self) -> tuple[Callable[..., SolverResult], type[object] | None]:
        """Load the selected solver callable and its validated option type.

        Import and return the selected callable and optional options class.
        Resolve each dotted path into its owning module and public attribute only when needed.

        A dotted path names a module followed by an attribute, with periods separating the parts.
        A callable is a function or object that supports a function call.

        Returns
        -------
        tuple[Callable, type | None]
            The selected implementation and optional options data record.

        Raises
        ------
        TypeError
            The loaded function is not callable or options type is not a class.
        """
        module, _, name = self.function.rpartition(".")
        function = getattr(import_module(module), name)
        options_type = None
        if self.options_type is not None:
            module, _, name = self.options_type.rpartition(".")
            options_type = getattr(import_module(module), name)
            if not isinstance(options_type, type):
                raise TypeError("options_type must resolve to a class.")
        if not callable(function):
            raise TypeError("function must resolve to a callable.")
        return cast(Callable[..., SolverResult], function), options_type


_SOLVERS = (
    SolverSpec(
        "trust-region",
        "designopt.point.methods.trust_region.trust_region",
        "designopt.point.methods.trust_region.TrustRegionOptions",
    ),
    SolverSpec(
        "limited-memory-bfgs",
        "designopt.point.methods.limited_memory_bfgs.limited_memory_bfgs",
        "designopt.point.methods.limited_memory_bfgs.LimitedMemoryBFGSOptions",
    ),
    SolverSpec(
        "augmented-lagrangian",
        "designopt.point.methods.augmented_lagrangian.augmented_lagrangian",
        "designopt.point.methods.augmented_lagrangian.AugmentedLagrangianOptions",
    ),
    SolverSpec(
        "nelder-mead",
        "designopt.point.methods.nelder_mead.nelder_mead",
        "designopt.point.methods.nelder_mead.NelderMeadOptions",
    ),
    SolverSpec(
        "covariance-matrix-adaptation",
        "designopt.point.methods.covariance_matrix_adaptation.covariance_matrix_adaptation",
        "designopt.point.methods.covariance_matrix_adaptation.CovarianceMatrixAdaptationOptions",
        False,
        ("cma-es",),
    ),
    SolverSpec(
        "steepest-descent",
        "designopt.point.methods.steepest_descent.steepest_descent",
        "designopt.point.options.LocalOptions",
    ),
    SolverSpec(
        "conjugate-gradient",
        "designopt.point.methods.conjugate_gradient.conjugate_gradient",
        "designopt.point.options.LocalOptions",
    ),
    SolverSpec(
        "quasi-newton",
        "designopt.point.methods.quasi_newton.quasi_newton",
        "designopt.point.options.LocalOptions",
    ),
    SolverSpec(
        "modified-newton",
        "designopt.point.methods.modified_newton.modified_newton",
        "designopt.point.methods.modified_newton.ModifiedNewtonOptions",
    ),
    SolverSpec(
        "genetic-algorithm",
        "designopt.point.methods.genetic_algorithm.genetic_algorithm",
        "designopt.point.methods.genetic_algorithm.GeneticAlgorithmOptions",
        True,
        ("optimization-genetic-algorithm-wrapper",),
    ),
    SolverSpec(
        "differential-evolution",
        "designopt.point.methods.differential_evolution.differential_evolution",
        "designopt.point.methods.differential_evolution.DifferentialEvolutionOptions",
        True,
        (),
    ),
    SolverSpec(
        "particle-swarm",
        "designopt.point.methods.particle_swarm.particle_swarm",
        "designopt.point.methods.particle_swarm.ParticleSwarmOptions",
        True,
        (),
    ),
    SolverSpec(
        "sampling",
        "designopt.point.methods.sampling_optimization.sampling_optimization",
        "designopt.point.methods.sampling_optimization.SamplingOptions",
        True,
        (),
    ),
    SolverSpec(
        "bayesian",
        "designopt.point.methods.bayesian_optimization.bayesian_optimization",
        "designopt.point.methods.bayesian_optimization.BayesianOptions",
    ),
    SolverSpec(
        "slp",
        "designopt.point.methods.sequential_linear_programming.sequential_linear_programming",
        "designopt.point.methods.sequential_linear_programming.SlpOptions",
    ),
    SolverSpec(
        "sqp",
        "designopt.point.methods.sequential_quadratic_programming.sequential_quadratic_programming",
        "designopt.point.methods.sequential_quadratic_programming.SqpOptions",
    ),
    SolverSpec(
        "mma",
        "designopt.point.methods.method_of_moving_asymptotes.method_of_moving_asymptotes",
        "designopt.point.methods.method_of_moving_asymptotes.MmaOptions",
    ),
    SolverSpec(
        "pattern-search",
        "designopt.point.methods.pattern_search.pattern_search",
        "designopt.point.methods.pattern_search.PatternSearchOptions",
        False,
        ("optimization-pattern-search-wrapper",),
    ),
    SolverSpec(
        "pareto-search",
        "designopt.point.methods.pareto_search.pareto_search",
        "designopt.point.methods.pareto_search.ParetoSearchOptions",
        True,
        ("optimization-pareto-search-wrapper",),
        problem_family="multiobjective",
    ),
    SolverSpec(
        "scipy-minimize",
        "designopt.point.adapters.scipy_minimize",
        None,
        False,
        ("optimization-constrained-local-wrapper",),
    ),
    SolverSpec(
        "scipy-differential-evolution",
        "designopt.point.adapters.scipy_differential_evolution",
        None,
        True,
        (),
    ),
)
_SOLVER_NAMES = {name: entry for entry in _SOLVERS for name in (entry.name, *entry.aliases)}
_LEAST_SQUARES_SOLVERS = {
    "gauss-newton": SolverSpec(
        "gauss-newton",
        "designopt.point.methods.gauss_newton.gauss_newton",
        "designopt.point.methods.gauss_newton.GaussNewtonOptions",
        problem_family="residual",
    ),
    "levenberg-marquardt": SolverSpec(
        "levenberg-marquardt",
        "designopt.point.methods.levenberg_marquardt.levenberg_marquardt",
        "designopt.point.methods.levenberg_marquardt.LevenbergMarquardtOptions",
        problem_family="residual",
    ),
}


def list_solvers(
    *, problem_family: Literal["scalar", "multiobjective", "residual"] | None = None
) -> tuple[SolverSpec, ...]:
    """Return immutable descriptions of bundled solvers without loading implementations.

    Parameters
    ----------
    problem_family : {"scalar", "multiobjective", "residual"} | None
        Return only this input family. None includes every bundled family.

    Returns
    -------
    tuple[SolverSpec, ...]
        Canonical names, aliases, import references, integer support, and problem families.
        The tuple and each specification are immutable. Constraint support remains method-specific.

    Raises
    ------
    ValueError
        The requested problem family is unknown.

    Notes
    -----
    Read the same specifications used by dispatch. Descriptions contain import strings,
    so discovery does not import solver implementations or create a mutable plugin registry.
    """
    if problem_family not in {None, "scalar", "multiobjective", "residual"}:
        raise ValueError("problem_family must be scalar, multiobjective, residual, or None.")
    entries = (*_SOLVERS, *_LEAST_SQUARES_SOLVERS.values())
    return tuple(
        entry
        for entry in entries
        if problem_family is None or entry.problem_family == problem_family
    )


def describe_solver(name: str) -> SolverSpec:
    """Return one bundled solver description from its canonical name or alias.

    Parameters
    ----------
    name : str
        Bundled solver name or alias. Case and underscore/hyphen forms follow solve.

    Returns
    -------
    SolverSpec
        Immutable description with lazy implementation and options import references.

    Raises
    ------
    TypeError
        name is not text.
    ValueError
        name does not identify a bundled solver.

    Notes
    -----
    Resolve the existing registry metadata without executing a solver or loading its implementation.
    A caller can use options_type to locate the options class before constructing a problem.
    """
    if not isinstance(name, str):
        raise TypeError("solver name must be text.")
    key = name.casefold().replace("_", "-")
    entry = _SOLVER_NAMES.get(key) or _LEAST_SQUARES_SOLVERS.get(key)
    if entry is None:
        raise ValueError(f"unknown solver {name!r}.")
    return entry


def solve(
    problem: OptimizationProblem | LeastSquaresProblem,
    solver: str | SolverFunction | SolverSpec = "scipy-minimize",
    *,
    options: SolverOptions | None = None,
    call_style: SolverCallStyle = "problem",
    solver_arguments: tuple[object, ...] = (),
    solver_keyword_arguments: Mapping[str, object] | None = None,
) -> SolverResult:
    """Solve a problem through a common interface that selects the requested solver.

    Return a common scalar or Pareto result from a named solver, specification, or custom
    callback. Selecting and invoking the matching solver is dispatch.
    Check problem family and options type before dispatch.
    Residual solvers require LeastSquaresProblem because scalar objective columns do not define
    residual equations.

    String names select bundled solvers. Custom functions default to the
    ``solver(problem, *, options=...)`` interface, while ``call_style`` can expose
    function-based constrained/unconstrained arguments or fully custom argument
    lists without sacrificing the typed problem model.

    A callable is a function or object that supports a function call.
    Positional arguments are matched by order.
    Keyword arguments are matched by name, using a dictionary-like mapping.

    Parameters
    ----------
    problem : OptimizationProblem | LeastSquaresProblem
        Objective/constraint problem, or an explicit residual problem for
        ``gauss-newton`` and ``levenberg-marquardt``. Residual solvers require
        LeastSquaresProblem; they never infer residuals from scalar objectives.
    solver : str | SolverFunction | SolverSpec
        Optimization solver invoked by the workflow.
    options : SolverOptions | None
        Options data record required by the selected bundled solver, or a mapping
        for SciPy/custom solvers; ``None`` selects that solver's defaults.
    call_style : SolverCallStyle
        Custom-solver parameter-list choice: problem object, unconstrained arrays,
        constrained arrays, fully custom, or automatic inspection.
    solver_arguments : tuple[object, ...]
        Extra positional arguments used only with a custom solver route.
    solver_keyword_arguments : Mapping[str, object] | None
        Dictionary-like extra keyword arguments used only with a custom solver route.

    Returns
    -------
    SolverResult
        Scalar :class:`OptimizationResult` or Pareto result returned by the
        selected solver, including its original termination status and histories.

    Notes
    -----
    For custom solvers, call_style defines the positional inputs before extra solver_arguments:

    - problem: (problem, *solver_arguments).
    - unconstrained: (objective, initial_design, lower, upper, *solver_arguments).
    - constrained: (objective, initial_design, lower, upper, constraints, *solver_arguments).
    - custom: only solver_arguments.

    Initial designs remain sample-major matrices, including a one-row initial point.
    Array call styles receive copies of initial designs and bound vectors.
    Unconstrained style rejects a problem with residual constraints instead of discarding them.
    Pass options as a keyword only when non-None; other keywords come from solver_keyword_arguments.

    Auto inspects positional parameters. A first parameter named problem or optimization_problem
    selects problem style.
    Otherwise, five or more positional parameters and residual constraints select constrained style.
    At least four select unconstrained style when that constrained rule does not apply.
    Remaining signatures use problem style. Parameter counts cannot establish the intended
    scientific interface.
    Select an explicit style when that inference does not describe your callback.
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
        residual_name = (
            solver.name if isinstance(solver, SolverSpec) else solver.casefold().replace("_", "-")
        )
        residual_entry = (
            solver if isinstance(solver, SolverSpec) else _LEAST_SQUARES_SOLVERS.get(residual_name)
        )
        if residual_entry is None or residual_entry.problem_family != "residual":
            raise ValueError("LeastSquaresProblem requires gauss-newton or levenberg-marquardt.")
        function, options_type = residual_entry.load()
        if (
            options is not None
            and options_type is not None
            and not isinstance(options, options_type)
        ):
            raise TypeError(f"solver options must be {options_type.__name__}.")
        return function(problem, options=options)
    if callable(solver):
        return _call_custom_solver(
            problem,
            solver,
            options=options,
            call_style=call_style,
            solver_arguments=solver_arguments,
            solver_keyword_arguments=solver_keyword_arguments,
        )
    if call_style != "problem" or solver_arguments or solver_keyword_arguments:
        raise ValueError("call_style and solver argument forwarding apply only to custom solvers.")
    name = solver.name if isinstance(solver, SolverSpec) else solver.casefold().replace("_", "-")
    if name in _LEAST_SQUARES_SOLVERS:
        raise TypeError(f"{name} requires LeastSquaresProblem.")
    entry = solver if isinstance(solver, SolverSpec) else _SOLVER_NAMES.get(name)
    if entry is None:
        supported = ", ".join(item.name for item in _SOLVERS)
        raise ValueError(f"unknown solver {solver!r}; supported names are {supported}.")
    if problem.has_integer_variables and not entry.integers:
        problem.require_continuous(entry.name)
    if entry.problem_family == "residual":
        raise TypeError(f"{entry.name} requires LeastSquaresProblem.")
    function, options_type = entry.load()
    if options_type is None:
        effective_options: object = _mapping_options(options)
    else:
        if options is not None and not isinstance(options, options_type):
            raise TypeError(f"solver options must be {options_type.__name__}.")
        effective_options = options
    return function(problem, options=effective_options)


@account_evaluations
def _call_custom_solver(
    problem: OptimizationProblem,
    solver: SolverFunction,
    *,
    options: SolverOptions | None,
    call_style: SolverCallStyle,
    solver_arguments: tuple[object, ...],
    solver_keyword_arguments: Mapping[str, object] | None,
) -> SolverResult:
    """Invoke a custom solver through one explicit Python call convention.

    Build arguments for the requested problem, constrained, unconstrained, or custom call style.
    Reject an unconstrained route when it would discard supplied constraints.
    Require a normalized result so later callback accounting can retain common evidence.
    """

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
    """Infer a custom solver input representation from positional names and counts.

    Inspect positional parameter names and counts to select a custom solver parameter list.
    A first parameter named problem selects the problem-object interface; otherwise, positional
    parameter count and constraint
    presence select array inputs.

    Positional parameters receive arguments by order.
    Their count and names identify which problem representation the supplied solver accepts.
    """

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
    """Copy optional named solver settings into a new dictionary.

    Return None or a new dictionary with the supplied mapping entries.
    Adding or replacing entries leaves the supplied mapping unchanged.
    Nested option objects remain shared because dict(value) copies entry references, not the
    objects themselves. Copying entries while sharing nested objects is a shallow copy.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("SciPy solver options must be a mapping.")
    return dict(value)
