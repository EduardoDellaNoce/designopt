"""Select a named or custom solver and call it with a validated problem and matching options.

Resolve bundled implementations only when used. Selecting an implementation from a name or
supplied function is dispatch.
Explicit problem families and call styles prevent passing scalar objectives to residual or Pareto
solver rules.
Optional workflow policies add evaluation logging, feasible-start recovery, best-feasible
selection, or a refinement phase around a named solver.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import Literal, cast

from designopt.point._accounting import account_evaluations
from designopt.point.least_squares import LeastSquaresProblem
from designopt.point.options import FeasibleStartOptions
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
    ),
    SolverSpec(
        "differential-evolution",
        "designopt.point.methods.differential_evolution.differential_evolution",
        "designopt.point.methods.differential_evolution.DifferentialEvolutionOptions",
        True,
    ),
    SolverSpec(
        "particle-swarm",
        "designopt.point.methods.particle_swarm.particle_swarm",
        "designopt.point.methods.particle_swarm.ParticleSwarmOptions",
        True,
    ),
    SolverSpec(
        "sampling",
        "designopt.point.methods.sampling_optimization.sampling_optimization",
        "designopt.point.methods.sampling_optimization.SamplingOptions",
        True,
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
    ),
    SolverSpec(
        "pareto-search",
        "designopt.point.methods.pareto_search.pareto_search",
        "designopt.point.methods.pareto_search.ParetoSearchOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "scipy-minimize",
        "designopt.point.adapters.scipy_minimize",
        None,
    ),
    SolverSpec(
        "scipy-differential-evolution",
        "designopt.point.adapters.scipy_differential_evolution",
        None,
        True,
    ),
)
_SOLVER_NAMES = {entry.name: entry for entry in _SOLVERS}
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
        Names, import references, integer support, and problem families.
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
    """Return one bundled solver description from its name.

    Parameters
    ----------
    name : str
        Bundled solver name. Case and underscore/hyphen forms follow solve.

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
    log_evaluations: bool = False,
    log_history_limit: int | None = None,
    feasible_start: FeasibleStartOptions | None = None,
    return_best_feasible: bool = False,
    refinement: str | SolverSpec | None = None,
    refinement_options: SolverOptions | None = None,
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

    Four workflow options add a policy around a named scalar or Pareto solver. The solver itself
    runs unchanged:

    - ``log_evaluations`` records every objective and constraint callback call.
    - ``feasible_start`` minimizes the constraint violation before the solver starts.
    - ``return_best_feasible`` selects the best feasible design among the start, the retained
      history, and the final design. It applies to scalar solvers only.
    - ``refinement`` starts a second scalar solver from the design that the first solver returns.

    A callable is a function or object that supports a function call.
    Positional arguments are matched by order.
    Keyword arguments are matched by name, using a dictionary-like mapping.

    Parameters
    ----------
    problem : OptimizationProblem | LeastSquaresProblem
        Objective/constraint problem, or an explicit residual problem for
        ``gauss-newton`` and ``levenberg-marquardt``. Residual solvers require
        LeastSquaresProblem; they never infer residuals from scalar objectives.
        Linear constraints and integer variables belong to the problem.
    solver : str | SolverFunction | SolverSpec
        Optimization solver invoked by the workflow.
    options : SolverOptions | None
        Options data record required by the selected bundled solver, or a mapping
        for SciPy/custom solvers; ``None`` selects that solver's defaults.
    log_evaluations : bool
        Retain every objective and nonlinear constraint callback call in ``objective_log`` and
        ``constraint_log``. Default False. Logs observe calls only; they change no design and
        no count.
    log_history_limit : int | None
        Maximum retained calls in each log when ``log_evaluations`` is True; None retains all
        calls. The logs keep complete row counters after they discard old calls.
    feasible_start : FeasibleStartOptions | None
        Recovery settings. Default None skips recovery. When supplied, a scalar solver starts
        from the first feasible initial row. A Pareto solver keeps its initial rows only when
        all of them are feasible. Otherwise recovery minimizes positive inequalities plus squared
        equalities from the least violated initial row, and the solver starts from the
        recovered design.
    return_best_feasible : bool
        Return the best feasible design among the start, the retained history, and the final
        design when it improves the result or replaces an infeasible final design. Default False.
        A returned earlier design has status ``BEST_FEASIBLE_SELECTED`` and success False;
        ``solver_status`` keeps the termination of the solver run.
    refinement : str | SolverSpec | None
        Bundled scalar solver that starts from the returned design of ``solver``. The result is
        a :class:`~designopt.point.results.SequentialOptimizationResult`. Default None.
    refinement_options : SolverOptions | None
        Options of the refinement solver, with the same rules as ``options``.
    call_style : SolverCallStyle
        Custom-solver parameter-list choice: problem object, unconstrained arrays,
        constrained arrays, or fully custom.
    solver_arguments : tuple[object, ...]
        Extra positional arguments used only with a custom solver route.
    solver_keyword_arguments : Mapping[str, object] | None
        Dictionary-like extra keyword arguments used only with a custom solver route.

    Returns
    -------
    SolverResult
        Scalar :class:`OptimizationResult` or Pareto result returned by the
        selected solver, including its original termination status and histories.
        Recovery evidence is in ``feasibility_result``.

    Raises
    ------
    ValueError
        The solver name is unknown, or a workflow option does not apply to the selected solver.
    TypeError
        The options or a workflow option has the wrong type.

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

    The caller states the call style. Dispatch never inspects the solver's parameter list, so a
    wrapped solver, such as a functools.partial object, receives the same arguments as the
    original function.

    With recovery or best-feasible selection, the counts include the recovery work, the selection
    constraint checks, and one final constraint check of the returned design.
    Recovery is an attempt, not a feasibility certificate: the solver starts from the recovered
    design even when the recovery stops without feasibility. Integer problems use SciPy
    differential evolution for recovery, with the population generator of ``options`` when
    ``feasible_start`` supplies no generator. Continuous problems use SciPy SLSQP.
    With ``refinement``, the policies apply to both phases. The top-level design and status
    describe the refinement phase, and the history identifiers of the refinement phase continue
    after the completed search iterations.
    """

    if not isinstance(log_evaluations, bool) or not isinstance(return_best_feasible, bool):
        raise TypeError("log_evaluations and return_best_feasible must be booleans.")
    if feasible_start is not None and not isinstance(feasible_start, FeasibleStartOptions):
        raise TypeError("feasible_start must be FeasibleStartOptions or None.")
    if refinement is not None and not isinstance(refinement, (str, SolverSpec)):
        raise TypeError("refinement must be a bundled solver name or SolverSpec.")
    if refinement is None and refinement_options is not None:
        raise ValueError("refinement_options requires refinement.")
    workflow_requested = (
        log_evaluations
        or feasible_start is not None
        or return_best_feasible
        or refinement is not None
    )
    if isinstance(problem, LeastSquaresProblem):
        if (
            callable(solver)
            or call_style != "problem"
            or solver_arguments
            or solver_keyword_arguments
            or workflow_requested
        ):
            raise ValueError(
                "LeastSquaresProblem dispatch requires a named residual solver without workflow "
                "options; call custom residual solvers directly."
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
        if workflow_requested:
            raise ValueError("workflow options apply only to named solvers.")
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
    entry = _named_entry(solver, problem)
    function, options_type = entry.load()
    effective_options = _checked_options(options, options_type)
    if not workflow_requested:
        return function(problem, options=effective_options)

    # Load the workflow policies, like the solvers, only when a caller selects them.
    from designopt.point.workflow_wrappers import (
        _run_pareto_workflow,
        _run_scalar_workflow,
        _run_sequential_workflow,
    )

    # A population solver's generator also seeds integer recovery when feasible_start has none.
    run = partial(function, options=effective_options)
    recovery_generator = getattr(effective_options, "generator", None)
    if entry.problem_family == "multiobjective":
        if return_best_feasible or refinement is not None:
            raise ValueError("return_best_feasible and refinement apply only to scalar solvers.")
        return _run_pareto_workflow(
            problem,
            cast(Callable[[OptimizationProblem], MultiobjectiveOptimizationResult], run),
            log_evaluations=log_evaluations,
            log_history_limit=log_history_limit,
            feasible_start=feasible_start,
            recovery_generator=recovery_generator,
        )
    scalar_run = cast(Callable[[OptimizationProblem], OptimizationResult], run)
    if refinement is None:
        return _run_scalar_workflow(
            problem,
            scalar_run,
            log_evaluations=log_evaluations,
            log_history_limit=log_history_limit,
            feasible_start=feasible_start,
            return_best_feasible=return_best_feasible,
            recovery_generator=recovery_generator,
        )
    refinement_entry = _named_entry(refinement, problem)
    if refinement_entry.problem_family != "scalar":
        raise ValueError("refinement must name a scalar solver.")
    refinement_function, refinement_options_type = refinement_entry.load()
    refinement_effective_options = _checked_options(refinement_options, refinement_options_type)
    return _run_sequential_workflow(
        problem,
        scalar_run,
        cast(
            Callable[[OptimizationProblem], OptimizationResult],
            partial(refinement_function, options=refinement_effective_options),
        ),
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        search_generator=recovery_generator,
        refinement_generator=getattr(refinement_effective_options, "generator", None),
    )


def _named_entry(solver: str | SolverSpec, problem: OptimizationProblem) -> SolverSpec:
    """Resolve a bundled scalar or Pareto solver and check its integer support.

    Normalize a name by case and by underscore/hyphen form. A passed specification is used
    directly. Residual solvers and unknown names raise before a solver is loaded.
    A continuous-only solver rejects a problem with integer variables.
    """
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
    return entry


def _checked_options(options: SolverOptions | None, options_type: type[object] | None) -> object:
    """Return solver options after checking them against the declared options type.

    A solver without a declared type receives a new dictionary copy of a mapping.
    A typed solver receives the supplied record unchanged, or None for its defaults.
    """
    if options_type is None:
        return _mapping_options(options)
    if options is not None and not isinstance(options, options_type):
        raise TypeError(f"solver options must be {options_type.__name__}.")
    return options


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

    if call_style not in {"problem", "unconstrained", "constrained", "custom"}:
        raise ValueError(f"unknown custom solver call_style {call_style!r}.")
    keywords = {} if solver_keyword_arguments is None else dict(solver_keyword_arguments)
    if any(not isinstance(key, str) for key in keywords):
        raise TypeError("solver_keyword_arguments keys must be strings.")
    if options is not None:
        if "options" in keywords:
            raise ValueError("options was supplied twice for the custom solver.")
        keywords["options"] = options
    if call_style == "problem":
        arguments: tuple[object, ...] = (problem, *solver_arguments)
    elif call_style == "unconstrained":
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
    elif call_style == "constrained":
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
