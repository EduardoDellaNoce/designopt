# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select a named or custom solver and call it with a validated problem and matching options.

The module resolves each solver implementation from its import path when the solver is
selected. Selecting an implementation from a name or supplied function is dispatch. The package root
``designoptpy.point`` already imports every bundled solver, so this late resolution matters for a
custom specification whose module nothing has imported yet. Explicit problem families prevent
passing scalar objectives to residual or Pareto solver rules. A bundled solver receives the problem
and its options record. A custom solver receives the problem and, when supplied, the options value.
Optional workflow policies add evaluation logging, feasible-start recovery, best-feasible selection,
a refinement phase, a returned-design tolerance, or a constraint back-off around a named solver.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
from importlib import import_module
from typing import Literal, cast

import numpy as np

from designoptpy.core.choices import check_choice_names, choice_key, parse_choice
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.options import FeasibleStartOptions
from designoptpy.point.problem import OptimizationProblem, _as_real_scalar
from designoptpy.point.results import MultiobjectiveOptimizationResult, OptimizationResult

# Each bundled solver validates its own options class. A custom solver can accept a
# caller-defined options value, so this alias does not list the solver option types.
type SolverOptions = object
type SolverResult = OptimizationResult | MultiobjectiveOptimizationResult
# Every solver is called as solver(problem) or solver(problem, options=options).
type SolverFunction = Callable[..., SolverResult]
# The input families of the bundled solvers, in their canonical spelling.
_PROBLEM_FAMILIES: tuple[Literal["scalar", "multiobjective", "residual"], ...] = (
    "scalar",
    "multiobjective",
    "residual",
)


@dataclass(frozen=True, slots=True)
class SolverSpec:
    """Describe a named solver and load its implementation when selected.

    The spec stores import paths, supported problem family, option type, and integer support for
    one solver. It loads the implementation only when selected. A custom spec can therefore name a
    module that nothing has imported yet, without changing a shared solver collection. The package
    root ``designoptpy.point`` already imports every bundled solver.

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
        Dotted path of the options record class. ``solve`` rejects options of another type.
        None declares no options type; ``solve`` then passes the options value unchanged.
    integers : bool
        Whether the solver accepts declared integer variables.
    problem_family : {"scalar", "multiobjective", "residual"}
        Input/output family. Residual solvers require LeastSquaresProblem.

    Notes
    -----
    A caller can pass a spec directly to :func:`solve` for a small extension;
    no modifiable global solver collection is needed.
    """

    name: str
    function: str
    options_type: str | None
    integers: bool = False
    problem_family: Literal["scalar", "multiobjective", "residual"] = "scalar"

    def __post_init__(self) -> None:
        """Validate import paths and family declarations before dispatch.

        The method validates dotted import paths, problem family, and integer support
        representation. It rejects invalid specifications before importing or dispatching solver
        code.

        No explicit inputs. The initialized fields are documented on :class:`SolverSpec`.

        Returns
        -------
        None
            The method validates and initializes this SolverSpec instance in place. It returns no
            value.
        """
        for name in ("function", "options_type"):
            path = getattr(self, name)
            if path is not None and (not isinstance(path, str) or "." not in path):
                raise ValueError(f"{name} must be a dotted import path.")
        object.__setattr__(
            self,
            "problem_family",
            parse_choice(self.problem_family, _PROBLEM_FAMILIES, name="problem_family"),
        )
        if not isinstance(self.integers, bool):
            raise TypeError("integers must be a boolean.")

    def load(self) -> tuple[Callable[..., SolverResult], type[object] | None]:
        """Load the selected solver callable and its validated option type.

        The method imports and returns the selected callable and optional options class.
        It resolves each dotted path into its owning module and public attribute only when
        needed.

        A dotted path names a module followed by an attribute, with periods separating the parts.
        A callable is a function or object that supports a function call.

        No explicit inputs. It reads ``function``, ``options_type`` from this SolverSpec instance.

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
        "designoptpy.point.methods.trust_region.trust_region",
        "designoptpy.point.methods.trust_region.TrustRegionOptions",
    ),
    SolverSpec(
        "limited-memory-bfgs",
        "designoptpy.point.methods.limited_memory_bfgs.limited_memory_bfgs",
        "designoptpy.point.methods.limited_memory_bfgs.LimitedMemoryBFGSOptions",
    ),
    SolverSpec(
        "augmented-lagrangian",
        "designoptpy.point.methods.augmented_lagrangian.augmented_lagrangian",
        "designoptpy.point.methods.augmented_lagrangian.AugmentedLagrangianOptions",
    ),
    SolverSpec(
        "nelder-mead",
        "designoptpy.point.methods.nelder_mead.nelder_mead",
        "designoptpy.point.methods.nelder_mead.NelderMeadOptions",
    ),
    SolverSpec(
        "covariance-matrix-adaptation",
        "designoptpy.point.methods.covariance_matrix_adaptation.covariance_matrix_adaptation",
        "designoptpy.point.methods.covariance_matrix_adaptation.CovarianceMatrixAdaptationOptions",
    ),
    SolverSpec(
        "steepest-descent",
        "designoptpy.point.methods.steepest_descent.steepest_descent",
        "designoptpy.point.options.LocalOptions",
    ),
    SolverSpec(
        "conjugate-gradient",
        "designoptpy.point.methods.conjugate_gradient.conjugate_gradient",
        "designoptpy.point.options.LocalOptions",
    ),
    SolverSpec(
        "quasi-newton",
        "designoptpy.point.methods.quasi_newton.quasi_newton",
        "designoptpy.point.options.LocalOptions",
    ),
    SolverSpec(
        "modified-newton",
        "designoptpy.point.methods.modified_newton.modified_newton",
        "designoptpy.point.options.LocalOptions",
    ),
    SolverSpec(
        "genetic-algorithm",
        "designoptpy.point.methods.genetic_algorithm.genetic_algorithm",
        "designoptpy.point.methods.genetic_algorithm.GeneticAlgorithmOptions",
        True,
    ),
    SolverSpec(
        "differential-evolution",
        "designoptpy.point.methods.differential_evolution.differential_evolution",
        "designoptpy.point.methods.differential_evolution.DifferentialEvolutionOptions",
        True,
    ),
    SolverSpec(
        "particle-swarm",
        "designoptpy.point.methods.particle_swarm.particle_swarm",
        "designoptpy.point.methods.particle_swarm.ParticleSwarmOptions",
        True,
    ),
    SolverSpec(
        "sampling",
        "designoptpy.point.methods.sampling_optimization.sampling_optimization",
        "designoptpy.point.methods.sampling_optimization.SamplingOptions",
        True,
    ),
    SolverSpec(
        "bayesian",
        "designoptpy.point.methods.bayesian_optimization.bayesian_optimization",
        "designoptpy.point.methods.bayesian_optimization.BayesianOptions",
    ),
    SolverSpec(
        "slp",
        "designoptpy.point.methods.sequential_linear_programming.sequential_linear_programming",
        "designoptpy.point.methods.sequential_linear_programming.SlpOptions",
    ),
    SolverSpec(
        "sqp",
        "designoptpy.point.methods.sequential_quadratic_programming.sequential_quadratic_programming",
        "designoptpy.point.methods.sequential_quadratic_programming.SqpOptions",
    ),
    SolverSpec(
        "mma",
        "designoptpy.point.methods.method_of_moving_asymptotes.method_of_moving_asymptotes",
        "designoptpy.point.methods.method_of_moving_asymptotes.MmaOptions",
    ),
    SolverSpec(
        "pattern-search",
        "designoptpy.point.methods.pattern_search.pattern_search",
        "designoptpy.point.methods.pattern_search.PatternSearchOptions",
    ),
    SolverSpec(
        "pareto-search",
        "designoptpy.point.methods.pareto_search.pareto_search",
        "designoptpy.point.methods.pareto_search.ParetoSearchOptions",
        True,
        problem_family="multiobjective",
    ),
    SolverSpec(
        "scipy-minimize",
        "designoptpy.point.adapters.scipy_minimize",
        "designoptpy.point.adapters.ScipyMinimizeOptions",
    ),
    SolverSpec(
        "scipy-differential-evolution",
        "designoptpy.point.adapters.scipy_differential_evolution",
        "designoptpy.point.adapters.ScipyDifferentialEvolutionOptions",
        True,
    ),
)
_LEAST_SQUARES_SOLVERS = {
    "gauss-newton": SolverSpec(
        "gauss-newton",
        "designoptpy.point.methods.gauss_newton.gauss_newton",
        "designoptpy.point.methods.gauss_newton.GaussNewtonOptions",
        problem_family="residual",
    ),
    "levenberg-marquardt": SolverSpec(
        "levenberg-marquardt",
        "designoptpy.point.methods.levenberg_marquardt.levenberg_marquardt",
        "designoptpy.point.methods.levenberg_marquardt.LevenbergMarquardtOptions",
        problem_family="residual",
    ),
}
# Solver names follow the choice-name rule of designoptpy.core.choices. The lookup tables are
# keyed by the choice key of each canonical name, so a lookup with choice_key(name) finds a
# solver in any accepted spelling. The check rejects two solver names with one key.
check_choice_names([*(entry.name for entry in _SOLVERS), *_LEAST_SQUARES_SOLVERS])
_SOLVER_NAMES = {choice_key(entry.name): entry for entry in _SOLVERS}
_LEAST_SQUARES_SOLVER_NAMES = {
    choice_key(name): entry for name, entry in _LEAST_SQUARES_SOLVERS.items()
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
    The function reads the same specifications used by dispatch. Descriptions contain import
    strings, so discovery does not import solver implementations or create a mutable plugin
    registry.
    """
    if problem_family is not None:
        problem_family = parse_choice(problem_family, _PROBLEM_FAMILIES, name="problem_family")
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
        Bundled solver name, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    SolverSpec
        Immutable description with lazy implementation and options import references.

    Raises
    ------
    TypeError
        name is not text.
    ValueError
        name does not identify a bundled solver. The message lists the canonical names.

    Notes
    -----
    The function resolves the existing registry metadata without executing a solver or loading
    its implementation.
    A caller can use options_type to locate the options class before constructing a problem.
    """
    if not isinstance(name, str):
        raise TypeError("solver name must be text.")
    key = choice_key(name)
    entry = _SOLVER_NAMES.get(key) or _LEAST_SQUARES_SOLVER_NAMES.get(key)
    if entry is None:
        supported = ", ".join(
            repr(item) for item in (*(spec.name for spec in _SOLVERS), *_LEAST_SQUARES_SOLVERS)
        )
        raise ValueError(f"unknown solver {name!r}; supported names are {supported}.")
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
    reuse_history_residuals: bool = True,
    refinement: str | SolverSpec | None = None,
    refinement_options: SolverOptions | None = None,
    return_constraint_tolerance: float | None = None,
    constraint_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> SolverResult:
    """Solve a problem through a common interface that selects the requested solver.

    The function returns a common scalar or Pareto result from a named solver, specification, or
    custom callback. Selecting and invoking the matching solver is dispatch.
    It checks problem family and options type before dispatch.
    Residual solvers require LeastSquaresProblem because scalar objective columns do not define
    residual equations.

    String names select bundled solvers. A bundled solver is called as
    ``solver(problem, options=options)``. A custom solver is called as ``solver(problem)``, or
    ``solver(problem, options=options)`` when ``options`` is not None. A custom solver with
    another parameter list needs a small adapter: a closure or a ``functools.partial`` object
    that receives the problem and calls the solver.

    Six workflow options add a policy around a named scalar or Pareto solver. The solver itself
    runs unchanged:

    - ``log_evaluations`` records every objective and constraint callback call.
    - ``feasible_start`` minimizes the nonlinear constraint violation before the solver starts.
    - ``return_best_feasible`` selects the best feasible design among the start, the retained
      history, and the final design. It applies to scalar solvers only.
    - ``refinement`` starts a second scalar solver from the design that the first solver returns.
    - ``return_constraint_tolerance`` judges every returned design of the workflow with one
      residual tolerance. It applies to scalar solvers only.
    - ``constraint_backoff`` solves a tightened problem, whose inequalities and bounds move
      inward, and judges the returned design against the original constraints. It applies to
      scalar solvers only.

    A callable is a function or object that supports a function call.

    Parameters
    ----------
    problem : OptimizationProblem | LeastSquaresProblem
        Objective/constraint problem, or an explicit residual problem for
        ``gauss-newton`` and ``levenberg-marquardt``. Residual solvers require
        LeastSquaresProblem; they never infer residuals from scalar objectives.
        Linear constraints and integer variables belong to the problem.
    solver : str | SolverFunction | SolverSpec
        Bundled solver name, solver specification, or custom solver callable. A name matches
        under the choice-name rule of :mod:`designoptpy.core.choices`, so ``"Quasi_Newton"``
        selects ``"quasi-newton"``. A custom solver
        takes the problem and an optional ``options`` keyword and returns a normalized result.
        The default is ``"scipy-minimize"``. Python only: the values ``"scipy-minimize"`` and
        ``"scipy-differential-evolution"`` select adapters that wrap SciPy. DesignOptRs fills
        these roles with its native ``"sqp"`` and ``"differential-evolution"`` solvers and has
        no counterpart. The DesignOptRs default is the native ``"sqp"``, the closest analog of
        SciPy SLSQP.
    options : SolverOptions | None
        Options record of the selected bundled solver, for example ``ScipyMinimizeOptions`` for
        ``"scipy-minimize"``. A custom solver receives the value unchanged. ``None`` selects the
        defaults of the solver.
    log_evaluations : bool
        When true, the workflow retains every objective and nonlinear constraint callback call
        in ``objective_log`` and ``constraint_log``. Default False. The loggers keep the callback
        layout: a ``combined`` callback stays combined, and separate ``inequality`` and ``equality``
        callbacks stay separate. Each user callback therefore runs as often as without logging, so
        logs change no design and no count, and the counts report the user-callback rows.
    log_history_limit : int | None
        Nonnegative maximum of retained calls in each log when ``log_evaluations`` is True;
        None retains all calls and zero retains none. The logs keep complete row counters after
        they discard old calls.
    feasible_start : FeasibleStartOptions | None
        Recovery settings. Default None skips recovery. When supplied, a scalar solver starts
        from the first feasible initial row. A Pareto solver keeps its initial rows only when
        all of them are feasible. Otherwise recovery starts from the initial row with the
        smallest summed overall violation of every constraint source. It minimizes positive
        nonlinear inequalities plus ``FeasibleStartOptions.equality_residual_weight`` times the
        squared nonlinear equalities, and it keeps the bounds, the linear constraints, and the
        integer variables as hard requirements (phase one). The solver then starts from the
        recovered design.
    return_best_feasible : bool
        When true, the workflow returns the best feasible design among the start, the retained
        history, and the final design when it improves the result or replaces an infeasible final
        design. Default False.
        A returned earlier design has status ``BEST_FEASIBLE_SELECTED`` and success False;
        ``solver_status`` keeps the termination of the solver run. A solver's stopping test
        certifies the point where it stopped, not an earlier iterate, so a replacement never
        reports convergence.
    reuse_history_residuals : bool
        Default True: the best-feasible selection reuses the constraint residuals that the
        history records of the gradient methods (steepest descent, conjugate gradient,
        quasi-Newton, modified Newton, L-BFGS, and trust region) hold for the same design, and
        evaluates the constraints only at the other candidates, at least the start. Stored
        residuals count only when their columns and tolerances match the problem constraints.
        The reuse is exact reuse of an observation at the same design and assumes a
        deterministic constraint model. Set False for a model that can change between calls:
        every candidate is then evaluated again, which costs one constraint row per retained
        record. The option has an effect only with ``return_best_feasible``.
    refinement : str | SolverSpec | None
        Bundled scalar solver that starts from the returned design of ``solver``. The result is
        a :class:`~designoptpy.point.results.SequentialOptimizationResult`. Default None.
    refinement_options : SolverOptions | None
        Options of the refinement solver, with the same rules as ``options``.
    return_constraint_tolerance : float | None
        Residual tolerance ``t`` of every returned-design decision of the workflow; default None
        keeps the tolerances of the constraint sources. A value judges every residual column of
        a returned design with ``c <= t`` and ``|h| <= t``, linear and nonlinear alike: the final
        verdict (``feasible``, ``success``, and the replacement of a converged status by
        INFEASIBLE), the best-feasible candidates, and both phase verdicts of a refinement. Bounds
        and integer coordinates stay exact. The solvers keep searching with the source
        tolerances. ``t`` must be finite, nonnegative, and at most ``problem.constraint_tolerance``,
        the smallest source tolerance. Without a constraint source that is
        ``DEFAULT_CONSTRAINT_TOLERANCE``, and ``t`` changes no verdict, because bounds and
        integer coordinates stay exact. The value applies to scalar solvers only.
    constraint_backoff : float
        Back-off ``d`` of the tightened problem; default 0.0 (no tightening). A finite
        nonnegative real number. With ``d > 0`` the solver solves a tightened problem: each
        nonlinear and linear inequality becomes ``c(x) + d <= 0``, a coordinate with two finite
        bounds moves inward by ``s = min(d, 1/2) * (ub - lb)``, and a coordinate with one finite
        bound moves by ``d`` (:func:`~designoptpy.point.workflow_wrappers.backed_off_bounds`).
        Equalities, fixed coordinates, and infinite bounds stay unchanged. The start rows are
        clipped into the tightened bounds. Without ``refinement`` the solver phase solves the
        tightened problem; with ``refinement`` only the refinement phase does. A ``feasible_start``
        recovery of a tightened phase also runs on the tightened problem, so its start check
        uses the back-off tolerance, and so does a best-feasible selection. The returned design is
        then judged with one counted query of the original constraints, so ``feasible`` keeps its
        meaning; ``return_constraint_tolerance`` applies to that query. The status of a tightened
        phase describes the tightened run: INFEASIBLE there means that the run did not meet the
        tightened constraints, while ``feasible`` describes the original constraints. Counts and
        logs record the original residuals. The value applies to scalar solvers and requires a
        problem without ``integer_variables``.
    backoff_tolerance : float | None
        Acceptance tolerance of both constraint sources of the tightened problem; default None
        uses ``s_min / 10`` with the smallest back-off ``s_min = min(d, every two-sided s)``.
        A finite nonnegative real number; it requires ``constraint_backoff > 0``.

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
        ``return_constraint_tolerance`` is negative, not finite, or larger than the smallest
        constraint-source tolerance. ``constraint_backoff`` or ``backoff_tolerance`` is negative
        or not finite, ``backoff_tolerance`` is given without a positive back-off, or a back-off
        meets a Pareto solver or a problem with integer variables.
    TypeError
        The options or a workflow option has the wrong type.

    Notes
    -----
    A custom solver receives the problem with counted callbacks. The result therefore reports
    the objective and constraint rows that the solver caused, and the final feasibility check
    qualifies its returned design. Dispatch never inspects the solver's parameter list, so a
    wrapped solver, such as a functools.partial object, receives the same arguments as the
    original function.

    With recovery, best-feasible selection, or a returned-design tolerance, the counts include the
    recovery work, the selection constraint checks, and one final constraint check of the
    returned design.
    Recovery is an attempt, not a feasibility certificate: the solver starts from the recovered
    design even when the recovery stops without feasibility. Integer problems use SciPy
    differential evolution for recovery, with the random generator ``rng`` of ``options`` when
    ``feasible_start`` supplies no ``rng``. Continuous problems use SciPy SLSQP.

    A workflow converts the ``rng`` of ``options`` into one Generator before the run (see
    :func:`_shared_generator`). The recovery and the solver then advance the same generator,
    so one integer seed reproduces both phases.

    With ``refinement``, the policies apply to both phases. The top-level design, objective, and
    status describe one phase, named by ``returned_phase``. The refinement design is returned only
    when it passes its final check and costs no more than a qualified search design; otherwise
    the search design is returned. Both checks use one rule: the constraint tolerances of the
    problem, or ``return_constraint_tolerance`` when it is set. The history identifiers of the
    refinement phase continue after the completed search iterations.

    Returned-design tolerance. Example: minimize ``x`` subject to ``0.5 - x <= 0`` with the source
    tolerance ``1e-6``. A search returns ``0.5`` and a refinement ``0.4999995``. Judged with the
    source tolerance, both pass, and the cheaper refinement is returned; an exact check of that
    design would then reject it. ``return_constraint_tolerance=0.0`` judges both phases with zero
    tolerance, so the search design is returned. Theory: one acceptance rule for every returned
    design makes the phase comparison and the final verdict agree. The value must not exceed
    the smallest source tolerance. Then the returned check can only be stricter than the search,
    so a design that the search judged infeasible never becomes feasible, and a converged status
    can only change to INFEASIBLE; status and ``feasible`` stay consistent without a second
    nominal status. Each phase and the workflow then run the final check of their accounting
    boundary with ``t``: a sampling or Bayesian result reads its selected row, and under a
    finite budget a result reuses its own record or matching verified observations; otherwise
    the check costs one counted constraint query.

    Constraint back-off. Theory: a design that meets the tightened problem within its tolerance
    ``t = s_min / 10`` meets each original requirement with the margin ``s - t >= 0.9 s``, when
    the start violates the tightened constraints by at most 1. The margin protects the returned
    design against a small model error or rounding. Tradeoff: the design can cost more than a
    design on the original boundary; to first order, the extra cost is the sum of each active
    back-off times its Lagrange multiplier. The records of a tightened phase (its witness,
    selected row, and own verdict) describe the tightened problem, so its accounting boundary
    ignores them and queries the original constraints once; this costs one counted constraint
    row per nonlinear callback. A refinement workflow then makes its usual final check of the
    returned design, except that under a finite budget a returned tightened refinement design
    keeps the verdict of that query, so no second query of the same design runs.

    During a workflow run the phases call counted callbacks, which enforce the evaluation
    budget. When the workflow returns, the retained ``search_result``, ``refinement_result``, and
    recovery ``feasibility_result`` get the callbacks of ``problem`` instead. Their
    ``merit_function`` then calls the caller's model directly: it adds no row to the finished
    run and cannot raise ``EvaluationBudgetExceededError``. This also holds for the phases of a
    nested workflow result that a custom ``SolverSpec`` solver returns. With module-level
    callbacks, the whole result can be saved with ``pickle``. The ``inner_result`` records of the
    augmented Lagrangian and penalty methods are an exception. They keep the counted callbacks of
    the run, so their merit can raise ``EvaluationBudgetExceededError`` after the run used its whole
    budget. A result that retains them cannot be saved with ``pickle``.
    """

    if not isinstance(log_evaluations, bool) or not isinstance(return_best_feasible, bool):
        raise TypeError("log_evaluations and return_best_feasible must be booleans.")
    if not isinstance(reuse_history_residuals, bool):
        raise TypeError("reuse_history_residuals must be a boolean.")
    if feasible_start is not None and not isinstance(feasible_start, FeasibleStartOptions):
        raise TypeError("feasible_start must be FeasibleStartOptions or None.")
    if refinement is not None and not isinstance(refinement, (str, SolverSpec)):
        raise TypeError("refinement must be a bundled solver name or SolverSpec.")
    if refinement is None and refinement_options is not None:
        raise ValueError("refinement_options requires refinement.")
    if return_constraint_tolerance is not None:
        return_constraint_tolerance = _as_real_scalar(
            return_constraint_tolerance, name="return_constraint_tolerance"
        )
        if not np.isfinite(return_constraint_tolerance) or return_constraint_tolerance < 0.0:
            raise ValueError("return_constraint_tolerance must be finite and nonnegative.")
    constraint_backoff = _as_real_scalar(constraint_backoff, name="constraint_backoff")
    if not np.isfinite(constraint_backoff) or constraint_backoff < 0.0:
        raise ValueError("constraint_backoff must be finite and nonnegative.")
    if backoff_tolerance is not None:
        backoff_tolerance = _as_real_scalar(backoff_tolerance, name="backoff_tolerance")
        if not np.isfinite(backoff_tolerance) or backoff_tolerance < 0.0:
            raise ValueError("backoff_tolerance must be finite and nonnegative.")
        if constraint_backoff == 0.0:
            raise ValueError("backoff_tolerance requires constraint_backoff > 0.")
    workflow_requested = (
        log_evaluations
        or feasible_start is not None
        or return_best_feasible
        or refinement is not None
        or return_constraint_tolerance is not None
        or constraint_backoff > 0.0
    )
    if isinstance(problem, LeastSquaresProblem):
        if callable(solver) or workflow_requested:
            raise ValueError(
                "LeastSquaresProblem dispatch requires a named residual solver without workflow "
                "options; call custom residual solvers directly."
            )
        residual_entry = (
            solver
            if isinstance(solver, SolverSpec)
            else _LEAST_SQUARES_SOLVER_NAMES.get(choice_key(solver))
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
        return _call_custom_solver(problem, solver, options=options)
    if (
        return_constraint_tolerance is not None
        and return_constraint_tolerance > problem.constraint_tolerance
    ):
        raise ValueError(
            "return_constraint_tolerance must not exceed the constraint tolerance of the problem."
        )
    if constraint_backoff > 0.0 and problem.has_integer_variables:
        raise ValueError("constraint_backoff requires a problem without integer_variables.")
    entry = _named_entry(solver, problem)
    function, options_type = entry.load()
    effective_options = _checked_options(options, options_type)
    if not workflow_requested:
        return function(problem, options=effective_options)

    # Load the workflow policies, like the solvers, only when a caller selects them.
    from designoptpy.point.workflow_wrappers import (
        _run_pareto_workflow,
        _run_scalar_workflow,
        _run_sequential_workflow,
        _with_caller_callbacks,
    )

    # The random generator of a stochastic solver also seeds integer recovery when
    # feasible_start has none. One Generator serves both phases.
    effective_options, recovery_generator = _shared_generator(effective_options)
    run = partial(function, options=effective_options)
    # Each workflow runs counted callbacks, which count rows and enforce the evaluation budget.
    # When it returns, its retained phase and recovery results get the caller's callbacks back.
    # Later inspection, such as a merit plot, then neither charges the finished run nor depends
    # on its local counting functions.
    if entry.problem_family == "multiobjective":
        if return_best_feasible or refinement is not None:
            raise ValueError("return_best_feasible and refinement apply only to scalar solvers.")
        if return_constraint_tolerance is not None:
            raise ValueError("return_constraint_tolerance applies only to scalar solvers.")
        if constraint_backoff > 0.0:
            raise ValueError("constraint_backoff applies only to scalar solvers.")
        pareto = _run_pareto_workflow(
            problem,
            cast(Callable[[OptimizationProblem], MultiobjectiveOptimizationResult], run),
            log_evaluations=log_evaluations,
            log_history_limit=log_history_limit,
            feasible_start=feasible_start,
            recovery_generator=recovery_generator,
        )
        return _with_caller_callbacks(pareto, problem)
    scalar_run = cast(Callable[[OptimizationProblem], OptimizationResult], run)
    if refinement is None:
        scalar = _run_scalar_workflow(
            problem,
            scalar_run,
            log_evaluations=log_evaluations,
            log_history_limit=log_history_limit,
            feasible_start=feasible_start,
            return_best_feasible=return_best_feasible,
            reuse_history_residuals=reuse_history_residuals,
            recovery_generator=recovery_generator,
            evaluation_policy=getattr(effective_options, "evaluation", EvaluationOptions()),
            return_constraint_tolerance=return_constraint_tolerance,
            constraint_backoff=constraint_backoff,
            backoff_tolerance=backoff_tolerance,
        )
        return _with_caller_callbacks(scalar, problem)
    refinement_entry = _named_entry(refinement, problem)
    if refinement_entry.problem_family != "scalar":
        raise ValueError("refinement must name a scalar solver.")
    refinement_function, refinement_options_type = refinement_entry.load()
    refinement_effective_options, refinement_generator = _shared_generator(
        _checked_options(refinement_options, refinement_options_type)
    )
    sequential = _run_sequential_workflow(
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
        reuse_history_residuals=reuse_history_residuals,
        search_generator=recovery_generator,
        refinement_generator=refinement_generator,
        search_policy=getattr(effective_options, "evaluation", EvaluationOptions()),
        refinement_policy=getattr(refinement_effective_options, "evaluation", EvaluationOptions()),
        return_constraint_tolerance=return_constraint_tolerance,
        refinement_backoff=constraint_backoff,
        backoff_tolerance=backoff_tolerance,
    )
    return _with_caller_callbacks(sequential, problem)


def _shared_generator(options: object) -> tuple[object, np.random.Generator | None]:
    """Convert the random-generator control of an options record into one shared Generator.

    A stochastic solver record has the field ``rng``: a NumPy ``Generator``, an integer seed,
    or None. ``numpy.random.default_rng`` converts it here, once, and the returned record holds
    that Generator. The workflow passes the same Generator to the feasible-start recovery. The
    recovery and the solver therefore advance one generator in sequence, so one integer seed
    reproduces the whole workflow. Without this step, an integer seed would start the recovery
    and the solver from the same state, and the two phases would draw equal random numbers.

    Parameters
    ----------
    options : object
        Checked solver options: an options record, a custom value, or None.

    Returns
    -------
    tuple[object, numpy.random.Generator | None]
        The options with ``rng`` replaced by the converted Generator, and that Generator.
        A value that is not a dataclass record with an ``rng`` field, including None, is
        returned unchanged with None.
    """
    if not is_dataclass(options) or isinstance(options, type) or not hasattr(options, "rng"):
        return options, None
    generator = np.random.default_rng(getattr(options, "rng", None))
    return replace(options, rng=generator), generator


def _named_entry(solver: str | SolverSpec, problem: OptimizationProblem) -> SolverSpec:
    """Resolve a bundled scalar or Pareto solver and check its integer support.

    The function matches a name under the choice-name rule of :mod:`designoptpy.core.choices`.
    It uses a passed
    specification directly. Residual solvers and unknown names raise before a solver is loaded.
    A continuous-only solver rejects a problem with integer variables.

    Parameters
    ----------
    solver : str | SolverSpec
        Bundled solver name or solver specification.
    problem : OptimizationProblem
        Problem whose integer metadata the solver must support.

    Returns
    -------
    SolverSpec
        Specification of a scalar or Pareto solver.

    Raises
    ------
    TypeError
        The solver needs a LeastSquaresProblem.
    ValueError
        The name is unknown, or the problem has integer variables and the solver handles only
        continuous variables.
    """
    key = choice_key(solver.name if isinstance(solver, SolverSpec) else solver)
    if key in _LEAST_SQUARES_SOLVER_NAMES:
        raise TypeError(f"{_LEAST_SQUARES_SOLVER_NAMES[key].name} requires LeastSquaresProblem.")
    entry = solver if isinstance(solver, SolverSpec) else _SOLVER_NAMES.get(key)
    if entry is None:
        supported = ", ".join(repr(item.name) for item in _SOLVERS)
        raise ValueError(f"unknown solver {solver!r}; supported names are {supported}.")
    if problem.has_integer_variables and not entry.integers:
        problem.require_continuous(entry.name)
    if entry.problem_family == "residual":
        raise TypeError(f"{entry.name} requires LeastSquaresProblem.")
    return entry


def _checked_options(options: SolverOptions | None, options_type: type[object] | None) -> object:
    """Return solver options after checking them against the declared options type.

    A typed solver receives the supplied record unchanged, or None for its defaults.
    A solver specification without a declared type receives the supplied value unchanged.

    Parameters
    ----------
    options : SolverOptions | None
        Supplied options value.
    options_type : type | None
        Options record class declared by the solver specification, or None.

    Returns
    -------
    object
        The supplied ``options`` value.

    Raises
    ------
    TypeError
        ``options`` is not None and is not an instance of ``options_type``.
    """
    if options_type is not None and options is not None and not isinstance(options, options_type):
        raise TypeError(f"solver options must be {options_type.__name__}.")
    return options


@account_evaluations
def _call_custom_solver(
    problem: OptimizationProblem,
    solver: SolverFunction,
    *,
    options: SolverOptions | None,
) -> SolverResult:
    """Call a custom solver with the counted problem and return its normalized result.

    The function calls ``solver(problem)``, or ``solver(problem, options=options)`` when
    ``options`` is not None. The accounting decorator passes a problem whose callbacks count their
    rows, so the result reports the user work that the custom solver caused. The decorator also
    qualifies the returned design.

    Parameters
    ----------
    problem : OptimizationProblem
        Counted problem passed to the custom solver.
    solver : SolverFunction
        Custom solver callable.
    options : SolverOptions | None
        Options value passed unchanged as the ``options`` keyword, or None to omit it.

    Returns
    -------
    SolverResult
        Scalar or Pareto result returned by the solver.

    Raises
    ------
    TypeError
        The solver does not return an OptimizationResult or MultiobjectiveOptimizationResult.
    """
    result = solver(problem) if options is None else solver(problem, options=options)
    if not isinstance(result, (OptimizationResult, MultiobjectiveOptimizationResult)):
        raise TypeError("custom solver must return a normalized optimization result.")
    return result
