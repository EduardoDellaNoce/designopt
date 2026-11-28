# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Call SciPy solvers and return common DesignOptPy result records.

Python only: these adapters wrap SciPy. DesignOptRs fills these roles with its native
``"sqp"`` and ``"differential-evolution"`` solvers and has no counterpart.

The module translates bounds, constraints, termination codes, and derivative counts at the
solver interface. Converting inputs and results between these interfaces makes each wrapper an
adapter. Each adapter takes one typed options record, like every other point solver. Thus
``solve`` can select the SciPy minimization method and seed SciPy differential evolution.

The module keeps solver diagnostics separate, so unavailable callback evidence remains
explicit.
History records use the observation (x, fun) that SciPy passes to its iteration callback.
Retained history then costs no extra objective calls.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.random import Generator
from scipy.optimize import Bounds as ScipyBounds
from scipy.optimize import NonlinearConstraint, OptimizeResult, minimize
from scipy.optimize import differential_evolution as scipy_de

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _projected_gradient,
)
from designoptpy.point.methods.constrained import (
    StationarityOptions,
    _check_gradient,
    _stationarity_evidence,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import (
    ConstraintValues,
    OptimizationProblem,
    _as_real_scalar,
    as_points,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)

type DerivativeFunction = Callable[[FloatArray], FloatArray]

# The differential-evolution adapter sets these keyword arguments itself.
_ADAPTER_DE_KEYWORDS = frozenset(
    {"args", "bounds", "callback", "constraints", "func", "integrality", "rng", "seed", "x0"}
)

# The scipy.optimize.minimize methods in the spelling of the SciPy documentation. SciPy itself
# ignores letter case; ScipyMinimizeOptions stores these canonical spellings.
_SCIPY_MINIMIZE_METHODS = (
    "Nelder-Mead",
    "Powell",
    "CG",
    "BFGS",
    "Newton-CG",
    "L-BFGS-B",
    "TNC",
    "COBYLA",
    "COBYQA",
    "SLSQP",
    "trust-constr",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
)
# SciPy reports success for these methods also after a small objective or step change. Such a
# stop is not an optimality test, so the adapter verifies first-order stationarity after it.
_STATIONARITY_CHECKED_METHODS = frozenset(
    {
        "slsqp",
        "l-bfgs-b",
        "tnc",
        "trust-constr",
        "bfgs",
        "cg",
        "newton-cg",
        "powell",
        "dogleg",
        "trust-ncg",
        "trust-krylov",
        "trust-exact",
    }
)


@dataclass(frozen=True, slots=True, eq=False)
class ScipyMinimizeOptions(ImmutableArrayRecord):
    """Controls of :func:`scipy_minimize`.

    Python only: this adapter wraps SciPy. DesignOptRs fills this role with its native
    sequential quadratic programming solver ``"sqp"`` and has no counterpart.

    The options select the SciPy local method, its method-specific controls, optional analytic
    derivatives, and the retained history. ``solve(problem, "scipy-minimize", options=...)``
    takes this record.

    Attributes
    ----------
    method : str
        Name of the ``scipy.optimize.minimize`` method: ``"Nelder-Mead"``, ``"Powell"``,
        ``"CG"``, ``"BFGS"``, ``"Newton-CG"``, ``"L-BFGS-B"``, ``"TNC"``, ``"COBYLA"``,
        ``"COBYQA"``, ``"SLSQP"``, ``"trust-constr"``, ``"dogleg"``, ``"trust-ncg"``,
        ``"trust-exact"``, or ``"trust-krylov"``. The record stores this canonical spelling of a
        name matched under the choice-name rule of :mod:`designoptpy.core.choices`. The default
        ``"SLSQP"`` selects Sequential Least Squares Programming. A problem with finite bounds needs
        ``Nelder-Mead``, ``Powell``, ``L-BFGS-B``, ``TNC``, ``SLSQP``, ``trust-constr``,
        ``COBYLA``, or ``COBYQA``. A constrained problem needs ``SLSQP``, ``trust-constr``,
        ``COBYLA`` (inequalities only), or ``COBYQA``.
    scipy_options : Mapping[str, object]
        Method-specific controls, passed as the ``options`` argument of
        ``scipy.optimize.minimize``, for example ``{"maxiter": 50, "ftol": 1e-10}``. The default
        empty mapping keeps the SciPy defaults. Set the method through ``method``; a ``"method"``
        key is rejected.
    gradient : DerivativeFunction | None
        Analytic objective gradient at one design vector, returning shape ``(n_variables,)``.
        None lets SciPy choose its derivative estimate, for example finite differences.
    hessian : DerivativeFunction | None
        Analytic objective Hessian at one design vector, returning shape
        ``(n_variables, n_variables)``. Only methods that use a Hessian call it.
    history_limit : int | None
        Nonnegative cap on the retained callback iterations. None keeps every record; zero keeps
        none and makes no history work. Counters and ``n_iterations`` include all completed work.
    retain_backend_result : bool
        Whether to keep the SciPy ``OptimizeResult`` in ``backend_result``. Default True.
    stationarity : StationarityOptions
        First-order check after a SciPy success of a method whose success can be a small
        objective or step change (see :func:`scipy_minimize`). The default verifies with the
        tolerances of :class:`~designoptpy.point.methods.constrained.StationarityOptions`.
        ``StationarityOptions(verify=False)`` reports every SciPy success as CONVERGED without
        the check: faster, but a stall can then pass as convergence.
    reuse_constraint_residuals : bool
        True (default) answers a constraint request at a recently evaluated design from the
        stored residuals of that design; see :func:`_scipy_constraints`. A ``combined``
        callback then runs once per design instead of once per residual group. The reuse
        assumes a deterministic model. Set False for a model whose residuals can change between
        calls at the same design: every request then runs its callbacks again.
    derivative_policy : DerivativePolicy
        Finite-difference steps of the stationarity check, their mode
        (``use_relative_step_size``), ``typical_x``, and the probe rows of one call
        (``evaluation_batch_size``), the :class:`~designoptpy.point.DerivativePolicy` defaults
        by default. With ``evaluation_batch_size=None`` each gradient and constraint Jacobian of
        the check sends all its probe designs to the objective or the constraint sources in one
        call, instead of one call per probe. The check keeps the nominal three-point stencil, so
        the policy stencil fields do not apply. The policy does not change the SciPy run itself.
    """

    method: str = "SLSQP"
    scipy_options: Mapping[str, object] = field(default_factory=dict)
    gradient: DerivativeFunction | None = None
    hessian: DerivativeFunction | None = None
    history_limit: int | None = None
    retain_backend_result: bool = True
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    reuse_constraint_residuals: bool = True
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)

    def __post_init__(self) -> None:
        """Validate the method name, SciPy controls, derivatives, and retention settings.

        The method rejects invalid controls before any model evaluation, then freezes the record
        fields.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`ScipyMinimizeOptions`.

        Returns
        -------
        None
            The method validates and initializes this ScipyMinimizeOptions instance in place. It
            returns no value.
        """
        if not isinstance(self.method, str):
            raise TypeError("method must be a SciPy minimize method name.")
        object.__setattr__(
            self, "method", parse_choice(self.method, _SCIPY_MINIMIZE_METHODS, name="method")
        )
        _validate_scipy_options(self.scipy_options, frozenset({"method"}))
        for name in ("gradient", "hessian"):
            if getattr(self, name) is not None and not callable(getattr(self, name)):
                raise TypeError(f"{name} must be callable or None.")
        if self.history_limit is not None:
            object.__setattr__(
                self,
                "history_limit",
                validate_integer(self.history_limit, "history_limit", minimum=0),
            )
        if not isinstance(self.retain_backend_result, bool):
            raise TypeError("retain_backend_result must be a boolean.")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions.")
        if not isinstance(self.reuse_constraint_residuals, bool):
            raise TypeError("reuse_constraint_residuals must be a boolean.")
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class ScipyDifferentialEvolutionOptions(ImmutableArrayRecord):
    """Controls of :func:`scipy_differential_evolution`.

    Python only: this adapter wraps SciPy. DesignOptRs fills this role with its native
    differential evolution solver ``"differential-evolution"`` and has no counterpart.

    The options set the random generator, the SciPy keyword controls, and the retained generation
    history. ``solve(problem, "scipy-differential-evolution", options=...)`` takes this record.

    A NumPy Generator stores and advances the state of reproducible random draws. A seed is an
    integer that sets the initial state of a new generator.

    Attributes
    ----------
    rng : numpy.random.Generator | int | None
        Random generator of the population draws: a NumPy Generator, a nonnegative integer
        seed, or None for fresh operating-system entropy. The adapter converts it with
        ``numpy.random.default_rng`` and passes the Generator to SciPy as its ``seed``. Equal
        seeds, or equal fresh generators, reproduce the same run. ``solve`` also uses this
        generator for integer feasible-start recovery when ``FeasibleStartOptions`` has none.
    scipy_options : Mapping[str, object]
        Keyword arguments of ``scipy.optimize.differential_evolution``, for example
        ``{"maxiter": 50, "popsize": 15, "polish": False}``. ``maxiter`` limits the generations;
        an explicit ``polish`` can add local evaluations after that limit. The adapter sets
        ``x0``, ``seed``, ``callback``, ``constraints``, and ``integrality`` itself, so these keys
        are rejected. ``workers != 1`` is rejected, because the callbacks run on the calling
        thread and the work counters count their rows there. ``vectorized=True`` (default
        False) sends each generation to the objective and to each constraint group as one batch
        of design rows instead of one call per member; see :func:`scipy_differential_evolution`.
        SciPy then updates the population once per generation (``updating="deferred"``), so the
        search path and the result differ from the default serial run.
    history_limit : int | None
        Nonnegative cap on the retained generation records. None keeps every record; zero keeps
        none. Counters and ``n_iterations`` include all completed generations.
    retain_backend_result : bool
        Whether to keep the SciPy ``OptimizeResult`` in ``backend_result``. Default True.
    reuse_constraint_residuals : bool
        True (default) answers a constraint request at a recently evaluated design from the
        stored residuals of that design, as in :class:`ScipyMinimizeOptions`. The reuse assumes
        a deterministic model. False runs the callbacks again for every request.
    """

    rng: Generator | int | None = None
    scipy_options: Mapping[str, object] = field(default_factory=dict)
    history_limit: int | None = None
    retain_backend_result: bool = True
    reuse_constraint_residuals: bool = True

    def __post_init__(self) -> None:
        """Validate the random generator, callback controls, and retention settings.

        The method rejects parallel workers here, before any model evaluation, because the
        adapter counts callback rows on the calling thread.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`ScipyDifferentialEvolutionOptions`.

        Returns
        -------
        None
            The method validates and initializes this ScipyDifferentialEvolutionOptions instance
            in place. It returns no value.
        """
        _validate_rng(self.rng)
        _validate_scipy_options(self.scipy_options, _ADAPTER_DE_KEYWORDS)
        workers = self.scipy_options.get("workers", 1)
        if not isinstance(workers, int) or isinstance(workers, bool) or workers != 1:
            raise ValueError("workers must be 1; parallel callback accounting is unsupported.")
        if self.history_limit is not None:
            object.__setattr__(
                self,
                "history_limit",
                validate_integer(self.history_limit, "history_limit", minimum=0),
            )
        if not isinstance(self.retain_backend_result, bool):
            raise TypeError("retain_backend_result must be a boolean.")
        if not isinstance(self.reuse_constraint_residuals, bool):
            raise TypeError("reuse_constraint_residuals must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)


@account_evaluations
def scipy_minimize(
    problem: OptimizationProblem, *, options: ScipyMinimizeOptions | None = None
) -> OptimizationResult:
    """Run ``scipy.optimize.minimize`` through the common result rules.

    Python only: this adapter wraps SciPy. DesignOptRs fills this role with its native
    sequential quadratic programming solver ``"sqp"`` and has no counterpart.
    ``"sqp"`` is the closest native analog of SciPy SLSQP, the default method of this adapter.

    The function requires one continuous starting design and a method that supports the supplied
    bounds and constraints. It converts the DesignOptPy residual groups to SciPy constraints, runs
    SciPy, and translates its result to the common result fields.

    The adapter evaluates the objective once at the starting design for
    ``initial_objective_value``. SciPy makes every other objective call and counts it in
    ``nfev``. The iteration callback receives SciPy's observation (x, fun), so the history
    records cost no extra objective calls. TNC passes only x, as SLSQP and COBYLA do in older
    SciPy versions. The adapter then evaluates the objective at x for each retained record.

    An analytic derivative comes from a supplied formula instead of finite differences.
    SciPy ``njev`` and ``nhev`` report the gradient and Hessian evaluation counts.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with one continuous initial design, its objective, bounds, and constraints.
    options : ScipyMinimizeOptions | None
        Method, SciPy controls, derivatives, and retention. None uses the defaults: SLSQP with
        the SciPy default controls.

    Returns
    -------
    OptimizationResult
        Final design and objective, translated SciPy termination status, evaluation counts, and
        callback iteration history. ``success`` is True only for CONVERGED; a SciPy success
        whose stationarity check fails reports STALLED with ``success`` False. When
        ``problem.evaluation_budget`` denies a callback batch, the status is MAX_EVALUATIONS and
        the result keeps the last iterate that SciPy reported with its value, or the start design.
        Only a rich iterate (``x`` and ``fun``) or a retained history record has a value; with
        ``history_limit=0``, TNC iterates therefore do not count. A denial before SciPy starts
        gives the start design with a NaN objective, and ``feasible`` is then None.

    Raises
    ------
    TypeError
        ``options`` is not a ScipyMinimizeOptions record.
    ValueError
        The problem has integer variables or several initial designs, or the method does not
        support the bounds or constraints.

    Notes
    -----
    SciPy reports a method-specific numeric status code. The adapter translates the code without
    matching message text. A code that SciPy uses for a work limit becomes ``MAX_ITERATIONS`` or
    ``MAX_EVALUATIONS``, so ``budget_exhausted`` is true. An unknown code becomes ``STOPPED``.
    See :func:`_scipy_status` for the codes.

    SciPy success is not always an optimality test. SLSQP stops on a small objective change,
    L-BFGS-B also on a small relative objective reduction (``ftol``), TNC also on small objective
    or step changes, trust-constr also on a small step (``xtol``), and Powell on small relative
    decreases. Such a stop shows only that progress became small. After a SciPy success of SLSQP,
    L-BFGS-B, TNC, trust-constr, BFGS, CG, Newton-CG, Powell, dogleg, or a trust-region Newton
    method, the adapter therefore checks first-order stationarity at a feasible returned design
    with ``options.stationarity``. It uses the check of the native constrained methods: a linear
    program finds the steepest descent rate over the directions that keep the active linearized
    constraints and the active bounds. The claim passes when that rate is at most
    ``tolerance * max(1, ||pg_0||_inf)``, with ``pg_0`` the projected gradient at the start.
    Otherwise the status is STALLED. A budget that denies the check gives MAX_EVALUATIONS.

    The check needs the constraint residuals at the returned design, the objective gradient and
    the constraint Jacobian there, and the linear program. The scale is at least 1, so a rate
    within the unscaled threshold ``tolerance`` passes for every start gradient. Only a rate
    above it needs the objective gradient at the start for the scale ``max(1, ||pg_0||_inf)``.
    The residuals cost no
    row when SciPy requested both groups of that design recently and
    ``reuse_constraint_residuals`` is on; otherwise they cost one constraint row. The bound-aware
    finite
    differences evaluate two probe rows per coordinate for each derivative (central differences,
    one-sided near a bound). The analytic ``gradient`` replaces the objective probes. For a short
    run, the check can cost as many rows as the solve itself; ``StationarityOptions(verify=False)``
    removes this cost and the guarantee. Nelder-Mead, COBYLA, and COBYQA stop on the size
    of their simplex or trust region, the analog of a mesh-size test, so their success stays
    CONVERGED without the check. An infeasible returned design is not checked; the final
    feasibility check reports it as INFEASIBLE.
    """

    controls = ScipyMinimizeOptions() if options is None else options
    if not isinstance(controls, ScipyMinimizeOptions):
        raise TypeError("options must be ScipyMinimizeOptions or None.")
    method = controls.method
    problem.require_continuous("scipy_minimize")
    bounded = np.any(np.isfinite(problem.bounds.lower)) or np.any(np.isfinite(problem.bounds.upper))
    if bounded and method.casefold() not in {
        "nelder-mead",
        "powell",
        "l-bfgs-b",
        "tnc",
        "slsqp",
        "trust-constr",
        "cobyla",
        "cobyqa",
    }:
        raise ValueError(f"method {method} does not support bounds.")
    if problem.has_constraints and method.casefold() not in {
        "slsqp",
        "trust-constr",
        "cobyla",
        "cobyqa",
    }:
        raise ValueError(f"method {method} does not support constraints.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("SciPy local minimization requires one initial point.")
    initial = problem.initial_design[0].copy()
    initial_objective_value = float("nan")
    try:
        initial_objective_value = _single_objective(problem, initial)
        residuals = _ConstraintResidualMemo(
            problem, initial, reuse=controls.reuse_constraint_residuals
        )
    except EvaluationBudgetExceededError as error:
        return _budget_stop_result(
            problem, error, None, initial, initial_objective_value, 0, [], EvaluationCounts()
        )
    scipy_constraints = _scipy_constraints(residuals)
    if method.casefold() == "cobyla" and "equality" in scipy_constraints:
        raise ValueError("method COBYLA does not support equality constraints.")
    derivative_calls = {"gradient": 0, "hessian": 0}

    def derivative(
        callback: DerivativeFunction | None, name: Literal["gradient", "hessian"]
    ) -> DerivativeFunction | None:
        """Count actual analytic calls while preserving derivative validation.

        If the analytic callback is absent, the function returns None so the solver can select its
        derivative policy. Otherwise it counts each actual callback invocation and validates the
        returned derivative. This separates analytic work evidence from solver estimates.

        Parameters
        ----------
        callback : DerivativeFunction | None
            Supplied analytic derivative, or None.
        name : {"gradient", "hessian"}
            Derivative kind, which sets the required output shape.

        Returns
        -------
        DerivativeFunction | None
            Counting and validating wrapper of ``callback``, or None.
        """
        if callback is None:
            return None

        def evaluate(point: FloatArray) -> FloatArray:
            """Validate one derivative with dimensions fixed by the problem.

            The function increments the analytic derivative counter before calling the supplied
            function. It requires a gradient vector or Hessian matrix with the problem dimension.
            Matching these shapes makes the derivative compatible with SciPy coordinate
            operations.

            Parameters
            ----------
            point : FloatArray
                Design vector, shape (n_variables,), at which SciPy requests the derivative.

            Returns
            -------
            FloatArray
                Finite real gradient, shape (n_variables,), or Hessian, shape
                (n_variables, n_variables).

            Raises
            ------
            ValueError
                The derivative is not finite or has another shape.
            """
            derivative_calls[name] += 1
            values = _real_derivative(callback, point, name=name)
            dimension = problem.bounds.dimension
            expected = (dimension,) if name == "gradient" else (dimension, dimension)
            if values.shape != expected:
                raise ValueError(f"{name} must return shape {expected}.")
            return values

        return evaluate

    history: list[IterationRecord] = []
    iterations = 0
    # Last accepted iterate with its value: the design of a budget stop.
    accepted: tuple[FloatArray, float] | None = None

    def record_iteration(intermediate_result: OptimizeResult | FloatArray) -> None:
        """Record one completed SciPy iteration.

        SciPy passes the current iterate in one of two forms. It selects the rich form because
        this parameter is named ``intermediate_result``: an ``OptimizeResult`` with the design
        ``x`` and its objective value ``fun``. The array form is the design alone. The function
        keeps the iterate and its value as the design of a later budget stop. With
        ``history_limit=0``, it retains no record and keeps only a rich iterate, so retention
        costs no objective call.

        Parameters
        ----------
        intermediate_result : OptimizeResult | FloatArray
            Current iterate, as a rich result with ``x`` and ``fun`` or as a design vector.

        Returns
        -------
        None
            The function counts the completed iteration, keeps the accepted iterate, and retains
            its record when configured. It does not request SciPy termination.
        """
        nonlocal iterations, accepted
        iterations += 1
        if controls.history_limit == 0 and getattr(intermediate_result, "fun", None) is None:
            # A design without its value would need an objective call.
            return
        point, value = _backend_observation(problem, intermediate_result)
        accepted = (point, value)
        if controls.history_limit == 0:
            return
        history.append(IterationRecord(iteration=iterations, point=point, objective_value=value))
        _limit_history(history, controls.history_limit)

    try:
        result = minimize(
            lambda point: _single_objective(problem, point),
            initial,
            method=method,
            bounds=ScipyBounds(problem.bounds.lower, problem.bounds.upper) if bounded else None,
            constraints=tuple(scipy_constraints.values()),
            callback=record_iteration,
            options=dict(controls.scipy_options),
            jac=derivative(controls.gradient, "gradient"),
            hess=derivative(controls.hessian, "hessian"),
        )
    except EvaluationBudgetExceededError as error:
        return _budget_stop_result(
            problem,
            error,
            accepted,
            initial,
            initial_objective_value,
            iterations,
            history,
            EvaluationCounts(
                gradient=derivative_calls["gradient"] if controls.gradient is not None else None,
                hessian=derivative_calls["hessian"] if controls.hessian is not None else None,
            ),
        )
    status = _scipy_status(method, result, controls.scipy_options, problem.bounds.dimension)
    point = np.asarray(result.x, dtype=np.float64)
    message = str(result.message)
    check_gradients = 0
    if status is OptimizationStatus.CONVERGED and method.casefold() in (
        _STATIONARITY_CHECKED_METHODS
    ):
        analytic_gradient = derivative(controls.gradient, "gradient")
        status, message, check_gradients = _verify_scipy_stationarity(
            problem,
            residuals,
            point,
            float(result.fun),
            initial,
            initial_objective_value,
            controls.stationarity,
            None
            if analytic_gradient is None
            else lambda _scalar, design: analytic_gradient(design),
            message,
            controls.derivative_policy,
        )
    backend_gradients = _backend_count(result, "njev")
    return OptimizationResult(
        problem=problem,
        point=point,
        objective_value=float(result.fun),
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=int(getattr(result, "nit", iterations)),
        counts=EvaluationCounts(
            gradient=derivative_calls["gradient"]
            if controls.gradient is not None
            else None
            if backend_gradients is None
            else backend_gradients + check_gradients,
            hessian=derivative_calls["hessian"]
            if controls.hessian is not None
            else _backend_count(result, "nhev"),
        ),
        initial_point=initial,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        backend_result=result if controls.retain_backend_result else None,
    )


@account_evaluations
def scipy_differential_evolution(
    problem: OptimizationProblem, *, options: ScipyDifferentialEvolutionOptions | None = None
) -> OptimizationResult:
    """Run SciPy differential evolution through the common result rules.

    Python only: this adapter wraps SciPy. DesignOptRs fills this role with its native
    differential evolution solver ``"differential-evolution"`` and has no counterpart.

    Differential evolution (DE) is a population method. Each generation mixes the differences
    of population members into trial designs and keeps a trial when it improves its member.
    The adapter runs one callback call per member by default, or one batch per generation in
    vectorized mode, and retains optional generation records.

    The adapter projects the initial design into the bounds and integer domain, evaluates the
    objective there once for ``initial_objective_value``, and passes it to SciPy as ``x0``.
    The generation callback receives SciPy's observation (x, fun) of the best member, so the
    history records cost no extra objective calls. SciPy does not evaluate the objective of a
    member that violates the constraints; its ``fun`` is positive infinity. A record of a
    generation whose best member is infeasible keeps that infinite value.

    By default, SciPy calls the objective once per population member, with one design row, and
    each constraint group once per member. With ``scipy_options["vectorized"] = True``, SciPy
    passes all members of one step as the columns of one array. The adapter transposes that
    array into design rows and sends them to the objective and to each constraint group as one
    batch, so the callback and accounting overhead occur once per generation. A batch that
    holds no member (all trials of a generation violate the constraints) calls no callback.
    The counters keep their meaning: one row per member, and one batch per call. SciPy then
    updates the population once per generation (``updating="deferred"``) instead of after each
    trial; the adapter passes this value unless ``scipy_options`` sets ``updating``. All trials
    of a generation then use the population of the previous generation. This is a
    solution-quality tradeoff: the search path, the result, and the number of generations
    differ from the default serial run with the same seed. Under an evaluation budget, the
    budget admits or denies a whole generation batch. The polishing step after the generations
    still sends single designs. ``workers != 1`` is rejected, because the callbacks run on the
    calling thread. This function converts problem inputs and result fields between SciPy and
    DesignOptPy; it is an adapter.

    The result records the bit-generator state of the converted generator before SciPy draws
    from it, in ``initial_rng_state``. The default ``"latinhypercube"`` initial population and
    the generations draw from that state, so the recorded state replays the run. The
    ``"sobol"`` and ``"halton"`` initial populations (``scipy_options["init"]``) spawn a child
    generator from the seed sequence instead. Replay those runs with a full copy of the
    generator made before the solve, ``designoptpy.core.sampling.copy_generator(rng)``, or with
    the same integer seed.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with one initial design, finite bounds, optional integer variables, and optional
        constraints.
    options : ScipyDifferentialEvolutionOptions | None
        Random generator, SciPy keyword controls, and retention. None uses the defaults.

    Returns
    -------
    OptimizationResult
        Best population design and objective, translated SciPy termination status, evaluation
        counts, and generation history. The status names the reason why the run stopped:

        - ``CONVERGED``, the only success: the population-spread test ended the generations,
          and the final check of the accounting boundary found the returned design feasible.
          A returned design that fails that check gives ``INFEASIBLE``.
        - ``MAX_ITERATIONS``: the ``maxiter`` generation limit ran out first.
        - ``MAX_EVALUATIONS``: ``problem.evaluation_budget`` denied a callback batch. The result
          keeps the best member of the last completed generation, or the start design when no
          generation completed. A denial before SciPy starts gives the start design with a NaN
          objective, and ``feasible`` is then None.

    Raises
    ------
    TypeError
        ``options`` is not a ScipyDifferentialEvolutionOptions record.
    ValueError
        The problem has several initial designs.

    Notes
    -----
    SciPy ends the generations in one of three ways. The population-spread test passes when the
    standard deviation of the population objectives is at most ``atol + tol * |mean|``; a member
    that violates a constraint has an infinite objective, so the test then fails. The ``maxiter``
    limit can run out. The generation callback can request a stop, but the callback of this
    adapter never does. SciPy reports success after the spread test only when its own final
    check finds every constraint violation equal to zero.

    The spread test is the convergence test of SciPy differential evolution, so the adapter
    reports it as ``CONVERGED``. The test checks only that the population objectives agree. It
    proves neither a global minimum nor first-order stationarity. The status also stays
    ``CONVERGED`` when SciPy's exact check rejects the returned design: the final check of the
    accounting boundary then decides feasibility with the tolerances of the problem. Optional
    polishing (``scipy_options["polish"]``, SciPy default True) runs a local SciPy method after
    the generations. It can move the returned design, but the status still names the spread
    test.

    SciPy reports no status code for differential evolution, and its public function has no
    ``maxfun`` limit. The adapter therefore separates the two stop reasons by the generation
    count: a failure after ``maxiter`` completed generations is the limit, and any other
    outcome follows the spread test. When the spread test passes in the last permitted
    generation and SciPy's own final check fails, the run reports ``MAX_ITERATIONS``; both
    reasons then hold.

    A denied batch raises inside SciPy, so SciPy returns no result. The adapter catches the
    denial and keeps the best member that the last completed generation reported, with its
    value, at no extra callback cost.
    """

    controls = ScipyDifferentialEvolutionOptions() if options is None else options
    if not isinstance(controls, ScipyDifferentialEvolutionOptions):
        raise TypeError("options must be ScipyDifferentialEvolutionOptions or None.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("SciPy differential evolution requires one initial point.")
    initial = problem.project(problem.initial_design[0])[0]
    initial_objective_value = float("nan")
    try:
        initial_objective_value = _single_objective(problem, initial)
        residuals = _ConstraintResidualMemo(
            problem, initial, reuse=controls.reuse_constraint_residuals
        )
    except EvaluationBudgetExceededError as error:
        return _budget_stop_result(
            problem, error, None, initial, initial_objective_value, 0, [], EvaluationCounts()
        )
    scipy_constraints = _scipy_constraints(residuals)
    history: list[IterationRecord] = []
    generations = 0
    # Best member of the last completed generation with its value: the design of a budget stop.
    accepted: tuple[FloatArray, float] | None = None

    def record_generation(intermediate_result: OptimizeResult | FloatArray) -> None:
        """Record the best member after one completed generation.

        SciPy passes an ``OptimizeResult`` with the best design ``x`` and its objective value
        ``fun``, because this parameter is named ``intermediate_result``. The function keeps
        that member as the design of a later budget stop. With ``history_limit=0``, it retains
        no history record. Returning None lets SciPy continue the run.

        Parameters
        ----------
        intermediate_result : OptimizeResult | FloatArray
            Best member after the generation, as a rich result or as a design vector.

        Returns
        -------
        None
            The function counts the completed generation, keeps its best member, and retains its
            record when configured. It does not request SciPy termination.
        """
        nonlocal generations, accepted
        generations += 1
        if controls.history_limit == 0 and getattr(intermediate_result, "fun", None) is None:
            # A design without its value would need an objective call.
            return
        point, value = _backend_observation(problem, intermediate_result)
        accepted = (point, value)
        if controls.history_limit == 0:
            return
        history.append(IterationRecord(iteration=generations, point=point, objective_value=value))
        _limit_history(history, controls.history_limit)

    integrality = np.zeros(problem.bounds.dimension, dtype=bool)
    integrality[problem.integer_variables] = True
    # Convert the rng control once and keep the state before the first draw for replay. SciPy
    # 1.12 names this keyword seed; a Generator passed as seed is used directly.
    generator = np.random.default_rng(controls.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    scipy_options = dict(controls.scipy_options)
    if scipy_options.get("vectorized", False):
        # SciPy uses deferred updating in vectorized mode; passing it avoids SciPy's warning.
        scipy_options.setdefault("updating", "deferred")
    try:
        result = scipy_de(
            lambda point: _population_objective(problem, point),
            list(zip(problem.bounds.lower, problem.bounds.upper, strict=True)),
            x0=initial,
            seed=generator,
            callback=record_generation,
            constraints=tuple(scipy_constraints.values()),
            integrality=integrality,
            **scipy_options,
        )
    except EvaluationBudgetExceededError as error:
        return _budget_stop_result(
            problem,
            error,
            accepted,
            initial,
            initial_objective_value,
            generations,
            history,
            # SciPy reports its polishing gradients only in a returned result.
            EvaluationCounts(gradient=None, hessian=None),
            initial_rng_state,
        )
    n_generations = int(getattr(result, "nit", generations))
    # SciPy ends the generations by the spread test or by the maxiter limit; the callback of
    # this adapter never requests a stop. A SciPy failure before the limit therefore follows the
    # spread test: only SciPy's exact final constraint check can withdraw the success of that
    # test, and the final check of the accounting boundary decides feasibility instead.
    message = str(result.message)
    if not result.success and n_generations >= _work_limit(controls.scipy_options, "maxiter", 1000):
        status = OptimizationStatus.MAX_ITERATIONS
    else:
        status = OptimizationStatus.CONVERGED
        if not result.success:
            message += (
                " The population-spread test ended the generations; the final check decides"
                " feasibility with the problem tolerances."
            )
    return OptimizationResult(
        problem=problem,
        point=np.asarray(result.x, dtype=np.float64),
        objective_value=float(result.fun),
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=n_generations,
        counts=EvaluationCounts(
            gradient=_backend_count(result, "njev"), hessian=_backend_count(result, "nhev")
        ),
        initial_point=initial,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        backend_result=result if controls.retain_backend_result else None,
        initial_rng_state=initial_rng_state,
    )


def _validate_scipy_options(values: object, reserved: frozenset[str]) -> None:
    """Require a mapping of SciPy control names without keys that the adapter sets.

    Parameters
    ----------
    values : object
        Candidate SciPy controls.
    reserved : frozenset[str]
        Control names that the adapter sets itself.

    Returns
    -------
    None
        The function returns normally for valid controls and raises for a malformed mapping or a
        reserved key.

    Raises
    ------
    TypeError
        ``values`` is not a mapping with string keys.
    ValueError
        ``values`` contains a reserved key.
    """
    if not isinstance(values, Mapping) or any(not isinstance(key, str) for key in values):
        raise TypeError("scipy_options must be a mapping with string keys.")
    conflicts = sorted(reserved.intersection(values))
    if conflicts:
        raise ValueError(f"scipy_options must not set {', '.join(conflicts)}; the adapter sets it.")


class _ConstraintResidualMemo:
    """Keep the constraint residuals of the designs that a SciPy run evaluated last.

    SciPy requests the inequality group and the equality group of a design in two separate
    calls, and it requests some designs again. SLSQP and trust-constr request one group at an
    iterate and at its finite-difference probes, then the other group at the same designs.
    COBYQA requests its interpolation points again in later iterations. The memo stores the
    residuals of the last ``2 * n_variables + 2`` designs, keyed by the exact bits of the design
    vector, and answers a repeated request from them. This window covers the repeats above:
    a repeat follows at most ``2 * n_variables + 1`` other designs. A vectorized
    differential-evolution request holds a whole population; the memo then keeps every design
    of that request, so the request for the other group of the population is answered too.

    A ``combined`` callback returns both groups, so one call stores both groups of its design.
    A separate ``inequality`` or ``equality`` callback stores only its own group, so a request
    still runs only the callback of its group. The memo calls the counted callbacks of the
    problem, so the work counters and the evaluation budget see only the calls that ran.

    This is exact reuse of an observation at the same design, so it assumes a deterministic
    model. With ``reuse=False`` the memo stores nothing, and every request runs its callbacks
    again. Then a combined callback runs once for each group request, as without the memo.
    The memo is mutable working state of one adapter run.
    """

    def __init__(self, problem: OptimizationProblem, initial: FloatArray, *, reuse: bool) -> None:
        """Evaluate all constraint sources at the start design to learn the group widths.

        Parameters
        ----------
        problem : OptimizationProblem
            Problem with counted callbacks. Its ``linear_constraints`` and ``constraints``
            define the residual groups.
        initial : FloatArray
            Start design vector, shape (n_variables,), of the width probe. With reuse on, the
            memo keeps its residuals, so a SciPy request at the start costs no row.
        reuse : bool
            True stores and reuses residuals. False stores nothing.

        Returns
        -------
        None
            The constructor evaluates the start residuals once (one counted row per nonlinear
            callback) and initializes the memo.

        Raises
        ------
        EvaluationBudgetExceededError
            The evaluation budget denies the width probe.
        """
        self.problem = problem
        self.capacity = 2 * problem.bounds.dimension + 2 if reuse else 0
        start = problem.evaluate_constraints(initial)
        self.widths = {"inequality": start.inequality.shape[1], "equality": start.equality.shape[1]}
        self.inequality_tolerance = start.inequality_tolerance
        self.equality_tolerance = start.equality_tolerance
        source = problem.constraints
        # One evaluation gives both groups without an extra callback when the nonlinear source is
        # absent or combined. A group runs no callback when only linear rows can define it.
        self.one_call_gives_both = source is None or source.combined is not None
        self.callback_free = {
            group: source is None or (source.combined is None and getattr(source, group) is None)
            for group in ("inequality", "equality")
        }
        self.entries: dict[bytes, dict[str, FloatArray]] = {}
        key = as_points(initial, dimension=problem.bounds.dimension).tobytes()
        self._remember([key], {"inequality": start.inequality, "equality": start.equality})

    def group(self, points: FloatArray, group: Literal["inequality", "equality"]) -> FloatArray:
        """Return the residuals of one group at design rows, from the memo where it holds them.

        The rows that the memo cannot answer are evaluated together in one batch.

        Parameters
        ----------
        points : FloatArray
            One design vector or design rows, shape (n_samples, n_variables).
        group : {"inequality", "equality"}
            Residual group.

        Returns
        -------
        FloatArray
            Finite residuals of the group, shape (n_samples, n_group_columns): the linear rows
            first, then the nonlinear residuals. The array is new, so a caller cannot change a
            stored value.
        """
        samples = as_points(points, dimension=self.problem.bounds.dimension)
        if self.capacity == 0 or samples.shape[0] == 0:
            return self.problem.evaluate_constraint_group(samples, group)
        keys = [row.tobytes() for row in samples]
        missing = [
            index for index, key in enumerate(keys) if group not in self.entries.get(key, {})
        ]
        if missing:
            rows = samples[missing]
            if self.one_call_gives_both:
                values = self.problem.evaluate_constraints(rows)
                found = {"inequality": values.inequality, "equality": values.equality}
            else:
                found = {group: self.problem.evaluate_constraint_group(rows, group)}
            self._remember([keys[index] for index in missing], found)
        result = np.vstack([self.entries[key][group].reshape(1, -1) for key in keys])
        self._keep_recent(keys)
        return result

    def values(self, point: FloatArray) -> ConstraintValues:
        """Return the residuals of every constraint source at one design with their tolerances.

        A group that the memo holds for this design costs no callback. So does a group that
        only linear rows define. When a group needs a callback that the memo cannot answer, the
        method evaluates all constraint sources at the design, as ``evaluate_constraints`` does.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        ConstraintValues
            One-row residuals with the per-column tolerances of the problem sources.
        """
        samples = as_points(point, dimension=self.problem.bounds.dimension)
        if self.capacity == 0:
            return self.problem.evaluate_constraints(samples)
        key = samples.tobytes()
        entry = self.entries.get(key, {})
        groups: dict[str, FloatArray] = {}
        for group in ("inequality", "equality"):
            if group in entry:
                groups[group] = entry[group].reshape(1, -1)
            elif self.callback_free[group]:
                groups[group] = self.problem.evaluate_constraint_group(samples, group)
            else:
                fresh = self.problem.evaluate_constraints(samples)
                self._remember([key], {"inequality": fresh.inequality, "equality": fresh.equality})
                self._keep_recent([key])
                return fresh
        return ConstraintValues(
            groups["inequality"],
            groups["equality"],
            self.inequality_tolerance,
            self.equality_tolerance,
        )

    def _remember(self, keys: list[bytes], found: dict[str, FloatArray]) -> None:
        """Store evaluated residual groups, one row per design key.

        Parameters
        ----------
        keys : list[bytes]
            Exact bits of each evaluated design vector, in row order.
        found : dict[str, FloatArray]
            Evaluated groups, ``"inequality"`` and/or ``"equality"``, each shape
            (len(keys), n_group_columns).

        Returns
        -------
        None
            The memo keeps a copy of each row under its design key.
        """
        if self.capacity == 0:
            return
        for position, key in enumerate(keys):
            entry = self.entries.setdefault(key, {})
            for group, residuals in found.items():
                entry[group] = np.array(residuals[position], dtype=np.float64)

    def _keep_recent(self, keys: list[bytes]) -> None:
        """Mark the designs of a request as the newest and drop the oldest designs.

        The memo keeps at most ``capacity`` designs, or all designs of the current request when
        the request is larger. A vectorized population request is then still stored when SciPy
        requests its other residual group.

        Parameters
        ----------
        keys : list[bytes]
            Exact bits of the design vectors of the current request.

        Returns
        -------
        None
            The memo reorders and trims its entries in place.
        """
        for key in keys:
            if key in self.entries:
                self.entries[key] = self.entries.pop(key)
        limit = max(self.capacity, len(set(keys)))
        while len(self.entries) > limit:
            del self.entries[next(iter(self.entries))]


def _scipy_constraints(
    residuals: _ConstraintResidualMemo,
) -> dict[Literal["inequality", "equality"], NonlinearConstraint]:
    """Convert the residual groups of a problem into SciPy nonlinear constraints.

    The function builds one SciPy constraint for each nonempty group: inequality residuals in
    ``(-inf, 0]`` and equality residuals equal to zero. The widths come from the start
    evaluation of the memo. Each group holds the linear rows of the problem first, then the
    nonlinear residuals. SciPy requests each group separately. Each request reads the memo
    first, so a repeated design costs no callback row; see :class:`_ConstraintResidualMemo`. A
    request that the memo cannot answer runs only the callbacks of its own group, or the
    ``combined`` callback once for both groups.

    Parameters
    ----------
    residuals : _ConstraintResidualMemo
        Residual memo of the run, which holds the problem and the group widths.

    Returns
    -------
    dict[{"inequality", "equality"}, NonlinearConstraint]
        One SciPy constraint for each nonempty group, inequality group first. Empty without
        constraints.
    """

    def scipy_group(point: FloatArray, group: Literal["inequality", "equality"]) -> FloatArray:
        """Return one residual group in the orientation that SciPy uses.

        Parameters
        ----------
        point : FloatArray
            One design vector, shape (n_variables,), or, in vectorized differential evolution,
            one design per column, shape (n_variables, n_designs).
        group : {"inequality", "equality"}
            Residual group.

        Returns
        -------
        FloatArray
            Shape (n_group_columns,) for one design vector, or (n_group_columns, n_designs) for
            designs in columns.
        """
        designs = np.asarray(point)
        if designs.ndim == 2:
            return residuals.group(designs.T, group).T
        return residuals.group(designs, group).reshape(-1)

    entries: dict[Literal["inequality", "equality"], NonlinearConstraint] = {}
    if residuals.widths["inequality"]:
        entries["inequality"] = NonlinearConstraint(
            lambda point: scipy_group(point, "inequality"), -np.inf, 0.0
        )
    if residuals.widths["equality"]:
        entries["equality"] = NonlinearConstraint(
            lambda point: scipy_group(point, "equality"), 0.0, 0.0
        )
    return entries


def _backend_observation(
    problem: OptimizationProblem, intermediate_result: OptimizeResult | FloatArray
) -> tuple[FloatArray, float]:
    """Return the design and objective value of one SciPy callback iterate.

    A rich ``OptimizeResult`` carries the design ``x`` and its objective value ``fun`` that SciPy
    already observed; the function returns them without an objective call. The value can be
    positive infinity for a differential-evolution member that violates the constraints. An array
    iterate carries the design alone; the function evaluates the objective at it once.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective evaluates an array iterate.
    intermediate_result : OptimizeResult | FloatArray
        SciPy callback iterate.

    Returns
    -------
    tuple[FloatArray, float]
        Copied design vector, shape ``(n_variables,)``, and its objective value.
    """
    point = getattr(intermediate_result, "x", None)
    value = getattr(intermediate_result, "fun", None)
    if point is None or value is None:
        design = np.asarray(intermediate_result, dtype=np.float64).reshape(-1).copy()
        return design, _single_objective(problem, design)
    return np.asarray(point, dtype=np.float64).reshape(-1).copy(), float(value)


def _budget_stop_result(
    problem: OptimizationProblem,
    error: EvaluationBudgetExceededError,
    accepted: tuple[FloatArray, float] | None,
    initial: FloatArray,
    initial_objective_value: float,
    n_iterations: int,
    history: list[IterationRecord],
    counts: EvaluationCounts,
    initial_rng_state: Mapping[str, object] | None = None,
) -> OptimizationResult:
    """Return the result of a SciPy run that the evaluation budget stopped.

    A denied callback batch raises inside SciPy, so SciPy returns no result. The function keeps
    the last design that SciPy accepted with a known value, as the native methods keep their last
    accepted design. Without such a design, it keeps the start design. The status is
    MAX_EVALUATIONS and ``success`` is False. The accounting boundary then runs the final check;
    when the budget denies that check too, ``feasible`` is None. A NaN start value marks a denial
    before the start was evaluated, so the boundary runs no check and ``feasible`` is None.

    Parameters
    ----------
    problem : OptimizationProblem
        Counted problem of the run.
    error : EvaluationBudgetExceededError
        Denied callback batch.
    accepted : tuple[FloatArray, float] | None
        Last accepted design, shape (n_variables,), with its objective value, or None when SciPy
        reported no iterate with a value.
    initial : FloatArray
        Start design, shape (n_variables,).
    initial_objective_value : float
        Objective at the start design, or NaN when the budget denied that evaluation.
    n_iterations : int
        Completed SciPy iterations or generations.
    history : list[IterationRecord]
        Retained iteration records.
    counts : EvaluationCounts
        Derivative counts that are known without a SciPy result. The accounting boundary
        replaces the objective and constraint counts.
    initial_rng_state : Mapping[str, object] | None
        Bit-generator state before the first random draw, or None for a deterministic method.

    Returns
    -------
    OptimizationResult
        Budget-stop result without ``backend_result``.
    """
    point, value = (initial, initial_objective_value) if accepted is None else accepted
    return OptimizationResult(
        problem=problem,
        point=point.copy(),
        objective_value=value,
        status=OptimizationStatus.MAX_EVALUATIONS,
        success=False,
        message=_budget_message(error),
        n_iterations=n_iterations,
        counts=counts,
        initial_point=initial,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        initial_rng_state=initial_rng_state,
    )


def _real_derivative(callback: DerivativeFunction, point: FloatArray, *, name: str) -> FloatArray:
    """Validate an analytic derivative before a solver can cast its raw output.

    The function rejects complex, nonnumeric, and NaN or infinite derivative outputs before the
    solver implementation converts them. Early validation prevents a solver cast from discarding
    invalid imaginary components. Converting raw values to the required numeric type is coercion;
    validation
    must precede it.

    Parameters
    ----------
    callback : DerivativeFunction
        Supplied analytic gradient or Hessian.
    point : FloatArray
        Design vector at which SciPy requests the derivative.
    name : str
        Derivative name used in error messages.

    Returns
    -------
    FloatArray
        Finite real derivative values in the shape that the callback returned.
    """
    values = as_float_array(callback(point), name=name)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values


def _backend_count(result: object, name: str) -> int | None:
    """Keep solver-reported derivative work distinct from unavailable evidence.

    The function returns an available solver derivative count as an integer, or None when it is
    unavailable. An unavailable count must not be reported as zero work.

    Parameters
    ----------
    result : object
        SciPy result record.
    name : str
        Count attribute, ``"njev"`` or ``"nhev"``.

    Returns
    -------
    int | None
        Nonnegative count, or None when SciPy reports none.
    """
    value = getattr(result, name, None)
    return None if value is None else int(value)


def _single_objective(problem: OptimizationProblem, point: FloatArray) -> float:
    """Return the sole scalar objective value and reject vector objectives.

    The function evaluates one design through the objective callback and requires one finite
    objective value. This adapter represents scalar optimization and cannot minimize a vector
    objective directly.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective is evaluated.
    point : FloatArray
        One design vector, shape ``(n_variables,)``.

    Returns
    -------
    float
        Finite objective value of the design.
    """
    value = as_float_array(
        problem.objective(as_float_array(point, name="point").reshape(1, -1)), name="objective"
    )
    if value.size != 1:
        raise ValueError("SciPy adapters require a scalar objective.")
    if not np.all(np.isfinite(value)):
        raise ValueError("objective must return a finite scalar.")
    return float(value.reshape(-1)[0])


def _population_objective(problem: OptimizationProblem, point: FloatArray) -> float | FloatArray:
    """Return the scalar objective of one design or of designs stored as columns.

    SciPy differential evolution passes one design vector in serial mode and in its polishing
    step. In vectorized mode it passes the designs of one step as the columns of one array. The
    function sends those columns to the objective as one batch of design rows. An empty batch
    (no column) returns an empty vector without a callback.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective is evaluated.
    point : FloatArray
        One design vector, shape (n_variables,), or designs as columns, shape
        (n_variables, n_designs).

    Returns
    -------
    float | FloatArray
        Finite objective value of one design vector, or the finite values of the columns, shape
        (n_designs,).

    Raises
    ------
    ValueError
        The objective returns another number of values than one per design, or a value that
        is not finite.
    """
    designs = as_float_array(point, name="point")
    if designs.ndim != 2:
        return _single_objective(problem, designs)
    rows = designs.T
    if rows.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    values = as_float_array(problem.objective(rows), name="objective")
    if values.ndim == 2 and values.shape[1] == 1:
        values = values.reshape(-1)
    if values.shape != (rows.shape[0],):
        raise ValueError("SciPy adapters require a scalar objective.")
    if not np.all(np.isfinite(values)):
        raise ValueError("objective must return a finite scalar.")
    return values


def _work_limit(scipy_options: Mapping[str, object], name: str, default: float) -> float:
    """Return a SciPy work limit from the supplied controls or the SciPy default.

    Parameters
    ----------
    scipy_options : Mapping[str, object]
        Supplied SciPy controls.
    name : str
        Control name, for example ``"maxiter"``.
    default : float
        SciPy default of the control.

    Returns
    -------
    float
        Supplied value, or ``default`` when the control is absent or None.
    """
    value = scipy_options.get(name)
    return default if value is None else _as_real_scalar(value, name=f"scipy_options[{name!r}]")


def _scipy_status(
    method: str,
    result: OptimizeResult,
    scipy_options: Mapping[str, object],
    dimension: int,
) -> OptimizationStatus:
    """Translate a SciPy minimize termination without matching message text.

    If SciPy reports success, the function returns CONVERGED. Otherwise it translates the numeric
    status code of the method. Work limits become MAX_ITERATIONS or MAX_EVALUATIONS:

    - Nelder-Mead and Powell: code 1 is the function-evaluation limit ``maxfev`` and code 2 is
      the iteration limit ``maxiter``. Powell code 3 is a NaN result.
    - TNC: code 3 is the function-evaluation limit ``maxfun``.
    - L-BFGS-B: code 1 covers both ``maxiter`` and ``maxfun``. SciPy tests the iteration limit
      first, so ``nit >= maxiter`` gives MAX_ITERATIONS and otherwise MAX_EVALUATIONS. Code 2 is
      an abnormal termination, such as a line-search failure (NUMERICAL_ERROR).
    - COBYLA: ``maxiter`` limits the function evaluations (default 1000). The limit code is 2
      before SciPy 1.16 and 3 from SciPy 1.16, and each code has another meaning in the other
      version. So code 2 or 3 gives MAX_EVALUATIONS only when ``nfev`` reached the limit.
    - COBYQA: code 5 is the ``maxfev`` limit (default ``500 * n``) and code 6 is the
      ``maxiter`` limit (default ``1000 * n``). Its initialization also returns code 6, with
      ``nit = 0``, when ``maxfev`` stops the first interpolation set. So code 6 with
      ``nit = 0`` gives MAX_EVALUATIONS when ``nfev`` reached ``maxfev``.
    - SLSQP: code 9 is the iteration limit. Code 4 means incompatible linearized inequalities
      (INFEASIBLE). Codes 5, 6, and 7 are singular or rank-deficient subproblems
      (NUMERICAL_ERROR). Code 8 is a positive directional derivative in the line search
      (NO_FEASIBLE_STEP).
    - trust-constr: code 0 is the iteration limit ``maxiter``, although SciPy's message names
      function evaluations. Code 4 is a final constraint violation above ``gtol`` (INFEASIBLE).
    - BFGS: code 1 is the iteration limit. Codes 2 (precision loss) and 3 (NaN result) are
      NUMERICAL_ERROR.

    An unknown code returns STOPPED; ``backend_result`` keeps SciPy's own status and message.

    Parameters
    ----------
    method : str
        Canonical SciPy method name, as :class:`ScipyMinimizeOptions` stores it.
    result : OptimizeResult
        SciPy result with ``success``, ``status``, and the available ``nit`` and ``nfev``.
    scipy_options : Mapping[str, object]
        SciPy controls of the run, which hold the configured work limits.
    dimension : int
        Number of design variables ``n``, which sets the COBYQA default limits.

    Returns
    -------
    OptimizationStatus
        Common termination status.
    """
    if result.success:
        return OptimizationStatus.CONVERGED
    name = method.casefold()
    code = int(getattr(result, "status", -1))
    if name == "l-bfgs-b" and code == 1:
        if int(getattr(result, "nit", 0)) >= _work_limit(scipy_options, "maxiter", 15000):
            return OptimizationStatus.MAX_ITERATIONS
        return OptimizationStatus.MAX_EVALUATIONS
    if (
        name == "cobyla"
        and code in (2, 3)
        and int(getattr(result, "nfev", 0)) >= _work_limit(scipy_options, "maxiter", 1000)
    ):
        return OptimizationStatus.MAX_EVALUATIONS
    if (
        name == "cobyqa"
        and code == 6
        and int(getattr(result, "nit", -1)) == 0
        and int(getattr(result, "nfev", 0)) >= _work_limit(scipy_options, "maxfev", 500 * dimension)
    ):
        return OptimizationStatus.MAX_EVALUATIONS
    known = {
        "slsqp": {
            9: OptimizationStatus.MAX_ITERATIONS,
            4: OptimizationStatus.INFEASIBLE,
            5: OptimizationStatus.NUMERICAL_ERROR,
            6: OptimizationStatus.NUMERICAL_ERROR,
            7: OptimizationStatus.NUMERICAL_ERROR,
            8: OptimizationStatus.NO_FEASIBLE_STEP,
        },
        "trust-constr": {0: OptimizationStatus.MAX_ITERATIONS, 4: OptimizationStatus.INFEASIBLE},
        "bfgs": {
            1: OptimizationStatus.MAX_ITERATIONS,
            2: OptimizationStatus.NUMERICAL_ERROR,
            3: OptimizationStatus.NUMERICAL_ERROR,
        },
        "l-bfgs-b": {2: OptimizationStatus.NUMERICAL_ERROR},
        "nelder-mead": {
            1: OptimizationStatus.MAX_EVALUATIONS,
            2: OptimizationStatus.MAX_ITERATIONS,
        },
        "powell": {
            1: OptimizationStatus.MAX_EVALUATIONS,
            2: OptimizationStatus.MAX_ITERATIONS,
            3: OptimizationStatus.NUMERICAL_ERROR,
        },
        "tnc": {3: OptimizationStatus.MAX_EVALUATIONS},
        "cobyqa": {5: OptimizationStatus.MAX_EVALUATIONS, 6: OptimizationStatus.MAX_ITERATIONS},
    }
    return known.get(name, {}).get(code, OptimizationStatus.STOPPED)


def _verify_scipy_stationarity(
    problem: OptimizationProblem,
    residuals: _ConstraintResidualMemo,
    point: FloatArray,
    objective_value: float,
    initial: FloatArray,
    initial_objective_value: float,
    stationarity: StationarityOptions,
    gradient_function: GradientFunction | None,
    message: str,
    policy: DerivativePolicy,
) -> tuple[OptimizationStatus, str, int]:
    """Check first-order stationarity after a SciPy success and qualify the CONVERGED claim.

    The function returns CONVERGED only when no significant first-order feasible descent remains
    at the returned design. It leaves the claim unchanged when verification is off, when no
    coordinate is free, or when the returned design is outside the bounds or violates a
    constraint; the final feasibility check of the accounting boundary then judges that design.

    The check runs in two steps. Step 1 tests the returned design with the scale 1: one
    objective gradient, one constraint Jacobian, and the linear program. The acceptance scale
    ``max(1, ||pg_0||_inf)`` is at least 1, and the descent rate does not depend on it, so a
    rate within the unscaled threshold passes for every start gradient. Step 2 runs only when
    the linear program is optimal and the rate is above the unscaled threshold: it estimates
    the gradient at the start design and compares the rate with the scaled threshold. The
    verdict, the rate, and the reported threshold are the same as with the start gradient
    first. A passing check makes no start-gradient evaluation, so an error of that gradient
    does not occur. A budget that denies a batch of either step gives MAX_EVALUATIONS.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks.
    residuals : _ConstraintResidualMemo
        Residual memo of the run. It supplies the residuals at ``point``, the base values of the
        constraint Jacobian stencil, without a callback row when it holds that design.
    point : FloatArray
        Design returned by SciPy, shape (n_variables,).
    objective_value : float
        SciPy objective value at ``point``, the base value of the gradient stencil.
    initial : FloatArray
        Start design, shape (n_variables,).
    initial_objective_value : float
        Objective at ``initial``, the base value of the start gradient stencil.
    stationarity : StationarityOptions
        Verification switch, tolerances, and linear-program settings.
    gradient_function : GradientFunction | None
        Counted analytic gradient, or None for bound-aware finite differences.
    message : str
        SciPy message of the claim.
    policy : DerivativePolicy
        Finite-difference steps, step mode, ``typical_x``, and row cap of the check.

    Returns
    -------
    status : OptimizationStatus
        CONVERGED when the check passes or does not apply, STALLED when descent remains or the
        verification linear program ends without an optimum, and MAX_EVALUATIONS when the
        evaluation budget denies a batch of the check.
    message : str
        SciPy message, extended with the reason for a changed status.
    gradients : int
        Number of completed finite-difference gradients of the check: 0, 1 (the returned
        design), or 2 (also the start design). Analytic gradient calls are counted by their own
        counter.
    """
    if not stationarity.verify or not np.any(problem.bounds.lower < problem.bounds.upper):
        return OptimizationStatus.CONVERGED, message, 0
    if not problem.bounds.contains(point)[0]:
        return OptimizationStatus.CONVERGED, message, 0
    gradients = 0

    def scalar(design: FloatArray) -> float:
        """Return the objective of one design vector.

        Parameters
        ----------
        design : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        float
            Finite scalar objective.
        """
        return _single_objective(problem, design)

    def rows(designs: FloatArray) -> FloatArray:
        """Return the objective of each design row in one objective call.

        Parameters
        ----------
        designs : FloatArray
            Design rows, shape (n_rows, n_variables).

        Returns
        -------
        FloatArray
            One objective value per row, shape (n_rows,). The derivative stencil checks that
            each value is finite.

        Raises
        ------
        ValueError
            The objective returns more than one column.
        """
        values = as_float_array(problem.objective(designs), name="objective")
        if values.size != designs.shape[0]:
            raise ValueError("SciPy adapters require a scalar objective.")
        return values.reshape(-1)

    try:
        values = residuals.values(point)
        if not bool(values.feasible()[0]):
            return OptimizationStatus.CONVERGED, message, 0
        # Step 1: test the returned design with the scale 1. The acceptance scale
        # max(1, ||pg_0||_inf) is at least 1, and the descent rate does not depend on it, so a
        # rate within the unscaled threshold passes for every start gradient.
        evidence = _stationarity_evidence(
            problem,
            point,
            values,
            problem.constraint_tolerance,
            scalar,
            1.0,
            objective_value=objective_value,
            gradient_function=gradient_function,
            policy=policy,
            options=stationarity,
            objective_rows=rows,
        )
        stationary = evidence.stationary
        measure = float("nan") if evidence.measure is None else evidence.measure
        threshold = evidence.threshold
        # A blocked direction set solves no LP and is stationary.
        lp_status = (
            OptimizationStatus.OPTIMAL
            if evidence.linear_program is None
            else evidence.linear_program.status
        )
        gradients += int(gradient_function is None)
        # Step 2: only an optimal LP with a rate above the unscaled threshold needs the scale,
        # so only then estimate the projected gradient pg_0 at the start design.
        if not stationary and lp_status is OptimizationStatus.OPTIMAL:
            initial_gradient = _check_gradient(
                scalar,
                rows,
                initial,
                policy,
                gradient_function,
                problem.bounds,
                value_at_point=initial_objective_value,
            )
            gradients += int(gradient_function is None)
            initial_projected, _ = _projected_gradient(initial_gradient, initial, problem.bounds)
            scale = max(1.0, float(np.max(np.abs(initial_projected), initial=0.0)))
            # The check gave threshold = tolerance * 1, so this is its scaled threshold.
            threshold = threshold * scale
            stationary = bool(np.isfinite(measure)) and measure <= threshold
    except EvaluationBudgetExceededError as error:
        return (
            OptimizationStatus.MAX_EVALUATIONS,
            f"{message} SciPy reported success, but the evaluation budget denied a "
            f"{error.callback_kind} batch of {error.requested_rows} rows of the stationarity "
            "check.",
            gradients,
        )
    if stationary:
        return OptimizationStatus.CONVERGED, message, gradients
    if lp_status is OptimizationStatus.OPTIMAL:
        reason = (
            f"first-order descent remains: descent rate {measure:.3g} is above the threshold "
            f"{threshold:.3g}."
        )
    else:
        reason = f"the stationarity linear program ended with status {lp_status.value}."
    return (
        OptimizationStatus.STALLED,
        f"{message} SciPy reported success, but {reason}",
        gradients,
    )


def _limit_history(history: list[IterationRecord], limit: int | None) -> None:
    """Retain the latest capped iterations without resetting their actual IDs.

    The function discards the oldest records when history exceeds its cap.
    It keeps iteration identifiers unchanged, so sparse history still refers to actual work.

    Parameters
    ----------
    history : list[IterationRecord]
        Retained records, changed in place.
    limit : int | None
        Nonnegative record cap, or None for no cap.

    Returns
    -------
    None
        The function discards the oldest records in place when the cap is exceeded.
    """
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]
