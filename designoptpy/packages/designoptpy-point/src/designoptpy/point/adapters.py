# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""SciPy adapters: ``scipy.optimize.minimize`` and differential evolution as point solvers.

Python only: these adapters wrap SciPy. DesignOptRs has no counterpart; its native
``"sqp"`` and ``"differential-evolution"`` solvers fill these roles.

An adapter converts inputs and results between two interfaces. Each adapter here converts
the bounds and the constraint residual groups of an optimization problem to SciPy, runs
SciPy, and converts the SciPy termination to an :class:`~designoptpy.point.OptimizationStatus`.
Each adapter takes one typed options record, like every other point solver, so ``solve``
can select it by name.

Evaluation accounting. Both adapters run inside the accounting boundary (see
:mod:`designoptpy.point.results`). A denied callback batch raises inside SciPy, so SciPy returns no
result. The adapter then builds the result from the last design that SciPy reported with its
objective value, at no extra callback cost.

Status translation. SciPy reports a method-specific numeric status code. The adapters
translate the code, not the message text (see :func:`_scipy_status`).

Stationarity check. A SciPy success is not always an optimality test. SLSQP stops on a
small objective change, L-BFGS-B also on a small relative objective reduction (``ftol``),
TNC also on small objective or step changes, trust-constr also on a small step (``xtol``),
and Powell on small relative decreases. Such a stop shows only that progress became small.
After such a success, :func:`scipy_minimize` therefore checks first-order stationarity at a
feasible returned design, with the check of the native constrained methods. A linear
program finds the steepest descent rate over the directions that keep the active
linearized constraints and the active bounds. The check passes when this rate is at most
``tolerance * max(1, ||pg_0||_inf)``, where ``pg_0`` is the projected gradient at the start
design. Nelder-Mead, COBYLA, and COBYQA stop on the size
of their simplex or trust region, the analog of a mesh-size test, so their success is not
checked. An infeasible returned design is not checked either; the final feasibility check
reports it.

Differential evolution (DE) is a population method. Each generation mixes the differences
of population members into trial designs, and a trial replaces its member when it is
better. SciPy ends the generations by its population-spread test or by its ``maxiter``
limit. The spread test passes when the standard deviation of the population objectives is
at most ``atol + tol * |mean|``. A member that violates a constraint has an infinite
objective, so the test fails while such a member exists. The test checks only that the
population objectives agree. It proves neither a global minimum nor first-order
stationarity. Optional polishing (``scipy_options["polish"]``) runs a local SciPy method
after the generations. It can move the returned design.

Both adapters record history from the observation (x, fun) that SciPy passes to its
iteration callback, so retained history costs no extra objective call. SciPy requests the
inequality and the equality group of a design in separate calls, and it requests some
designs again. The adapters keep the residuals of recent designs and answer a repeated
request from them (see :class:`_ConstraintResidualMemo`). This exact reuse assumes a
deterministic model.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike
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
    """Options of :func:`scipy_minimize`.

    ``solve(problem, "scipy-minimize", options=...)`` takes this record.

    Attributes
    ----------
    method : str, default="SLSQP"
        ``scipy.optimize.minimize`` method; ``"SLSQP"`` is Sequential Least Squares
        Programming. One of ``"Nelder-Mead"``, ``"Powell"``, ``"CG"``, ``"BFGS"``,
        ``"Newton-CG"``, ``"L-BFGS-B"``, ``"TNC"``, ``"COBYLA"``, ``"COBYQA"``, ``"SLSQP"``,
        ``"trust-constr"``, ``"dogleg"``, ``"trust-ncg"``, ``"trust-exact"``, or
        ``"trust-krylov"``, matched under the choice-name rule of :mod:`designoptpy.core.choices`
        and stored in this spelling. A finite bound needs Nelder-Mead, Powell, L-BFGS-B, TNC,
        SLSQP, trust-constr, COBYLA, or COBYQA. Constraints need SLSQP, trust-constr, COBYLA
        (inequalities only), or COBYQA.
    scipy_options : Mapping[str, object], default={}
        Method controls, passed as the ``options`` argument of SciPy, for example
        ``{"maxiter": 50, "ftol": 1e-10}``. An empty mapping keeps the SciPy defaults.
        A ``"method"`` key is rejected; set ``method`` instead.
    gradient : DerivativeFunction | None, default=None
        Analytic objective gradient at one design vector, shape (n_variables,). None lets SciPy
        estimate it, for example by finite differences.
    hessian : DerivativeFunction | None, default=None
        Analytic objective Hessian at one design vector, shape (n_variables, n_variables). Only
        methods that use a Hessian call it.
    history_limit : int | None, default=None
        Largest number of retained iteration records, at least 0. None keeps every record; 0
        keeps none and does no history work. ``n_iterations`` and the counts include every
        iteration.
    retain_backend_result : bool, default=True
        True keeps the SciPy ``OptimizeResult`` in ``backend_result``.
    stationarity : StationarityOptions | None, default=StationarityOptions()
        Stationarity check after a SciPy success (see the module docstring). The check costs
        the constraint residuals at the returned design (no row when they are reused), one
        objective gradient and one constraint Jacobian there (two probe rows per free
        coordinate each; an analytic ``gradient`` replaces the objective probes), and a linear
        program. Only a rate above the unscaled ``tolerance`` also needs the gradient at the
        start design for the scale. For a short run, the check can cost as many rows as the
        solve. None reports every SciPy success as CONVERGED
        without the check. Tradeoff: faster, but a stall can then pass as convergence.
    reuse_constraint_residuals : bool, default=True
        True answers a constraint request at a recently evaluated design from its
        stored residuals. The adapter also reuses both matrices of a combined Jacobian
        at the last design. Set False if repeated calls can return different results.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference steps, step mode, ``typical_x``, and ``evaluation_batch_size`` of the
        stationarity check. With ``evaluation_batch_size=None``, each gradient and Jacobian of
        the check sends all its probe designs in one call. The check keeps the nominal
        three-point stencil, so the stencil fields do not apply. The policy does not change the
        SciPy run.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or value, or ``scipy_options`` sets ``"method"``.
    """

    method: str = "SLSQP"
    scipy_options: Mapping[str, object] = field(default_factory=dict)
    gradient: DerivativeFunction | None = None
    hessian: DerivativeFunction | None = None
    history_limit: int | None = None
    retain_backend_result: bool = True
    stationarity: StationarityOptions | None = field(default_factory=StationarityOptions)
    reuse_constraint_residuals: bool = True
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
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
        if self.stationarity is not None and not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions or None.")
        if not isinstance(self.reuse_constraint_residuals, bool):
            raise TypeError("reuse_constraint_residuals must be a boolean.")
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy.")
        ImmutableArrayRecord.__post_init__(self)

    def check_support(
        self,
        *,
        bounded: bool = False,
        constrained: bool = False,
        equalities: bool = False,
        gradient_supplied: bool = False,
    ) -> None:
        """Check known requirements before evaluating a model.

        Parameters
        ----------
        bounded : bool
            At least one variable has a finite bound.
        constrained : bool
            The problem has constraints in addition to its bounds.
        equalities : bool
            At least one constraint is a known equality. The adapter checks
            the actual groups when it receives the first residuals.
        gradient_supplied : bool
            A surrounding formulation supplies the gradient when it builds the problem.

        Raises
        ------
        ValueError
            The method cannot handle a requirement or lacks a required derivative.
        """
        method = self.method
        if bounded and method not in {
            "Nelder-Mead",
            "Powell",
            "L-BFGS-B",
            "TNC",
            "SLSQP",
            "trust-constr",
            "COBYLA",
            "COBYQA",
        }:
            raise ValueError(f"method {method} does not support bounds.")
        if (constrained or equalities) and method not in {
            "SLSQP",
            "trust-constr",
            "COBYLA",
            "COBYQA",
        }:
            raise ValueError(f"method {method} does not support constraints.")
        if equalities and method == "COBYLA":
            raise ValueError("method COBYLA does not support equality constraints.")
        if method in {"Newton-CG", "dogleg", "trust-ncg", "trust-exact", "trust-krylov"}:
            if self.gradient is None and not gradient_supplied:
                raise ValueError(f"method {method} requires a gradient.")
            if method != "Newton-CG" and self.hessian is None:
                raise ValueError(f"method {method} requires a Hessian.")


@dataclass(frozen=True, slots=True, eq=False)
class ScipyDifferentialEvolutionOptions(ImmutableArrayRecord):
    """Options of :func:`scipy_differential_evolution`.

    ``solve(problem, "scipy-differential-evolution", options=...)`` takes this record.

    Attributes
    ----------
    rng : numpy.random.Generator | int | None, default=None
        Random source of the population draws: a NumPy Generator, a nonnegative integer seed,
        or None for fresh operating-system entropy. The adapter converts it with
        ``numpy.random.default_rng`` and passes the Generator to SciPy as ``seed``. Equal seeds,
        or equal fresh generators, reproduce the same run. ``solve`` also uses this generator
        for integer feasible-start recovery when ``FeasibleStartOptions`` has none.
    scipy_options : Mapping[str, object], default={}
        Keyword arguments of ``scipy.optimize.differential_evolution``, for example
        ``{"maxiter": 50, "popsize": 15, "polish": False}``. ``maxiter`` limits the
        generations; polishing (``polish``, SciPy default True) can add local evaluations after
        that limit. The adapter sets ``func``, ``bounds``, ``x0``, ``seed``, ``callback``,
        ``constraints``, and ``integrality`` itself, so these keys are rejected. ``args`` and
        ``rng`` are rejected too; the ``rng`` field of this record sets the generator.
        ``workers`` must be 1, because the callbacks run and are counted on the calling thread.

        ``vectorized=True`` (SciPy default False) sends the trial designs of one generation to
        the objective and to each constraint group as one batch of design rows, instead of one
        call per member. A batch without a member calls no callback. The row counts keep their
        meaning, but the callback overhead occurs once per generation. SciPy then updates the
        population once per generation (``updating="deferred"``, which the adapter passes
        unless ``updating`` is set), so all trials of a generation use the previous population.
        Tradeoff: the search path, the result, and the number of generations differ from the
        default serial run with the same seed. The evaluation budget admits or denies a whole
        generation batch. The polishing step still sends single designs.
    history_limit : int | None, default=None
        Largest number of retained generation records, at least 0. None keeps every record; 0
        keeps none. ``n_iterations`` and the counts include every generation.
    retain_backend_result : bool, default=True
        True keeps the SciPy ``OptimizeResult`` in ``backend_result``.
    reuse_constraint_residuals : bool, default=True
        As in :class:`ScipyMinimizeOptions`.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or value, ``scipy_options`` sets a key that the adapter
        sets, or ``workers`` is not 1.
    """

    rng: Generator | int | None = None
    scipy_options: Mapping[str, object] = field(default_factory=dict)
    history_limit: int | None = None
    retain_backend_result: bool = True
    reuse_constraint_residuals: bool = True

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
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
    """Minimize the objective with ``scipy.optimize.minimize``.

    The module docstring explains the status translation, the stationarity check, and the
    budget stop. The ``"sqp"`` solver of DesignOptRs is the closest native analog of SLSQP, the
    default method. The adapter evaluates the objective once at the start design for
    ``initial_objective_value``. SciPy makes every other objective call and counts it in
    ``nfev``. TNC, and SLSQP and COBYLA in older SciPy versions, pass only x to the iteration
    callback, so each of their iterations costs one objective call unless ``history_limit=0``.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design. Its bounds and constraints must suit the method (see
        ``ScipyMinimizeOptions.method``). SLSQP and trust-constr use each Jacobian supplied
        through :class:`~designoptpy.point.NonlinearConstraints`. SciPy estimates missing
        groups numerically. The stationarity check uses analytic constraint derivatives
        when all nonlinear groups supply them. Otherwise it estimates both groups together.
    options : ScipyMinimizeOptions | None
        None uses ``ScipyMinimizeOptions()``: SLSQP with the SciPy default controls.

    Returns
    -------
    OptimizationResult
        The returned design, its objective value, the status, the counts, and the iteration
        history. :class:`~designoptpy.point.OptimizationStatus` defines each status.
        ``success`` is True only for CONVERGED. A SciPy failure takes the status of its code
        (:func:`_scipy_status`): a work limit gives MAX_ITERATIONS or MAX_EVALUATIONS. A SciPy
        success whose stationarity check fails gives STALLED, and a budget that denies the
        check gives MAX_EVALUATIONS. A budget stop returns the last iterate that SciPy reported
        with a value, or the start design. Only an iterate with ``fun`` or a retained record
        has a value, so with ``history_limit=0`` TNC iterates do not count. A denial before
        SciPy starts gives the start design with a NaN objective and ``feasible=None``. The
        objective derivative counts are the analytic calls when a derivative is supplied, otherwise
        SciPy's ``njev`` and ``nhev`` (None when SciPy reports none); the finite-difference
        gradients of the stationarity check add to ``njev``.

    Raises
    ------
    TypeError
        ``options`` is not a ScipyMinimizeOptions record.
    ValueError
        The problem has integer variables or several initial designs, the method does not
        support the bounds or constraints, or an objective or derivative output is not finite or
        has another shape.
    """

    controls = ScipyMinimizeOptions() if options is None else options
    if not isinstance(controls, ScipyMinimizeOptions):
        raise TypeError("options must be ScipyMinimizeOptions or None.")
    method = controls.method
    problem.require_continuous("scipy_minimize")
    bounded = np.any(np.isfinite(problem.bounds.lower)) or np.any(np.isfinite(problem.bounds.upper))
    controls.check_support(bounded=bool(bounded), constrained=problem.has_constraints)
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
    if method.casefold() in {"slsqp", "trust-constr"}:
        residuals.enable_jacobians()
    scipy_constraints = _scipy_constraints(residuals)
    if "equality" in scipy_constraints:
        controls.check_support(equalities=True)
    derivative_calls = {"gradient": 0, "hessian": 0}

    def derivative(
        callback: DerivativeFunction | None, name: Literal["gradient", "hessian"]
    ) -> DerivativeFunction | None:
        """Wrap an analytic derivative so that each call is counted and validated.

        Parameters
        ----------
        callback : DerivativeFunction | None
            Supplied analytic derivative, or None.
        name : {"gradient", "hessian"}
            Derivative kind, which sets the required output shape.

        Returns
        -------
        DerivativeFunction | None
            Counting and validating wrapper of ``callback``, or None, so that SciPy selects its
            own derivative estimate.
        """
        if callback is None:
            return None

        def evaluate(point: FloatArray) -> FloatArray:
            """Count one analytic derivative call and require the shape of the problem dimension.

            Parameters
            ----------
            point : FloatArray
                Design vector, shape (n_variables,).

            Returns
            -------
            FloatArray
                Finite gradient, shape (n_variables,), or Hessian, shape (n_variables, n_variables).

            Raises
            ------
            ValueError
                The derivative is not finite and real, or has another shape.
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
        """Count one SciPy iteration, keep its iterate for a budget stop, and retain its record.

        SciPy passes an ``OptimizeResult`` with ``x`` and ``fun``, because this parameter is named
        ``intermediate_result``. Some methods pass the design alone. With ``history_limit=0``, the
        function keeps only an iterate with ``fun``, so that retention costs no objective call.

        Parameters
        ----------
        intermediate_result : OptimizeResult | FloatArray
            Current iterate, as a result with ``x`` and ``fun`` or as a design vector.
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
                constraint_jacobians=residuals.jacobian_calls,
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
            constraint_jacobians=residuals.jacobian_calls,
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
    """Minimize the objective with SciPy differential evolution.

    The module docstring explains differential evolution, its stop tests, and the budget stop.
    The adapter projects the initial design into the bounds and the integer domain, evaluates
    the objective there once for ``initial_objective_value``, and passes the design to SciPy as
    ``x0``. SciPy does not evaluate the objective of a member that violates the constraints; its
    value is positive infinity. A history record whose best member is infeasible keeps that
    value.

    ``initial_rng_state`` of the result holds the bit-generator state before SciPy draws from
    it. The default ``"latinhypercube"`` initial population and the generations draw from that
    state, so the state replays the run. The ``"sobol"`` and ``"halton"`` initial populations
    (``scipy_options["init"]``) spawn a child generator from the seed sequence instead. Replay
    those runs with ``designoptpy.core.sampling.copy_generator(rng)`` made before the solve, or
    with the same integer seed.

    Parameters
    ----------
    problem : OptimizationProblem
        One initial design, finite bounds, and optional integer variables and constraints.
    options : ScipyDifferentialEvolutionOptions | None
        None uses ``ScipyDifferentialEvolutionOptions()``.

    Returns
    -------
    OptimizationResult
        The best population design, its objective value, the status, the counts, and the
        generation history. :class:`~designoptpy.point.OptimizationStatus` defines each status.
        CONVERGED, the only success, means that the population-spread test ended the
        generations, also when polishing moved the design afterwards. A returned design that
        fails the final feasibility check gives INFEASIBLE instead. MAX_ITERATIONS means that
        the ``maxiter`` limit ended the generations. A budget stop (MAX_EVALUATIONS) returns the
        best member of the last completed generation, or the start design. A denial before
        SciPy starts gives the start design with a NaN objective and ``feasible=None``.

    Raises
    ------
    TypeError
        ``options`` is not a ScipyDifferentialEvolutionOptions record.
    ValueError
        The problem has several initial designs, or the objective does not return one finite
        value per design.

    Notes
    -----
    SciPy reports no status code for differential evolution, and its public function has no
    ``maxfun`` limit. The generation callback of the adapter never requests a stop. The adapter
    therefore separates the two stop reasons by the generation count: a failure after
    ``maxiter`` completed generations is the limit, and any other outcome follows the spread
    test. When the spread test passes in the last permitted generation and SciPy's own final
    constraint check fails, the run reports MAX_ITERATIONS; both reasons then hold.

    SciPy reports success after the spread test only when its exact final check finds every
    constraint violation equal to zero. The adapter keeps CONVERGED also when that check fails,
    because the final feasibility check decides feasibility with the tolerances of the
    problem.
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
        """Count one generation, keep its best member for a budget stop, and retain its record.

        SciPy passes an ``OptimizeResult`` with the best design ``x`` and its value ``fun``,
        because this parameter is named ``intermediate_result``. With ``history_limit=0``, the
        function keeps only an iterate with ``fun``, so that retention costs no objective call.

        Parameters
        ----------
        intermediate_result : OptimizeResult | FloatArray
            Best member after the generation, as a result with ``x`` and ``fun`` or as a design
            vector.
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
    """Require a mapping of SciPy control names without the keys that the adapter sets.

    Parameters
    ----------
    values : object
        Candidate SciPy controls.
    reserved : frozenset[str]
        Control names that the adapter sets itself.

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

    The memo stores the residuals of the last ``2 * n_variables + 2`` designs, keyed by the
    exact bits of the design vector, and answers a repeated request from them. This window
    covers the repeats of SciPy. SLSQP and trust-constr request one group at an iterate and at
    its finite-difference probes, then the other group at the same designs. COBYQA requests its
    interpolation points again in later iterations. A repeat therefore follows at most
    ``2 * n_variables + 1`` other designs. A vectorized differential-evolution request holds a
    whole population; the memo then keeps every design of that request, so the request for the
    other group of the population is answered too.

    A ``combined`` callback returns both groups, so one call stores both groups of its design.
    A separate ``inequality`` or ``equality`` callback stores only its own group, and a request
    runs only the callback of its group. The memo calls the counted callbacks of the problem,
    so the counters and the evaluation budget see only the calls that ran. With ``reuse=False``
    the memo stores nothing, and every request runs its callbacks again. The memo is mutable
    state of one adapter run.
    """

    def __init__(self, problem: OptimizationProblem, initial: FloatArray, *, reuse: bool) -> None:
        """Evaluate all constraint sources at the start design to learn the group widths.

        Parameters
        ----------
        problem : OptimizationProblem
            Problem with counted callbacks. Its ``linear_constraints`` and ``constraints`` define
            the residual groups.
        initial : FloatArray
            Start design, shape (n_variables,). With reuse, the memo keeps its residuals, so a
            SciPy request at the start costs no row.
        reuse : bool
            True stores and reuses residuals; False stores nothing.

        Raises
        ------
        EvaluationBudgetExceededError
            The evaluation budget denies the start evaluation.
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
        self.jacobians: dict[str, DerivativeFunction] = {}
        self.jacobian_calls = 0
        key = as_points(initial, dimension=problem.bounds.dimension).tobytes()
        self._remember([key], {"inequality": start.inequality, "equality": start.equality})

    def enable_jacobians(self) -> None:
        """Build each available group Jacobian in the same row order as the residuals.

        A group starts with its linear coefficient rows. A combined callback supplies both
        nonlinear matrices, even when SciPy requests only one. Save the pair for the next
        request at the same design when reuse is enabled.
        """
        source = self.problem.constraints
        if source is None or (
            source.combined_jacobian is None
            and source.inequality_jacobian is None
            and source.equality_jacobian is None
        ):
            return
        dimension = self.problem.bounds.dimension
        linear = self.problem.linear_constraints
        coefficients = {
            "inequality": np.empty((0, dimension))
            if linear is None
            else np.asarray(linear.inequality_matrix),
            "equality": np.empty((0, dimension))
            if linear is None
            else np.asarray(linear.equality_matrix),
        }

        def assemble(group: str, raw: ArrayLike) -> FloatArray:
            """Check the nonlinear rows before adding constant linear rows."""
            matrix = as_float_array(raw, name=f"{group}_jacobian")
            expected = (self.widths[group] - len(coefficients[group]), dimension)
            if matrix.shape != expected:
                raise ValueError(f"{group}_jacobian must return shape {expected}.")
            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"{group}_jacobian must contain only finite values.")
            return np.vstack((coefficients[group], matrix))

        combined = source.combined_jacobian
        last_key: bytes | None = None
        pair: dict[str, FloatArray] = {}

        def evaluate(point: FloatArray, group: str) -> FloatArray:
            """Count only callbacks that run and protect stored matrices from SciPy writes."""
            nonlocal last_key
            if combined is not None:
                key = point.tobytes()
                if self.capacity == 0 or last_key != key:
                    self.jacobian_calls += 1
                    inequality, equality = combined(point.copy())
                    pair["inequality"] = assemble("inequality", inequality)
                    pair["equality"] = assemble("equality", equality)
                    last_key = key
                return pair[group].copy()
            callback = (
                source.inequality_jacobian if group == "inequality" else source.equality_jacobian
            )
            if callback is None:
                return coefficients[group].copy()
            self.jacobian_calls += 1
            return assemble(group, callback(point.copy()))

        if (
            combined is not None
            or source.inequality_jacobian is not None
            or source.inequality is None
        ):
            self.jacobians["inequality"] = lambda point: evaluate(point, "inequality")
        if combined is not None or source.equality_jacobian is not None or source.equality is None:
            self.jacobians["equality"] = lambda point: evaluate(point, "equality")

    def stationarity_jacobians(self, point: FloatArray) -> tuple[FloatArray, FloatArray] | None:
        """Supply both Jacobians when available, else keep the joint numerical sweep."""
        if any(width and group not in self.jacobians for group, width in self.widths.items()):
            return None
        empty = np.empty((0, point.size))
        inequality = self.jacobians["inequality"](point) if self.widths["inequality"] else empty
        equality = self.jacobians["equality"](point) if self.widths["equality"] else empty
        return inequality, equality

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
            Residuals of the group, shape (n_samples, n_group_columns): the linear rows first,
            then the nonlinear residuals. The array is new, so a caller cannot change a stored
            value.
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
        """Return the residuals of every constraint source at one design, with their tolerances.

        A group that the memo holds for this design, or that only linear rows define, costs no
        callback. Otherwise the method evaluates all constraint sources at the design.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        ConstraintValues
            One-row residuals with the column tolerances of the problem sources.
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
        """Store a copy of each evaluated residual row under its design key."""
        if self.capacity == 0:
            return
        for position, key in enumerate(keys):
            entry = self.entries.setdefault(key, {})
            for group, residuals in found.items():
                entry[group] = np.array(residuals[position], dtype=np.float64)

    def _keep_recent(self, keys: list[bytes]) -> None:
        """Mark the designs of a request as the newest and drop the oldest designs.

        The memo keeps at most ``capacity`` designs, or all designs of a larger request, so the
        other group of a vectorized population request is still answered.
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

    The inequality group must lie in ``(-inf, 0]`` and the equality group at zero. Each group
    holds the linear rows first, then the nonlinear residuals. Each SciPy request reads the
    memo first (see :class:`_ConstraintResidualMemo`).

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
            lambda point: scipy_group(point, "inequality"),
            -np.inf,
            0.0,
            jac=residuals.jacobians.get("inequality", "2-point"),
        )
    if residuals.widths["equality"]:
        entries["equality"] = NonlinearConstraint(
            lambda point: scipy_group(point, "equality"),
            0.0,
            0.0,
            jac=residuals.jacobians.get("equality", "2-point"),
        )
    return entries


def _backend_observation(
    problem: OptimizationProblem, intermediate_result: OptimizeResult | FloatArray
) -> tuple[FloatArray, float]:
    """Return the design and objective value of one SciPy callback iterate.

    A result with ``x`` and ``fun`` gives both without an objective call. The value can be
    positive infinity for a differential-evolution member that violates the constraints. A
    design vector alone costs one objective call.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective evaluates a design vector.
    intermediate_result : OptimizeResult | FloatArray
        SciPy callback iterate.

    Returns
    -------
    tuple[FloatArray, float]
        Copied design vector, shape (n_variables,), and its objective value.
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

    The result keeps the last design that SciPy accepted with a known value, as the native
    methods do, or else the start design. The status is MAX_EVALUATIONS. A NaN start value
    marks a denial before the start was evaluated; the final feasibility check then does not
    run, and ``feasible`` is None.

    Parameters
    ----------
    problem : OptimizationProblem
        Counted problem of the run.
    error : EvaluationBudgetExceededError
        Denied callback batch.
    accepted : tuple[FloatArray, float] | None
        Last accepted design, shape (n_variables,), with its objective value, or None.
    initial : FloatArray
        Start design, shape (n_variables,).
    initial_objective_value : float
        Objective at the start design, or NaN when the budget denied that evaluation.
    n_iterations : int
        Completed SciPy iterations or generations.
    history : list[IterationRecord]
        Retained iteration records.
    counts : EvaluationCounts
        Derivative counts known without a SciPy result. The evaluation accounting replaces the
        objective and constraint counts.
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
    """Return an analytic derivative as finite real values before SciPy casts it.

    A SciPy cast would drop the imaginary part of a complex output without an error, so the
    validation comes first.

    Parameters
    ----------
    callback : DerivativeFunction
        Supplied analytic gradient or Hessian.
    point : FloatArray
        Design vector at which SciPy requests the derivative.
    name : str
        Derivative name for the error messages.

    Returns
    -------
    FloatArray
        Finite real derivative values in the shape that the callback returned.

    Raises
    ------
    ValueError
        The output is complex or not finite.
    """
    values = as_float_array(callback(point), name=name)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values


def _backend_count(result: object, name: str) -> int | None:
    """Return a SciPy derivative count, or None when SciPy reports none.

    An unavailable count is not zero work, so it stays None.

    Parameters
    ----------
    result : object
        SciPy result.
    name : str
        Count attribute, ``"njev"`` or ``"nhev"``.

    Returns
    -------
    int | None
        Nonnegative count, or None.
    """
    value = getattr(result, name, None)
    return None if value is None else int(value)


def _single_objective(problem: OptimizationProblem, point: FloatArray) -> float:
    """Return the one finite objective value of one design; the adapters need a scalar objective.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective is evaluated.
    point : FloatArray
        One design vector, shape (n_variables,).

    Returns
    -------
    float
        Finite objective value.

    Raises
    ------
    ValueError
        The objective does not return exactly one value, or the value is not finite.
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
    """Return the objective of one design, or of designs stored as columns.

    SciPy differential evolution passes one design vector in serial mode and in polishing. In
    vectorized mode it passes the designs of one step as the columns of one array; the
    function sends them to the objective as one batch of design rows. An empty batch returns
    an empty vector without a callback.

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
        Finite objective value of one design vector, or the finite values of the columns,
        shape (n_designs,).

    Raises
    ------
    ValueError
        The objective does not return one finite value per design.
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
    """Return a SciPy work limit from the supplied controls, or its SciPy default.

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
    """Translate a ``scipy.optimize.minimize`` termination by its status code.

    A SciPy success gives CONVERGED. Otherwise the numeric status code of the method decides:

    - Nelder-Mead and Powell: code 1 is the function-evaluation limit ``maxfev`` and code 2 the
      iteration limit ``maxiter``. Powell code 3 is a NaN result (NUMERICAL_ERROR).
    - TNC: code 3 is the function-evaluation limit ``maxfun``.
    - L-BFGS-B: code 1 covers both ``maxiter`` and ``maxfun``. SciPy tests the iteration limit
      first, so ``nit >= maxiter`` gives MAX_ITERATIONS, otherwise MAX_EVALUATIONS. Code 2 is
      an abnormal termination, such as a line-search failure (NUMERICAL_ERROR).
    - COBYLA: ``maxiter`` limits the function evaluations (default 1000). The limit code is 2
      before SciPy 1.16 and 3 from SciPy 1.16, and each code has another meaning in the other
      version. So code 2 or 3 gives MAX_EVALUATIONS only when ``nfev`` reached the limit.
    - COBYQA: code 5 is the ``maxfev`` limit (default ``500 * n``) and code 6 the ``maxiter``
      limit. Its initialization also returns code 6, with ``nit = 0``, when ``maxfev`` stops the
      first interpolation set. So code 6 with ``nit = 0`` gives MAX_EVALUATIONS when ``nfev``
      reached ``maxfev``.
    - SLSQP: code 9 is the iteration limit. Code 4 means incompatible linearized inequalities
      (INFEASIBLE). Codes 5, 6, and 7 are singular or rank-deficient subproblems
      (NUMERICAL_ERROR). Code 8 is a positive directional derivative in the line search
      (NO_FEASIBLE_STEP).
    - trust-constr: code 0 is the iteration limit ``maxiter``, although SciPy's message names
      function evaluations. Code 4 is a final constraint violation above ``gtol`` (INFEASIBLE).
    - BFGS: code 1 is the iteration limit. Codes 2 (precision loss) and 3 (NaN result) are
      NUMERICAL_ERROR.

    Any other code gives STOPPED; ``backend_result`` keeps SciPy's own status and message.

    Parameters
    ----------
    method : str
        Canonical SciPy method name, as :class:`ScipyMinimizeOptions` stores it.
    result : OptimizeResult
        SciPy result with ``success``, ``status``, and the available ``nit`` and ``nfev``.
    scipy_options : Mapping[str, object]
        SciPy controls of the run, which hold the configured work limits.
    dimension : int
        Number of design variables ``n``, which sets the COBYQA default limit.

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
    stationarity: StationarityOptions | None,
    gradient_function: GradientFunction | None,
    message: str,
    policy: DerivativePolicy,
) -> tuple[OptimizationStatus, str, int]:
    """Check first-order stationarity after a SciPy success and qualify the CONVERGED claim.

    The claim stays unchanged when verification is off, when no coordinate is free, or when the
    returned design is outside the bounds or violates a constraint; the final feasibility check
    then judges that design. The check runs in two steps, so that a passing check needs no
    gradient at the start design:

    1. Test the returned design with the scale 1. The acceptance scale
       ``max(1, ||pg_0||_inf)`` is at least 1, and the descent rate does not depend on it, so a
       rate within the unscaled threshold passes for every start gradient.
    2. Only when the linear program is optimal and the rate is above the unscaled threshold,
       estimate the gradient at the start design and compare the rate with the scaled
       threshold.

    The verdict, the rate, and the threshold equal those of a check that computes the start
    gradient first.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks.
    residuals : _ConstraintResidualMemo
        Residual memo of the run. It supplies the residuals at ``point``, without a callback
        row when it holds that design.
    point : FloatArray
        Design returned by SciPy, shape (n_variables,).
    objective_value : float
        SciPy objective value at ``point``, the base value of the gradient stencil.
    initial : FloatArray
        Start design, shape (n_variables,).
    initial_objective_value : float
        Objective at ``initial``, the base value of the start gradient stencil.
    stationarity : StationarityOptions | None
        Tolerances and linear-program settings; None turns verification off.
    gradient_function : GradientFunction | None
        Counted analytic gradient, or None for finite differences inside the bounds.
    message : str
        SciPy message of the claim.
    policy : DerivativePolicy
        Finite-difference steps, step mode, ``typical_x``, and row cap of the check.

    Returns
    -------
    status : OptimizationStatus
        CONVERGED when the check passes or does not apply, STALLED when descent remains or the
        linear program ends without an optimum, and MAX_EVALUATIONS when the evaluation budget
        denies a batch of the check.
    message : str
        SciPy message, extended with the reason for a changed status.
    gradients : int
        Completed finite-difference gradients of the check: 0, 1 (the returned design), or 2
        (also the start design). Analytic gradient calls have their own counter.
    """
    if stationarity is None or not np.any(problem.bounds.lower < problem.bounds.upper):
        return OptimizationStatus.CONVERGED, message, 0
    if not problem.bounds.contains(point)[0]:
        return OptimizationStatus.CONVERGED, message, 0
    gradients = 0

    def scalar(design: FloatArray) -> float:
        """Return the objective of one design vector."""
        return _single_objective(problem, design)

    def rows(designs: FloatArray) -> FloatArray:
        """Return the objective of each design row, shape (n_rows,), from one objective call.

        Raises
        ------
        ValueError
            The objective returns more than one value per row.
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
            known_jacobians=residuals.stationarity_jacobians(point),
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
    """Drop the oldest records beyond ``limit`` in place; the iteration numbers stay unchanged."""
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]
