# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared options of the gradient methods, the population methods, and feasible-start recovery.

Each record checks its fields when it is built, so an invalid value fails before any callback
runs. The retention options (``history_stride``, ``history_limit``, and the ``retain_*``
switches) change what a result keeps; each states any other effect.

The gradient methods stop by the stationarity test and the stop rule that
:mod:`designoptpy.point.methods` explains. The population methods compare designs as
:mod:`designoptpy.point.methods.population` explains. Feasible-start recovery is a workflow
policy of :func:`~designoptpy.point.solve`; the module docstring of
:mod:`designoptpy.point.workflow_dispatch` explains it.

Random generators. An ``rng`` option takes a NumPy ``Generator``, a nonnegative integer seed (the
initial state of a new generator), or None. The solver converts it with
``numpy.random.default_rng``: a Generator is used directly and advances with each solve, an
integer seed creates a new generator at each solve so that repeated solves give the same draws,
and None draws fresh operating-system entropy.

The four line-search gradient methods share :class:`LocalOptions`. Steepest descent takes
this class directly. The other methods take :class:`ConjugateGradientOptions`,
:class:`QuasiNewtonOptions`, or :class:`ModifiedNewtonOptions`. Each subclass adds only the
fields that its method reads. Passing another method's options raises TypeError.

In the step formulas of these records, eps is the float64 machine epsilon, the gap between 1 and
the next larger float64 value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    DEFAULT_HESSIAN_STEP,
    FirstDerivativeStencil,
    InverseUpdateForm,
    _evaluation_batch_size,
    _positive_coordinate_control,
    _relative_points,
)
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.line_search import GoldenSectionOptions
from designoptpy.point.methods.constrained import StationarityOptions
from designoptpy.point.problem import EvaluationBudget, _normalize_real_fields
from designoptpy.point.results import StopCallback

type ConstraintSelection = Literal["feasible-first", "scalar-merit"]


def _validate_rng(value: object, name: str = "rng") -> None:
    """Check one ``rng`` option without creating or advancing a generator.

    A boolean is rejected, because ``True`` is not a meaningful seed.

    Parameters
    ----------
    value : object
        Option value.
    name : str
        Field name for the error messages.

    Raises
    ------
    TypeError
        ``value`` is not a Generator, a non-boolean integer, or None.
    ValueError
        ``value`` is a negative integer; NumPy seeds must be nonnegative.
    """

    if value is None or isinstance(value, Generator):
        return
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a numpy.random.Generator, an integer seed, or None.")
    if value < 0:
        raise ValueError(f"{name} integer seed must be nonnegative.")


def _validate_constraint_selection(
    selection: object, evaluation: EvaluationOptions
) -> ConstraintSelection:
    """Check a constraint-selection mode against the merit terms of its evaluation policy.

    Feasible-first selection never reads a merit term, so a penalty, barrier, multiplier, or
    merit weight would have no effect. Rejecting the combination keeps an option from being
    ignored silently.

    Parameters
    ----------
    selection : object
        ``"feasible-first"`` or ``"scalar-merit"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    evaluation : EvaluationOptions
        Evaluation policy of the same options record.

    Returns
    -------
    ConstraintSelection
        The canonical mode.

    Raises
    ------
    TypeError
        The mode is not a string.
    ValueError
        The mode is another value, or ``"feasible-first"`` is combined with a merit term.
    """
    mode: ConstraintSelection = parse_choice(
        selection, ("feasible-first", "scalar-merit"), name="constraint_selection"
    )
    if mode == "scalar-merit":
        return mode
    merit_terms = [
        name
        for name in ("inequality_penalty", "equality_penalty", "inequality_barrier")
        if getattr(evaluation, name) is not None
    ] + [
        name
        for name in (
            "penalty_constant",
            "inequality_lagrange",
            "equality_lagrange",
            "inequality_merit_weight",
            "equality_merit_weight",
        )
        if np.any(np.asarray(getattr(evaluation, name)) != 0.0)
    ]
    if merit_terms:
        raise ValueError(
            f"constraint_selection='feasible-first' does not read {merit_terms}; "
            "use constraint_selection='scalar-merit' or remove these terms."
        )
    return mode


def _validate_skip_infeasible_objectives(skip: object, selection: str) -> None:
    """Require a boolean ``skip`` and, when it is True, feasible-first ``selection``."""
    if not isinstance(skip, bool):
        raise TypeError("skip_infeasible_objectives must be a boolean.")
    if skip and selection != "feasible-first":
        raise ValueError(
            "skip_infeasible_objectives requires constraint_selection='feasible-first'."
        )


@dataclass(frozen=True, slots=True, eq=False)
class FeasibleStartOptions(ImmutableArrayRecord):
    """Options of feasible-start recovery; ``solve`` runs recovery only when it receives them.

    The module docstring of :mod:`designoptpy.point.workflow_dispatch` (Workflow policies)
    explains the recovery. A continuous problem uses SLSQP (sequential least squares
    programming); an integer problem uses SciPy differential evolution.

    Attributes
    ----------
    continuous_max_iterations : int, default=200
        SLSQP iterations, at least 0. Its ``ftol`` is the smallest constraint tolerance, floored
        at ``1e-12``.
    integer_max_iterations : int, default=50
        Differential-evolution generations, at least 0.
    integer_population_size : int, default=8
        Differential-evolution population multiplier per variable, at least 1.
    integer_polish : bool, default=False
        Whether differential evolution polishes its result with a local solver.
    rng : numpy.random.Generator | int | None, default=None
        Random generator of the recovery. None uses the ``rng`` of the main solver options when
        that record has one; the module docstring of :mod:`designoptpy.point.workflow_dispatch`
        explains the shared generator. Only integer recovery draws random values.
    evaluation_budget : EvaluationBudget | None, default=None
        Separate row cap of the recovery; None sets no separate cap. The budget of the problem
        also covers the recovery. When a cap denies a recovery batch, ``feasibility_result``
        reports MAX_EVALUATIONS and the solver starts from the design that recovery kept.
    stationarity : StationarityOptions | None, default=StationarityOptions()
        First-order check after an SLSQP success, passed to ``ScipyMinimizeOptions.stationarity``;
        the default verifies, as ``scipy_minimize`` does. Its verdict only labels
        ``feasibility_result`` (STALLED instead of CONVERGED); the recovered design and the main
        solve do not depend on it. None skips the check and saves its work: one
        gradient estimate of the recovery objective at the returned design, about
        ``2 * n_free`` rows of each nonlinear constraint callback for ``n_free`` free
        coordinates, and a second one at the start when the descent rate is above the unscaled
        tolerance (see :func:`~designoptpy.point.adapters.scipy_minimize`). Tradeoff: every
        SLSQP success then reports CONVERGED, so a stall can pass as convergence in that record.
        Under a budget the saved rows stay available, so a budget stop can come later. Integer
        recovery ignores this field.
    equality_residual_weight : float, default=1.0
        Weight ``w`` of the squared equality term of the recovery objective
        ``sum(max(c, 0)) + w * sum(h**2)``, finite and positive. It changes only the
        recovery objective, not the constraints of the main solver. A larger weight moves a
        compromise start of incompatible constraints toward the equalities. Zero is rejected,
        because recovery could then stop at an equality-violating design whose measure is zero.

    Raises
    ------
    TypeError
        A count is not an integer, ``integer_polish`` is not a boolean, ``rng`` is of the wrong
        kind, ``evaluation_budget`` is not an ``EvaluationBudget`` or None, ``stationarity`` is
        not a ``StationarityOptions``, or ``equality_residual_weight`` is not a real scalar.
    ValueError
        A count is below its minimum, an integer seed is negative, or
        ``equality_residual_weight`` is not finite and positive.
    """

    continuous_max_iterations: int = 200
    integer_max_iterations: int = 50
    integer_population_size: int = 8
    integer_polish: bool = False
    rng: Generator | int | None = None
    evaluation_budget: EvaluationBudget | None = None
    stationarity: StationarityOptions | None = field(default_factory=StationarityOptions)
    equality_residual_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not np.isfinite(self.equality_residual_weight) or self.equality_residual_weight <= 0.0:
            raise ValueError("equality_residual_weight must be finite and positive.")
        # Store built-in integers: later arithmetic on a narrow NumPy integer can overflow.
        for name, minimum in (
            ("continuous_max_iterations", 0),
            ("integer_max_iterations", 0),
            ("integer_population_size", 1),
        ):
            object.__setattr__(
                self, name, validate_integer(getattr(self, name), name, minimum=minimum)
            )
        if not isinstance(self.integer_polish, bool):
            raise TypeError("integer_polish must be a boolean.")
        _validate_rng(self.rng)
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        if self.stationarity is not None and not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions or None.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class LocalOptions(ImmutableArrayRecord):
    """Options of steepest descent, conjugate gradient, quasi-Newton, and modified Newton.

    The stationarity test and the stop rule of :mod:`designoptpy.point.methods` end a
    run. Several options trade derivative accuracy for fewer callback rows; each states its
    tradeoff.

    Attributes
    ----------
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th iteration record, at least
        1; 1 keeps all. ``stop_callback`` still receives every iteration.
    history_limit : int | None, default=None
        Keep only this many of the most recent records after stride thinning, at least 1. None
        keeps all.
    retain_evaluations : bool, default=True
        Whether the records keep the merit decomposition at each accepted design.
    retain_line_search : bool, default=True
        Whether the records keep the trial trace of each line search.
    retain_derivatives : bool, default=True
        Whether the records keep gradients, directions, and curvature matrices. False stores
        empty arrays, so the matching trace plots are not available.
    retain_derivative_records : bool, default=False
        False keeps no record. True stores, in each iteration record, the
        :class:`~designoptpy.core.numdiff.DerivativeResult` of each finite-difference
        derivative: ``gradient_record``, and ``hessian_record`` of modified Newton. A record
        holds the probe designs, their objective values, the stencil offsets, the requested
        steps, and the row count ``evaluations``. It is None for a derivative from a callback or
        from ``ModifiedNewtonOptions.hessian_from_gradient``. Independent of
        ``retain_derivatives`` and of history thinning: every record passed to ``stop_callback``
        carries it. Tradeoff: memory of about ``2 n`` rows per gradient and ``2 n**2`` rows per
        Hessian for ``n`` coordinates; iterates, counts, and statuses do not change.
    max_iterations : int, default=100
        Largest number of iterations, at least 0.
    objective_tolerance : float, default=1e-6
        Absolute tolerance of the stop rule on the change of the merit between accepted designs,
        finite and at least 0. A change at most
        ``objective_tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        fires the stop rule (see :func:`~designoptpy.point.objective_change_within_tolerance`).
    objective_relative_tolerance : float, default=0.0
        Relative tolerance on the same change, finite and at least 0. Zero keeps the absolute
        rule exactly. With ``objective_tolerance=0`` and a positive value, a positive rescaling
        of the objective does not change the stop decision. Ignored when the method receives a
        ``convergence_function``.
    gradient_tolerance : float, default=1e-6
        Relative tolerance of the stationarity test, finite and at least 0: the test passes when
        ``||pg||_inf <= gradient_tolerance * max(1, ||pg_0||_inf)``. The relative scale keeps
        the test reachable for large objective magnitudes, where finite-difference rounding
        noise of about ``eps * |f| / h`` exceeds an absolute ``1e-6``. Tradeoff: the test is less
        strict for badly scaled large objectives; lower the tolerance or supply
        ``gradient_function`` there. Zero accepts only an exactly stationary design.
    gradient_step : float | FloatArray, default=cbrt(eps)
        Finite-difference step of the gradient, positive and finite, one scalar or one value per
        variable. The default, about ``6.1e-6``, balances the truncation error ``O(h**2)`` and
        the rounding error ``O(eps / h)`` of a three-point difference. Coordinate i uses
        ``gradient_step[i] * max(|x_i|, typical_x[i])``, or ``gradient_step[i]`` with
        ``use_relative_step_size=False``. The default does not depend on the stencil: set it to
        match ``gradient_relative_points``.
    typical_x : float | FloatArray, default=1.0
        Typical magnitude of the coordinates, positive and finite, one scalar or one value per
        variable. It sets the relative step scale where ``|x_i|`` is smaller, for example near
        zero. Absolute steps ignore it.
    use_relative_step_size : bool, default=True
        True scales each finite-difference step by ``max(|x_i|, typical_x[i])``. False uses
        the steps as absolute steps for every finite-difference derivative of the solver, the
        Hessian steps of :class:`ModifiedNewtonOptions` included. Tradeoff: an absolute step can
        round away at a large coordinate, and the stencil check then raises ValueError; a
        relative step can be too large for a function whose curvature does not grow with
        ``|x_i|``.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Stencil of the finite-difference gradient. ``"two-point"`` uses one one-sided probe per
        free coordinate instead of two, so a gradient costs about half the rows. Tradeoff: the
        truncation error grows from ``O(h**2)`` to ``O(h)``, so iterates, counts, and statuses
        near a tolerance can change. With it, set the step to
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP` (``sqrt(eps)``) for a
        relative error near ``1e-8``; the default step gives about ``6e-6``.
    gradient_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal stencil of ``first_derivative_stencil``. A tuple of at least two
        distinct integers selects a general stencil of :func:`designoptpy.core.numdiff.gradient`,
        with ``gradient_step``, ``use_relative_step_size``, ``typical_x``,
        ``evaluation_batch_size``, the bounds, and the current objective value as the known base
        value. Near a bound the stencil shifts to the open side and its step shrinks. Conflicts
        with ``first_derivative_stencil="two-point"`` (ValueError). Tradeoff: a wider stencil costs
        more rows per gradient; match the step to it, for example near ``eps**(1/5)`` for the
        five-point central stencil ``(-2, -1, 0, 1, 2)``.
    evaluation_batch_size : int | None, default=1
        Largest number of finite-difference probe rows in one objective call. 1 sends one row
        per call; an objective that accepts only one design per call needs it. None sends all
        probes of one gradient or Hessian sweep in one call. An integer ``k >= 2`` cuts each
        sweep into calls of at most ``k`` rows, and the evaluation budget admits each call on its
        own. The derivative is the same for an objective that treats its rows independently.
        Tradeoffs of large calls: the budget admits or denies a whole call, so a run near its row
        limit can stop before it spends the remaining rows (the status stays MAX_EVALUATIONS);
        the batch counts fall; and an objective whose batch arithmetic differs at rounding level
        gives other last bits.
    normalize_direction : bool, default=False
        Whether the line search receives the direction rescaled to unit norm. The
        conjugate-gradient recurrence keeps the unscaled projected direction. A line search that
        selects the same point for any positive direction scale, such as an exact search, then
        gives the same iterates in exact arithmetic. The default golden-section search does not:
        its first trial is the absolute multiplier ``line_search.initial_step``, so a rescaled
        direction moves that trial and can change the selected step.
    line_search : GoldenSectionOptions, default=GoldenSectionOptions()
        Options of the golden-section line search.
    adaptive_initial_step : bool, default=False
        False starts every golden-section search at ``line_search.initial_step``. True starts each
        search after the first at ``t0 = 1.01 * 2 * (f_k - f_(k-1)) / slope``, where ``f_k`` is
        the merit at the current design, ``f_(k-1)`` the merit at the previous one, and ``slope``
        the directional derivative of the merit along the new direction. It is the minimizer of a
        quadratic model along the new direction whose decrease equals the previous decrease
        (Nocedal and Wright, section 3.5). The factor 1.01 lets a Newton-type search still try
        its unit step. A search then needs about ``log2(initial_step / accepted_step)`` fewer
        contraction rows when the fixed start is too long. Quasi-Newton and modified Newton
        directions reach the model minimum at step one, so their ``t0`` is at most
        ``initial_step``. Tradeoff: the sampled steps, the bracket, and the selected step change,
        so the path, the counts, and possibly the status change; on a line with several minima a
        shorter start can select a nearer minimum, and a start that is too short costs expansion
        rows.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint merit terms.
    stop_callback : StopCallback | None, default=None
        Called after each iteration; a True return stops the run with STOPPED. None never stops.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type, a value outside its domain, or a conflicting
        combination named above. The solver checks the length of per-coordinate fields against
        the problem dimension.
    """

    history_limit: int | None = None
    history_stride: int = 1
    max_iterations: int = 100
    objective_tolerance: float = 1e-6
    objective_relative_tolerance: float = 0.0
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    evaluation_batch_size: int | None = 1
    retain_evaluations: bool = True
    retain_line_search: bool = True
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    normalize_direction: bool = False
    adaptive_initial_step: bool = False
    line_search: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        self._validate_local_fields()
        ImmutableArrayRecord.__post_init__(self)

    def _validate_local_fields(self) -> None:
        """Validate and normalize the fields of this class, not those of a subclass."""
        _normalize_real_fields(self)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")
        if self.objective_relative_tolerance < 0.0 or not np.isfinite(
            self.objective_relative_tolerance
        ):
            raise ValueError("objective_relative_tolerance must be finite and nonnegative.")
        if self.gradient_tolerance < 0.0 or not np.isfinite(self.gradient_tolerance):
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        for name in ("gradient_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        object.__setattr__(
            self,
            "gradient_relative_points",
            _relative_points(self.gradient_relative_points, "gradient_relative_points", 2),
        )
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        if (
            self.gradient_relative_points is not None
            and self.first_derivative_stencil == "two-point"
        ):
            raise ValueError(
                'gradient_relative_points conflicts with first_derivative_stencil="two-point".'
            )
        if not isinstance(self.line_search, GoldenSectionOptions):
            raise TypeError("line_search must be GoldenSectionOptions.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        for name in (
            "retain_evaluations",
            "retain_line_search",
            "retain_derivatives",
            "retain_derivative_records",
            "use_relative_step_size",
            "adaptive_initial_step",
            "normalize_direction",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")


@dataclass(frozen=True, slots=True, eq=False)
class ConjugateGradientOptions(LocalOptions):
    """Control the nonlinear conjugate-gradient recurrence and the shared :class:`LocalOptions`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    beta : str, default="fletcher-reeves"
        Coefficient formula for the previous direction. Choose ``"fletcher-reeves"``,
        ``"polak-ribiere-plus"``, ``"hestenes-stiefel"``, ``"dai-yuan"``, or ``"hager-zhang"``.
        See :mod:`designoptpy.point.methods.conjugate_gradient` for line-search assumptions.
    restart : {"none", "powell"}, default="none"
        Optional restart in addition to the bound and descent safeguards. Powell's rule
        restarts when successive projected gradients lose orthogonality,
        ``|g_k @ g_(k-1)| >= 0.2 * (g_k @ g_k)``.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    beta: Literal[
        "fletcher-reeves", "polak-ribiere-plus", "hestenes-stiefel", "dai-yuan", "hager-zhang"
    ] = "fletcher-reeves"
    restart: Literal["none", "powell"] = "none"

    def __post_init__(self) -> None:
        """Validate the shared controls and normalize the two choices."""
        self._validate_local_fields()
        object.__setattr__(
            self,
            "beta",
            parse_choice(
                self.beta,
                (
                    "fletcher-reeves",
                    "polak-ribiere-plus",
                    "hestenes-stiefel",
                    "dai-yuan",
                    "hager-zhang",
                ),
                name="beta",
            ),
        )
        object.__setattr__(
            self, "restart", parse_choice(self.restart, ("none", "powell"), name="restart")
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class QuasiNewtonOptions(LocalOptions):
    """Control the quasi-Newton inverse-Hessian update and the :class:`LocalOptions` fields.

    Attributes
    ----------
    curvature_tolerance : float, default=1e-12
        Relative curvature threshold of the inverse update, finite and at least 0.
    update : {"bfgs", "dfp"}, default="bfgs"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Select the Broyden-Fletcher-Goldfarb-Shanno (BFGS) or Davidon-Fletcher-Powell (DFP)
        update. See :mod:`designoptpy.point.methods.quasi_newton` for the difference.
    inverse_update_form : {"product", "rank-two"}, default="product"
        Arithmetic of either update. ``"product"`` uses two dense matrix products:
        ``O(n**2)`` memory and ``O(n**3)`` work per iteration. ``"rank-two"`` evaluates the equal
        expanded formula with one matrix-vector product, ``O(n**2)`` work. Tradeoff: the rounding
        differs, so iterates can differ in the last bits, and at extreme magnitudes the update guard
        and ``update_applied`` can differ. The gain matters for some hundreds of variables with an
        analytic gradient.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain, as for
        :class:`LocalOptions`.
    """

    curvature_tolerance: float = 1e-12
    inverse_update_form: InverseUpdateForm = "product"
    update: Literal["bfgs", "dfp"] = "bfgs"

    def __post_init__(self) -> None:
        """Validate the fields; the class docstrings state their domains."""
        self._validate_local_fields()
        if self.curvature_tolerance < 0.0 or not np.isfinite(self.curvature_tolerance):
            raise ValueError("curvature_tolerance must be finite and nonnegative.")
        object.__setattr__(
            self, "update", parse_choice(self.update, ("bfgs", "dfp"), name="update")
        )
        object.__setattr__(
            self,
            "inverse_update_form",
            parse_choice(
                self.inverse_update_form, ("product", "rank-two"), name="inverse_update_form"
            ),
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class ModifiedNewtonOptions(LocalOptions):
    """Options of modified Newton: the :class:`LocalOptions` fields and the Hessian estimate.

    Attributes
    ----------
    hessian_step : float | FloatArray, default=1e-4
        Finite-difference step of the Hessian, positive and finite, one scalar or one value per
        variable, relative or absolute as ``gradient_step``. The default is near ``eps**(1/4)``,
        which balances the rounding error ``O(eps / h**2)`` of a second difference against its
        truncation error. Without a derivative callback, when ``gradient_step`` equals
        ``hessian_step``, ``first_derivative_stencil`` is ``"three-point"``, and
        ``gradient_relative_points`` equals ``hessian_relative_points``, the solver takes the
        gradient from the Hessian probes and saves the gradient probes.
    hessian_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal three-point Hessian stencil. A tuple of at least three distinct
        integers selects a general stencil of :func:`designoptpy.core.numdiff.hessian`, with
        ``hessian_step``. Conflicts with ``two_probe_mixed_derivatives`` and
        ``hessian_from_gradient`` (ValueError). Tradeoff: about ``(k - 1)**2`` rows per
        coordinate pair for ``k`` offsets.
    two_probe_mixed_derivatives : bool, default=False
        False estimates each mixed Hessian entry with four corner probes per pair of central
        coordinates. True uses the two-probe mixed formula of
        :func:`~designoptpy.point.differentiation.finite_difference_hessian`: an interior Hessian
        then costs ``n**2 + n`` objective rows instead of ``2 n**2``. Tradeoff: the truncation error
        gains ``h_i h_j f_iijj / 4`` and the worst-case rounding error is about three times larger,
        so iterates, counts, and statuses can change.
    hessian_from_gradient : bool, default=False
        False estimates a missing Hessian from objective values, about ``2 n**2`` objective rows.
        True differences the supplied ``gradient_function`` with the step ``gradient_step``
        instead: two gradient calls per free coordinate and no objective row. The result is
        symmetrized, and ``counts.gradient`` includes these calls. The solver raises ValueError
        without ``gradient_function`` or with ``hessian_function``. Tradeoff: other truncation
        and rounding errors, so iterates, counts, and statuses can change.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type, a value outside its domain, or a conflicting
        combination named above, as for :class:`LocalOptions`.
    """

    hessian_step: float | FloatArray = DEFAULT_HESSIAN_STEP
    hessian_relative_points: tuple[int, ...] | None = None
    two_probe_mixed_derivatives: bool = False
    hessian_from_gradient: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstrings state their domains."""
        self._validate_local_fields()
        object.__setattr__(
            self, "hessian_step", _positive_coordinate_control(self.hessian_step, "hessian_step")
        )
        object.__setattr__(
            self,
            "hessian_relative_points",
            _relative_points(self.hessian_relative_points, "hessian_relative_points", 3),
        )
        for name in ("two_probe_mixed_derivatives", "hessian_from_gradient"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
            if self.hessian_relative_points is not None and getattr(self, name):
                raise ValueError(f"hessian_relative_points conflicts with {name}=True.")
        ImmutableArrayRecord.__post_init__(self)


def _check_options_type(options: LocalOptions, expected: type[LocalOptions]) -> None:
    """Raise TypeError unless ``options`` is exactly of the options class of the method.

    An exact class check keeps the fields of another method from being silently unused: for
    example, steepest descent rejects :class:`ModifiedNewtonOptions`, although it is a
    :class:`LocalOptions`.
    """
    if type(options) is not expected:
        raise TypeError(f"options must be {expected.__name__}, not {type(options).__name__}.")


@dataclass(frozen=True, slots=True, eq=False)
class PopulationOptions(ImmutableArrayRecord):
    """Options of differential evolution, the genetic algorithm, and particle swarm optimization.

    The module :mod:`designoptpy.point.methods.population` explains how the constraints enter
    the comparison of two designs. Tradeoff of the default ``"feasible-first"``: on a directly
    constrained problem the results differ from a scalar comparison, and a run can use more
    evaluations, because no convergence test, the default one or a supplied
    ``convergence_function``, stops a population that holds an infeasible member. The result
    records the state of the converted generator before its first draw in
    ``initial_rng_state``.

    Attributes
    ----------
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th iteration record, at least
        1; 1 keeps all. ``stop_callback`` still receives every iteration.
    history_limit : int | None, default=None
        Keep only this many of the most recent records after stride thinning, at least 1. None
        keeps all.
    max_iterations : int, default=100
        Largest number of generations, at least 0.
    population_size : int, default=40
        Number of members, at least 1.
    population_tolerance : float, default=1e-5
        Tolerance of the default convergence criterion on the spread of the merit values across
        the population, finite and at least 0. A supplied ``convergence_function`` does not use
        it, and ``convergence_options={"tolerance": value}`` of the method replaces it. A
        one-member population uses the best-objective change instead, with tolerance ``1e-6``,
        which ``convergence_options`` also replaces. Agreement within the tolerance proves
        neither a global minimum nor stationarity.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and, under ``"scalar-merit"``, the constraint penalties, barriers,
        multipliers, and merit weights. A merit term under ``"feasible-first"`` raises
        ValueError, because that mode would not read it.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Comparison of two designs, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`. A problem without constraints gives the same run in
        both modes.
    rng : Generator | int | None, default=None
        Random generator of the initial sampling and of the variation steps; see the module
        docstring.
    stop_callback : StopCallback | None, default=None
        Called after each generation; a True return stops the run with STOPPED. None never
        stops.
    reuse_evaluated_designs : bool, default=False
        False evaluates every requested row. True keeps one store per run that maps the
        exact bits of each evaluated design to its first observation (merit and constraint excess).
        Each evaluation call then receives only the new distinct rows, in first-batch order, and the
        other rows take the stored observation. The iteration records mark each reused row with the
        generation and row of its original observation, and the result reports
        ``reused_design_rows``. Exact repeats occur mostly on integer or mixed-integer domains,
        where projection rounds coordinates. Contract: the objective and constraint callbacks are
        deterministic and treat rows independently, and so does the scalarization; a callback whose
        value for one row depends on the other rows of its batch returns other values. Tradeoff:
        fewer objective and constraint rows, so a run under a budget can continue further and return
        another result; memory grows with the distinct evaluated designs. The random stream does not
        change.
    skip_infeasible_objectives : bool, default=False
        False evaluates the objective of every design. True evaluates the
        constraints of each batch first and the objective only at the rows
        with zero excess. It requires ``"feasible-first"``. A skipped row has the objective
        value positive infinity, which here means unavailable, not rejected; its positive
        ``population_constraint_excess`` marks it. Changed signals: two infeasible designs with
        equal excess do not compare objectives, so the accepted designs and the result can
        differ; the best objective, ``initial_objective_value``, and the population objectives
        are positive infinity while their design is infeasible; ``counts.objective`` counts only
        the evaluated rows; and the callback order becomes constraints first. A population
        without a feasible member continues and ranks by excess. Supported convergence criteria:
        the default, ``population_objective_range``, and ``best_objective_change``; another
        ``convergence_function`` and a custom genetic ``fitness_function`` raise ValueError.
        Under a finite budget, a batch with an infeasible design gives the accounting boundary no
        matched objective and constraint rows, so the final check can query the constraints
        again, and a denied query gives ``feasible=None``. Contract: an objective callback that
        treats rows independently. The mapped workflows share one cached model response between
        the objective and the constraints, so the option adds model rows there; keep it off. The
        random stream does not change.
    retain_evaluations : bool, default=False
        False keeps none. True keeps the merit decomposition
        (``ObjectiveEvaluation``) of every evaluated row:
        ``population_evaluations`` and ``evaluation`` of each iteration record,
        ``trial_evaluations`` of differential evolution, and ``initial_population_evaluations``
        and ``final_evaluation`` of the result. It runs the penalty and barrier policies of
        ``evaluation`` for every row, also with ``penalty_constant=0``. It changes no row
        count, random draw, design, or status. Tradeoff: policy work and memory grow with the
        evaluated rows, and a policy error (for example a penalty that returns NaN) stops the
        run also with ``penalty_constant=0``.
    objective_threshold : float, default=-inf
        Objective target of differential evolution, particle swarm, and the genetic algorithm;
        a real number or an infinity, not NaN. ``-inf`` disables it. The run stops with
        OBJECTIVE_THRESHOLD when the incumbent is feasible (zero tolerance-adjusted constraint
        excess, in both selection modes) and its merit is finite and at most this value, so the
        threshold has the units of the merit. ``+inf`` accepts the first feasible incumbent with
        a finite merit. The test runs after the initial population (unless every coordinate is
        fixed; then ``n_iterations`` is 0) and after each generation, after ``stop_callback`` and
        before the convergence test. The final check of the accounting boundary decides
        ``feasible`` and ``success``; a failed check keeps the status. The mapped workflows
        recheck the threshold against the fresh final observation in noisy mode.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type, a value outside its domain, or a conflicting
        combination named above.
    """

    history_limit: int | None = None
    history_stride: int = 1
    max_iterations: int = 100
    population_size: int = 40
    population_tolerance: float = 1e-5
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None
    constraint_selection: ConstraintSelection = "feasible-first"
    reuse_evaluated_designs: bool = False
    skip_infeasible_objectives: bool = False
    retain_evaluations: bool = False
    objective_threshold: float = -np.inf

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.population_size, "population_size", minimum=1)
        if self.population_tolerance < 0.0 or not np.isfinite(self.population_tolerance):
            raise ValueError("population_tolerance must be finite and nonnegative.")
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        if not isinstance(self.reuse_evaluated_designs, bool):
            raise TypeError("reuse_evaluated_designs must be a boolean.")
        _validate_skip_infeasible_objectives(
            self.skip_infeasible_objectives, self.constraint_selection
        )
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)
