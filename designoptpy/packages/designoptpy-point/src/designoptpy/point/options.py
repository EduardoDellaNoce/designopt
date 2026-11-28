# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define controls for gradient methods, population methods, and initial feasibility recovery.

The module validates control values before solver work. It keeps retention limits separate from
iteration and callback work limits.

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Validate one random-generator control before any solver work.

    A random number generator (RNG) control accepts a NumPy ``Generator``, a nonnegative integer
    seed, or None. A seed is an integer that sets the initial state of a new generator. The
    solver later converts the value with ``numpy.random.default_rng``: a Generator is used
    directly, an integer seed creates a new generator at each solve, and None draws fresh
    operating-system entropy. Booleans are rejected, because ``True`` is not a meaningful seed.

    Parameters
    ----------
    value : object
        Candidate control value.
    name : str
        Field name used in the error messages.

    Returns
    -------
    None
        The function returns normally for an accepted random-generator control without advancing or
        creating a generator.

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
    """Validate a population constraint-selection mode against the merit terms of its policy.

    Feasible-first selection ranks designs by their constraint excess, so it never reads a merit
    term. A penalty, barrier, multiplier, or merit weight would then have no effect. The function
    rejects that combination, so no option is silently ignored.

    Parameters
    ----------
    selection : object
        Candidate mode: ``"feasible-first"`` or ``"scalar-merit"``, matched under the
        choice-name rule of :mod:`designoptpy.core.choices`.
    evaluation : EvaluationOptions
        Scalarization and merit policy of the same options record.

    Returns
    -------
    ConstraintSelection
        The canonical mode of an accepted combination.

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
    """Validate the objective-skip option of the population methods.

    The skip is valid only under feasible-first selection: that rule reads the objective of an
    infeasible design only to break an exact excess tie, while the scalar merit reads it always.

    Parameters
    ----------
    skip : object
        Value of ``skip_infeasible_objectives``.
    selection : str
        Value of ``constraint_selection``, already validated.

    Returns
    -------
    None
        The function returns nothing for a valid combination.

    Raises
    ------
    TypeError
        The skip value is not a boolean.
    ValueError
        The skip is True under ``"scalar-merit"``.
    """
    if not isinstance(skip, bool):
        raise TypeError("skip_infeasible_objectives must be a boolean.")
    if skip and selection != "feasible-first":
        raise ValueError(
            "skip_infeasible_objectives requires constraint_selection='feasible-first'."
        )


@dataclass(frozen=True, slots=True, eq=False)
class FeasibleStartOptions(ImmutableArrayRecord):
    """Scoped recovery controls used before a wrapper's main solver.

    The options set separate recovery work limits, randomness, and optional callback row limits.
    Recovery is opt-in: ``solve`` runs it only when it receives this record
    (``feasible_start=None`` is the default). The recovery phase minimizes positive
    nonlinear inequality residuals plus ``equality_residual_weight`` times the squared nonlinear
    equality residuals. It keeps the bounds,
    the linear constraints, and the integer variables as hard requirements. This is the standard
    phase-one formulation: the linear rows are exact for SLSQP and SciPy differential evolution,
    so the objective measures only the nonlinear part. The main solver continues from the
    returned candidate even if the recovery attempt remains infeasible. Recovery termination and
    original residual feasibility are separate evidence.

    Polishing runs a local solver after population search.
    A random number generator (RNG) stores and advances the state used to produce reproducible
    draws. A seed is an integer that sets the initial state of a new generator.

    Parameters
    ----------
    continuous_max_iterations : int
        Sequential Least Squares Programming (SLSQP) recovery iterations;
        default 200. Its ftol remains the constraint
        tolerance floored at ``1e-12``.
    integer_max_iterations : int
        Differential-evolution recovery iterations; default 50. A nonnegative integer.
    integer_population_size : int
        Differential-evolution population multiplier per variable; default 8. A positive integer.
    integer_polish : bool
        Whether to enable differential-evolution local polishing; default False.
    rng : numpy.random.Generator | int | None
        Recovery random generator: a Generator, a nonnegative integer seed, or None. None uses
        the ``rng`` of the main solver options when that record has one. ``solve`` converts that
        main ``rng`` into one Generator before the run, so the same generator advances through
        the recovery and the main solver, and one integer seed reproduces both phases. Only
        integer recovery (SciPy differential evolution) draws random values.
    evaluation_budget : EvaluationBudget | None
        Independent total recovery callback row cap. The enclosing problem's cap
        also applies to the entire workflow, including recovery and final checks. When a cap
        denies a recovery batch, recovery stops with MAX_EVALUATIONS in ``feasibility_result``,
        and the solver starts from the design that recovery kept.
    stationarity : StationarityOptions
        First-order check after a SciPy success of the continuous (SLSQP) recovery, passed to
        ``ScipyMinimizeOptions.stationarity``. The default verifies, as ``scipy_minimize`` does.
        Its verdict only labels ``feasibility_result``: a failed check reports STALLED instead
        of CONVERGED. The recovered design and the main solve do not depend on it.
        ``StationarityOptions(verify=False)`` skips the check and saves its work: one gradient
        estimate of the recovery objective at the returned design, about ``2 * n_free`` rows of
        each nonlinear constraint callback for ``n_free`` free coordinates, and a second one at
        the start when the descent rate is above the unscaled tolerance (see
        :func:`~designoptpy.point.adapters.scipy_minimize`). Then every SLSQP success reports
        CONVERGED in ``feasibility_result``, so a stall can pass as convergence in that record.
        Under a recovery or workflow budget, the saved rows stay available, so a budget stop can
        occur later. Integer recovery does not use this field.
    equality_residual_weight : float
        Weight ``w`` of the squared equality term in the recovery objective
        ``sum(max(c, 0)) + w * sum(h**2)`` (see :func:`nonlinear_constraint_violation`);
        default 1. A finite positive real number. The weight changes only the objective of the
        start preparation, not the constraints of the main solver. A larger weight moves a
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
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    equality_residual_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate recovery counts, random generator, callback budget, and equality weight.

        The method requires discrete work limits before model evaluation.
        It validates the random generator control; None remains allowed for it and for the
        callback budget. Recovery uses its own settings while the enclosing workflow can impose a
        total row cap. The equality weight must be finite and positive.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`FeasibleStartOptions`.

        Returns
        -------
        None
            The method validates and initializes this FeasibleStartOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError, ValueError
            A field is outside its documented domain (see the class ``Raises`` section).
        """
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
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class LocalOptions(ImmutableArrayRecord):
    """Shared controls for local derivative-based methods.

    The options control derivative-based solver work, direction calculation, stop rules, and
    retained records. Separate retention controls preserve work counts when callers discard
    detailed trace data.

    Steepest descent, conjugate gradient, quasi-Newton, and modified Newton use two stop
    tolerances. ``gradient_tolerance`` is the first-order stationarity test. After each gradient
    evaluation, before the line search, the solver measures the infinity norm of the projected
    gradient: the gradient g with each blocked component set to zero. A component is blocked
    when the design lies at its lower bound and ``g_i > 0``, or at its upper bound and
    ``g_i < 0``; the negative gradient then points out of the box. The norm is zero exactly when
    no bound-feasible first-order descent remains, which is first-order stationarity for a box.
    A norm at most ``gradient_tolerance * max(1, ||pg_0||_inf)`` gives CONVERGED, where ``pg_0``
    is the projected gradient at the initial design. ``objective_tolerance`` decides when
    progress has become small. When that stop rule fires, the next pass computes the gradient at
    the accepted design: the stationarity test then gives CONVERGED, otherwise STALLED, which is
    not a success. This pass runs also after the last permitted iteration.

    The Hessian contains second derivatives. float64 eps is the gap between 1 and the next larger
    double-precision value. A stride keeps records at a chosen iteration spacing.

    Attributes
    ----------
    history_stride : int
        The history retains the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps
        every selected record; a positive cap keeps the most recent records.
    retain_evaluations : bool
        Whether to retain objective decomposition records at accepted endpoints.
    retain_line_search : bool
        Whether to retain the detailed line-search evaluation trace.
    retain_derivatives : bool
        Whether to retain gradients, directions, and method curvature matrices. False
        stores empty arrays and disables corresponding trace visualizations.
    retain_derivative_records : bool
        False (default) keeps no finite-difference record. True stores in each iteration record
        the :class:`~designoptpy.core.numdiff.DerivativeResult` of each derivative that the
        iteration computed by finite differences: ``gradient_record``, and ``hessian_record`` of
        modified Newton. A record holds the evaluated probe designs, their objective values,
        the stencil offsets, the requested steps, and the row count ``evaluations``. It is None
        for a derivative from a callback or from ``hessian_from_gradient``. The switch is
        independent of ``retain_derivatives`` and of history thinning: every iteration record
        passed to ``stop_callback`` carries its records. Tradeoff: a gradient record holds about
        ``2 n`` rows and a Hessian record about ``2 n**2`` rows of ``n`` coordinates per
        iteration; iterates, counts, and statuses do not change.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    objective_tolerance : float
        Finite nonnegative tolerance on the absolute change of the evaluator scalar between
        accepted designs; default ``1e-6``. A change at most
        ``objective_tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        stops the search (see :func:`~designoptpy.point.objective_change_within_tolerance`).
        The stop is a success only if the projected-gradient check also passes.
    objective_relative_tolerance : float
        Finite nonnegative tolerance on the same change, relative to
        ``max(|f_previous|, |f_current|)``; default ``0.0``, which keeps the absolute rule bit
        for bit. With ``objective_tolerance=0`` and a positive value, a positive rescaling of the
        objective does not change the stop decision. Steepest descent, conjugate gradient,
        quasi-Newton, and modified Newton read it; it is ignored when ``convergence_function``
        is supplied.
    gradient_tolerance : float
        Finite nonnegative relative tolerance of the stationarity test; default ``1e-6``. The
        test passes when the infinity norm of the projected gradient, with blocked components
        zero, is at most
        ``gradient_tolerance * max(1, ||pg_0||_inf)``. The projected gradient keeps gradient
        units, so the tolerance means the same in every box, also in a box narrower than the
        tolerance. The relative scale keeps the test reachable for large objective magnitudes,
        where finite-difference rounding noise of about ``eps * |f| / h`` exceeds an absolute
        ``1e-6``. Below an initial norm of one the threshold is absolute. The relative rule is
        less strict for badly scaled large objectives; lower the tolerance or supply
        ``gradient_function`` there. Zero accepts only an exactly stationary design.
    gradient_step : float | FloatArray
        Positive finite finite-difference step of the gradient, one scalar or one value per
        design variable; default ``cbrt(eps)``, about ``6.1e-6``. Coordinate i uses
        ``gradient_step[i] * max(|x_i|, typical_x[i])``, or ``gradient_step[i]`` with
        ``use_relative_step_size=False``. A three-point difference has truncation error
        ``O(h**2)`` and rounding error ``O(eps / h)``; ``cbrt(eps)`` balances them. The default
        does not depend on the stencil: set it to match ``gradient_relative_points``.
    hessian_step : float | FloatArray
        Positive finite finite-difference step of the modified-Newton Hessian, one scalar or one
        value per design variable, relative or absolute as ``gradient_step``; default ``1e-4``.
        A second difference has rounding error ``O(eps / h**2)``, which ``h`` near ``eps**(1/4)``
        balances against its truncation error. When no derivative callback is given,
        ``gradient_step`` and ``hessian_step`` are equal, ``first_derivative_stencil`` is
        ``"three-point"``, and ``gradient_relative_points`` equals ``hessian_relative_points``
        (both None, or equal tuples), modified Newton takes the gradient from the Hessian probes
        and saves the gradient probes.
    hessian_from_gradient : bool
        False (default) estimates a missing modified-Newton Hessian from objective values with
        the second-order stencil, about ``2 n**2`` objective rows. True differences the supplied
        ``gradient_function`` instead, with the step ``gradient_step``: two gradient calls per
        free coordinate and no objective row. The result is symmetrized, and ``counts.gradient``
        includes these gradient calls. It requires ``gradient_function`` and no
        ``hessian_function``; otherwise the solver raises ValueError. It raises ValueError with
        ``hessian_relative_points``. Tradeoff: the Hessian then has other truncation and
        rounding errors, so iterates, counts, and statuses can change.
    two_probe_mixed_derivatives : bool
        False (default) estimates each mixed entry of the modified-Newton Hessian with four corner
        probes per pair of central coordinates. True uses the two-probe mixed formula of
        :func:`~designoptpy.point.differentiation.finite_difference_hessian`: an interior
        Hessian then costs ``n**2 + n`` objective rows instead of ``2 n**2``. Tradeoff: the
        truncation error gains ``h_i h_j f_iijj / 4`` and the worst-case rounding error is about
        three times larger, so iterates, iteration counts, and statuses can change. It raises
        ValueError with ``hessian_relative_points``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the design coordinates, one scalar or one value per
        design variable; default ``1.0``. It sets the finite-difference
        step scale where ``|x_i|`` is smaller, for example near zero. Only relative steps use it.
    use_relative_step_size : bool
        True (default) scales each finite-difference step by ``max(|x_i|, typical_x[i])``. False
        uses ``gradient_step`` and ``hessian_step`` as absolute steps at every design, for every
        finite-difference derivative of the solver, nominal or general, also the
        gradient-difference Hessian of ``hessian_from_gradient``. Tradeoff: an absolute step can
        round away at a large coordinate; the stencil check then raises ValueError. A relative
        step can be too large for a function whose curvature does not grow with ``|x_i|``.
    first_derivative_stencil : {"three-point", "two-point"}
        Stencil of the finite-difference gradient; default ``"three-point"``.
        ``"two-point"`` uses one one-sided probe per free coordinate instead of two, so a
        numerical first derivative costs about half the rows. Tradeoff: the truncation error
        grows from ``O(h**2)`` to ``O(h)``. Set the step to
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP` (``sqrt(eps)``) for a
        relative error near ``1e-8``; the default step gives about ``6e-6``. The stationarity
        test then uses the less accurate derivative, so iterates, counts, and statuses near a
        tolerance can change.
    gradient_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal stencil of ``first_derivative_stencil``. A tuple of at
        least two distinct integers selects a general stencil of
        :func:`designoptpy.core.numdiff.gradient` for the gradient of steepest descent,
        conjugate gradient, quasi-Newton, and modified Newton, with ``gradient_step``,
        ``use_relative_step_size``, ``typical_x``, ``evaluation_batch_size``, the problem bounds,
        and the current objective value as the known base value. Near a bound the stencil
        shifts to the open side and its step shrinks. It raises ValueError with
        ``first_derivative_stencil="two-point"``. Tradeoff: a wider stencil costs more rows per
        gradient, and the step should match the stencil, because the step default does not
        depend on it; for example the five-point central stencil ``(-2, -1, 0, 1, 2)`` balances
        its errors near ``eps**(1/5)``.
    hessian_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal three-point Hessian stencil. A tuple of at least three
        distinct integers selects a general stencil of :func:`designoptpy.core.numdiff.hessian`
        for the modified-Newton Hessian, with ``hessian_step``. The other methods ignore it, as
        they ignore ``hessian_step``. It raises ValueError with ``two_probe_mixed_derivatives``
        or ``hessian_from_gradient``. Tradeoff: about ``(k - 1)**2`` rows per coordinate pair
        for ``k`` offsets.
    evaluation_batch_size : int | None
        Largest number of finite-difference probe rows in one objective call; default ``1``,
        one design row per call. None sends all probe designs of one sweep (gradient or
        modified-Newton Hessian) to the objective in one call. An integer ``k >= 2`` cuts each
        sweep into consecutive calls of at most ``k`` rows, and an evaluation budget admits each
        call on its own, so a run near its row limit can spend the rows that fit. The derivative
        is the same for an objective that treats its rows independently. Tradeoffs of large
        calls: an evaluation budget admits or denies a whole call, so a run near its row limit
        can stop before it spends the remaining rows (the status stays ``MAX_EVALUATIONS``), the
        batch counts fall, and an objective whose batch arithmetic differs at rounding level
        gives other last bits. An objective that accepts only one design per call needs ``1``.
    curvature_tolerance : float
        Finite nonnegative curvature threshold used by quasi-Newton updates;
        default ``1e-12``.
    inverse_update_form : {"product", "rank-two"}
        Arithmetic of the quasi-Newton inverse BFGS update; default ``"product"``, two dense
        matrix products, ``O(n**2)`` memory and ``O(n**3)`` work per iteration. ``"rank-two"``
        evaluates the equal expanded formula with one matrix-vector product, ``O(n**2)`` work
        (see :func:`~designoptpy.point.differentiation.bfgs_inverse_update`). Tradeoff: the
        rounding differs, so iterates can differ in the last bits, and at extreme magnitudes the
        update guard and ``update_applied`` can differ. The gain matters for some hundreds of
        variables with an analytic gradient.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
        Only the line-search copy is rescaled. The conjugate-gradient recurrence keeps the
        unnormalized projected direction. A line search that selects the same point for any
        positive direction scale, such as an exact search, then gives the same iterates in
        exact arithmetic. The default golden-section search is not such a search: its first
        trial is the absolute multiplier ``line_search.initial_step``, so a rescaled direction
        moves that trial to another design and can change the selected step.
    line_search : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    adaptive_initial_step : bool
        False (default) starts every golden-section search of steepest descent and conjugate
        gradient at the fixed ``line_search.initial_step``. True starts each search after the
        first at ``t0 = t_previous * slope_previous / slope``, which keeps the first-order
        change of the objective of the previous accepted step (Nocedal and Wright, section
        3.5). A search then needs about ``log2(initial_step / accepted_step)`` fewer contraction
        rows when the fixed start is too long. Quasi-Newton and modified Newton keep the unit
        start, because their directions reach the model minimum at step one. Tradeoff: the
        sampled steps, the bracket, and the selected step change, so the path, the counts, and
        possibly the status change; on a line with several minima a shorter start can select a
        nearer minimum, and a start that is too short costs expansion rows.
    evaluation : EvaluationOptions
        Scalarization, constraint penalties, barriers, and merit weights.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_limit: int | None = None
    history_stride: int = 1
    max_iterations: int = 100
    objective_tolerance: float = 1e-6
    objective_relative_tolerance: float = 0.0
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    hessian_step: float | FloatArray = DEFAULT_HESSIAN_STEP
    two_probe_mixed_derivatives: bool = False
    hessian_from_gradient: bool = False
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    hessian_relative_points: tuple[int, ...] | None = None
    evaluation_batch_size: int | None = 1
    curvature_tolerance: float = 1e-12
    inverse_update_form: InverseUpdateForm = "product"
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
        """Validate derivative steps, stopping controls, and retained-history settings.

        The method requires finite tolerances, positive derivative steps, and matching option
        records. Discrete retention controls change stored evidence rather than completed solver
        work. The per-coordinate controls must hold one scalar or one value per variable; the
        solver checks their length against the problem dimension.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LocalOptions`.

        Returns
        -------
        None
            The method validates and initializes this LocalOptions instance in place. It returns
            no value.
        """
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
        for name in ("gradient_step", "hessian_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        if self.curvature_tolerance < 0.0 or not np.isfinite(self.curvature_tolerance):
            raise ValueError("curvature_tolerance must be finite and nonnegative.")
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        for name, minimum in (("gradient_relative_points", 2), ("hessian_relative_points", 3)):
            object.__setattr__(self, name, _relative_points(getattr(self, name), name, minimum))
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
        for name in ("two_probe_mixed_derivatives", "hessian_from_gradient"):
            if self.hessian_relative_points is not None and getattr(self, name) is True:
                raise ValueError(f"hessian_relative_points conflicts with {name}=True.")
        object.__setattr__(
            self,
            "inverse_update_form",
            parse_choice(
                self.inverse_update_form, ("product", "rank-two"), name="inverse_update_form"
            ),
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
            "two_probe_mixed_derivatives",
            "adaptive_initial_step",
            "hessian_from_gradient",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if not isinstance(self.normalize_direction, bool):
            raise TypeError("normalize_direction must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class PopulationOptions(ImmutableArrayRecord):
    """Shared controls for population methods.

    The options control population size, random sampling, stopping rules, and retained
    generations. A population maintains several candidate designs rather than one local iterate.

    ``constraint_selection`` selects how constraints enter the comparison of two designs. The
    default ``"feasible-first"`` compares a feasible design before an infeasible one. Feasible
    pairs compare the objective. Infeasible pairs compare the largest tolerance-adjusted excess,
    then the objective. Thus no penalty factor must balance two units, and the result is the best
    feasible design when one was observed. ``"scalar-merit"`` compares only the scalar merit of
    ``evaluation``. A problem without constraints gives the same run in both modes.

    Tradeoff of the default: results on a directly constrained problem differ from a scalar
    comparison, and a run can use more evaluations, because no convergence test, the default one
    or a supplied ``convergence_function``, can stop a population that holds an infeasible member.

    The random number generator (RNG) stores the random state used for sampling and variation.
    The solver converts ``rng`` with ``numpy.random.default_rng`` and records the state of the
    converted generator before its first draw in ``initial_rng_state`` of the result.
    A supplied Generator advances with each solve. An integer seed creates a new generator at
    each solve, so repeated solves with the same options give the same draws.

    Attributes
    ----------
    history_stride : int
        The history retains the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps
        every selected record; a positive cap keeps the most recent records.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    population_size : int
        Number of candidate solutions maintained in the population. A positive integer.
    population_tolerance : float
        Convergence tolerance on the spread of objective values across the population.
        Only the default criterion uses it; a supplied convergence_function does not. Objective
        agreement within this tolerance proves neither a global minimum nor stationarity.
        ``convergence_options={"tolerance": value}`` of the method replaces it.
        A one-member population has a spread of zero in every generation, so its default
        criterion is the best-objective change instead: convergence when two successive best
        objectives differ by at most 1e-6. ``convergence_options={"tolerance": value}`` also
        changes that tolerance.
    evaluation : EvaluationOptions
        Scalarization, and under ``constraint_selection="scalar-merit"`` the constraint
        penalties, barriers, multipliers, and merit weights. Setting a merit term under
        ``"feasible-first"`` raises ValueError, because that mode would not read it.
    constraint_selection : {"feasible-first", "scalar-merit"}
        Comparison of two designs, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`; default ``"feasible-first"``. See above.
    rng : Generator | int | None
        Random generator of the initial sampling and the variation steps: a NumPy Generator,
        a nonnegative integer seed, or None for fresh operating-system entropy.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    reuse_evaluated_designs : bool
        False (default) evaluates every design row that the method requests, also a row that the
        run evaluated before. True keeps one store per run that maps the exact bits of each
        evaluated design to its first observation (merit and constraint excess). Each
        evaluation call then receives only the new distinct rows, in their first batch order,
        and the other rows take the stored observation. The iteration records mark each reused
        row and name the generation and the row of its original observation, and the result
        reports ``reused_design_rows``. Exact repeats occur mostly on integer or mixed-integer
        domains, where projection rounds coordinates. Contract: the reuse is valid only for
        deterministic, row-independent objective and constraint callbacks and a row-independent
        scalarization policy. The callbacks receive smaller batches in another composition, so
        a callback whose value of one row depends on the other rows of its batch returns other
        values. Tradeoff: the objective and constraint row counts drop, so a run under an
        evaluation budget can continue further and return another result. The random stream
        does not change. Memory grows with the number of distinct evaluated designs.
    skip_infeasible_objectives : bool
        False (default) evaluates the objective and then the constraints of every design. True
        evaluates the constraints of each batch first and the objective only at the feasible
        designs, the rows with zero excess. It requires ``constraint_selection="feasible-first"``,
        which reads the objective of an infeasible design only to break an exact excess tie. A
        skipped design has the objective value positive infinity, which here means unavailable,
        not rejected; its positive ``population_constraint_excess`` marks it. Changed signals:
        two infeasible designs with equal excess no longer compare objectives, so the accepted
        designs and the result can differ. The best objective, ``initial_objective_value``, and
        the population objectives are positive infinity while their design is infeasible.
        ``counts.objective`` counts only the evaluated rows, and the callback order becomes
        constraints first. A population without a feasible member continues and ranks by excess.
        Supported convergence criteria: the default criterion, ``population_objective_range``,
        and ``best_objective_change``; they read only evaluated rows, because they can pass only
        when every member is feasible. The range of fewer than two evaluated rows is unavailable
        (positive infinity), so ``population_objective_range`` is not met for a one-member
        population. Another ``convergence_function`` and a custom genetic
        ``fitness_function`` raise ValueError. Under a finite evaluation budget, a batch with an
        infeasible design gives the accounting boundary no matched objective and constraint
        rows, so the final check can query the constraints again, and a denied query gives
        ``feasible=None``. Contract: a row-independent objective callback. In the mapped
        workflows the objective and the constraints share one cached model response, so the
        option adds model rows there; keep it off. The random stream does not change.
    retain_evaluations : bool
        Whether the records keep the objective decomposition (``ObjectiveEvaluation``) of the
        evaluated designs; default False. True runs the penalty and barrier policies of
        ``evaluation`` for every evaluated row, also with ``penalty_constant=0``, and keeps one
        record per row: ``population_evaluations`` and ``evaluation`` of each iteration record,
        ``trial_evaluations`` of differential evolution, and ``initial_population_evaluations``
        and ``final_evaluation`` of the result. Each entry is the record of the observation
        behind the aligned value; a ``None`` entry marks an objective that
        ``skip_infeasible_objectives`` skipped. It changes no callback row count, no random
        draw, no design, and no status. Tradeoff: policy work and memory grow with the
        evaluated rows, and a policy error (for example a penalty that returns NaN) now stops
        the run also with ``penalty_constant=0``.
    objective_threshold : float
        Objective target of differential evolution, particle swarm, and the genetic algorithm;
        default ``-inf`` (disabled). A real number or ``+inf``; NaN raises ValueError. The run
        stops with status OBJECTIVE_THRESHOLD when the best member (the incumbent of the run) is
        feasible and its merit is finite and at most this value. Feasible means zero
        tolerance-adjusted constraint excess, ``violation(None) == 0``, in both selection modes:
        under ``"scalar-merit"`` the selection ignores the excess, but the test still requires a
        feasible member. The merit is the evaluator scalar of ``evaluation``, so the threshold has
        the units of that scalar. ``+inf`` accepts the first feasible best member with a finite
        merit. The test runs after the initial population (unless the domain is fixed; then
        ``n_iterations`` is 0) and after each completed generation, after ``stop_callback`` and
        before the convergence test. The final check of the accounting boundary decides
        ``feasible`` and ``success``; a failed check keeps the status. The mapped workflows
        recheck the threshold against the fresh final observation in noisy mode.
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
        """Validate population size, work limits, stopping controls, and the random generator.

        The method requires discrete counts and a finite nonnegative convergence tolerance.
        The random generator control owns its random state instead of changing NumPy's global
        state.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`PopulationOptions`.

        Returns
        -------
        None
            The method validates and initializes this PopulationOptions instance in place. It
            returns no value.
        """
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
