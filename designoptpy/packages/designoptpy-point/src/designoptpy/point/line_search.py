# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Line searches: choose a step length along a given search direction.

A line search reduces the objective along ``x + t * d`` for steps ``0 <= t <= maximum_step``.
Brent's search can also include negative steps.
The design solvers call it after they choose a direction d. An infinite ``maximum_step``
describes a ray without a restricting bound.

Golden-section search first brackets a local minimum, then shrinks the bracket. It assumes
unimodality: along the line, the values decrease toward one minimum and increase after it.
Each comparison of two interior values can then discard one section of the interval. Noisy or
multimodal values can violate this assumption and discard a better region. A final quadratic
interpolation through three values proposes the step.

Brent (1973, chapter 5) uses the same unimodality assumption on a finite interval.
He fits a parabola through three samples during refinement. A vertex inside the
interval can accelerate the search near a smooth minimum. A large step or a poor
fit triggers a golden-section step on the longer side of the best sample.

Armijo backtracking shortens a trial step until it gives sufficient decrease: the actual
decrease must be at least a fraction of the decrease that the directional derivative
predicts. This local test does not prove that the step minimizes the line.

Wolfe searches assume a differentiable line with negative starting slope. A step t meets
the Wolfe conditions when the change in value is at most ``c1 * t * slope(0)`` (Armijo)
and ``slope(t) >= c2 * slope(0)`` (curvature). Curvature rules out steps that are too
short and gives a positive secant curvature for a quasi-Newton update.

Moré and Thuente (1994, sections 3 and 4) require strong curvature,
``abs(slope(t)) <= c2 * abs(slope(0))``. They first bracket a minimum of the difference
between the line and its Armijo limit. Once a sufficient decrease has a nonnegative slope,
they use the line itself. Safeguarded cubic and quadratic interpolation refine the interval.

Hager and Zhang (2005, section 4) bracket opposite slopes and try a pair of secant steps.
Near a minimum, rounding can hide sufficient decrease. Their approximate Wolfe test allows
a small increase and replaces Armijo by ``slope(t) <= (2*c1 - 1) * slope(0)``. This upper
limit is equivalent to Armijo on a quadratic line.

A bound can cut off the line before curvature holds. Both Wolfe searches also accept an
Armijo step to the first box boundary. A user step cap alone gives no such exception.
A rejected search returns step zero, so the caller keeps its design. No search certifies
a global minimum.
:class:`~designoptpy.point.results.LineSearchResult` defines the result fields.

A unit first trial suits Newton and quasi-Newton directions: they reach the minimum of their
quadratic model at step one, so a unit trial keeps their fast local convergence (Nocedal and
Wright, Numerical Optimization, section 3.5). With ``bounds``, the searches limit the step by
the box and clip each trial design to it. The rounded ``x + t * d`` at the step limit can land
one unit in the last place outside a bound, and clipping removes this, so no evaluated design
leaves the callback domain.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import backtracking_search, golden_section_search
>>> result = backtracking_search(
...     lambda x: float(x @ x), [1.0], [-1.0], np.inf, directional_derivative=-2.0)
>>> result.step_size, result.converged
(1.0, True)
>>> result = golden_section_search(lambda x: float((x[0] - 0.3) ** 2), [0.0], [1.0], 1.0)
>>> round(result.step_size, 6), result.converged
(0.3, True)
>>> from designoptpy.point import strong_wolfe_search
>>> result = strong_wolfe_search(
...     lambda x: float(x @ x), [1.0], [-1.0], np.inf, trial_gradient=lambda x: 2*x)
>>> result.step_size, result.acceptance_condition
(1.0, 'strong-wolfe')
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import copysign, inf, nextafter
from sys import float_info
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import finite_difference_gradient
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.problem import Bounds, _as_real_scalar, _normalize_real_fields
from designoptpy.point.results import LineSearchIteration, LineSearchResult, ObjectiveEvaluation


@dataclass(frozen=True, slots=True)
class GoldenSectionOptions:
    """Options of :func:`golden_section_search`.

    Attributes
    ----------
    max_iterations : int, default=20
        Largest number of iterations of the bracketing phase, and separately of the sectioning
        phase, at least 1. It does not cap the objective calls: the setup probes and the final
        evaluation of the selected step also call the objective.
    sectioning_relative_tolerance : float, default=1e-1
        Sectioning stops when the interval width is at most this fraction of its width at the
        start of sectioning, in ``(0, 1]``. 1 stops sectioning at once.
    initial_step : float, default=1.0
        Finite positive first trial step. Bracketing starts here when
        ``initial_step <= maximum_step``.
    initial_step_relative_factor : float, default=1e-2
        Fraction of ``maximum_step`` used as the first trial when ``initial_step`` exceeds a finite
        ``maximum_step``, in ``(0, 1]``.
    bracketing_update_factor : float, default=2.0
        Finite factor, greater than 1, by which bracketing expands or shortens the trial step.
    reuse_bracket_point : bool, default=False
        False starts sectioning with two new interior samples at the golden fractions of the
        interval. True keeps the interior middle sample of the bracket as one of them and evaluates
        one new sample at the golden fraction of the larger subinterval, so a search makes one
        objective call fewer. The middle can sit anywhere in the bracket, so every later reduction
        also places its new sample beside the kept one. This rule keeps the minimizer of a
        unimodal line inside the interval for any spacing, and the spacing tends to the golden one.
        A middle that is not interior keeps the default sectioning. Tradeoff: the sampled steps
        change, so the selected step, the iterates, and the counts of every golden-section solver
        change; the interval reductions are not exactly 0.618 until the spacing is golden.
    retain_history : bool, default=True
        True keeps every evaluation record in ``LineSearchResult.iterations``. False keeps none;
        the steps, the decision, and the other result fields do not change. A solver that receives
        these options, such as through ``LocalOptions.line_search`` or
        ``SqpOptions.line_search_options``, keeps the same steps, statuses, and counts. Then
        ``plot_line_search`` shows only the selected step, and ``plot_point_line_search_progress``
        raises ValueError for such an iteration.

    Raises
    ------
    TypeError
        ``max_iterations`` is not an integer, or a switch is not a bool.
    ValueError
        A value is outside its domain.
    """

    max_iterations: int = 20
    sectioning_relative_tolerance: float = 1e-1
    initial_step: float = 1.0
    initial_step_relative_factor: float = 1e-2
    bracketing_update_factor: float = 2.0
    reuse_bracket_point: bool = False
    retain_history: bool = True

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, (int, np.integer)
        ):
            raise TypeError("max_iterations must be an integer.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if (
            self.sectioning_relative_tolerance <= 0.0
            or self.sectioning_relative_tolerance > 1.0
            or not np.isfinite(self.sectioning_relative_tolerance)
        ):
            raise ValueError("sectioning_relative_tolerance must lie in (0, 1].")
        if self.initial_step <= 0.0 or not np.isfinite(self.initial_step):
            raise ValueError("initial_step must be finite and positive.")
        if (
            self.initial_step_relative_factor <= 0.0
            or self.initial_step_relative_factor > 1.0
            or not np.isfinite(self.initial_step_relative_factor)
        ):
            raise ValueError("initial_step_relative_factor must lie in (0, 1].")
        if self.bracketing_update_factor <= 1.0 or not np.isfinite(self.bracketing_update_factor):
            raise ValueError("bracketing_update_factor must be finite and greater than one.")
        if not isinstance(self.reuse_bracket_point, bool):
            raise TypeError("reuse_bracket_point must be a boolean.")
        if not isinstance(self.retain_history, bool):
            raise TypeError("retain_history must be a boolean.")


@dataclass(frozen=True, slots=True)
class BacktrackingOptions:
    """Options of :func:`backtracking_search`.

    Attributes
    ----------
    sufficient_decrease_fraction : float, default=0.3
        Armijo constant c, in (0, 1): the smallest fraction of the predicted linear decrease that
        an accepted step must achieve.
    step_contraction_factor : float, default=0.707
        Factor in (0, 1) that multiplies the step after each rejected trial.
    max_iterations : int, default=30
        Largest number of trials, at least 1.
    initial_step : float, default=1.0
        Finite positive first trial step. The first trial is ``min(initial_step, maximum_step)``.
        Backtracking can only shorten its first trial, so a unit step keeps the Newton step
        available.
    retain_history : bool, default=True
        True keeps every trial record in ``LineSearchResult.iterations``. False keeps none; the
        steps, the decision, and the other result fields do not change. A solver that receives
        these options through ``SqpOptions.line_search_options`` keeps the same steps, statuses, and
        counts. Gauss-Newton and limited-memory BFGS build their own options, so their records
        keep full traces.

    Raises
    ------
    TypeError
        ``max_iterations`` is not an integer, or ``retain_history`` is not a bool.
    ValueError
        A value is outside its domain.
    """

    sufficient_decrease_fraction: float = 0.3
    step_contraction_factor: float = 0.707
    max_iterations: int = 30
    initial_step: float = 1.0
    retain_history: bool = True

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not 0.0 < self.sufficient_decrease_fraction < 1.0:
            raise ValueError("sufficient_decrease_fraction must be strictly between zero and one.")
        if not 0.0 < self.step_contraction_factor < 1.0:
            raise ValueError("step_contraction_factor must be strictly between zero and one.")
        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, (int, np.integer)
        ):
            raise TypeError("max_iterations must be an integer.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if self.initial_step <= 0.0 or not np.isfinite(self.initial_step):
            raise ValueError("initial_step must be finite and positive.")
        if not isinstance(self.retain_history, bool):
            raise TypeError("retain_history must be a boolean.")


class _SearchObjective:
    """Count the objective calls of one search and keep the record of its latest evaluation.

    A search calls this wrapper in place of its objective, and the count gives
    ``LineSearchResult.n_evaluations``. With an :class:`ObjectiveEvaluator`, the wrapper evaluates
    each design with :meth:`ObjectiveEvaluator.evaluate_deferred` and keeps only the record builder
    of the latest call. A record builder is a function that builds the record of one row on request.
    All searches evaluate their accepted trial last, so the kept builder gives the record of the
    accepted design, and the records of the rejected trials are never built.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Scalar callback of one design vector, or a problem evaluator.
    """

    __slots__ = ("_evaluator", "_function", "_latest", "calls")

    def __init__(self, objective: Callable[[FloatArray], float] | ObjectiveEvaluator) -> None:
        """Wrap one search objective with a zero call count."""
        self._evaluator = objective if isinstance(objective, ObjectiveEvaluator) else None
        self._function = None if isinstance(objective, ObjectiveEvaluator) else objective
        self._latest: tuple[FloatArray, Callable[[int], ObjectiveEvaluation]] | None = None
        self.calls = 0

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one design and count the call.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        float
            The callback value, unchanged, or the evaluator merit at ``point``. The search validates
            it.
        """
        self.calls += 1
        if self._function is not None:
            return self._function(point)
        assert self._evaluator is not None
        design = np.array(point, dtype=np.float64, copy=True).reshape(-1)
        values, record = self._evaluator.evaluate_deferred(design)
        self._latest = (design, record)
        return float(values[0])

    def evaluation_at(self, point: FloatArray) -> ObjectiveEvaluation | None:
        """Return the record of the latest evaluation when it was made at exactly ``point``.

        Parameters
        ----------
        point : FloatArray
            Accepted design vector.

        Returns
        -------
        ObjectiveEvaluation | None
            Decomposition record of ``point``. None without an evaluator, or when the latest
            evaluation was at another design.
        """
        if self._latest is None or not np.array_equal(self._latest[0], point):
            return None
        return self._latest[1](0)


def golden_section_search(
    objective: Callable[[FloatArray], float] | ObjectiveEvaluator,
    starting_point: ArrayLike,
    direction: object,
    maximum_step: float,
    *,
    options: GoldenSectionOptions | None = None,
    starting_value: float | None = None,
    bounds: Bounds | None = None,
) -> LineSearchResult:
    """Minimize a scalar objective along a bounded line by golden-section search.

    The module docstring explains the method and its assumption. The first trial is
    ``initial_step``, or ``initial_step_relative_factor * maximum_step`` when ``initial_step``
    exceeds a finite ``maximum_step``. Bracketing expands or shortens the trial until it finds a
    sampled bracket (a middle value no higher than its endpoint values) or reaches
    ``maximum_step``. In the second case the interval can hold an endpoint minimum. Sectioning
    then shrinks the interval, also when bracketing used all its iterations. A guarded quadratic
    interpolation selects the step, and the search evaluates it. A fit on a flat or
    rounding-dominated line can propose a step with a higher value than the start; the final
    decrease test then rejects it, so a caller never moves uphill.

    The trace labels the three phases. Its first record is the start (step zero) and its last
    record is the selected step, also when the search rejects it.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Callback that maps one design vector, shape (n_variables,), to one scalar, or an
        :class:`ObjectiveEvaluator` of a problem. With an evaluator the search minimizes its merit,
        and an accepted search returns the decomposition record of the accepted design. Each
        evaluator call runs the full decomposition, penalty and barrier terms included, with the
        callback rows of ``ObjectiveEvaluator.scalar``.
    starting_point : ArrayLike
        Finite start design x.
    direction : object
        Finite search direction d, with the size of the start.
    maximum_step : float
        Largest admissible step, at least 0. ``inf`` describes a ray; the search then expands from
        ``initial_step``.
    options : GoldenSectionOptions | None
        None uses ``GoldenSectionOptions()``.
    starting_value : float | None
        ``objective(starting_point)`` when the caller already has it, for example the current
        value of a solver. This saves one objective call. It must equal that value; another value
        can change the bracket and the acceptance. None evaluates the objective at the start.
    bounds : Bounds | None
        Optional callback domain that contains ``starting_point``. The search limits
        ``maximum_step`` by ``bounds.maximum_step`` and clips each trial design to the box; each
        record keeps the evaluated, clipped design. None leaves the trials unclipped.

    Returns
    -------
    LineSearchResult
        Selected step and the ordered records. A zero-length line (``maximum_step`` zero after
        the bound reduction, or a zero direction) returns step zero with ``converged=False`` and
        one ``"zero_length"`` start record. The search then evaluates the start only when
        ``starting_value`` is None, because further evaluations at the start add no evidence and
        spend budget rows.

    Raises
    ------
    TypeError
        ``maximum_step`` is a bool.
    ValueError
        The start, direction, maximum step, or bounds are invalid. All checks run before any
        objective call.
    """

    options = GoldenSectionOptions() if options is None else options
    search_objective = _SearchObjective(objective)
    start = as_float_array(starting_point, name="starting_point").reshape(-1)
    search_direction = as_float_array(direction, name="direction").reshape(-1)
    if start.size != search_direction.size:
        raise ValueError("starting_point and direction must have the same size.")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(search_direction)):
        raise ValueError("starting_point and direction must contain only finite values.")
    if isinstance(maximum_step, (bool, np.bool_)):
        raise TypeError("maximum_step must be a real scalar.")
    maximum = _as_real_scalar(maximum_step, name="maximum_step")
    if maximum < 0.0 or np.isnan(maximum):
        raise ValueError("maximum_step must be nonnegative.")
    if bounds is not None:
        if bounds.dimension != start.size or not bool(bounds.contains(start)[0]):
            raise ValueError("bounds must match the dimension of starting_point and contain it.")
        # The box limits the line, so no trial leaves the callback domain.
        maximum = min(maximum, float(bounds.maximum_step(start, search_direction)[0]))
    if starting_value is not None:
        starting_value = _as_real_scalar(starting_value, name="starting_value")

    def trial_point(step: float) -> FloatArray:
        """Return the design at ``step``, clipped to the bounds when they are supplied.

        Parameters
        ----------
        step : float
            Nonnegative step inside the current search interval.

        Returns
        -------
        FloatArray
            Design ``start + step * search_direction``, shape (n_variables,).
        """
        trial = start + step * search_direction
        return trial if bounds is None else bounds.clip(trial)[0]

    def evaluate(step: float) -> tuple[FloatArray, float]:
        """Evaluate the design at ``step`` once and keep a copy of the design for its record.

        The copy is taken before the callback, so an objective that changes its argument cannot
        change the recorded design.

        Parameters
        ----------
        step : float
            Nonnegative step.

        Returns
        -------
        tuple[FloatArray, float]
            The evaluated design, shape (n_variables,), and its objective value.
        """
        design = trial_point(step)
        recorded = design.copy()
        return recorded, _as_real_scalar(search_objective(design), name="objective")

    if maximum == 0.0 or not np.any(search_direction):
        value = (
            _as_real_scalar(search_objective(start), name="objective")
            if starting_value is None
            else starting_value
        )
        record = LineSearchIteration(
            iteration=0,
            search_type="zero_length",
            step_size=0.0,
            point=start.copy(),
            objective=value,
            working_interval=(0.0, 0.0),
        )
        # No positive step exists, so the search selects the start itself and rejects it.
        # The start record is then the last rejected trial, at step zero.
        return LineSearchResult(
            step_size=0.0,
            iterations=(record,) if options.retain_history else (),
            converged=False,
            last_rejected_trial=record,
            n_evaluations=search_objective.calls,
        )

    sectioning_ratio = 2.0 - (1.0 + np.sqrt(5.0)) / 2.0
    left = 0.0
    # Start at the natural unit step when it fits; otherwise at a fraction of the line length.
    right = (
        options.initial_step
        if options.initial_step <= maximum
        else options.initial_step_relative_factor * maximum
    )
    f_left = (
        _as_real_scalar(search_objective(start), name="objective")
        if starting_value is None
        else starting_value
    )
    start_value = f_left
    right_point, f_right = evaluate(right)
    records = [
        _line_search_record(0, "bracketing", left, trial_point(left), f_left, left, right),
        _line_search_record(0, "bracketing", right, right_point, f_right, left, right),
    ]

    initial_step_too_large = f_left <= f_right
    if initial_step_too_large:
        middle = right
        f_middle = f_right
    else:
        middle = left
        f_middle = f_left

    # Bracketing ends at a sampled bracket, at the admissible endpoint, or at the iteration cap.
    for iteration in range(1, options.max_iterations + 1):
        if initial_step_too_large:
            right = middle
            f_right = f_middle
            evaluated_step = middle / options.bracketing_update_factor
            evaluated_point, evaluated_value = evaluate(evaluated_step)
            middle = evaluated_step
            f_middle = evaluated_value
        else:
            # A decrease at the maximum step already closes the interval [0, maximum_step].
            if right >= maximum:
                break
            left = middle
            f_left = f_middle
            middle = right
            f_middle = f_right
            evaluated_step = min(
                options.bracketing_update_factor * right,
                maximum,
            )
            evaluated_point, evaluated_value = evaluate(evaluated_step)
            right = evaluated_step
            f_right = evaluated_value
        records.append(
            _line_search_record(
                iteration,
                "bracketing",
                evaluated_step,
                evaluated_point,
                evaluated_value,
                left,
                right,
            )
        )
        if f_left >= f_middle and f_middle <= f_right:
            break
        if not initial_step_too_large and right >= maximum:
            break

    def golden_step_beside(kept: float) -> float:
        """Return the step at the golden fraction of the larger subinterval beside ``kept``.

        The kept sample splits ``[left, right]`` into two subintervals. The new step lies in the
        larger one, ``sectioning_ratio`` of its width away from ``kept``. For a kept sample at a
        golden position, this is the other golden position of the interval. For any other position
        the two samples are still two ordered interior steps, and their spacing tends to the golden
        one in later reductions.

        Parameters
        ----------
        kept : float
            Interior step whose value is known, ``left < kept < right``.

        Returns
        -------
        float
            New interior step.
        """
        if kept - left >= right - kept:
            return float(kept - sectioning_ratio * (kept - left))
        return float(kept + sectioning_ratio * (right - kept))

    # With the option, sectioning keeps the interior bracket sample. Its position is arbitrary,
    # so every reduction places the new sample beside the kept one, as the golden-section
    # routine of Numerical Recipes (Press et al.) does, instead of at the fixed golden positions
    # of the interval. The fixed positions assume a golden pair; with another pair the new
    # sample can land on the wrong side of the kept one and discard the minimizer. A middle
    # that is not interior keeps the default sectioning.
    reuse_middle = options.reuse_bracket_point and left < middle < right
    if reuse_middle:
        new_step = golden_step_beside(middle)
        new_point, f_new = evaluate(new_step)
        if new_step < middle:
            intermediary_left, f_intermediary_left = new_step, f_new
            intermediary_right, f_intermediary_right = middle, f_middle
        else:
            intermediary_left, f_intermediary_left = middle, f_middle
            intermediary_right, f_intermediary_right = new_step, f_new
        records.append(
            _line_search_record(0, "sectioning", new_step, new_point, f_new, left, right)
        )
    else:
        intermediary_left = left + sectioning_ratio * (right - left)
        intermediary_right = right - sectioning_ratio * (right - left)
        left_point, f_intermediary_left = evaluate(intermediary_left)
        right_point, f_intermediary_right = evaluate(intermediary_right)
        records.extend(
            (
                _line_search_record(
                    0,
                    "sectioning",
                    intermediary_left,
                    left_point,
                    f_intermediary_left,
                    left,
                    right,
                ),
                _line_search_record(
                    0,
                    "sectioning",
                    intermediary_right,
                    right_point,
                    f_intermediary_right,
                    left,
                    right,
                ),
            )
        )

    initial_width = right - left
    sectioning_tolerance = options.sectioning_relative_tolerance * initial_width

    for iteration in range(1, options.max_iterations + 1):
        if right - left <= sectioning_tolerance:
            break
        if reuse_middle:
            # Discard the side beyond the higher sample. The lower sample stays interior and the
            # new sample goes beside it, so the minimizer of a unimodal line stays bracketed.
            if f_intermediary_left <= f_intermediary_right:
                right, f_right = intermediary_right, f_intermediary_right
                kept, f_kept = intermediary_left, f_intermediary_left
            else:
                left, f_left = intermediary_left, f_intermediary_left
                kept, f_kept = intermediary_right, f_intermediary_right
            evaluated_step = golden_step_beside(kept)
            evaluated_point, evaluated_value = evaluate(evaluated_step)
            if evaluated_step < kept:
                intermediary_left, f_intermediary_left = evaluated_step, evaluated_value
                intermediary_right, f_intermediary_right = kept, f_kept
            else:
                intermediary_left, f_intermediary_left = kept, f_kept
                intermediary_right, f_intermediary_right = evaluated_step, evaluated_value
        elif f_intermediary_left <= f_intermediary_right:
            right = intermediary_right
            f_right = f_intermediary_right
            intermediary_right = intermediary_left
            f_intermediary_right = f_intermediary_left
            evaluated_step = left + sectioning_ratio * (right - left)
            evaluated_point, evaluated_value = evaluate(evaluated_step)
            intermediary_left = evaluated_step
            f_intermediary_left = evaluated_value
        else:
            left = intermediary_left
            f_left = f_intermediary_left
            intermediary_left = intermediary_right
            f_intermediary_left = f_intermediary_right
            evaluated_step = right - sectioning_ratio * (right - left)
            evaluated_point, evaluated_value = evaluate(evaluated_step)
            intermediary_right = evaluated_step
            f_intermediary_right = evaluated_value
        records.append(
            _line_search_record(
                iteration,
                "sectioning",
                evaluated_step,
                evaluated_point,
                evaluated_value,
                left,
                right,
            )
        )

    if f_intermediary_left <= f_intermediary_right:
        right = intermediary_right
        f_right = f_intermediary_right
        middle = intermediary_left
        f_middle = f_intermediary_left
    else:
        left = intermediary_left
        f_left = f_intermediary_left
        middle = intermediary_right
        f_middle = f_intermediary_right

    candidates = np.asarray([left, middle, right], dtype=np.float64)
    candidate_values = np.asarray([f_left, f_middle, f_right], dtype=np.float64)
    step = float(np.clip(_quadratic_interpolation_step(candidates, candidate_values), left, right))
    # Evaluate the selected step. Its record lets a solver reuse this evaluation.
    final_point, final_value = evaluate(step)
    records.append(
        _line_search_record(
            0,
            "quadratic_interpolation",
            step,
            final_point,
            final_value,
            left,
            right,
        )
    )
    # Accept only the returned step, and only when it lowers the objective below its start value.
    accepted = final_value < start_value
    selected = records[-1]
    return LineSearchResult(
        step_size=step if accepted else 0.0,
        iterations=tuple(records) if options.retain_history else (),
        converged=accepted,
        accepted_trial=selected if accepted else None,
        last_rejected_trial=None if accepted else selected,
        # The selected step was evaluated last, so the kept record belongs to it.
        accepted_evaluation=search_objective.evaluation_at(final_point) if accepted else None,
        n_evaluations=search_objective.calls,
    )


@dataclass(frozen=True, slots=True, eq=False)
class BrentOptions(ImmutableArrayRecord):
    """Options for :func:`brent_search`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=100
        Maximum interval reductions, at least one. Endpoint and selection calls are extra.
    step_tolerance : float, default=1e-10
        Positive finite absolute step tolerance. Brent adds the square root of machine
        precision times the magnitude of the current best step. Refinement ends when
        each endpoint lies within twice this combined tolerance of the best step.
        Tradeoff: a larger tolerance saves calls but can miss a small decrease.
    retain_history : bool, default=True
        Keep the trial sequence. False saves memory without changing the search.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    max_iterations: int = 100
    step_tolerance: float = 1e-10
    retain_history: bool = True

    def __post_init__(self) -> None:
        """Validate the controls before evaluating the line."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        if not np.isfinite(self.step_tolerance) or self.step_tolerance <= 0.0:
            raise ValueError("step_tolerance must be finite and positive.")
        if not isinstance(self.retain_history, bool):
            raise TypeError("retain_history must be a bool.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class BrentSearchResult(LineSearchResult):
    """A bounded line search with separate step and interval tests.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    interval_converged : bool
        True when the interval meets the step tolerance, including a zero-length line.
        The inherited ``converged`` flag reports strict decrease independently.
    final_interval : tuple[float, float]
        Last lower and upper step limits after refinement.
    """

    interval_converged: bool
    final_interval: tuple[float, float]


def brent_search(
    objective: Callable[[FloatArray], float] | ObjectiveEvaluator,
    starting_point: ArrayLike,
    direction: ArrayLike,
    maximum_step: float,
    *,
    minimum_step: float = 0.0,
    options: BrentOptions | None = None,
    starting_value: float | None = None,
    directional_derivative: float | None = None,
    trial_gradient: Callable[[FloatArray], FloatArray] | None = None,
    bounds: Bounds | None = None,
) -> BrentSearchResult:
    """Minimize a scalar objective on a bounded line with Brent's method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The search samples both endpoints and the start. If refinement selects an earlier
    improving sample, a final evaluation confirms the decrease and supplies its witness.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Maps a design vector of shape (n_variables,) to a finite scalar or positive infinity.
        A problem evaluator supplies the merit and the accepted evaluation record.
    starting_point, direction : ArrayLike
        Finite vectors of equal size defining ``starting_point + step * direction``.
    maximum_step, minimum_step : float
        Nonnegative upper limit and nonpositive lower limit. Infinite limits require bounds
        that reduce the interval to a finite width. The default lower limit is zero.
    options : BrentOptions | None
        None uses ``BrentOptions()``.
    starting_value : float | None
        Known objective at step zero. None evaluates the start.
    directional_derivative : float | None
        Starting slope from the line-search callback protocol. Not used by Brent's method.
    trial_gradient : Callable[[FloatArray], FloatArray] | None
        Gradient of one trial design from the same protocol. Not used by Brent's method.
    bounds : Bounds | None
        Optional box containing the start. It restricts both limits and clips roundoff.

    Returns
    -------
    BrentSearchResult
        Step, acceptance evidence and final interval. A rejection keeps the start.

    Raises
    ------
    TypeError, ValueError
        Invalid controls, line, box, objective value or nonfinite trial design.

    Examples
    --------
    >>> result = brent_search(lambda x: float((x[0] + 1)**2), [0], [1], 2, minimum_step=-2)
    >>> round(result.step_size, 6), result.interval_converged
    (-1.0, True)
    """
    options = BrentOptions() if options is None else options
    if not isinstance(options, BrentOptions):
        raise TypeError("options must be BrentOptions.")
    start = as_float_array(starting_point, name="starting_point").reshape(-1).copy()
    vector = as_float_array(direction, name="direction").reshape(-1)
    if start.size != vector.size or not np.isfinite(start).all() or not np.isfinite(vector).all():
        raise ValueError("starting_point and direction must be finite and have the same size.")
    if isinstance(minimum_step, (bool, np.bool_)) or isinstance(maximum_step, (bool, np.bool_)):
        raise TypeError("minimum_step and maximum_step must be real scalars.")
    left = _as_real_scalar(minimum_step, name="minimum_step")
    right = _as_real_scalar(maximum_step, name="maximum_step")
    if not left <= 0.0 <= right:
        raise ValueError("minimum_step <= 0 <= maximum_step is required.")
    if bounds is not None:
        if bounds.dimension != start.size or not bounds.contains(start)[0]:
            raise ValueError("bounds must match and contain starting_point.")
        with np.errstate(over="ignore"):
            left = max(left, -float(bounds.maximum_step(start, -vector)[0]))
            right = min(right, float(bounds.maximum_step(start, vector)[0]))
    if not vector.any():
        left = right = 0.0
    if not np.isfinite(right - left):
        raise ValueError("minimum_step and maximum_step must give a finite interval width.")

    search = _SearchObjective(objective)
    records: list[LineSearchIteration] = []

    def sample(step: float, phase: str) -> tuple[LineSearchIteration, float]:
        """Keep the exact trial design and count only new observations."""
        with np.errstate(over="ignore"):
            point = start + step * vector
        if bounds is not None:
            point = bounds.clip(point)[0]
        if not np.isfinite(point).all():
            raise ValueError("A trial design is not finite.")
        if step == 0.0 and starting_value is not None:
            value = _as_real_scalar(starting_value, name="starting_value")
        else:
            value = _as_real_scalar(search(point.copy()), name="objective")
        if np.isnan(value) or value == -inf:
            raise ValueError("The objective must be finite or positive infinity.")
        record = _line_search_record(search.calls, phase, step, point, value, left, right)
        if options.retain_history:
            records.append(record)
        return record, value

    last, initial = sample(0.0, "zero_length" if left == right else "start")
    # x is the best step. w and v supply two more points for the interpolating parabola.
    x = w = v = 0.0
    fx = fw = fv = initial
    for endpoint in (left, right):
        if endpoint == 0.0:
            continue
        last, value = sample(endpoint, "endpoint")
        if value < fx:
            v, fv, w, fw, x, fx = w, fw, x, fx, endpoint, value
        elif w == x or value < fw:
            v, fv, w, fw = w, fw, endpoint, value
        else:
            v, fv = endpoint, value

    movement = previous = 0.0
    for iteration in range(options.max_iterations + 1):
        tolerance = options.step_tolerance + float_info.epsilon**0.5 * abs(x)
        finished = 0.5 * max(x - left, right - x) <= tolerance
        if finished or iteration == options.max_iterations:
            break

        midpoint = left + 0.5 * (right - left)
        side = right - x if x < midpoint else left - x
        phase = "golden_section"
        # Scale the fit so large finite values and step units do not overflow its products.
        scale = max(abs(fx), abs(fw), abs(fv))
        if abs(previous) > tolerance and 0.0 < scale < inf and x != w and x != v and w != v:
            width = max(abs(x - w), abs(x - v))
            a, b = (x - w) / width, (x - v) / width
            q = b * (fx / scale - fw / scale)
            r = a * (fx / scale - fv / scale)
            if q != r:
                offset = 0.5 * (a * r - b * q) / (q - r) * width
                if abs(offset) < abs(previous) / 2.0 and left < x + offset < right:
                    phase = "quadratic_interpolation"
                    previous, movement = movement, offset
                    if min(x + offset - left, right - (x + offset)) < 2.0 * tolerance:
                        movement = copysign(tolerance, side)
        if phase == "golden_section":
            previous = side
            movement = (3.0 - 5.0**0.5) / 2.0 * side
        # A tiny move would sample the same point again and leave the interval unchanged.
        step = x + copysign(max(abs(movement), tolerance), movement)
        last, value = sample(step, phase)
        if value < fx:
            if step < x:
                right = x
            else:
                left = x
            v, fv, w, fw, x, fx = w, fw, x, fx, step, value
        else:
            if step < x:
                left = step
            else:
                right = step
            if value <= fw or w == x:
                v, fv, w, fw = w, fw, step, value
            elif value <= fv or v in (x, w):
                v, fv = step, value

    if fx < initial and last.step_size != x:
        last, fx = sample(x, "selection")
    accept = fx < initial
    return BrentSearchResult(
        step_size=x if accept else 0.0,
        converged=accept,
        interval_converged=finished,
        final_interval=(left, right),
        iterations=tuple(records),
        accepted_trial=last if accept else None,
        accepted_evaluation=search.evaluation_at(last.point) if accept else None,
        last_rejected_trial=None if accept else last,
        n_evaluations=search.calls,
    )


def _line_search_record(
    iteration: int,
    search_type: str,
    step: float,
    point: FloatArray,
    objective: float | None,
    left: float,
    right: float,
) -> LineSearchIteration:
    """Build one line-search trace record.

    The record keeps its own read-only copy of the design, so later changes cannot alter the
    search evidence.

    Parameters
    ----------
    iteration : int
        Nonnegative trial identifier within the search phase.
    search_type : str
        Label of the search phase.
    step : float
        Step of this trial.
    point : FloatArray
        Evaluated design, shape (n_variables,), clipped to the bounds when the search has them.
    objective : float | None
        Evaluated merit, possibly a positive-infinity barrier rejection, or None when unavailable.
    left, right : float
        Endpoints of the working step interval of this trial.

    Returns
    -------
    LineSearchIteration
        The trace record.
    """

    return LineSearchIteration(
        iteration=iteration,
        search_type=search_type,
        step_size=float(step),
        point=point,
        objective=objective,
        working_interval=(float(left), float(right)),
    )


def _quadratic_interpolation_step(
    steps: FloatArray,
    objectives: FloatArray,
) -> float:
    """Return the vertex of the parabola through three samples, with safeguards.

    The function returns the sampled step with the lowest value when the steps coincide, a value is
    not finite, the fit matrix is ill-conditioned (1-norm condition number at least 1e12), the
    fitted curvature is not resolved as positive, or the vertex overflows. The caller clips the
    returned step to its search interval.

    The fit uses the centered coordinate ``c = (t - origin) / width``, which lies in ``[-1, 1]`` at
    every bracket position. The fit conditioning therefore does not depend on where the bracket lies
    on the line or on the units of the step. A raw ``[1, t, t**2]`` fit at ``t`` near ``1e7`` is
    singular to working precision, while the centered fit still interpolates. The curvature test
    compares the scaled coefficients, so it measures curvature against the objective magnitude.

    Parameters
    ----------
    steps : FloatArray
        Three steps, shape (3,). The middle entry is the fit origin.
    objectives : FloatArray
        Objective values at ``steps``, shape (3,).

    Returns
    -------
    float
        Vertex of the fitted parabola, which can lie outside the sampled interval, or the sampled
        step with the lowest value.
    """

    best_sample = float(steps[int(np.argmin(objectives))])
    origin = float(steps[1])
    width = float(np.max(np.abs(steps - origin)))
    if width == 0.0 or not np.all(np.isfinite(objectives)):
        return best_sample
    coordinates = (steps - origin) / width
    matrix = np.column_stack((np.ones(3), coordinates, coordinates**2))
    if np.linalg.cond(matrix, 1) >= 1e12:
        return best_sample
    coefficients = np.linalg.solve(matrix, objectives)
    quadratic = float(coefficients[2])
    scale = float(np.max(np.abs(coefficients)))
    coefficient_tolerance = 10.0 * abs(float(np.spacing(scale)))
    if not np.isfinite(quadratic) or quadratic <= 0.0 or abs(quadratic) <= coefficient_tolerance:
        return best_sample
    # Map the vertex -b / (2a) of the scaled parabola back to the line multiplier.
    with np.errstate(over="ignore", invalid="ignore"):
        step = float(origin + width * (-coefficients[1] / (2.0 * quadratic)))
    # An overflowed vertex keeps the best sample, like the other safeguards.
    return step if np.isfinite(step) else best_sample


def backtracking_search(
    objective: Callable[[FloatArray], float] | ObjectiveEvaluator,
    starting_point: ArrayLike,
    direction: object,
    maximum_step: float,
    *,
    directional_derivative: float | None = None,
    trial_gradient: Callable[[FloatArray], FloatArray] | None = None,
    starting_value: float | None = None,
    bounds: Bounds | None = None,
    options: BacktrackingOptions | None = None,
) -> LineSearchResult:
    """Find a step with Armijo sufficient decrease by backtracking.

    The first trial is ``min(initial_step, maximum_step)``, and each rejected trial multiplies the
    step by ``step_contraction_factor``. A trial t is accepted when
    ``f(x + t * d) <= f(x) + c * t * g_d``, where c is ``sufficient_decrease_fraction`` and ``g_d``
    is the directional derivative ``gradient @ d`` at the start. The linear model predicts the
    decrease ``-t * g_d``. Without ``directional_derivative``, the search estimates the gradient by
    finite differences; the probes stay inside ``bounds`` and are not trace records.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Callback that maps one design vector, shape (n_variables,), to one scalar, or an
        :class:`ObjectiveEvaluator` of a problem, as for :func:`golden_section_search`. Each
        evaluator call, finite-difference probes included, runs the full decomposition.
    starting_point : ArrayLike
        Finite start design x, inside ``bounds`` when they are supplied.
    direction : object
        Finite search direction d, with the size of the start.
    maximum_step : float
        Largest admissible step, at least 0. ``inf`` describes a ray.
    directional_derivative : float | None
        Finite ``gradient @ direction`` at ``starting_point`` when the caller already has it. None
        estimates the gradient by finite differences, reusing the start value.
    trial_gradient : Callable[[FloatArray], FloatArray] | None
        Not used by this policy. The smooth line-search protocol supplies it.
    starting_value : float | None
        ``objective(starting_point)`` when the caller already has it. It must equal that value.
        None evaluates the objective at the start.
    bounds : Bounds | None
        Optional callback domain. The search limits ``maximum_step`` by ``bounds.maximum_step``,
        clips each trial design to the box, and keeps the finite-difference probes inside it. None
        leaves the trials and probes unrestricted.
    options : BacktrackingOptions | None
        None uses ``BacktrackingOptions()``.

    Returns
    -------
    LineSearchResult
        Accepted step and every trial in order. A non-descent direction
        (``directional_derivative >= 0``) or a zero admissible step returns step zero with
        ``converged=False`` and no rejected trial.

    Raises
    ------
    TypeError
        ``maximum_step`` or ``directional_derivative`` is a bool.
    ValueError
        The start, direction, maximum step, bounds, or directional derivative are invalid. All
        checks run before any objective call.
    """

    options = BacktrackingOptions() if options is None else options
    start = as_float_array(starting_point, name="starting_point").reshape(-1)
    search_direction = as_float_array(direction, name="direction").reshape(-1)
    if isinstance(maximum_step, (bool, np.bool_)):
        raise TypeError("maximum_step must be a real scalar.")
    if isinstance(directional_derivative, (bool, np.bool_)):
        raise TypeError("directional_derivative must be a real scalar.")
    maximum_step = _as_real_scalar(maximum_step, name="maximum_step")
    if (
        start.shape != search_direction.shape
        or not np.all(np.isfinite(start))
        or not np.all(np.isfinite(search_direction))
    ):
        raise ValueError("starting_point and direction must have equal finite dimensions.")
    if maximum_step < 0.0 or np.isnan(maximum_step):
        raise ValueError("maximum_step must be nonnegative.")
    if bounds is not None:
        if bounds.dimension != start.size or not bool(bounds.contains(start)[0]):
            raise ValueError("bounds must match the dimension of starting_point and contain it.")
        # The box limits the line, so no trial leaves the callback domain.
        maximum_step = min(maximum_step, float(bounds.maximum_step(start, search_direction)[0]))
    if directional_derivative is not None:
        directional_derivative = _as_real_scalar(
            directional_derivative, name="directional_derivative"
        )
        if not np.isfinite(directional_derivative):
            raise ValueError("directional_derivative must be finite.")
    search_objective = _SearchObjective(objective)
    initial = (
        _as_real_scalar(search_objective(start), name="objective")
        if starting_value is None
        else _as_real_scalar(starting_value, name="starting_value")
    )
    if directional_derivative is None:
        gradient = finite_difference_gradient(
            search_objective, start, bounds=bounds, value_at_point=initial
        )
        directional_derivative = float(gradient @ search_direction)
    initial_record = LineSearchIteration(
        iteration=0,
        search_type="backtracking",
        step_size=0.0,
        point=start.copy(),
        objective=initial,
        working_interval=(0.0, maximum_step),
    )
    if maximum_step == 0.0 or directional_derivative >= 0.0:
        # No trial was evaluated, so the search has no rejected trial.
        return LineSearchResult(
            step_size=0.0,
            iterations=(initial_record,) if options.retain_history else (),
            converged=False,
            n_evaluations=search_objective.calls,
        )
    records = [initial_record]
    # Start at the natural step, limited by the maximum step and the design bounds.
    step = min(options.initial_step, maximum_step)
    converged = False
    for iteration in range(1, options.max_iterations + 1):
        point = start + step * search_direction
        if bounds is not None:
            # Clipping removes a last-bit rounding of x + t * d past a bound.
            point = bounds.clip(point)[0]
        value = _as_real_scalar(search_objective(point), name="objective")
        records.append(
            LineSearchIteration(
                iteration=iteration,
                search_type="backtracking",
                step_size=step,
                point=point.copy(),
                objective=value,
                working_interval=(0.0, step),
            )
        )
        if value <= initial + options.sufficient_decrease_fraction * step * directional_derivative:
            converged = True
            break
        step *= options.step_contraction_factor
    # The loop evaluated at least one trial; the last one decided the search.
    last_trial = records[-1]
    return LineSearchResult(
        step_size=step if converged else 0.0,
        iterations=tuple(records) if options.retain_history else (),
        converged=converged,
        accepted_trial=last_trial if converged else None,
        last_rejected_trial=None if converged else last_trial,
        # The accepted trial was evaluated last, so the kept record belongs to it.
        accepted_evaluation=search_objective.evaluation_at(last_trial.point) if converged else None,
        n_evaluations=search_objective.calls,
    )


@dataclass(frozen=True, slots=True)
class StrongWolfeOptions:
    """Controls for :func:`strong_wolfe_search`.

    Attributes
    ----------
    sufficient_decrease_fraction : float, default=1e-4
        Armijo fraction c1 in (0, curvature_fraction).
    curvature_fraction : float, default=0.9
        Curvature fraction c2 in (c1, 1). The default suits quasi-Newton steps.
        Use 0.1 for a tighter slope limit with conjugate gradients.
    initial_step : float, default=1.0
        First step before clipping to the search interval. Finite and positive.
    max_iterations : int, default=40
        Maximum number of trials after the start, at least 1.
    retain_history : bool, default=True
        Keep the full trace. False keeps only the decision and its final trial.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or lies outside its domain.
    """

    sufficient_decrease_fraction: float = 1e-4
    curvature_fraction: float = 0.9
    initial_step: float = 1.0
    max_iterations: int = 40
    retain_history: bool = True

    def __post_init__(self) -> None:
        """Check the common Wolfe controls."""
        _validate_wolfe_options(self)


@dataclass(frozen=True, slots=True)
class ApproximateWolfeOptions:
    """Controls for :func:`approximate_wolfe_search`.

    Attributes
    ----------
    sufficient_decrease_fraction : float, default=1e-4
        Armijo fraction c1 in (0, 0.5) and below c2.
    curvature_fraction : float, default=0.9
        Curvature fraction c2 in (c1, 1).
    initial_step : float, default=1.0
        First step before clipping to the search interval. Finite and positive.
    max_iterations : int, default=40
        Maximum number of trials after the start, at least 1.
    retain_history : bool, default=True
        Keep the full trace. False keeps only the decision and its final trial.
    relative_value_tolerance : float, default=1e-6
        Finite nonnegative allowance for rounding. The approximate test permits an
        increase of at most this fraction of the absolute starting value.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or lies outside its domain.
    """

    sufficient_decrease_fraction: float = 1e-4
    curvature_fraction: float = 0.9
    initial_step: float = 1.0
    max_iterations: int = 40
    retain_history: bool = True
    relative_value_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Check the slope limits and the relative value allowance."""
        _validate_wolfe_options(self)
        if self.sufficient_decrease_fraction >= 0.5:
            raise ValueError("sufficient_decrease_fraction must be below 0.5.")
        if self.relative_value_tolerance < 0 or not np.isfinite(self.relative_value_tolerance):
            raise ValueError("relative_value_tolerance must be finite and nonnegative.")


def _validate_wolfe_options(options: StrongWolfeOptions | ApproximateWolfeOptions) -> None:
    """Check that the curvature condition can hold together with sufficient decrease."""
    _normalize_real_fields(options)
    validate_integer(options.max_iterations, "max_iterations", minimum=1)
    if not 0 < options.sufficient_decrease_fraction < options.curvature_fraction < 1:
        raise ValueError("Expected 0 < sufficient_decrease_fraction < curvature_fraction < 1.")
    if not np.isfinite(options.initial_step) or options.initial_step <= 0:
        raise ValueError("initial_step must be finite and positive.")
    if not isinstance(options.retain_history, bool):
        raise TypeError("retain_history must be a boolean.")


@dataclass(frozen=True, slots=True)
class _Sample:
    """Line value and slope at one step. A nonfinite value has no slope."""

    step: float
    value: float
    slope: float


def _wolfe_limit(factor: float, value: float, step: float = 1.0, *, lower: bool = False) -> float:
    """Multiply a Wolfe limit without losing a tiny slope before a large step."""
    product = factor * value
    limit = step * product
    if abs(product) > float_info.min and abs(limit) > float_info.min:
        return limit
    if factor == 0 or value == 0 or step == 0:
        return limit
    # A subnormal product can round up to the smallest normal float. Recover the
    # exact threshold from the inputs and round inward so a missed test cannot pass.
    exact = Fraction(factor) * Fraction(value) * Fraction(step)
    limit = float(exact)
    if lower and limit < exact:
        return nextafter(limit, inf)
    if not lower and limit > exact:
        return nextafter(limit, -inf)
    return limit


class _WolfeSearch:
    """Evaluate the line and keep the evidence for one Wolfe search."""

    def __init__(
        self,
        objective: Callable[[FloatArray], float] | ObjectiveEvaluator,
        starting_point: ArrayLike,
        direction: ArrayLike,
        maximum_step: float,
        trial_gradient: Callable[[FloatArray], FloatArray],
        directional_derivative: float | None,
        starting_value: float | None,
        bounds: Bounds | None,
        options: StrongWolfeOptions | ApproximateWolfeOptions,
    ) -> None:
        """Validate the line and evaluate missing start data."""
        self.options = options
        self.objective = _SearchObjective(objective)
        self.gradient = trial_gradient
        self.gradient_calls = 0
        self.x = as_float_array(starting_point, name="starting_point").reshape(-1).copy()
        self.d = as_float_array(direction, name="direction").reshape(-1).copy()
        if (
            self.x.size == 0
            or self.x.size != self.d.size
            or not np.all(np.isfinite(self.x))
            or not np.all(np.isfinite(self.d))
        ):
            raise ValueError(
                "starting_point and direction must have equal, finite, nonempty dimensions."
            )
        if not callable(trial_gradient):
            raise TypeError("trial_gradient must be callable.")
        if isinstance(maximum_step, (bool, np.bool_)):
            raise TypeError("maximum_step must be a real scalar.")
        self.maximum = _as_real_scalar(maximum_step, name="maximum_step")
        if np.isnan(self.maximum) or self.maximum < 0:
            raise ValueError("maximum_step must be nonnegative.")
        self.bounds = bounds
        self.bound_step = float("inf")
        if bounds is not None:
            if bounds.dimension != self.x.size or not bounds.contains(self.x)[0]:
                raise ValueError("bounds must match and contain starting_point.")
            self.bound_step = float(bounds.maximum_step(self.x, self.d)[0])
            self.maximum = min(self.maximum, self.bound_step)
        if directional_derivative is not None:
            if isinstance(directional_derivative, (bool, np.bool_)):
                raise TypeError("directional_derivative must be a real scalar.")
            directional_derivative = _as_real_scalar(
                directional_derivative, name="directional_derivative"
            )
            if not np.isfinite(directional_derivative):
                raise ValueError("directional_derivative must be finite.")
        initial = (
            _as_real_scalar(self.objective(self.x.copy()), name="objective")
            if starting_value is None
            else _as_real_scalar(starting_value, name="starting_value")
        )
        self._start_calls = self.objective.calls
        if not np.isfinite(initial):
            raise ValueError("A Wolfe search requires a finite starting_value.")
        slope = self._slope(self.x) if directional_derivative is None else directional_derivative
        self.start = _Sample(0.0, initial, slope)
        self.armijo_slope = options.sufficient_decrease_fraction * slope
        self.allowance = 0.0
        if isinstance(options, ApproximateWolfeOptions):
            self.allowance = _wolfe_limit(options.relative_value_tolerance, abs(initial))
            if not np.isfinite(self.allowance):
                raise ValueError("relative_value_tolerance gives a nonfinite value allowance.")
        self.condition: (
            Literal["strong-wolfe", "wolfe", "approximate-wolfe", "bound-endpoint"] | None
        ) = None
        self.last: LineSearchIteration | None = None
        self.records: list[LineSearchIteration] = []
        if options.retain_history:
            self.records.append(
                LineSearchIteration(
                    iteration=0,
                    search_type="start",
                    step_size=0.0,
                    point=self.x,
                    objective=initial,
                    directional_derivative=slope,
                    working_interval=(0.0, self.maximum),
                )
            )

    def _slope(self, point: FloatArray) -> float:
        """Validate the gradient before projecting it onto the search direction."""
        gradient = as_float_array(self.gradient(point.copy()), name="trial_gradient").reshape(-1)
        self.gradient_calls += 1
        if gradient.size != self.x.size or not np.all(np.isfinite(gradient)):
            raise ValueError("trial_gradient must return one finite value per variable.")
        with np.errstate(over="ignore", invalid="ignore"):
            slope = float(gradient @ self.d)
        if not np.isfinite(slope):
            raise ValueError("The directional derivative must be finite.")
        return slope

    def armijo_change(self, step: float) -> float:
        """Return the largest allowed objective change at this step."""
        return _wolfe_limit(self.options.sufficient_decrease_fraction, self.start.slope, step)

    def sufficient_decrease(self, step: float, value: float) -> bool:
        """Check Armijo without rounding the required decrease into the starting value."""
        if value >= self.start.value:
            return False
        change = value - self.start.value
        if np.isfinite(change):
            return change <= self.armijo_change(step)
        # Two finite values of opposite sign can overflow when subtracted.
        # Halving both sides keeps the change finite, so two infinities cannot tie.
        return value / 2 - self.start.value / 2 <= self.armijo_change(step / 2)

    def probe(self, step: float, left: float, right: float, phase: str) -> _Sample | None:
        """Return a rejected sample for refinement. Stop on acceptance or exhausted trials."""
        if (
            self.objective.calls >= self.options.max_iterations + self._start_calls
            or not 0 < step <= self.maximum
            or not np.isfinite(step)
        ):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            point = self.x + step * self.d
        if not np.all(np.isfinite(point)):
            return None
        if self.bounds is not None:
            point = self.bounds.clip(point)[0]
        if np.array_equal(self.x, point):
            return None
        value = _as_real_scalar(self.objective(point.copy()), name="objective")
        slope = self._slope(point) if np.isfinite(value) else None
        self.last = LineSearchIteration(
            iteration=self.objective.calls - self._start_calls,
            search_type=phase,
            step_size=step,
            point=point,
            objective=value,
            directional_derivative=slope,
            working_interval=(left, right),
        )
        if self.options.retain_history:
            self.records.append(self.last)
        if slope is None:
            return _Sample(step, float("inf"), float("nan"))

        decrease = self.sufficient_decrease(step, value)
        lower = _wolfe_limit(self.options.curvature_fraction, self.start.slope, lower=True)
        if isinstance(self.options, StrongWolfeOptions):
            if decrease and abs(slope) <= -lower:
                self.condition = "strong-wolfe"
        elif slope >= lower:
            if decrease:
                self.condition = "wolfe"
            elif value - self.start.value <= self.allowance and slope <= _wolfe_limit(
                2 * self.options.sufficient_decrease_fraction - 1, self.start.slope
            ):
                self.condition = "approximate-wolfe"
        if self.condition is None and step == self.bound_step and decrease:
            self.condition = "bound-endpoint"
        return _Sample(step, value, slope) if self.condition is None else None

    def result(self) -> LineSearchResult:
        """Keep the deciding trial and its evidence even without the full history."""
        accepted = self.last if self.condition is not None else None
        return LineSearchResult(
            step_size=accepted.step_size if accepted else 0.0,
            iterations=tuple(self.records),
            converged=accepted is not None,
            accepted_trial=accepted,
            accepted_evaluation=self.objective.evaluation_at(accepted.point) if accepted else None,
            last_rejected_trial=None if accepted else self.last,
            acceptance_condition=self.condition,
            n_evaluations=self.objective.calls,
            n_gradient_evaluations=self.gradient_calls,
            wolfe_options=self.options,
        )


def _secant(a: _Sample, b: _Sample) -> float:
    """Find a zero of the line through two slopes. NaN requests a safeguard."""
    scale = max(abs(a.slope), abs(b.slope))
    if not np.isfinite(scale) or scale == 0:
        return float("nan")
    first = a.slope / scale
    difference = b.slope / scale - first
    return a.step - (b.step - a.step) * (first / difference) if difference else float("nan")


def _cubic_minimum(a: _Sample, b: _Sample) -> float:
    """Minimize the cubic that matches both values and slopes. NaN requests a safeguard."""
    width = b.step - a.step
    mean = (b.value - a.value) / width
    scale = max(abs(mean), abs(a.slope), abs(b.slope))
    if not np.isfinite(scale) or scale == 0:
        return float("nan")
    # Use u = (step - a.step) / width. In these coordinates the derivative
    # divided by scale is A*u**2 + 2*B*u + C.
    first, last, mean = a.slope / scale, b.slope / scale, mean / scale
    quadratic = 3 * (first + last - 2 * mean)
    linear = 3 * mean - 2 * first - last
    discriminant = linear * linear - quadratic * first
    if discriminant <= 0:
        return float("nan")
    # The second derivative in the original step coordinate must be positive.
    root = float(np.copysign(np.sqrt(discriminant), width))
    if abs(linear + root) > abs(linear - root):
        u = -first / (linear + root)
    elif quadratic != 0:
        u = (root - linear) / quadratic
    else:
        return float("nan")
    return a.step + width * u


def _more_thuente(search: _WolfeSearch) -> None:
    """Bracket and refine with the four interpolation cases of Moré and Thuente."""

    def residual(sample: _Sample) -> _Sample:
        """Subtract the Armijo line while bracketing the auxiliary minimum."""
        if not auxiliary:
            return sample
        return _Sample(
            sample.step,
            sample.value - search.armijo_change(sample.step),
            sample.slope - search.armijo_slope,
        )

    best = search.start
    other: _Sample | None = None
    step = min(search.options.initial_step, search.maximum)
    auxiliary = True
    previous_width = older_width = float("inf")
    while True:
        left, right = (
            (best.step, search.maximum)
            if other is None
            else (min(best.step, other.step), max(best.step, other.step))
        )
        trial = search.probe(step, left, right, "bracketing" if other is None else "interpolation")
        if trial is None:
            return

        # Switch from the auxiliary line to the original line only once.
        if trial.slope >= 0 and search.sufficient_decrease(step, trial.value):
            auxiliary = False
        a = residual(best)
        t = residual(trial)
        width = step - a.step
        cubic = _cubic_minimum(a, t)
        secant = _secant(a, t)
        if t.value > a.value or not np.isfinite(t.value):
            # Higher value. The quadratic matches both values and the slope at a.
            curvature = (t.value - a.value) / width - a.slope
            vertex = a.step - 0.5 * width * (a.slope / curvature) if curvature else float("nan")
            proposal = (
                cubic if abs(cubic - a.step) < abs(vertex - a.step) else 0.5 * (cubic + vertex)
            )
            other = trial
        elif (t.slope < 0) != (a.slope < 0):
            # Opposite slopes bracket a minimum. Prefer the larger move from t.
            proposal = cubic if abs(cubic - step) >= abs(secant - step) else secant
            other, best = best, trial
        else:
            # Descending toward the other endpoint or still expanding the interval.
            if abs(t.slope) < abs(a.slope):
                proposal = secant
                # Extrapolate farther while searching for a bracket. Once we
                # have one, prefer the closer candidate inside the interval.
                if (cubic > step) == (width > 0) and np.isfinite(cubic):
                    closer = abs(cubic - step) < abs(secant - step)
                    if closer == (other is not None):
                        proposal = cubic
                if other is not None:
                    limit = step + 0.66 * (other.step - step)
                    proposal = min(proposal, limit) if width > 0 else max(proposal, limit)
            elif other is not None:
                proposal = _cubic_minimum(t, residual(other))
            else:
                proposal = step + 4 * width
            best = trial

        if other is None:
            if step == search.maximum:
                return
            # Safeguard extrapolation when the interpolant is nearly linear.
            upper = min(search.maximum, step + 4 * width)
            proposal = (
                min(upper, max(step + 0.1 * width, proposal)) if np.isfinite(proposal) else upper
            )
            if proposal <= step:
                return
        else:
            left, right = min(best.step, other.step), max(best.step, other.step)
            span = right - left
            if not left < proposal < right or span >= 0.66 * older_width:
                proposal = left + 0.5 * span
            if not left < proposal < right:
                return
            older_width, previous_width = previous_width, span
        step = proposal


def _hager_zhang(search: _WolfeSearch) -> None:
    """Bracket opposite slopes and refine with the double secant update of Hager and Zhang."""
    left = search.start
    step = min(search.options.initial_step, search.maximum)

    def update(
        a: _Sample, b: _Sample | None, trial: _Sample
    ) -> tuple[_Sample, _Sample | None] | None:
        """Restore opposite slopes when a high value still has negative slope."""
        while True:
            if trial.slope >= 0:
                return a, trial
            if trial.value - search.start.value <= search.allowance:
                if b is not None and not b.slope >= 0:
                    a = trial
                else:
                    return trial, b
            else:
                b = trial
            midpoint = a.step + 0.5 * (b.step - a.step)
            if not a.step < midpoint < b.step:
                return None
            sample = search.probe(midpoint, a.step, b.step, "bisection")
            if sample is None:
                return None
            trial = sample

    while True:
        trial = search.probe(step, left.step, search.maximum, "bracketing")
        if trial is None:
            return
        interval = update(left, None, trial)
        if interval is None:
            return
        left, right = interval
        if right is not None:
            break
        if step == search.maximum:
            return
        step = min(5 * step, search.maximum)

    while True:
        old_width = right.step - left.step
        proposal = _secant(left, right)
        for phase in ("secant", "second_secant"):
            if not left.step < proposal < right.step:
                break
            trial = search.probe(proposal, left.step, right.step, phase)
            if trial is None:
                return
            interval = update(left, right, trial)
            if interval is None:
                return
            old_left, old_right = left, right
            left, right = interval
            assert right is not None
            # Extrapolate from the endpoint replaced by the first secant.
            if trial is left:
                proposal = _secant(old_left, left)
            elif trial is right:
                proposal = _secant(old_right, right)
            else:
                break

        if right.step - left.step > 0.66 * old_width:
            midpoint = left.step + 0.5 * (right.step - left.step)
            if not left.step < midpoint < right.step:
                return
            trial = search.probe(midpoint, left.step, right.step, "bisection")
            if trial is None:
                return
            interval = update(left, right, trial)
            if interval is None:
                return
            left, right = interval
            assert right is not None


def strong_wolfe_search(
    objective: Callable[[FloatArray], float] | ObjectiveEvaluator,
    starting_point: ArrayLike,
    direction: ArrayLike,
    maximum_step: float,
    *,
    trial_gradient: Callable[[FloatArray], FloatArray],
    directional_derivative: float | None = None,
    starting_value: float | None = None,
    bounds: Bounds | None = None,
    options: StrongWolfeOptions | None = None,
) -> LineSearchResult:
    """Find a strong Wolfe step by Moré-Thuente interpolation.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Differentiable scalar of one design vector, or a problem evaluator for its merit.
    starting_point : ArrayLike
        Finite start design inside the box. Its value must be finite.
    direction : ArrayLike
        Finite direction with one entry per variable.
    maximum_step : float
        Nonnegative upper limit. Infinity permits an unbounded ray.
    trial_gradient : Callable[[FloatArray], FloatArray]
        Gradient of the same scalar at one design. Return one finite value per variable.
    directional_derivative : float | None
        Finite starting slope. None evaluates the gradient at the start.
    starting_value : float | None
        Known starting value. None calls the objective at the start.
    bounds : Bounds | None
        Box for clipping and endpoint acceptance. None disables both.
    options : StrongWolfeOptions | None
        None uses :class:`StrongWolfeOptions` defaults.

    Returns
    -------
    LineSearchResult
        Decision, trials and counts. A zero-length line or a nonnegative starting slope
        rejects the search without a trial.

    Raises
    ------
    TypeError, ValueError
        A parameter has the wrong type or violates its domain, or a slope is nonfinite.
    """
    options = StrongWolfeOptions() if options is None else options
    if not isinstance(options, StrongWolfeOptions):
        raise TypeError("options must be StrongWolfeOptions.")
    search = _WolfeSearch(
        objective,
        starting_point,
        direction,
        maximum_step,
        trial_gradient,
        directional_derivative,
        starting_value,
        bounds,
        options,
    )
    if search.maximum > 0 and search.start.slope < 0 and np.any(search.d):
        _more_thuente(search)
    return search.result()


def approximate_wolfe_search(
    objective: Callable[[FloatArray], float] | ObjectiveEvaluator,
    starting_point: ArrayLike,
    direction: ArrayLike,
    maximum_step: float,
    *,
    trial_gradient: Callable[[FloatArray], FloatArray],
    directional_derivative: float | None = None,
    starting_value: float | None = None,
    bounds: Bounds | None = None,
    options: ApproximateWolfeOptions | None = None,
) -> LineSearchResult:
    """Find a Wolfe or approximate Wolfe step by the Hager-Zhang double secant method.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Differentiable scalar of one design vector, or a problem evaluator for its merit.
    starting_point : ArrayLike
        Finite start design inside the box. Its value must be finite.
    direction : ArrayLike
        Finite direction with one entry per variable.
    maximum_step : float
        Nonnegative upper limit. Infinity permits an unbounded ray.
    trial_gradient : Callable[[FloatArray], FloatArray]
        Gradient of the same scalar at one design. Return one finite value per variable.
    directional_derivative : float | None
        Finite starting slope. None evaluates the gradient at the start.
    starting_value : float | None
        Known starting value. None calls the objective at the start.
    bounds : Bounds | None
        Box for clipping and endpoint acceptance. None disables both.
    options : ApproximateWolfeOptions | None
        None uses :class:`ApproximateWolfeOptions` defaults.

    Returns
    -------
    LineSearchResult
        Decision, trials and counts. A zero-length line or a nonnegative starting slope
        rejects the search without a trial.

    Raises
    ------
    TypeError, ValueError
        A parameter has the wrong type or violates its domain, or a slope is nonfinite.
    """
    options = ApproximateWolfeOptions() if options is None else options
    if not isinstance(options, ApproximateWolfeOptions):
        raise TypeError("options must be ApproximateWolfeOptions.")
    search = _WolfeSearch(
        objective,
        starting_point,
        direction,
        maximum_step,
        trial_gradient,
        directional_derivative,
        starting_value,
        bounds,
        options,
    )
    if search.maximum > 0 and search.start.slope < 0 and np.any(search.d):
        _hager_zhang(search)
    return search.result()
