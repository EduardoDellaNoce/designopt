# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select scalar steps along a supplied design direction and retain search evaluations.

Golden-section search brackets and refines a local minimum. Armijo backtracking requires sufficient
objective decrease. Both methods inspect objective values along one line; they do not certify a
global minimum. Both accept a step only with evidence of decrease at the returned step itself:
golden-section search requires a strictly lower value than the start, and backtracking requires
the Armijo decrease. A rejected search returns step zero with ``converged=False``, so the caller
keeps its current design.

Both searches start at the absolute first trial ``initial_step``, default ``1``. Newton and
quasi-Newton directions reach the minimum of their quadratic model at step one, so a unit first
trial keeps their fast local convergence (Nocedal and Wright, Numerical Optimization, section
3.5). An infinite ``maximum_step`` is allowed: it describes a ray without a restricting bound.
Both searches accept optional ``bounds``: they then limit the step by the box and clip each trial
design to it, so no evaluated design leaves the callback domain.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.point.differentiation import finite_difference_gradient
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.problem import Bounds, _as_real_scalar, _normalize_real_fields
from designoptpy.point.results import LineSearchIteration, LineSearchResult, ObjectiveEvaluation


@dataclass(frozen=True, slots=True)
class GoldenSectionOptions:
    """Bracketing, golden-section, and final interpolation controls.

    A sampled bracket has a middle value no higher than its endpoint values.
    Expansion can also reach the admissible upper endpoint while values still decrease.
    Sectioning refines either interval by comparing interior objective samples.
    The search always evaluates its returned step and accepts it only for a strictly lower value
    than the start.

    Attributes
    ----------
    max_iterations : int
        Separate positive iteration cap for bracketing and for sectioning.
        The two phases can each use this many iterations. This is not an
        objective-evaluation cap: initial and sectioning setup probes also evaluate
        the objective, as does the final evaluation of the returned step.
    sectioning_relative_tolerance : float
        Sectioning stops when the interval width is at most this fraction of the interval width
        at the start of sectioning; a value in ``(0, 1]``, default 0.1. One stops sectioning at
        once, so a larger value has no other meaning.
    initial_step : float
        Positive finite first trial step; default ``1``. Bracketing starts here when
        ``initial_step <= maximum_step``. A unit step is the natural trial of Newton and
        quasi-Newton directions.
    initial_step_relative_factor : float
        Fraction of ``maximum_step`` used as the first trial step when ``initial_step`` exceeds
        a finite ``maximum_step``; default ``0.01``.
    bracketing_update_factor : float
        Factor by which the trial step is expanded or contracted while
        searching for a bracket. Finite and greater than one.
    reuse_bracket_point : bool
        False (default) starts sectioning with two new interior samples at the golden
        fractions of the interval. True keeps the interior middle sample of the bracket as one
        of them and evaluates one new sample at the golden fraction of the larger
        subinterval, so a search makes one objective call fewer. The middle can sit anywhere
        inside the bracket, so every later reduction also places its new sample at the golden
        fraction of the larger subinterval beside the retained sample. This rule keeps the
        minimizer of a unimodal line inside the interval for any spacing, and the spacing tends
        to the golden one. A middle that is not interior keeps the default sectioning.
        Tradeoff: the sampled steps change, so the selected step, the iterates, and the counts
        of every golden-section solver change; the interval reductions are not exactly 0.618
        until the spacing is golden.
    retain_history : bool
        True (default) keeps every evaluation record in ``LineSearchResult.iterations``. False
        returns ``iterations == ()``; the steps, the decision, the objective calls,
        ``accepted_trial``, ``last_rejected_trial``, and ``n_evaluations`` do not change. A solver
        that receives these options through ``LocalOptions.line_search`` or
        ``SqpOptions.line_search_options`` then keeps line-search results with empty traces: its
        steps, statuses, and counts do not change, because it reads only ``step_size``,
        ``converged``, and ``last_rejected_trial``. ``plot_line_search`` then shows only the
        selected step, and ``plot_point_line_search_progress`` raises ``ValueError`` for such an
        iteration.
    """

    max_iterations: int = 20
    sectioning_relative_tolerance: float = 1e-1
    initial_step: float = 1.0
    initial_step_relative_factor: float = 1e-2
    bracketing_update_factor: float = 2.0
    reuse_bracket_point: bool = False
    retain_history: bool = True

    def __post_init__(self) -> None:
        """Validate bracketing, sectioning, first-trial, and iteration controls.

        The method requires positive finite step scales and an expansion factor greater than one.
        These controls bracket and refine a line interval without changing its admissible
        endpoint.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`GoldenSectionOptions`.

        Returns
        -------
        None
            The method validates and initializes this GoldenSectionOptions instance in place. It
            returns no value.
        """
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
    """Armijo backtracking controls.

    Backtracking repeatedly shortens a trial step.
    The Armijo rule compares actual objective decrease with a fraction of gradient-predicted
    decrease.

    Attributes
    ----------
    sufficient_decrease_fraction : float
        Armijo sufficient-decrease constant: minimum fraction of the
        predicted linear decrease that a step must achieve to be accepted.
    step_contraction_factor : float
        Contraction factor applied to the step size after each rejected
        trial. Strictly between zero and one.
    max_iterations : int
        Maximum number of algorithm iterations. A positive integer.
    initial_step : float
        Positive finite first trial step; default ``1``. The first trial is
        ``min(initial_step, maximum_step)``. Backtracking can only shorten its first trial, so
        a unit step keeps the Newton step available.
    retain_history : bool
        True (default) keeps every trial record in ``LineSearchResult.iterations``. False
        returns ``iterations == ()``; the steps, the decision, the objective calls,
        ``accepted_trial``, ``last_rejected_trial``, and ``n_evaluations`` do not change. A solver
        that receives these options through ``SqpOptions.line_search_options`` then keeps
        line-search results with empty traces, with unchanged steps, statuses, and counts.
        Gauss-Newton and limited-memory BFGS build their own options with the default True, so
        their records keep full traces.
    """

    sufficient_decrease_fraction: float = 0.3
    step_contraction_factor: float = 0.707
    max_iterations: int = 30
    initial_step: float = 1.0
    retain_history: bool = True

    def __post_init__(self) -> None:
        """Validate decrease fractions, step contraction, the first trial, and the trial limit.

        The method requires both fractions strictly between zero and one and a positive finite
        first trial. Contraction shortens rejected steps, while the decrease fraction sets Armijo
        acceptance.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`BacktrackingOptions`.

        Returns
        -------
        None
            The method validates and initializes this BacktrackingOptions instance in place. It
            returns no value.
        """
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

    A search calls this wrapper in place of its objective. The wrapper counts each call, which
    gives ``LineSearchResult.n_evaluations``. With an :class:`ObjectiveEvaluator` it evaluates
    each design with :meth:`ObjectiveEvaluator.evaluate_deferred` and keeps only the record
    builder of the latest call. Both searches evaluate their accepted trial last, so the kept
    builder gives the decomposition record of the accepted design without building the records
    of the rejected trials. A record builder is a function that builds the record of one row on
    request.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Scalar callback of one design vector, or a problem evaluator.
    """

    __slots__ = ("_evaluator", "_function", "_latest", "calls")

    def __init__(self, objective: Callable[[FloatArray], float] | ObjectiveEvaluator) -> None:
        """Wrap one search objective with a zero call count.

        Parameters
        ----------
        objective : Callable[[FloatArray], float] | ObjectiveEvaluator
            Scalar callback of one design vector, or a problem evaluator.

        Returns
        -------
        None
            The constructor stores the objective. It evaluates nothing.
        """
        self._evaluator = objective if isinstance(objective, ObjectiveEvaluator) else None
        self._function = None if isinstance(objective, ObjectiveEvaluator) else objective
        self._latest: tuple[FloatArray, Callable[[int], ObjectiveEvaluation]] | None = None
        self.calls = 0

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one design, count the call, and return its scalar.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        float
            Objective value, unchanged, or the evaluator merit at ``point``. The search
            validates the value as before.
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
            Decomposition record of ``point``, or None without an evaluator or for another
            design.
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
    """Minimize a scalar objective along a bounded nonnegative line.

    The function returns a nonnegative line step and its evaluation trace.

    The search starts at the first trial ``initial_step``, or at
    ``initial_step_relative_factor * maximum_step`` when ``initial_step`` exceeds a finite
    ``maximum_step``. It expands or shortens the trial to find a sampled bracket or reach the
    admissible upper endpoint. It refines that interval with golden-section comparisons. Then it
    tries guarded quadratic interpolation. Bracketing and sectioning have separate max_iterations
    caps. Refinement still runs if bracketing exhausts its cap. Finally the search evaluates the
    selected step. It accepts the step only when its value is strictly lower than the value at the
    start; otherwise it returns step zero with ``converged=False``.

    The trace retains every objective value that the search uses and labels all three phases.
    The first record is the start of the line (step zero). With ``starting_value`` that record
    reuses the supplied value, so the search makes one objective call fewer. The last record is
    the evaluated selected step, also when the search rejects it.

    With ``bounds``, the search limits ``maximum_step`` by the box and clips each trial design to
    it. The rounded product and sum of ``x + t * d`` at the step limit can land one unit in the
    last place outside a bound. Clipping keeps every evaluated design inside the callback domain.

    A sampled bracket has a middle value no higher than its endpoint values.
    If values keep decreasing at maximum_step, the interval can contain an endpoint minimum instead.
    Interval reduction assumes a single minimum: values decrease toward it and increase afterward.
    This property is unimodality. It lets each interior comparison discard one interval section.
    Noisy or multimodal values can violate this assumption and discard a better region.
    Quadratic interpolation fits a parabola through three values and proposes its minimum.
    The fitted proposal is guarded and clipped to the retained interval. The fit can propose a
    point with a higher value than the start, for example on a flat or rounding-dominated line.
    The final decrease test then rejects it, so a caller never moves uphill.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Callback taking one design vector of shape (n_variables,) and returning one scalar, or
        an :class:`ObjectiveEvaluator` of a problem. The search then minimizes the evaluator
        merit, and an accepted search returns the decomposition record of its accepted design in
        ``accepted_evaluation``. Each evaluator call runs the full decomposition, penalty and
        barrier policies included; the callback rows are those of ``ObjectiveEvaluator.scalar``.
    starting_point : object
        Point from which the line search begins.
    direction : object
        Search direction applied to the starting point.
    maximum_step : float
        Largest admissible scalar step along the direction, nonnegative. ``inf`` describes a
        ray without a restricting bound; the search then expands from ``initial_step``.
    options : GoldenSectionOptions | None
        First-trial, bracketing, sectioning tolerance, and iteration controls;
        :class:`GoldenSectionOptions` defaults are used when omitted.
    starting_value : float | None
        ``objective(starting_point)`` when the caller already has it, for example the current
        scalar of a solver. It must equal that value; a different value can change the bracket
        and the acceptance. None evaluates the objective at the start. For a deterministic
        objective the selected step is the same either way.
    bounds : Bounds | None
        Optional callback domain that contains ``starting_point``. The search limits
        ``maximum_step`` by ``bounds.maximum_step`` and clips each trial design to the box; each
        record keeps the evaluated, clipped design. None leaves the trials unclipped.

    Returns
    -------
    LineSearchResult
        Selected scalar step and ordered search records. ``converged`` is True when the
        returned step lowers the objective strictly below its value at the start. A rejected
        search returns ``step_size=0.0`` and keeps the rejected trial as the last record. A
        zero-length line, with ``maximum_step=0`` after the bound reduction or a zero direction,
        returns step zero with ``converged=False`` and one ``"zero_length"`` start record. The
        start is the only admissible point, so its record is the ``last_rejected_trial`` at step
        zero: a caller reports that no evaluated step lowers the objective. The search evaluates
        the start only when ``starting_value`` is None, because further evaluations at the start
        add no evidence and spend budget rows.
        Acceptance is evidence of decrease, not an optimality certificate.
        ``accepted_trial`` is the ``"quadratic_interpolation"`` record of an accepted search,
        ``last_rejected_trial`` the selected record of a rejected search (the start record of a
        zero-length line), and ``n_evaluations`` the objective calls. With
        ``options.retain_history=False``, ``iterations`` is empty and these fields stay.

    Raises
    ------
    ValueError
        The start, direction, maximum step, or bounds are invalid, before any objective call.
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
        """Return the design at ``step``; clipping removes a last-bit rounding past a bound.

        Parameters
        ----------
        step : float
            Nonnegative line multiplier selected within the current search interval.

        Returns
        -------
        FloatArray
            Design vector start + step * search_direction, with shape (n_variables,). Apply bounds
            when supplied.
        """
        trial = start + step * search_direction
        return trial if bounds is None else bounds.clip(trial)[0]

    def evaluate(step: float) -> tuple[FloatArray, float]:
        """Evaluate the design at ``step`` once and keep the design for its record.

        The copy is taken before the callback, so an objective that changes its argument
        cannot change the recorded design.

        Parameters
        ----------
        step : float
            Nonnegative line multiplier.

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

        The kept sample splits the interval ``[left, right]`` into two subintervals. The new
        step lies in the larger one, ``sectioning_ratio`` of its width away from ``kept``. For a
        kept sample at a golden position this is the other golden position of the interval.
        For any other position the two samples are still two ordered interior steps, and their
        spacing tends to the golden one in later reductions.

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


def _line_search_record(
    iteration: int,
    search_type: str,
    step: float,
    point: FloatArray,
    objective: float | None,
    left: float,
    right: float,
) -> LineSearchIteration:
    """Build one line-search trace record with independent data copies.

    The function stores one evaluated design and its search interval in a trace record. The
    record takes its own read-only snapshot of the design, so later changes cannot alter
    previous search evidence. ``point`` is the evaluated design at ``step``, clipped to the
    bounds when the search has them.

    Parameters
    ----------
    iteration : int
        Nonnegative trial identifier in the current line search.
    search_type : str
        Trace label identifying the search phase or stopping condition.
    step : float
        Line multiplier used at this recorded design.
    point : FloatArray
        Evaluated real design vector with shape (n_variables,).
    objective : float | None
        Evaluated scalar merit, including a positive-infinity barrier rejection, or None when
        unavailable.
    left, right : float
        Endpoints of the working multiplier interval recorded for this trial.

    Returns
    -------
    LineSearchIteration
        Trace record containing an independent design copy and the supplied objective and interval
        evidence.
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
    """Return a guarded three-point quadratic minimizer.

    The function fits a quadratic to three objective samples and returns a guarded minimizer.
    It uses safeguards when curvature or the fitted step cannot provide an admissible improvement.
    It centers and scales the step coordinates before fitting. This preserves the parabola's
    minimum while avoiding overflow from squaring very large line multipliers.

    The safeguards return the sampled step with the lowest objective when the steps coincide,
    an objective is not finite, the fit matrix is ill-conditioned, the fitted curvature is not
    resolved as positive, or the mapped vertex overflows. Ill-conditioned means a 1-norm
    condition number of at least 1e12. Every safeguard keeps the best sample.
    The caller clips the returned step to its search interval.

    The centered coordinate ``c = (t - origin) / width`` lies in ``[-1, 1]`` at every bracket
    position. The fit conditioning therefore does not depend on where the bracket lies on the
    line or on the units of the multiplier. A raw ``[1, t, t**2]`` fit at ``t`` near ``1e7`` is
    singular to working precision, while the centered fit still interpolates. The curvature test
    compares the scaled coefficients, so it measures curvature against the objective magnitude.

    Parameters
    ----------
    steps : FloatArray
        Three line multipliers, shape (3,); the middle entry is the fit origin.
    objectives : FloatArray
        Objective values at ``steps``, shape (3,).

    Returns
    -------
    float
        Vertex of the fitted parabola or the sampled step with the lowest objective. The vertex
        can lie outside the sampled interval.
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
    starting_value: float | None = None,
    bounds: Bounds | None = None,
    options: BacktrackingOptions | None = None,
) -> LineSearchResult:
    """Perform an Armijo sufficient-decrease line search.

    The search starts at ``min(initial_step, maximum_step)`` and shortens the step after each
    rejected objective value. It accepts values at or below the Armijo sufficient decrease
    threshold. If no step is accepted, it returns zero while retaining the last rejected trial
    separately. With ``bounds``, the search keeps every line trial and every derivative probe
    inside the box: it limits ``maximum_step`` by the box and clips each trial to it.

    The Armijo threshold is ``f(x) + c * t * g_d``, where c is ``sufficient_decrease_fraction``,
    t the trial step, and ``g_d`` the directional derivative ``gradient @ direction`` at the
    start. The decrease predicted by the linear model is ``-t * g_d``. A scalar directional
    derivative is the only derivative quantity that this test uses. When it is omitted, the
    search estimates the gradient by bound-aware finite differences. This local test does not
    prove that the selected step minimizes the entire line.

    Parameters
    ----------
    objective : Callable[[FloatArray], float] | ObjectiveEvaluator
        Callback taking one design vector of shape (n_variables,) and returning one scalar, or
        an :class:`ObjectiveEvaluator` of a problem. The search then uses the evaluator merit,
        and an accepted search returns the decomposition record of its accepted design in
        ``accepted_evaluation``. Each evaluator call, also a finite-difference probe, runs the
        full decomposition; the callback rows are those of ``ObjectiveEvaluator.scalar``.
    starting_point : object
        Point from which the line search begins, inside ``bounds`` when they are supplied.
    direction : object
        Search direction applied to the starting point.
    maximum_step : float
        Largest admissible scalar step along the direction, nonnegative. ``inf`` describes a
        ray without a restricting bound.
    directional_derivative : float | None
        Finite ``gradient @ direction`` at ``starting_point`` when the caller already has it.
        None estimates the gradient by finite differences inside ``bounds``, reusing
        ``starting_value``. Derivative probes are not retained as line-search trial records.
    starting_value : float | None
        ``objective(starting_point)`` when the caller already has it. It must equal that value.
        None evaluates the objective at the start.
    bounds : Bounds | None
        Optional callback domain. The search limits ``maximum_step`` by
        ``bounds.maximum_step``, clips each trial design to the box, and keeps the
        finite-difference probes inside it. None leaves line trials and probes unrestricted.
    options : BacktrackingOptions | None
        Armijo decrease fraction, contraction factor, first trial, and iteration limit;
        :class:`BacktrackingOptions` defaults are used when omitted.

    Returns
    -------
    LineSearchResult
        Accepted scalar step, acceptance flag ``converged``, and every rejected or accepted
        trial evaluation in order. A non-descent direction (``directional_derivative >= 0``)
        or a zero admissible step returns step zero with ``converged=False`` and no rejected
        trial. ``accepted_trial`` is the accepted trial, ``last_rejected_trial`` the last trial
        of a rejected search, and ``n_evaluations`` the objective calls, probes included. With
        ``options.retain_history=False``, ``iterations`` is empty and these fields stay.

    Raises
    ------
    ValueError
        The start, direction, bounds, or derivative are invalid, before any objective call.
    """

    options = BacktrackingOptions() if options is None else options
    start = as_float_array(starting_point, name="starting_point").reshape(-1)
    search_direction = as_float_array(direction, name="direction").reshape(-1)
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
