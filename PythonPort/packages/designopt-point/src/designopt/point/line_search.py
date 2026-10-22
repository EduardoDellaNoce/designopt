"""Select scalar steps along a supplied design direction and retain search evaluations.

Golden-section search brackets and refines a local minimum. Armijo backtracking requires sufficient
objective decrease. Both methods inspect objective values along one line; they do not certify a
global minimum.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray, as_float_array
from designopt.point.differentiation import finite_difference_gradient
from designopt.point.problem import _as_real_scalar, _normalize_real_fields
from designopt.point.results import LineSearchIteration, LineSearchResult


@dataclass(frozen=True, slots=True)
class GoldenSectionOptions:
    """Bracketing, golden-section, and final interpolation controls.

    A sampled bracket has a middle value no higher than its endpoint values.
    Expansion can also reach the admissible upper endpoint while values still decrease.
    Sectioning refines either interval by comparing interior objective samples.

    Attributes
    ----------
    max_iterations : int
        Separate positive iteration cap for bracketing and for sectioning.
        The two phases can each use this many iterations. This is not an
        objective-evaluation cap: initial and sectioning setup probes also evaluate
        the objective, as does the optional final interpolated step.
    sectioning_relative_tolerance : float
        Sectioning stops when the interval width is at most this fraction of the interval width
        at the start of sectioning. Default 0.1.
    evaluate_final_step : bool
        Whether the objective is evaluated once more at the accepted
        interpolated step before returning.
    initial_step_relative_factor : float
        Initial trial step, as a fraction of ``maximum_step``, used to start
        bracketing.
    bracketing_update_factor : float
        Factor by which the trial step is expanded or contracted while
        searching for a bracket. Finite and greater than one.
    """

    max_iterations: int = 20
    sectioning_relative_tolerance: float = 1e-1
    evaluate_final_step: bool = True
    initial_step_relative_factor: float = 1e-2
    bracketing_update_factor: float = 2.0

    def __post_init__(self) -> None:
        """Validate bracketing, sectioning, final-evaluation, and iteration controls.

        Require positive finite step scales and an expansion factor greater than one.
        These controls bracket and refine a line interval without changing its admissible endpoint.
        """
        _normalize_real_fields(self)
        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, (int, np.integer)
        ):
            raise TypeError("max_iterations must be an integer.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if self.sectioning_relative_tolerance <= 0.0 or not np.isfinite(
            self.sectioning_relative_tolerance
        ):
            raise ValueError("sectioning_relative_tolerance must be finite and positive.")
        if not isinstance(self.evaluate_final_step, bool):
            raise TypeError("evaluate_final_step must be a boolean.")
        if (
            self.initial_step_relative_factor <= 0.0
            or self.initial_step_relative_factor > 1.0
            or not np.isfinite(self.initial_step_relative_factor)
        ):
            raise ValueError("initial_step_relative_factor must lie in (0, 1].")
        if self.bracketing_update_factor <= 1.0 or not np.isfinite(self.bracketing_update_factor):
            raise ValueError("bracketing_update_factor must be finite and greater than one.")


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
    """

    sufficient_decrease_fraction: float = 0.3
    step_contraction_factor: float = 0.707
    max_iterations: int = 30

    def __post_init__(self) -> None:
        """Validate decrease fractions, step contraction, and the trial iteration limit.

        Require both fractions strictly between zero and one.
        Contraction shortens rejected steps, while the decrease fraction sets Armijo acceptance.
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


def golden_section_search(
    objective: Callable[[FloatArray], float],
    starting_point: object,
    direction: object,
    maximum_step: float,
    *,
    options: GoldenSectionOptions | None = None,
    starting_value: float | None = None,
) -> LineSearchResult:
    """Minimize a scalar objective along a bounded nonnegative line.

    Return a nonnegative line step and its evaluation trace.
    Expand or shorten the initial step to find a sampled bracket or reach the admissible
    upper endpoint. Refine that interval with golden-section comparisons.
    Then try guarded quadratic interpolation.
    Bracketing and sectioning have separate max_iterations caps.
    Refinement still runs if bracketing exhausts its cap.
    The trace retains every objective value that the search uses and labels all three phases.
    The first record is the start of the line (step zero). With ``starting_value`` that record
    reuses the supplied value, so the search makes one objective call fewer.
    If final evaluation is disabled, the interpolation record has an unavailable objective value.

    A sampled bracket has a middle value no higher than its endpoint values.
    If values keep decreasing at maximum_step, the interval can contain an endpoint minimum instead.
    Interval reduction assumes a single minimum: values decrease toward it and increase afterward.
    This property is unimodality. It lets each interior comparison discard one interval section.
    Noisy or multimodal values can violate this assumption and discard a better region.
    Quadratic interpolation fits a parabola through three values and proposes its minimum.
    The fitted proposal is guarded and clipped to the retained interval.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Callback taking one design vector of shape (n_variables,) and returning one scalar.
        Use ObjectiveEvaluator.scalar to adapt a problem objective that takes batches.
    starting_point : object
        Point from which the line search begins.
    direction : object
        Search direction applied to the starting point.
    maximum_step : float
        Largest admissible scalar step along the direction, finite and nonnegative.
    options : GoldenSectionOptions | None
        Bracketing, sectioning tolerance, iteration, and final-evaluation controls;
        :class:`GoldenSectionOptions` defaults are used when omitted.
    starting_value : float | None
        ``objective(starting_point)`` when the caller already has it, for example the current
        scalar of a solver. It must equal that value; a different value can change the bracket.
        None evaluates the objective at the start. For a deterministic objective the selected
        step is the same either way.

    Returns
    -------
    LineSearchResult
        Selected scalar step and ordered search records. converged requires a
        sampled bracket or reached upper endpoint, and a final interval width
        within the relative sectioning tolerance. A zero-length line also converges.
        This flag describes interval completion, not an optimality certificate.
    """

    options = GoldenSectionOptions() if options is None else options
    start = as_float_array(starting_point, name="starting_point").reshape(-1)
    search_direction = as_float_array(direction, name="direction").reshape(-1)
    if start.size != search_direction.size:
        raise ValueError("starting_point and direction must have the same size.")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(search_direction)):
        raise ValueError("starting_point and direction must contain only finite values.")
    if isinstance(maximum_step, (bool, np.bool_)):
        raise TypeError("maximum_step must be a real scalar.")
    maximum = _as_real_scalar(maximum_step, name="maximum_step")
    if maximum < 0.0 or not np.isfinite(maximum):
        raise ValueError("maximum_step must be finite and nonnegative.")
    if starting_value is not None:
        starting_value = _as_real_scalar(starting_value, name="starting_value")
    if maximum == 0.0 or not np.any(search_direction):
        value = (
            _as_real_scalar(objective(start), name="objective")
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
        return LineSearchResult(step_size=0.0, iterations=(record,), converged=True)

    sectioning_ratio = 2.0 - (1.0 + np.sqrt(5.0)) / 2.0
    left = 0.0
    right = options.initial_step_relative_factor * maximum
    f_left = (
        _as_real_scalar(objective(start), name="objective")
        if starting_value is None
        else starting_value
    )
    f_right = _as_real_scalar(objective(start + right * search_direction), name="objective")
    records = [
        _line_search_record(0, "bracketing", left, start, search_direction, f_left, left, right),
        _line_search_record(0, "bracketing", right, start, search_direction, f_right, left, right),
    ]

    initial_step_too_large = f_left <= f_right
    if initial_step_too_large:
        middle = right
        f_middle = f_right
    else:
        middle = left
        f_middle = f_left

    bracketed = False
    for iteration in range(1, options.max_iterations + 1):
        if initial_step_too_large:
            right = middle
            f_right = f_middle
            evaluated_step = middle / options.bracketing_update_factor
            evaluated_value = _as_real_scalar(
                objective(start + evaluated_step * search_direction), name="objective"
            )
            middle = evaluated_step
            f_middle = evaluated_value
        else:
            left = middle
            f_left = f_middle
            middle = right
            f_middle = f_right
            evaluated_step = min(
                options.bracketing_update_factor * right,
                maximum,
            )
            evaluated_value = _as_real_scalar(
                objective(start + evaluated_step * search_direction), name="objective"
            )
            right = evaluated_step
            f_right = evaluated_value
        records.append(
            _line_search_record(
                iteration,
                "bracketing",
                evaluated_step,
                start,
                search_direction,
                evaluated_value,
                left,
                right,
            )
        )
        if f_left >= f_middle and f_middle <= f_right:
            bracketed = True
            break
        if not initial_step_too_large and right >= maximum:
            bracketed = True
            break

    intermediary_left = left + sectioning_ratio * (right - left)
    intermediary_right = right - sectioning_ratio * (right - left)
    f_intermediary_left = _as_real_scalar(
        objective(start + intermediary_left * search_direction), name="objective"
    )
    f_intermediary_right = _as_real_scalar(
        objective(start + intermediary_right * search_direction), name="objective"
    )
    records.extend(
        (
            _line_search_record(
                0,
                "sectioning",
                intermediary_left,
                start,
                search_direction,
                f_intermediary_left,
                left,
                right,
            ),
            _line_search_record(
                0,
                "sectioning",
                intermediary_right,
                start,
                search_direction,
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
        if f_intermediary_left <= f_intermediary_right:
            right = intermediary_right
            f_right = f_intermediary_right
            intermediary_right = intermediary_left
            f_intermediary_right = f_intermediary_left
            evaluated_step = left + sectioning_ratio * (right - left)
            evaluated_value = _as_real_scalar(
                objective(start + evaluated_step * search_direction), name="objective"
            )
            intermediary_left = evaluated_step
            f_intermediary_left = evaluated_value
        else:
            left = intermediary_left
            f_left = f_intermediary_left
            intermediary_left = intermediary_right
            f_intermediary_left = f_intermediary_right
            evaluated_step = right - sectioning_ratio * (right - left)
            evaluated_value = _as_real_scalar(
                objective(start + evaluated_step * search_direction), name="objective"
            )
            intermediary_right = evaluated_step
            f_intermediary_right = evaluated_value
        records.append(
            _line_search_record(
                iteration,
                "sectioning",
                evaluated_step,
                start,
                search_direction,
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
    step = _quadratic_interpolation_step(candidates, candidate_values, middle)
    if not np.isfinite(step):
        step = float(middle)
    step = float(np.clip(step, left, right))
    final_value = (
        _as_real_scalar(objective(start + step * search_direction), name="objective")
        if options.evaluate_final_step
        else None
    )
    records.append(
        _line_search_record(
            0,
            "quadratic_interpolation",
            step,
            start,
            search_direction,
            final_value,
            left,
            right,
        )
    )
    sectioned = right - left <= sectioning_tolerance
    return LineSearchResult(
        step_size=step,
        iterations=tuple(records),
        converged=bracketed and sectioned,
    )


def _line_search_record(
    iteration: int,
    search_type: str,
    step: float,
    start: FloatArray,
    direction: FloatArray,
    objective: float | None,
    left: float,
    right: float,
) -> LineSearchIteration:
    """Build one line-search trace record with independent data copies.

    Copy one evaluated design and its search interval into a trace record.
    Independent storage prevents later changes from altering previous search evidence.
    """

    return LineSearchIteration(
        iteration=iteration,
        search_type=search_type,
        step_size=float(step),
        point=(start + step * direction).copy(),
        objective=objective,
        working_interval=(float(left), float(right)),
    )


def _quadratic_interpolation_step(
    steps: FloatArray,
    objectives: FloatArray,
    fallback: float,
) -> float:
    """Return a guarded three-point quadratic minimizer.

    Fit a quadratic to three objective samples and return a guarded minimizer.
    Use safeguards when curvature or the fitted step cannot provide an admissible improvement.
    Center and scale the step coordinates before fitting. This preserves the parabola's minimum
    while avoiding overflow from squaring very large line multipliers.

    The safeguards return the sampled step with the lowest objective when the steps coincide,
    an objective is not finite, the fit matrix is ill-conditioned (condition number of at least
    1e12), or the fitted curvature is not resolved as positive. The caller clips the returned
    step to its search interval.

    Parameters
    ----------
    steps : FloatArray
        Three line multipliers, shape (3,); the middle entry is the fit origin.
    objectives : FloatArray
        Objective values at ``steps``, shape (3,).
    fallback : float
        Step returned when the fitted vertex is not finite.

    Returns
    -------
    float
        Vertex of the fitted parabola, a sampled step, or ``fallback``. The vertex can lie
        outside the sampled interval.
    """

    origin = float(steps[1])
    width = float(np.max(np.abs(steps - origin)))
    if width == 0.0 or not np.all(np.isfinite(objectives)):
        return float(steps[int(np.argmin(objectives))])
    coordinates = (steps - origin) / width
    matrix = np.column_stack((np.ones(3), coordinates, coordinates**2))
    if np.linalg.cond(matrix) >= 1e12:
        return float(steps[int(np.argmin(objectives))])
    coefficients = np.linalg.solve(matrix, objectives)
    quadratic = float(coefficients[2])
    scale = float(np.max(np.abs(coefficients)))
    coefficient_tolerance = 10.0 * abs(float(np.spacing(scale)))
    if not np.isfinite(quadratic) or quadratic <= 0.0 or abs(quadratic) <= coefficient_tolerance:
        return float(steps[int(np.argmin(objectives))])
    step = float(origin + width * (-coefficients[1] / (2.0 * quadratic)))
    return step if np.isfinite(step) else float(fallback)


def backtracking_search(
    objective: Callable[[FloatArray], float],
    starting_point: object,
    direction: object,
    maximum_step: float,
    *,
    gradient: FloatArray | None = None,
    options: BacktrackingOptions | None = None,
) -> LineSearchResult:
    """Perform an Armijo sufficient-decrease line search.

    Start at maximum_step and shorten the step after each rejected objective value.
    Accept values at or below the Armijo sufficient decrease threshold.
    If no step is accepted, return zero while retaining the last rejected trial separately.

    The Armijo threshold uses the starting objective plus a fraction of the gradient-predicted
    change. This local test does not prove that the selected step minimizes the entire line.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Callback taking one design vector of shape (n_variables,) and returning one scalar.
        Use ObjectiveEvaluator.scalar to adapt a problem objective that takes batches.
    starting_point : object
        Point from which the line search begins.
    direction : object
        Search direction applied to the starting point.
    maximum_step : float
        Largest admissible scalar step along the direction, finite and nonnegative.
    gradient : FloatArray | None
        Optional finite real objective gradient at starting_point, with shape
        ``(n_variables,)``. If omitted, use finite differences without domain bounds.
        These surrounding probes can leave the admissible line segment; maximum_step
        restricts line trials only. Supply a gradient for callbacks with a restricted
        domain. Derivative probes are not retained as line-search trial records.
    options : BacktrackingOptions | None
            Armijo decrease fraction, contraction factor, and iteration limit;
        :class:`BacktrackingOptions` defaults are used when omitted.

    Returns
    -------
    LineSearchResult
        Accepted scalar step, convergence flag, and every rejected or accepted
        trial evaluation in order.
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
    supplied_gradient = (
        None if gradient is None else as_float_array(gradient, name="gradient").reshape(-1)
    )
    if supplied_gradient is not None and (
        supplied_gradient.shape != start.shape or not np.all(np.isfinite(supplied_gradient))
    ):
        raise ValueError("gradient must have the same finite dimension as starting_point.")
    if maximum_step < 0.0 or not np.isfinite(maximum_step):
        raise ValueError("maximum_step must be finite and nonnegative.")
    initial = _as_real_scalar(objective(start), name="objective")
    derivative = (
        finite_difference_gradient(objective, start)
        if supplied_gradient is None
        else supplied_gradient
    )
    directional_derivative = float(derivative @ search_direction)
    initial_record = LineSearchIteration(
        iteration=0,
        search_type="backtracking",
        step_size=0.0,
        point=start.copy(),
        objective=initial,
        working_interval=(0.0, maximum_step),
    )
    if maximum_step == 0.0 or directional_derivative >= 0.0:
        return LineSearchResult(step_size=0.0, iterations=(initial_record,), converged=False)
    records = [initial_record]
    step = _as_real_scalar(maximum_step, name="maximum_step")
    converged = False
    for iteration in range(1, options.max_iterations + 1):
        point = start + step * search_direction
        value = _as_real_scalar(objective(point), name="objective")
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
    return LineSearchResult(
        step_size=step if converged else 0.0, iterations=tuple(records), converged=converged
    )
