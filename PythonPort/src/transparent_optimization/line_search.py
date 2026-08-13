"""Inspectable golden-section and Armijo line searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from transparent_optimization.differentiation import finite_difference_gradient
from transparent_optimization.problem import FloatArray
from transparent_optimization.results import LineSearchIteration, LineSearchResult


@dataclass(frozen=True, slots=True)
class GoldenSectionOptions:
    """Golden-section search controls."""

    max_iterations: int = 30
    tolerance: float = 1e-6
    evaluate_final_step: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, (int, np.integer)
        ):
            raise TypeError("max_iterations must be an integer.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if not isinstance(self.evaluate_final_step, bool):
            raise TypeError("evaluate_final_step must be a boolean.")


@dataclass(frozen=True, slots=True)
class BacktrackingOptions:
    """Armijo backtracking controls."""

    alpha: float = 0.3
    beta: float = 0.707
    max_iterations: int = 30

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be strictly between zero and one.")
        if not 0.0 < self.beta < 1.0:
            raise ValueError("beta must be strictly between zero and one.")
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
) -> LineSearchResult:
    """Minimize a scalar objective along a bounded nonnegative line."""

    options = GoldenSectionOptions() if options is None else options
    start = np.asarray(starting_point, dtype=np.float64).reshape(-1)
    search_direction = np.asarray(direction, dtype=np.float64).reshape(-1)
    if maximum_step < 0.0 or not np.isfinite(maximum_step):
        raise ValueError("maximum_step must be finite and nonnegative.")
    if maximum_step == 0.0 or np.linalg.norm(search_direction) == 0.0:
        value = float(objective(start))
        record = LineSearchIteration(
            iteration=0,
            search_type="zero_length",
            step_size=0.0,
            point=start.copy(),
            objective=value,
            working_interval=(0.0, 0.0),
        )
        return LineSearchResult(step_size=0.0, iterations=(record,), converged=True)

    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    left = 0.0
    right = float(maximum_step)
    x_left = right - ratio * (right - left)
    x_right = left + ratio * (right - left)
    f_left = float(objective(start + x_left * search_direction))
    f_right = float(objective(start + x_right * search_direction))
    records: list[LineSearchIteration] = []
    for iteration in range(1, options.max_iterations + 1):
        if f_left <= f_right:
            right = x_right
            x_right = x_left
            f_right = f_left
            x_left = right - ratio * (right - left)
            f_left = float(objective(start + x_left * search_direction))
            evaluated_step = x_left
            evaluated_value = f_left
        else:
            left = x_left
            x_left = x_right
            f_left = f_right
            x_right = left + ratio * (right - left)
            f_right = float(objective(start + x_right * search_direction))
            evaluated_step = x_right
            evaluated_value = f_right
        records.append(
            LineSearchIteration(
                iteration=iteration,
                search_type="golden_section",
                step_size=float(evaluated_step),
                point=(start + evaluated_step * search_direction).copy(),
                objective=float(evaluated_value),
                working_interval=(left, right),
            )
        )
        if right - left <= options.tolerance * max(1.0, maximum_step):
            break

    middle = x_left if f_left <= f_right else x_right
    if not options.evaluate_final_step:
        return LineSearchResult(
            step_size=float(middle),
            iterations=tuple(records),
            converged=(right - left <= options.tolerance * max(1.0, maximum_step)),
        )
    candidates = np.asarray([left, middle, right], dtype=np.float64)
    candidate_values = np.asarray(
        [float(objective(start + value * search_direction)) for value in candidates]
    )
    matrix = np.column_stack((np.ones(3), candidates, candidates**2))
    step = float(middle)
    if np.linalg.cond(matrix) < 1e12:
        coefficients = np.linalg.solve(matrix, candidate_values)
        if coefficients[2] > np.finfo(np.float64).eps * max(1.0, np.max(np.abs(coefficients))):
            step = float(-coefficients[1] / (2.0 * coefficients[2]))
    if not np.isfinite(step):
        step = float(middle)
    step = float(np.clip(step, left, right))
    final_value = float(objective(start + step * search_direction))
    records.append(
        LineSearchIteration(
            iteration=0,
            search_type="quadratic_interpolation",
            step_size=step,
            point=(start + step * search_direction).copy(),
            objective=final_value,
            working_interval=(left, right),
        )
    )
    return LineSearchResult(
        step_size=step,
        iterations=tuple(records),
        converged=(right - left <= options.tolerance * max(1.0, maximum_step)),
    )


def backtracking_search(
    objective: Callable[[FloatArray], float],
    starting_point: object,
    direction: object,
    maximum_step: float,
    *,
    gradient: FloatArray | None = None,
    options: BacktrackingOptions | None = None,
) -> LineSearchResult:
    """Perform an Armijo sufficient-decrease line search."""

    options = BacktrackingOptions() if options is None else options
    start = np.asarray(starting_point, dtype=np.float64).reshape(-1)
    search_direction = np.asarray(direction, dtype=np.float64).reshape(-1)
    if maximum_step < 0.0 or not np.isfinite(maximum_step):
        raise ValueError("maximum_step must be finite and nonnegative.")
    initial = float(objective(start))
    derivative = (
        finite_difference_gradient(objective, start)
        if gradient is None
        else np.asarray(gradient, dtype=np.float64).reshape(-1)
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
    step = float(maximum_step)
    converged = False
    for iteration in range(1, options.max_iterations + 1):
        point = start + step * search_direction
        value = float(objective(point))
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
        if value <= initial + options.alpha * step * directional_derivative:
            converged = True
            break
        step *= options.beta
    return LineSearchResult(step_size=step, iterations=tuple(records), converged=converged)
