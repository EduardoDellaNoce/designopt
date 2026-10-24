"""Check golden-section and backtracking line searches against analytic line minima.

Controlled quadratics give known minimizers along a line and known curvature at several scales.
Each trace must pair every evaluated trial design with its recorded objective.
A failed search must return the evaluated start, not an unevaluated or worsening step.
Both searches start at the absolute first trial ``initial_step``; both can keep their trials,
and backtracking also its derivative probes, inside a box.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import (
    BacktrackingOptions,
    Bounds,
    GoldenSectionOptions,
    backtracking_search,
    golden_section_search,
)


def _golden_options(**changes: object) -> GoldenSectionOptions:
    """Construct accurate options while allowing one-test overrides."""

    values: dict[str, object] = {
        "initial_step_relative_factor": 0.1,
        "sectioning_relative_tolerance": 1e-4,
        "max_iterations": 40,
    }
    values.update(changes)
    return GoldenSectionOptions(**values)  # type: ignore[arg-type]


def test_golden_section_finds_quadratic_minimum_and_retains_all_phases() -> None:
    """Captured quadratic targets retain their analytic minima and admissible trace."""

    def captured_quadratic(target: float) -> Callable[[np.ndarray], float]:
        """Bind a target in a callable that the Python search evaluates."""

        def objective(design: np.ndarray) -> float:
            """Evaluate the quadratic with the captured target."""
            return float((design[0] - target) ** 2)

        return objective

    for target in (2.0, 1.5):
        objective = captured_quadratic(target)
        result = golden_section_search(
            objective, np.array([0.0]), np.array([1.0]), 4.0, options=_golden_options()
        )
        assert result.step_size == pytest.approx(target, abs=1e-2)
        assert objective(np.array([result.step_size])) < 1e-4
        assert result.iterations
        assert all(0.0 <= item.step_size <= 4.0 for item in result.iterations)


def test_golden_section_respects_maximum_step() -> None:
    """A minimizer beyond the admissible line returns the maximum step."""

    result = golden_section_search(
        lambda design: float((design[0] - 10.0) ** 2),
        np.array([0.0]),
        np.array([1.0]),
        3.0,
        options=_golden_options(),
    )

    assert result.step_size >= 0.0
    assert result.step_size <= 3.0
    assert result.step_size == pytest.approx(3.0, abs=1e-2)


def test_golden_section_retains_scaled_quadratic_curvature() -> None:
    """Objective scaling below machine epsilon does not disable quadratic interpolation."""

    result = golden_section_search(
        lambda design: float(1e-20 * (design[0] - 2.0) ** 2),
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        options=_golden_options(),
    )

    assert result.step_size == pytest.approx(2.0, abs=1e-10)


@pytest.mark.parametrize(("initial_step", "first_trial"), [(0.125, 0.125), (10.0, 0.5)])
def test_golden_section_bracketing_controls_expansion_and_evaluates_the_returned_step(
    initial_step: float, first_trial: float
) -> None:
    """The first trial is initial_step when it fits, otherwise a fraction of the line.

    On [0, 4] the trial 0.125 fits. The trial 10 does not, so the search starts at
    0.125 * 4 = 0.5. Expansion by three then brackets the minimum 1.5, and the last record holds
    the evaluated returned step.
    """

    def objective(design: FloatArray) -> float:
        """Evaluate the shifted quadratic with its minimum at 1.5."""
        return float((design[0] - 1.5) ** 2)

    result = golden_section_search(
        objective,
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        options=_golden_options(
            initial_step=initial_step,
            initial_step_relative_factor=0.125,
            bracketing_update_factor=3.0,
        ),
    )

    assert result.converged
    assert result.step_size == pytest.approx(1.5, abs=1e-2)
    final = result.iterations[-1]
    assert final.step_size == result.step_size
    assert final.objective == pytest.approx(objective(final.point), abs=1e-15)
    bracketing_steps = [
        item.step_size for item in result.iterations if item.search_type.casefold() == "bracketing"
    ]
    assert bracketing_steps[1] == pytest.approx(first_trial, abs=1e-15)
    assert all(0.0 <= value <= 4.0 for value in bracketing_steps)
    assert all(np.diff(bracketing_steps) >= 0.0)


def test_golden_section_rejects_a_step_without_strict_decrease() -> None:
    """An increasing line has no lower value, so the search returns step zero, rejected.

    Every positive trial of f = t lies above f(0) = 0, so the evaluated returned step cannot be
    strictly lower than the start. The search rejects it and keeps it as the last rejected
    trial.
    """
    result = golden_section_search(lambda design: float(design[0]), [0.0], [1.0], 1.0)
    assert not result.converged
    assert result.step_size == 0.0
    trial = result.last_rejected_trial
    assert trial is not None
    assert trial.search_type == "quadratic_interpolation"
    assert trial.objective is not None
    assert trial.objective >= 0.0


def test_golden_section_accepts_an_infinite_maximum_step() -> None:
    """A ray without a restricting bound expands from the unit step to bracket t = 10."""
    result = golden_section_search(
        lambda design: float((design[0] - 10.0) ** 2), [0.0], [1.0], np.inf
    )
    assert result.converged
    assert result.step_size == pytest.approx(10.0, abs=1e-8)


@pytest.mark.parametrize("direction,maximum", [(1.0, 1.0), (1e-200, 1e200), (1e200, 1e-200)])
@pytest.mark.parametrize("target", [0.25, 1.0])
def test_golden_search_preserves_equivalent_finite_lines(
    direction: float, maximum: float, target: float
) -> None:
    """Reciprocal scales reach the same analytic interior minimum or boundary endpoint.

    A first trial at the full line, ``initial_step = maximum``, scales with the line, so every
    pair samples the same designs. The default absolute first trial 1 would instead move only
    1e-200 along the direction 1e-200, where the objective cannot resolve any change.
    """
    result = golden_section_search(
        lambda point: float((point[0] - target) ** 2),
        [0.0],
        [direction],
        maximum,
        options=GoldenSectionOptions(initial_step=maximum),
    )
    point = result.step_size * direction
    assert result.converged
    assert np.isfinite(point)
    assert_allclose(point, target, atol=1e-6, rtol=0.0)


def test_golden_search_keeps_actual_zero_direction_stationary() -> None:
    """An actual zero direction leaves the initial design and its recorded objective intact.

    No positive step exists, so the search holds no evidence of decrease and does not accept.
    """
    result = golden_section_search(lambda point: float((point[0] - 1) ** 2), [0.0], [0.0], 1.0)
    assert not result.converged
    assert_allclose(result.step_size, 0.0, atol=1e-12)
    assert_allclose(result.iterations[-1].point, [0.0], atol=1e-12)
    assert_allclose(result.iterations[-1].objective, 1.0, atol=1e-12)


def test_golden_section_zero_length_returns_zero_step() -> None:
    """A zero admissible line length retains the explicit zero-length outcome."""

    def objective(point: np.ndarray) -> float:
        """Evaluate a controlled shifted quadratic."""
        return float((point[0] - 1.0) ** 2)

    zero = golden_section_search(objective, np.array([0.0]), np.array([1.0]), 0.0)
    assert zero.step_size == pytest.approx(0.0, abs=1e-12)
    assert not zero.converged
    assert zero.iterations[0].search_type == "zero_length"
    # The start is the only admissible point, so it is the rejected zero step.
    rejected = zero.last_rejected_trial
    assert rejected is not None
    assert rejected.step_size == 0.0
    assert_allclose(rejected.point, [0.0])


def test_line_searches_find_descent_step_and_record_work() -> None:
    """Golden-section and Armijo searches produce inspectable evaluation traces."""

    def objective(point: np.ndarray) -> float:
        return float((point[0] - 2.0) ** 2)

    golden = golden_section_search(objective, np.array([0.0]), np.array([1.0]), 4.0)
    backtracking = backtracking_search(
        objective,
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        directional_derivative=-4.0,
        options=BacktrackingOptions(sufficient_decrease_fraction=0.3),
    )
    assert golden.step_size == pytest.approx(2.0, abs=5e-5)
    assert golden.converged
    assert objective(np.array([golden.step_size])) < 1e-8
    for search in (golden, backtracking):
        assert search.iterations
        for record in search.iterations:
            assert_allclose(record.point, [record.step_size], atol=1e-12)
            assert record.objective is not None
            assert record.objective == pytest.approx(objective(record.point), abs=5e-11)
    assert backtracking.step_size > 0.0
    assert backtracking.converged
    assert objective(np.array([backtracking.step_size])) <= (
        4.0 - 0.3 * backtracking.step_size * 4.0 + 1e-12
    )


@pytest.mark.parametrize("backtracking", [False, True])
def test_line_search_objective_receives_one_design_vector(backtracking: bool) -> None:
    """The scalar interface supplies one vector at every evaluated trial design."""

    def objective(point: FloatArray) -> float:
        """Reject a matrix interface and evaluate a known two-dimensional quadratic."""
        if point.shape != (2,):
            raise ValueError("design vector")
        return float(np.sum((point - 1.0) ** 2))

    if backtracking:
        result = backtracking_search(
            objective, [0.0, 0.0], [1.0, 1.0], 1.0, directional_derivative=-4.0
        )
    else:
        result = golden_section_search(objective, [0.0, 0.0], [1.0, 1.0], 1.0)
    assert result.converged
    assert_allclose(result.step_size, 1.0, atol=1e-6, rtol=0.0)


def test_armijo_boundary_accepts_equality_and_failed_search_retains_last_trial() -> None:
    """Exact threshold equality is accepted while rejection returns zero accepted step."""
    accepted = backtracking_search(
        lambda x: -0.3 * x[0], [0.0], [1.0], 1.0, directional_derivative=-1.0
    )
    assert accepted.converged
    assert accepted.step_size == pytest.approx(1.0, abs=1e-9)
    failed = backtracking_search(
        lambda x: x[0] ** 2,
        [0.0],
        [1.0],
        1.0,
        directional_derivative=-1.0,
        options=BacktrackingOptions(max_iterations=2, step_contraction_factor=0.5),
    )
    assert not failed.converged
    assert failed.step_size == pytest.approx(0.0, abs=1e-9)
    assert failed.last_rejected_trial is not None
    assert failed.last_rejected_trial.step_size == pytest.approx(0.5, abs=1e-9)
    assert failed.last_rejected_trial.objective == pytest.approx(0.25, abs=1e-9)


def test_exhausted_backtracking_returns_the_evaluated_start() -> None:
    """A failed trial cannot return an unevaluated, worsening step.

    The first trial ``min(initial_step, maximum_step) = 10`` moves x**2 from 1 to 81, so the
    only permitted trial fails.
    """
    result = backtracking_search(
        lambda x: float(x[0] ** 2),
        [1.0],
        [-1.0],
        10.0,
        directional_derivative=-2.0,
        options=BacktrackingOptions(max_iterations=1, initial_step=10.0),
    )
    assert not result.converged
    assert result.step_size == pytest.approx(0.0, abs=1e-12)


def test_backtracking_starts_at_the_unit_step() -> None:
    """The default first trial is min(1, maximum_step), the natural Newton step.

    Along (t - 2)**2 with maximum 10, the unit trial already meets the Armijo condition.
    """
    result = backtracking_search(
        lambda x: float((x[0] - 2.0) ** 2), [0.0], [1.0], 10.0, directional_derivative=-4.0
    )
    assert result.converged
    assert result.step_size == 1.0
    assert result.iterations[1].step_size == 1.0


def test_backtracking_keeps_trials_and_probes_inside_bounds() -> None:
    """With bounds, the box limits the line and the finite-difference probes.

    From x = 0.5 in [0, 1] the box shortens the step limit 10 to 0.5. The objective rejects
    every design outside the box, so any probe or trial outside it would raise. The supplied
    start value replaces the evaluation at the start.
    """
    calls: list[float] = []

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 2)**2 only inside the declared domain [0, 1]."""
        assert 0.0 <= point[0] <= 1.0
        calls.append(float(point[0]))
        return float((point[0] - 2.0) ** 2)

    result = backtracking_search(
        objective,
        [0.5],
        [1.0],
        10.0,
        starting_value=2.25,
        bounds=Bounds([0.0], [1.0]),
    )
    assert result.converged
    assert result.step_size == 0.5
    assert 0.5 not in calls


def test_golden_section_bounds_keep_rounded_trials_inside_the_box() -> None:
    """With bounds, golden-section search evaluates only designs inside the box.

    From x = -0.34053656700181567 along d = 0.9792650049457704, the step limit to the upper
    bound u = 2.5768574068568086 is t = (u - x) / d. The rounded x + t * d lands one unit in the
    last place above u. The decreasing objective -x drives the search to that limit. The box
    shortens the supplied maximum 10 to t and clips the trials at t onto u.
    """
    lower, upper = -1.0, 2.5768574068568086
    start, direction = -0.34053656700181567, 0.9792650049457704
    limit = (upper - start) / direction
    assert start + limit * direction > upper

    def objective(point: FloatArray) -> float:
        """Evaluate -x only inside the declared domain [lower, upper]."""
        assert lower <= point[0] <= upper
        return -float(point[0])

    result = golden_section_search(
        objective, [start], [direction], 10.0, bounds=Bounds([lower], [upper])
    )
    assert result.converged
    assert result.step_size == limit
    assert result.iterations[-1].point[0] == upper


def test_backtracking_rejects_a_non_descent_direction() -> None:
    """An ascent direction returns zero accepted step without convergence."""

    def objective(point: np.ndarray) -> float:
        """Evaluate a controlled shifted quadratic."""
        return float((point[0] - 1.0) ** 2)

    rejected = backtracking_search(
        objective,
        np.array([0.0]),
        np.array([-1.0]),
        1.0,
        directional_derivative=2.0,
    )
    assert rejected.step_size == pytest.approx(0.0, abs=1e-12)
    assert not rejected.converged


def test_armijo_rejects_dimension_broadcast_before_objective() -> None:
    """Armijo validates point, direction, and bounds before evaluation."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid line-search inputs reach the objective."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="dimensions"):
        backtracking_search(forbidden, [0, 0], [1], 1.0)
    with pytest.raises(ValueError, match="bounds"):
        backtracking_search(forbidden, [0], [1], 1.0, bounds=Bounds([0.0, 0.0], [1.0, 1.0]))


@pytest.mark.parametrize(
    ("factory", "keywords"),
    [
        (GoldenSectionOptions, {"max_iterations": 0}),
        (GoldenSectionOptions, {"max_iterations": True}),
        (GoldenSectionOptions, {"initial_step_relative_factor": 0.0}),
        (GoldenSectionOptions, {"initial_step_relative_factor": 1.1}),
        (GoldenSectionOptions, {"bracketing_update_factor": 1.0}),
        (GoldenSectionOptions, {"sectioning_relative_tolerance": 0.0}),
        (GoldenSectionOptions, {"sectioning_relative_tolerance": np.inf}),
        (GoldenSectionOptions, {"sectioning_relative_tolerance": 1.5}),
        (GoldenSectionOptions, {"tolerance": 0.1}),
        (GoldenSectionOptions, {"initial_step": 0.0}),
        (BacktrackingOptions, {"sufficient_decrease_fraction": 1.0}),
        (BacktrackingOptions, {"step_contraction_factor": 0.0}),
        (BacktrackingOptions, {"initial_step": np.inf}),
    ],
)
def test_line_search_options_reject_invalid_domains(
    factory: Callable[..., object], keywords: dict[str, object]
) -> None:
    """Iteration, bracketing, sectioning, and decrease controls have explicit domains."""
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)
