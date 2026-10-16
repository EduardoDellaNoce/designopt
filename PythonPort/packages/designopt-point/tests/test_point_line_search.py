"""Check golden-section and backtracking line searches against analytic line minima.

Controlled quadratics give known minimizers along a line and known curvature at several scales.
Each trace must pair every evaluated trial design with its recorded objective.
A failed search must return the evaluated start, not an unevaluated or worsening step.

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


def test_golden_section_bracketing_controls_expansion_and_final_evaluation() -> None:
    """New controls affect trial steps and preserve unavailable final values."""

    result = golden_section_search(
        lambda design: float((design[0] - 1.5) ** 2),
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        options=_golden_options(
            initial_step_relative_factor=0.125,
            bracketing_update_factor=3.0,
            evaluate_final_step=False,
        ),
    )

    assert result.step_size == pytest.approx(1.5, abs=1e-2)
    assert result.iterations[-1].objective is None
    bracketing_steps = [
        item.step_size for item in result.iterations if item.search_type.casefold() == "bracketing"
    ]
    assert bracketing_steps
    assert all(0.0 <= value <= 4.0 for value in bracketing_steps)
    assert all(np.diff(bracketing_steps) >= 0.0)


@pytest.mark.parametrize("direction,maximum", [(1.0, 1.0), (1e-200, 1e200), (1e200, 1e-200)])
@pytest.mark.parametrize("target", [0.25, 1.0])
def test_golden_search_preserves_equivalent_finite_lines(
    direction: float, maximum: float, target: float
) -> None:
    """Reciprocal scales reach the same analytic interior minimum or boundary endpoint."""
    result = golden_section_search(
        lambda point: float((point[0] - target) ** 2), [0.0], [direction], maximum
    )
    point = result.step_size * direction
    assert result.converged
    assert np.isfinite(point)
    assert_allclose(point, target, atol=1e-6, rtol=0.0)


def test_golden_search_keeps_actual_zero_direction_stationary() -> None:
    """An actual zero direction leaves the initial design and its recorded objective intact."""
    result = golden_section_search(lambda point: float((point[0] - 1) ** 2), [0.0], [0.0], 1.0)
    assert result.converged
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
    assert zero.iterations[0].search_type == "zero_length"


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
        gradient=np.array([-4.0]),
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
            objective, [0.0, 0.0], [1.0, 1.0], 1.0, gradient=np.array([-2.0, -2.0])
        )
    else:
        result = golden_section_search(objective, [0.0, 0.0], [1.0, 1.0], 1.0)
    assert result.converged
    assert_allclose(result.step_size, 1.0, atol=1e-6, rtol=0.0)


def test_armijo_boundary_accepts_equality_and_failed_search_retains_last_trial() -> None:
    """Exact threshold equality is accepted while rejection returns zero accepted step."""
    accepted = backtracking_search(
        lambda x: -0.3 * x[0], [0.0], [1.0], 1.0, gradient=np.array([-1.0])
    )
    assert accepted.converged
    assert accepted.step_size == pytest.approx(1.0, abs=1e-9)
    failed = backtracking_search(
        lambda x: x[0] ** 2,
        [0.0],
        [1.0],
        1.0,
        gradient=np.array([-1.0]),
        options=BacktrackingOptions(max_iterations=2, step_contraction_factor=0.5),
    )
    assert not failed.converged
    assert failed.step_size == pytest.approx(0.0, abs=1e-9)
    assert failed.last_rejected_trial is not None
    assert failed.last_rejected_trial.step_size == pytest.approx(0.5, abs=1e-9)
    assert failed.last_rejected_trial.objective == pytest.approx(0.25, abs=1e-9)


def test_exhausted_backtracking_returns_the_evaluated_start() -> None:
    """A failed trial cannot return an unevaluated, worsening step."""
    result = backtracking_search(
        lambda x: float(x[0] ** 2),
        [1.0],
        [-1.0],
        10.0,
        gradient=np.array([2.0]),
        options=BacktrackingOptions(max_iterations=1),
    )
    assert not result.converged
    assert result.step_size == pytest.approx(0.0, abs=1e-12)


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
        gradient=np.array([-2.0]),
    )
    assert rejected.step_size == pytest.approx(0.0, abs=1e-12)
    assert not rejected.converged


def test_armijo_rejects_dimension_broadcast_before_objective() -> None:
    """Armijo validates point, direction and supplied gradient before evaluation."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid line-search inputs reach the objective."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="dimensions"):
        backtracking_search(forbidden, [0, 0], [1], 1.0)
    with pytest.raises(ValueError, match="gradient"):
        backtracking_search(forbidden, [0], [1], 1.0, gradient=[1, 2])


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
        (GoldenSectionOptions, {"tolerance": 0.1}),
        (BacktrackingOptions, {"sufficient_decrease_fraction": 1.0}),
        (BacktrackingOptions, {"step_contraction_factor": 0.0}),
    ],
)
def test_line_search_options_reject_invalid_domains(
    factory: Callable[..., object], keywords: dict[str, object]
) -> None:
    """Iteration, bracketing, sectioning, and decrease controls have explicit domains."""
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)
