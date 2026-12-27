# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Spectral projection, nonmonotone acceptance and stationarity evidence."""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods.spectral_projected_gradient import (
    SpectralProjectedGradientIteration,
    SpectralProjectedGradientOptions,
    spectral_projected_gradient,
)
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def test_active_bound_requires_gradient_units_even_in_a_narrow_box() -> None:
    """A tiny feasible step alone must not certify stationarity."""
    upper = np.array([1e-12, 1.0])
    target = np.array([1.0, 0.5])
    rows = 0

    def quadratic(points: FloatArray) -> FloatArray:
        nonlocal rows
        assert np.all((points >= 0.0) & (points <= upper))
        rows += len(points)
        return 0.5 * np.sum((points - target) ** 2, axis=1)

    problem = OptimizationProblem.from_bounds(
        objective=quadratic, initial_design=[0.0, 0.5], lower=[0.0, 0.0], upper=upper
    )
    result = spectral_projected_gradient(
        problem,
        options=SpectralProjectedGradientOptions(max_iterations=1),
        gradient_function=lambda _, x: x - target,
    )
    assert result.status is OptimizationStatus.CONVERGED and result.success
    np.testing.assert_array_equal(result.point, [1e-12, 0.5])
    assert result.projected_gradient_norm == 0.0
    assert result.counts.objective == rows == 2
    assert result.counts.gradient == 2


def _diagonal_quadratic() -> OptimizationProblem:
    """Return a quadratic whose two curvatures lead to different spectral estimates."""
    return OptimizationProblem.from_bounds(
        objective=lambda x: 0.5 * x[:, 0] ** 2 + 3.0 * x[:, 1] ** 2,
        initial_design=[10.0, 1.0],
        lower=[-np.inf, -np.inf],
        upper=[np.inf, np.inf],
    )


def test_nonmonotone_reference_includes_only_recent_accepted_values() -> None:
    """The search window must ignore rejected trials and survive history thinning."""
    for memory in (1, 2):
        result = spectral_projected_gradient(
            _diagonal_quadratic(),
            options=SpectralProjectedGradientOptions(
                memory=memory, max_iterations=2, history_limit=1
            ),
            gradient_function=lambda _, x: x * [1.0, 6.0],
        )
        (second,) = result.history
        assert isinstance(second, SpectralProjectedGradientIteration)
        # A half step reaches (5, -2) with merit 24.5. The initial merit was 53.
        np.testing.assert_array_equal(second.starting_point, [5.0, -2.0])
        assert second.spectral_step == pytest.approx(34 / 79)
        assert second.line_search is not None
        assert second.line_search.n_evaluations == (1 if memory == 2 else 2)
        if memory == 2:
            assert second.reference_value == 53.0
            assert 24.5 < second.objective_value < 53.0
            assert second.step_size == 1.0
        else:
            assert second.reference_value == 24.5
            assert second.objective_value < 24.5
            assert second.step_size == 0.5


def test_alternating_step_uses_both_secant_fits() -> None:
    """The second update must use the gradient-change norm when alternating."""
    result = spectral_projected_gradient(
        _diagonal_quadratic(),
        options=SpectralProjectedGradientOptions(spectral_step="alternating", max_iterations=3),
        gradient_function=lambda _, x: x * [1.0, 6.0],
    )
    _, second, third = result.history
    assert isinstance(second, SpectralProjectedGradientIteration)
    assert isinstance(third, SpectralProjectedGradientIteration)
    # The second displacement is proportional to (-5, 12), the gradient change to (-5, 72).
    assert second.spectral_step == pytest.approx(34 / 79)
    assert third.spectral_step == pytest.approx(889 / 5209)


def test_zero_curvature_uses_maximum_spectral_step() -> None:
    """A linear objective must permit another step without division by zero."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: -x[:, 0],
        initial_design=[0.0],
        lower=[0.0],
        upper=[4.0],
    )
    result = spectral_projected_gradient(
        problem,
        options=SpectralProjectedGradientOptions(max_spectral_step=3.0),
        gradient_function=lambda _, x: -np.ones_like(x),
    )
    _, second = result.history
    assert isinstance(second, SpectralProjectedGradientIteration)
    assert second.spectral_step == 3.0
    assert result.success and result.objective_value == -4.0


def test_row_cap_denies_stationarity_pass_after_a_move() -> None:
    """A denied gradient must clear the old norm and preserve the accepted step."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: 0.5 * x[:, 0] ** 2,
        initial_design=[1.0],
        lower=[-2.0],
        upper=[2.0],
    )
    result = spectral_projected_gradient(
        problem,
        options=SpectralProjectedGradientOptions(
            max_evaluations=4, evaluation_batch_size=None, retain_derivative_records=True
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 1
    assert result.counts.objective == 4 and result.counts.gradient == 1
    (first,) = result.history
    assert isinstance(first, SpectralProjectedGradientIteration)
    assert first.gradient_record is not None and first.gradient_record.evaluations == 2
    assert result.projected_gradient_norm is None
    assert abs(result.point[0]) < 1e-9
    assert result.problem is problem


def test_window_length_must_be_positive() -> None:
    """Reject an empty window before taking its maximum."""
    with pytest.raises(ValueError, match="memory"):
        SpectralProjectedGradientOptions(memory=0)
