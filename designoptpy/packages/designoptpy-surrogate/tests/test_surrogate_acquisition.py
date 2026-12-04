# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test acquisition scores and acquisition optimizers.

An acquisition is a score used to choose the next expensive evaluation.
"""

from __future__ import annotations

from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    AcquisitionOptimizationResult,
    DirectionalLineOptimizer,
    Prediction,
    gaussian_straddle_acquisition,
    scipy_internal_acquisition_optimizer,
    scipy_uncertainty_optimizer,
)
from designoptpy.surrogate.acquisition import accepted_optimizer_designs


def test_margin_acquisition_ranks_boundary_uncertainty() -> None:
    """Margin acquisition ranks boundary proximity, and an infinite factor ranks only deviation."""
    prediction = Prediction(np.array([[-1.0], [0.0], [1.0]]), np.full((3, 1), 0.2))
    lower = np.array([0.0])
    upper = np.array([np.inf])
    # Equal deviations and factor zero make the margin the negative boundary distance.
    margin = gaussian_straddle_acquisition(prediction, lower, upper)
    assert_allclose(margin, [-1.0, 0.0, -1.0])
    # An infinite factor selects only the deviation 0.2.
    assert_allclose(gaussian_straddle_acquisition(prediction, lower, upper, np.inf), 0.2)


def test_margin_acquisition_matches_manual_scores_for_bounded_and_unbounded_limits() -> None:
    """Factor 2 adds twice the deviation to the negative boundary distance, with any limits."""
    prediction = Prediction(np.array([[-1.0], [0.5], [2.0]]), np.array([[0.1], [0.2], [0.3]]))
    # For [0, 1], the means -1, 0.5, and 2 have the boundary distances 1, 0.5, and 1.
    # Without limits, only the scaled deviations 0.2, 0.4, and 0.6 remain.
    assert_allclose(
        gaussian_straddle_acquisition(prediction, np.array([0.0]), np.array([1.0]), 2.0),
        [-0.8, -0.1, -0.4],
    )
    assert_allclose(
        gaussian_straddle_acquisition(prediction, np.array([-np.inf]), np.array([np.inf]), 2.0),
        [0.2, 0.4, 0.6],
    )


def test_gaussian_acquisition_rejects_reversed_limits_and_negative_exploration() -> None:
    """Reversed limits and a negative exploration factor raise instead of producing scores."""
    prediction = Prediction(np.zeros((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="must not exceed"):
        gaussian_straddle_acquisition(prediction, np.array([2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="exploration_factor"):
        gaussian_straddle_acquisition(prediction, np.array([0.0]), np.array([1.0]), -1.0)


def test_gaussian_acquisition_rejects_unavailable_uncertainty() -> None:
    """Missing predictive uncertainty raises instead of acting as zero uncertainty."""
    with pytest.raises(ValueError, match="uncertainty"):
        gaussian_straddle_acquisition(
            Prediction(np.array([[0.1]])), np.array([-np.inf]), np.array([0.4])
        )


def test_acquisition_rejects_nontext_named_uncertainty_option() -> None:
    """A nontext ``uncertainty_kind`` raises ``TypeError`` before any metadata comparison."""
    prediction = Prediction(np.array([[0.0]]), np.array([[0.5]]), "latent")
    with pytest.raises(TypeError, match="uncertainty_kind"):
        gaussian_straddle_acquisition(
            prediction,
            np.array([0.0]),
            np.array([1.0]),
            uncertainty_kind=np.array(["latent", "response"]),
        )


def test_nonconvergence_policy_separates_useful_candidates_and_status() -> None:
    """Iteration-limited candidates stay usable unless the nonconvergence policy is an error."""
    result = AcquisitionOptimizationResult([[0.75]], [0.0], False, "iteration_limit", 2, 1)
    assert_allclose(accepted_optimizer_designs(result, Box([0.0], [1.0])), [[0.75]], atol=1e-12)
    with pytest.raises(RuntimeError, match="acquisition_nonconvergence"):
        accepted_optimizer_designs(result, Box([0.0], [1.0]), nonconvergence="error")
    with pytest.raises(ValueError, match="bounds"):
        accepted_optimizer_designs(AcquisitionOptimizationResult([[2.0]]), Box([0.0], [1.0]))


@pytest.mark.parametrize("backend", ["uncertainty", "internal", "directional"])
def test_builtin_optimizers_report_useful_iteration_limited_candidates(backend: str) -> None:
    """Each iteration-limited optimizer keeps bounded candidates, work counts, and status codes."""
    box = Box([0.0], [1.0])
    starts = np.array([[0.1]])
    rng = np.random.default_rng(1)

    def acquisition(designs: np.ndarray) -> np.ndarray:
        """Return a smooth acquisition whose optimum is away from the start."""
        return np.sin(8.0 * designs[:, 0])

    if backend == "uncertainty":
        result = scipy_uncertainty_optimizer(acquisition, box, starts, rng, options={"maxiter": 0})
    elif backend == "internal":
        result = scipy_internal_acquisition_optimizer(
            acquisition, box, starts[0], None, rng, options={"maxiter": 1}
        )
    else:
        result = DirectionalLineOptimizer(maximum_iterations=1)(acquisition, box, starts, rng)
    assert result.converged is False
    assert result.status_codes
    assert result.predictor_rows > 0
    assert np.all(box.classify(accepted_optimizer_designs(result, box))[0])


@pytest.mark.parametrize("backend", ["uncertainty", "internal"])
def test_scipy_optimizers_return_the_only_design_of_a_fixed_box(backend: str) -> None:
    """Both SciPy optimizers return the single design of a fixed box and no iteration count."""
    box = Box([0.5], [0.5])
    rng = np.random.default_rng(0)

    def acquisition(designs: np.ndarray) -> np.ndarray:
        """Return a constant acquisition value for every design."""
        return np.ones(designs.shape[0])

    if backend == "uncertainty":
        result = scipy_uncertainty_optimizer(acquisition, box, np.array([[0.5]]), rng)
    else:
        result = scipy_internal_acquisition_optimizer(acquisition, box, np.array([0.5]), None, rng)
    assert_allclose(result.designs, [[0.5]], atol=0.0)
    # SciPy skips the solve when every bound is fixed and reports no iteration count.
    assert result.optimizer_iterations is None


def test_internal_optimizer_rejects_a_method_that_ignores_constraints() -> None:
    """A constrained request with L-BFGS-B fails before the acquisition is evaluated."""

    def acquisition(designs: np.ndarray) -> Never:
        """Fail if the optimizer evaluates the acquisition."""
        raise AssertionError("acquisition was evaluated")

    with pytest.raises(ValueError, match="ignores constraints"):
        scipy_internal_acquisition_optimizer(
            acquisition,
            Box([0.0], [1.0]),
            np.array([0.5]),
            lambda designs: designs[:, 0] - 0.25,
            np.random.default_rng(0),
            method="L-BFGS-B",
        )


def test_scipy_acquisition_optimizer_projects_a_failed_endpoint_into_the_box() -> None:
    """A failed solve outside the box returns the nearest box point as unconverged, not an error."""
    # No box point meets 2 - x <= 0, so COBYLA stops at x = 1.5 with success=False.
    result = scipy_internal_acquisition_optimizer(
        lambda designs: designs[:, 0],
        Box(np.array([0.0]), np.array([1.0])),
        np.array([0.5]),
        lambda designs: 2.0 - designs[:, 0],
        np.random.default_rng(0),
        method="COBYLA",
    )
    # The nearest box point is 1, with acquisition 1, so the objective is -1.
    assert_allclose(result.designs, [[1.0]])
    assert result.objective is not None
    assert_allclose(result.objective, [-1.0])
    assert result.converged is False
    assert result.termination_reason == "nonconvergence"


def _row_wise_acquisition(designs: np.ndarray) -> np.ndarray:
    """Return a smooth acquisition whose batched and one-row calls give the same bits."""
    # Elementwise arithmetic and a sum along each row make every row independent.
    return np.sin(3.0 * designs[:, 0]) * np.cos(2.0 * designs[:, 2]) - 0.3 * np.sum(
        designs**2, axis=1
    )


@pytest.mark.parametrize("backend", ["uncertainty", "internal"])
def test_batched_gradient_reproduces_scipy_forward_differences(backend: str) -> None:
    """The batched gradient gives SciPy's solve path with fewer calls and exact row counts."""
    box = Box(np.zeros(3), np.ones(3))
    rng = np.random.default_rng(0)
    # Some starts lie on a bound, where SciPy reverses or shortens the difference step.
    starts = np.array([[0.2, 0.7, 0.4], [0.0, 1.0, 0.5], [1.0, 0.3, 1.0]])
    call_sizes: list[int] = []

    def recorded(designs: np.ndarray) -> np.ndarray:
        """Record the row count of each call and evaluate the row-wise acquisition."""
        call_sizes.append(designs.shape[0])
        return _row_wise_acquisition(designs)

    def solve(**options: bool) -> list[AcquisitionOptimizationResult]:
        """Run the selected optimizer from every start."""
        if backend == "uncertainty":
            return [scipy_uncertainty_optimizer(recorded, box, starts, rng, **options)]
        return [
            scipy_internal_acquisition_optimizer(
                recorded, box, start, lambda designs: designs[:, 1] - 0.6, rng, **options
            )
            for start in starts
        ]

    plain = solve()
    plain_calls = len(call_sizes)
    call_sizes.clear()
    batched = solve(batched_gradient=True)
    # The row-wise acquisition makes the batched gradient equal SciPy's, so the paths match.
    for reference, result in zip(plain, batched, strict=True):
        assert np.array_equal(reference.designs, result.designs)
        assert reference.objective is not None and result.objective is not None
        assert np.array_equal(reference.objective, result.objective)
        assert reference.optimizer_iterations == result.optimizer_iterations
        assert reference.status_codes == result.status_codes
        assert reference.converged == result.converged
    # Each batched call holds one row, or the point and one moved row per coordinate.
    assert set(call_sizes) <= {1, 4}
    assert sum(call_sizes) == sum(result.predictor_rows or 0 for result in batched)
    assert len(call_sizes) < plain_calls
    # SLSQP also predicts the point itself per gradient; L-BFGS-B predicts SciPy's rows.
    if backend == "uncertainty":
        assert batched[0].predictor_rows == plain[0].predictor_rows


def test_batched_gradient_rejects_a_method_with_another_difference_rule() -> None:
    """A batched gradient with Nelder-Mead fails before the acquisition is evaluated."""

    def acquisition(designs: np.ndarray) -> Never:
        """Fail if the optimizer evaluates the acquisition."""
        raise AssertionError("acquisition was evaluated")

    box = Box([0.0], [1.0])
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="batched_gradient"):
        scipy_uncertainty_optimizer(
            acquisition, box, np.array([[0.5]]), rng, method="Nelder-Mead", batched_gradient=True
        )
    with pytest.raises(ValueError, match="batched_gradient"):
        scipy_internal_acquisition_optimizer(
            acquisition,
            box,
            np.array([0.5]),
            None,
            rng,
            method="Nelder-Mead",
            batched_gradient=True,
        )


def test_directional_line_optimizer_refines_acquisition_starts() -> None:
    """A positive ray from -0.8 reaches the maximum of -(x - 0.3)² at x = 0.3."""
    optimizer = DirectionalLineOptimizer(
        direction_sampler=lambda count, dimension, rng: np.ones((count, dimension))
    )
    result = optimizer(
        lambda designs: -((designs[:, 0] - 0.3) ** 2),
        Box(np.array([-1.0]), np.array([1.0])),
        np.array([[-0.8]]),
        np.random.default_rng(2),
    )
    assert_allclose(result.designs, [[0.3]], atol=1e-5)


@pytest.mark.parametrize("magnitude", [1.0, 1e308, 1e-308])
@pytest.mark.parametrize("read_only", [False, True])
def test_direction_scaling_preserves_the_bounded_maximum_and_buffer(
    magnitude: float, read_only: bool
) -> None:
    """Finite direction scaling changes neither the bounded maximum nor caller directions."""
    directions = np.array([[magnitude]])
    directions.flags.writeable = not read_only
    result = DirectionalLineOptimizer(direction_sampler=lambda *_: directions)(
        lambda designs: designs[:, 0],
        Box([0], [1]),
        np.array([[0.25]]),
        np.random.default_rng(1),
    )
    # A positive direction multiple traces the same bounded ray after normalization.
    assert result.converged
    assert_allclose(result.designs, [[1.0]], atol=1e-5)
    assert_allclose(directions / magnitude, [[1.0]], atol=1e-12)
