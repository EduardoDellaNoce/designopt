"""Test acquisition scores, misclassification probabilities, and acquisition optimizers.

An acquisition is a score used to choose the next expensive evaluation.
Normal-distribution tail areas and boundary distances give the expected scores.
Smooth one-dimensional objectives give known bounded optima.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import ndtr

from designopt.core.geometry import Box
from designopt.surrogate import (
    AcquisitionOptimizationResult,
    DirectionalLineOptimizer,
    Prediction,
    gaussian_misclassification_acquisition,
    gaussian_misclassification_probability,
    scipy_internal_acquisition_optimizer,
    scipy_uncertainty_optimizer,
)
from designopt.surrogate.acquisition import accepted_optimizer_designs


def test_margin_and_probability_acquisitions_rank_boundary_uncertainty() -> None:
    """The margin score and the misclassification probability both peak at the limit.

    With equal deviations and factor zero, the margin is the negative boundary distance.
    Positive infinity as the factor selects only the deviation 0.2.
    For the interval [-1, 1] and unit deviation, the inside mean 0 has risk 2 * Phi(-1).
    The outside mean 2 has the inside probability Phi(-1) - Phi(-3) as its risk.
    Phi is the standard normal cumulative distribution function.
    """
    prediction = Prediction(np.array([[-1.0], [0.0], [1.0]]), np.full((3, 1), 0.2))
    lower = np.array([0.0])
    upper = np.array([np.inf])
    margin = gaussian_misclassification_acquisition(prediction, lower, upper)
    probability = gaussian_misclassification_probability(prediction, lower, upper)
    assert_allclose(margin, [-1.0, 0.0, -1.0])
    assert int(np.argmax(probability)) == 1
    assert_allclose(gaussian_misclassification_acquisition(prediction, lower, upper, np.inf), 0.2)
    two_sided = gaussian_misclassification_probability(
        Prediction(np.array([[0.0], [2.0]]), np.ones((2, 1))),
        np.array([-1.0]),
        np.array([1.0]),
    )
    assert_allclose(two_sided, [0.31731050786291415, 0.15730535589982697])


def test_margin_acquisition_matches_manual_scores_for_bounded_and_unbounded_limits() -> None:
    """Factor 2 adds twice the deviation to the negative nearest-boundary distance.

    For [0, 1], the means -1, 0.5, and 2 have distances 1, 0.5, and 1.
    Without limits, only the scaled deviations 0.2, 0.4, and 0.6 remain.
    """
    prediction = Prediction(np.array([[-1.0], [0.5], [2.0]]), np.array([[0.1], [0.2], [0.3]]))
    assert_allclose(
        gaussian_misclassification_acquisition(prediction, np.array([0.0]), np.array([1.0]), 2.0),
        [-0.8, -0.1, -0.4],
    )
    assert_allclose(
        gaussian_misclassification_acquisition(
            prediction, np.array([-np.inf]), np.array([np.inf]), 2.0
        ),
        [0.2, 0.4, 0.6],
    )


def test_gaussian_acquisition_rejects_reversed_limits_and_negative_exploration() -> None:
    """Invalid acquisition parameters fail independently of score arithmetic."""
    prediction = Prediction(np.zeros((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="must not exceed"):
        gaussian_misclassification_acquisition(prediction, np.array([2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="exploration_factor"):
        gaussian_misclassification_acquisition(prediction, np.array([0.0]), np.array([1.0]), -1.0)


@pytest.mark.parametrize(
    "acquisition", [gaussian_misclassification_acquisition, gaussian_misclassification_probability]
)
def test_gaussian_acquisition_rejects_unavailable_uncertainty(
    acquisition: Callable[..., np.ndarray],
) -> None:
    """A missing uncertainty capability cannot masquerade as zero acquisition."""
    with pytest.raises(ValueError, match="uncertainty"):
        acquisition(Prediction(np.array([[0.1]])), np.array([-np.inf]), np.array([0.4]))


def test_acquisition_rejects_nontext_named_uncertainty_option() -> None:
    """Raw forwarded options are validated before comparing metadata."""
    prediction = Prediction(np.array([[0.0]]), np.array([[0.5]]), "latent")
    with pytest.raises(ValueError, match="uncertainty_kind"):
        gaussian_misclassification_acquisition(
            prediction,
            np.array([0.0]),
            np.array([1.0]),
            uncertainty_kind=np.array(["latent", "response"]),
        )


@pytest.mark.parametrize(
    "mean,lower,upper", [(0.0, -np.inf, 0.0), (0.0, 0.0, 0.0), (0.5, 0.0, 1.0), (2.0, 0.0, 1.0)]
)
def test_deterministic_gaussian_classification_has_zero_risk(
    mean: float, lower: float, upper: float
) -> None:
    """A zero-deviation value is classified correctly, even on an inclusive boundary."""
    probability = gaussian_misclassification_probability(
        Prediction(np.array([[mean]]), np.zeros((1, 1))), np.array([lower]), np.array([upper])
    )
    assert_allclose(probability, [0], atol=1e-12)


def test_mixed_gaussian_uncertainty_ignores_deterministic_boundary_channel() -> None:
    """One stochastic centered output gives risk 0.5 beside an exact boundary output."""
    prediction = Prediction(np.array([[0.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert_allclose(
        gaussian_misclassification_probability(
            prediction, np.array([-np.inf, -np.inf]), np.array([0.0, 0.0])
        ),
        [0.5],
        atol=1e-12,
    )


def test_tail_interval_probability_preserves_representable_mass() -> None:
    """Positive and negative Gaussian tail intervals retain the same tiny weight."""
    prediction = Prediction([[0.0]], [[1.0]])
    positive = gaussian_misclassification_probability(prediction, np.array([9.0]), np.array([10.0]))
    negative = gaussian_misclassification_probability(
        prediction, np.array([-10.0]), np.array([-9.0])
    )
    assert positive[0] > 1e-20
    assert_allclose(positive, negative, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scale", [1.0, 2.0**-1024])
def test_misclassification_probability_is_invariant_to_a_binary_scale(scale: float) -> None:
    """Scaling the mean, limits, and deviation by a power of two keeps the probability.

    The mean 0 lies inside [-s, 2s] with deviation s, so the risk is the probability of
    falling outside: Phi(-1) + Phi(-2). The scale 2**-1024 makes s subnormal, below the
    smallest normal float64 2**-1022. Powers of two scale exactly, so both scales give
    the standardized distances -1 and 2.
    """
    probability = gaussian_misclassification_probability(
        Prediction(np.array([[0.0]]), np.array([[scale]])),
        np.array([-scale]),
        np.array([2.0 * scale]),
    )
    assert_allclose(probability, [ndtr(-1.0) + ndtr(-2.0)], rtol=1e-12, atol=0.0)


def test_gaussian_inside_complement_retains_multioutput_far_tail_mass() -> None:
    """Each output falls below -9 with the standard normal probability Phi(-9).

    The risk 1 - (1 - Phi(-9)) ** 2 equals 2 * Phi(-9) in double precision.
    """
    result = gaussian_misclassification_probability(
        Prediction([[0.0, 0.0]], [[1.0, 1.0]]), np.array([-9.0, -9.0]), np.array([np.inf, np.inf])
    )
    assert_allclose(result, [2.257176811907665e-19], rtol=1e-12, atol=0.0)


def test_nonconvergence_policy_separates_useful_candidates_and_status() -> None:
    """Iteration-limit results remain usable under a deliberate selection policy."""
    result = AcquisitionOptimizationResult([[0.75]], [0.0], False, "iteration_limit", 2, 1)
    assert_allclose(accepted_optimizer_designs(result, Box([0.0], [1.0])), [[0.75]], atol=1e-12)
    with pytest.raises(RuntimeError, match="acquisition_nonconvergence"):
        accepted_optimizer_designs(result, Box([0.0], [1.0]), nonconvergence="error")
    with pytest.raises(ValueError, match="bounds"):
        accepted_optimizer_designs(AcquisitionOptimizationResult([[2.0]]), Box([0.0], [1.0]))


@pytest.mark.parametrize("backend", ["uncertainty", "internal", "directional"])
def test_builtin_optimizers_report_useful_iteration_limited_candidates(backend: str) -> None:
    """Every maintained optimizer separates bounded output and convergence evidence."""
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
    """A box with equal bounds holds one design, and both SciPy optimizers return it.

    SciPy skips the optimization when every bound is fixed and reports no iteration
    count, so the result reports the count as unavailable.
    """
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
    assert result.optimizer_iterations is None


def test_internal_optimizer_rejects_a_method_that_ignores_constraints() -> None:
    """L-BFGS-B ignores constraints, so a constrained request fails before any acquisition."""

    def acquisition(designs: np.ndarray) -> np.ndarray:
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
    """Finite direction scaling changes neither the bounded optimum x = 1 nor caller storage."""
    directions = np.array([[magnitude]])
    directions.flags.writeable = not read_only
    result = DirectionalLineOptimizer(direction_sampler=lambda *_: directions)(
        lambda designs: designs[:, 0],
        Box([0], [1]),
        np.array([[0.25]]),
        np.random.default_rng(1),
    )
    assert result.converged
    assert_allclose(result.designs, [[1.0]], atol=1e-5)
    assert_allclose(directions / magnitude, [[1.0]], atol=1e-12)
