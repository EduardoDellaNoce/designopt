# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test acquisition scores and acquisition optimizers.

An acquisition is a score used to choose the next expensive evaluation.
Boundary distances and predictive deviations give the expected scores.
Smooth one-dimensional objectives give known bounded optima.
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
    """The margin score peaks at the limit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With equal deviations and factor zero, the margin is the negative boundary distance. Positive
    infinity as the factor selects only the deviation 0.2.

    Regression: Prevent margin acquisition from reversing boundary proximity or pure-uncertainty
    rankings.
    """
    prediction = Prediction(np.array([[-1.0], [0.0], [1.0]]), np.full((3, 1), 0.2))
    lower = np.array([0.0])
    upper = np.array([np.inf])
    margin = gaussian_straddle_acquisition(prediction, lower, upper)
    assert_allclose(margin, [-1.0, 0.0, -1.0])
    assert_allclose(gaussian_straddle_acquisition(prediction, lower, upper, np.inf), 0.2)


def test_margin_acquisition_matches_manual_scores_for_bounded_and_unbounded_limits() -> None:
    """Factor 2 adds twice the deviation to the negative nearest-boundary distance.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    For [0, 1], the means -1, 0.5, and 2 have distances 1, 0.5, and 1. Without limits, only the
    scaled deviations 0.2, 0.4, and 0.6 remain.

    Regression: Prevent finite and absent limits from changing the manual exploration-margin
    formula.
    """
    prediction = Prediction(np.array([[-1.0], [0.5], [2.0]]), np.array([[0.1], [0.2], [0.3]]))
    assert_allclose(
        gaussian_straddle_acquisition(prediction, np.array([0.0]), np.array([1.0]), 2.0),
        [-0.8, -0.1, -0.4],
    )
    assert_allclose(
        gaussian_straddle_acquisition(prediction, np.array([-np.inf]), np.array([np.inf]), 2.0),
        [0.2, 0.4, 0.6],
    )


def test_gaussian_acquisition_rejects_reversed_limits_and_negative_exploration() -> None:
    """Invalid acquisition parameters fail independently of score arithmetic.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent reversed limits or negative exploration factors from producing acquisition
    scores.
    """
    prediction = Prediction(np.zeros((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="must not exceed"):
        gaussian_straddle_acquisition(prediction, np.array([2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="exploration_factor"):
        gaussian_straddle_acquisition(prediction, np.array([0.0]), np.array([1.0]), -1.0)


def test_gaussian_acquisition_rejects_unavailable_uncertainty() -> None:
    """A missing uncertainty capability cannot masquerade as zero acquisition.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent missing predictive uncertainty from being treated as zero uncertainty.
    """
    with pytest.raises(ValueError, match="uncertainty"):
        gaussian_straddle_acquisition(
            Prediction(np.array([[0.1]])), np.array([-np.inf]), np.array([0.4])
        )


def test_acquisition_rejects_nontext_named_uncertainty_option() -> None:
    """Raw forwarded options are validated before comparing metadata.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent nontext uncertainty requests from bypassing option validation.
    """
    prediction = Prediction(np.array([[0.0]]), np.array([[0.5]]), "latent")
    with pytest.raises(ValueError, match="uncertainty_kind"):
        gaussian_straddle_acquisition(
            prediction,
            np.array([0.0]),
            np.array([1.0]),
            uncertainty_kind=np.array(["latent", "response"]),
        )


def test_nonconvergence_policy_separates_useful_candidates_and_status() -> None:
    """Iteration-limit results remain usable under a deliberate selection policy.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent nonconvergence policy from conflating useful bounded candidates with
    convergence status.
    """
    result = AcquisitionOptimizationResult([[0.75]], [0.0], False, "iteration_limit", 2, 1)
    assert_allclose(accepted_optimizer_designs(result, Box([0.0], [1.0])), [[0.75]], atol=1e-12)
    with pytest.raises(RuntimeError, match="acquisition_nonconvergence"):
        accepted_optimizer_designs(result, Box([0.0], [1.0]), nonconvergence="error")
    with pytest.raises(ValueError, match="bounds"):
        accepted_optimizer_designs(AcquisitionOptimizationResult([[2.0]]), Box([0.0], [1.0]))


@pytest.mark.parametrize("backend", ["uncertainty", "internal", "directional"])
def test_builtin_optimizers_report_useful_iteration_limited_candidates(backend: str) -> None:
    """Every maintained optimizer separates bounded output and convergence evidence.

    Parameters
    ----------
    backend : str
        Case value: ``'uncertainty'``, ``'internal'``, ``'directional'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent iteration-limited optimizers from discarding useful candidates or losing
    work and status evidence.
    """
    box = Box([0.0], [1.0])
    starts = np.array([[0.1]])
    rng = np.random.default_rng(1)

    def acquisition(designs: np.ndarray) -> np.ndarray:
        """Return a smooth acquisition whose optimum is away from the start.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``np.sin(8.0 * designs[:, 0])``.
        """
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

    Parameters
    ----------
    backend : str
        Case value: ``'uncertainty'``, ``'internal'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    SciPy skips the optimization when every bound is fixed and reports no iteration count, so the
    result reports the count as unavailable.

    Regression: Prevent fixed boxes from failing optimization or reporting invented iteration
    counts.
    """
    box = Box([0.5], [0.5])
    rng = np.random.default_rng(0)

    def acquisition(designs: np.ndarray) -> np.ndarray:
        """Return a constant acquisition value for every design.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``np.ones(designs.shape[0])``.
        """
        return np.ones(designs.shape[0])

    if backend == "uncertainty":
        result = scipy_uncertainty_optimizer(acquisition, box, np.array([[0.5]]), rng)
    else:
        result = scipy_internal_acquisition_optimizer(acquisition, box, np.array([0.5]), None, rng)
    assert_allclose(result.designs, [[0.5]], atol=0.0)
    assert result.optimizer_iterations is None


def test_internal_optimizer_rejects_a_method_that_ignores_constraints() -> None:
    """L-BFGS-B ignores constraints, so a constrained request fails before any acquisition.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent constraint-ignoring methods from evaluating an acquisition under a
    constrained request.
    """

    def acquisition(designs: np.ndarray) -> Never:
        """Fail if the optimizer evaluates the acquisition.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Never
            Does not return. Raises AssertionError when invoked.

        Raises
        ------
        AssertionError
            The deliberate failure occurs whenever this callback is invoked.
        """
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
    """A failed COBYLA solve that stops at x = 1.5 returns the box point x = 1, unconverged.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The acquisition is ``x`` on ``[0, 1]`` under the constraint ``2 - x <= 0``, which no box
    point meets. COBYLA stops at ``x = 1.5`` with ``success=False``. The nearest box point is
    1, with acquisition 1, so the objective is -1.

    Regression: Prevent the adapter from raising for a finite endpoint outside the box, which
    made a failed solve stop the sampler instead of giving a nonconverged candidate.
    """
    result = scipy_internal_acquisition_optimizer(
        lambda designs: designs[:, 0],
        Box(np.array([0.0]), np.array([1.0])),
        np.array([0.5]),
        lambda designs: 2.0 - designs[:, 0],
        np.random.default_rng(0),
        method="COBYLA",
    )
    assert_allclose(result.designs, [[1.0]])
    assert result.objective is not None
    assert_allclose(result.objective, [-1.0])
    assert result.converged is False
    assert result.termination_reason == "nonconvergence"


def test_directional_line_optimizer_refines_acquisition_starts() -> None:
    """A positive ray from -0.8 reaches the maximum of -(x - 0.3)² at x = 0.3.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent directional line refinement from missing the known interior acquisition
    maximum.
    """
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
    """Finite direction scaling changes neither the bounded optimum x = 1 nor caller storage.

    Parameters
    ----------
    magnitude : float
        Case value: ``1.0``, ``1e+308``, ``1e-308``.
    read_only : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent finite direction rescaling from changing the bounded maximum or mutating
    caller directions.

    A positive direction multiple traces the same bounded ray after normalization. It therefore
    reaches the same maximum without needing to modify the caller's vector.
    """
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
