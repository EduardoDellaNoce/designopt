# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Probability and sampling behavior of bounded adaptive Parzen kernels."""

import numpy as np
import pytest

from designoptpy.point.methods._parzen import fit_parzen


@pytest.mark.parametrize("multivariate", [True, False])
def test_integer_draws_match_the_normalized_mass_of_each_design(multivariate: bool) -> None:
    """The end bins keep their full mass even when the original bounds are fractional."""
    points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    model = fit_parzen(
        points,
        np.array([-0.6, -0.2]),
        np.array([1.3, 1.9]),
        integer_variables=np.array([0, 1]),
        multivariate=multivariate,
    )
    grid = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    probabilities = np.exp(model.log_probability(grid))
    np.testing.assert_allclose(np.sum(probabilities), 1.0, rtol=1e-14)
    # Independence implies P(0,0) = P(first = 0) * P(second = 0).
    product = probabilities[:2].sum() * probabilities[::2].sum()
    if multivariate:
        assert probabilities[0] > product
    else:
        np.testing.assert_allclose(probabilities[0], product)

    draws = model.sample(30000, rng=np.random.default_rng(42))
    frequencies = [np.mean(np.all(draws == row, axis=1)) for row in grid]
    np.testing.assert_allclose(frequencies, probabilities, atol=0.012)
    invalid = np.array([[0.5, 0.0], [0.0, 2.0]])
    assert np.isneginf(model.log_probability(invalid)).all()


def test_bounded_density_integrates_to_one_with_ties_and_fixed_coordinates() -> None:
    """Duplicate centers and fixed coordinates must not change the total probability."""
    points = np.array([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0], [3.0, 2.0, 0.0]])
    model = fit_parzen(
        points,
        np.array([1.0, 2.0, -0.1]),
        np.array([3.0, 2.0, 0.4]),
        integer_variables=np.array([2]),
    )
    nodes, weights = np.polynomial.legendre.leggauss(32)
    grid = np.tile(points[0], (len(nodes), 1))
    grid[:, 0] = 2.0 + nodes
    integral = weights @ np.exp(model.log_probability(grid))
    np.testing.assert_allclose(integral, 1.0, rtol=1e-13)
    draws = model.sample(20, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(draws[:, 1], 2.0)
    np.testing.assert_array_equal(draws[:, 2], 0.0)


def test_integer_bin_limits_protect_the_probability_calculation() -> None:
    """Wide grids keep nonzero masses until half-unit edges become unrepresentable."""
    grid = np.array([[0.0], [2.0**52 - 1]])
    integers = np.array([0])
    model = fit_parzen(grid, grid[0], grid[1], integer_variables=integers)
    assert np.isfinite(model.log_probability(grid)).all()
    # A large offset must not turn a range of draws into half-integer ties.
    shifted = np.array([[2.0**52 - 2], [2.0**52 - 1]])
    model = fit_parzen(shifted, shifted[0], shifted[1], integer_variables=integers)
    draws = model.sample(10000, rng=np.random.default_rng(42))
    np.testing.assert_allclose(np.mean(draws == shifted[0]), 0.5, atol=0.02)
    with pytest.raises(ValueError, match="Integer"):
        fit_parzen(grid, grid[0], grid[1] + 1, integer_variables=integers)


def test_joint_probability_keeps_integer_kernel_tails() -> None:
    """A tiny one-coordinate probability can still dominate the joint mixture."""
    dimension = 250
    points = np.zeros((99, dimension))
    points[-1] = 1.0
    model = fit_parzen(
        points,
        np.zeros(dimension),
        np.full(dimension, 100.0),
        integer_variables=np.arange(dimension),
    )
    queries = np.zeros((2, dimension))
    queries[:, 0] = [39.0, 40.0]
    # The concentrated kernels favor 39. The broad prior alone would favor 40.
    scores = model.log_probability(queries)
    assert np.isfinite(scores).all()
    assert scores[0] > scores[1]
