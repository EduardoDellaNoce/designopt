# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Behavior of the bootstrap forest used in sequential model-based optimization."""

import numpy as np

from designoptpy.point.methods._regression_forest import fit_regression_forest


def test_zero_gain_first_cut_exposes_an_exclusive_or_interaction() -> None:
    """A split can improve both children even when its own mean gain is zero."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    values = np.array([0.0, 1.0, 1.0, 0.0])
    # This bootstrap includes all four rows once.
    model = fit_regression_forest(points, values, rng=np.random.default_rng(8), n_trees=1)
    mean, variance = model.predict(points)
    np.testing.assert_array_equal(mean, values)
    np.testing.assert_array_equal(variance, 0.0)


def test_tied_coordinates_share_a_leaf_and_adjacent_values_can_split() -> None:
    """Rounding a midpoint up must keep the larger coordinate in the right child."""
    high = 1.0
    low = np.nextafter(high, 0.0)
    points = np.array([[low], [low], [high]])
    values = np.array([1.0, 3.0, 5.0])
    # This bootstrap includes all three rows once.
    model = fit_regression_forest(points, values, rng=np.random.default_rng(12), n_trees=1)
    mean, _ = model.predict(points)
    np.testing.assert_allclose(mean, [2.0, 2.0, 5.0])


def test_unsplittable_bootstraps_have_the_variance_of_their_sample_means() -> None:
    """A repeated design still has uncertainty when its observed values differ."""
    points = np.ones((3, 1))
    values = np.array([-1.0, 0.0, 4.0])
    model = fit_regression_forest(points, values, rng=np.random.default_rng(19), n_trees=11)
    draws = np.random.default_rng(19).integers(3, size=(11, 3))
    tree_means = np.mean(values[draws], axis=1)
    mean, variance = model.predict(np.array([[0.0], [2.0]]))
    np.testing.assert_allclose(mean, np.mean(tree_means))
    np.testing.assert_allclose(variance, np.var(tree_means))


def test_distant_outlier_does_not_erase_local_tree_disagreement() -> None:
    """Unqueried leaves must not cause underflow in the variance across trees."""
    points = np.arange(3.0)[:, None]
    values = np.array([1.0, 2.0, 1e200])
    model = fit_regression_forest(points, values, rng=np.random.default_rng(0), n_trees=5)
    mean, variance = model.predict(points[:1])
    # Three bootstraps predict 2 at the first point. The other two predict 1.
    np.testing.assert_allclose(mean, 1.6)
    np.testing.assert_allclose(variance, 0.24)


def test_adjacent_tree_predictions_keep_their_finite_variance() -> None:
    """Rounding the forest mean to one of two adjacent predictions must not inflate the variance."""
    points = np.arange(2.0)[:, None]
    base = 1.3e170
    high = np.nextafter(base, np.inf)
    model = fit_regression_forest(
        points, np.array([base, high]), rng=np.random.default_rng(0), n_trees=4
    )
    # One tree predicts high. The other three predict base.
    expected = (high - base) * (np.sqrt(3.0) / 4.0)
    np.testing.assert_allclose(model.predict_mean_std(points[:1])[1], expected)
    np.testing.assert_allclose(model.predict(points[:1])[1], expected**2)


def test_small_leaf_responses_remain_distinct_after_an_extreme_split() -> None:
    """A large observation in another leaf must not merge small, distinct responses."""
    points = np.arange(3.0)[:, None]
    values = np.array([-1e-20, 1e-20, 1e308])
    model = fit_regression_forest(points, values, rng=np.random.default_rng(12), n_trees=1)
    mean, variance = model.predict(points)
    np.testing.assert_array_equal(mean, values)
    np.testing.assert_array_equal(variance, 0.0)
