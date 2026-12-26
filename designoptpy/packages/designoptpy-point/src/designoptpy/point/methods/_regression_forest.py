# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bootstrap regression trees for sequential model-based optimization.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Each tree draws as many training rows as the original sample, with
replacement. The draw counts act as weights. A node splits at a threshold
of one coordinate to minimize the squared error of the two child means.
The equivalent gain is

    left_weight * right_weight / total_weight * (left_mean - right_mean)**2.

A zero gain can hide an interaction. For example, an exclusive-or response
depends on two binary inputs, yet its mean can be identical on each side
of the first cut. The tree therefore accepts a zero gain on a nonconstant
response. A leaf predicts the weighted average of its observations.

The forest reports the mean and population variance of the tree predictions.
The variance measures disagreement. It can be zero far from the observations,
since every tree predicts a constant within each leaf.

Examples
--------
>>> import numpy as np
>>> model = fit_regression_forest(
...     np.array([[0.], [1.]]), np.array([3., 3.]), rng=np.random.default_rng(42), n_trees=4
... )
>>> model.predict(np.array([[0.5]]))
(array([3.]), array([0.]))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, IntArray


@dataclass(frozen=True, slots=True, eq=False)
class RegressionForest:
    """Store nodes by tree and node index. A branch has two adjacent children."""

    feature: IntArray
    threshold: FloatArray
    left_child: IntArray
    response: FloatArray

    def predict(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the mean and variance across trees for each row, +inf on variance overflow."""
        mean, deviation = self.predict_mean_std(points)
        with np.errstate(over="ignore"):
            return mean, np.square(deviation)

    def predict_mean_std(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the mean and population standard deviation without squaring in response units."""
        trees = np.arange(len(self.feature))[:, None]
        rows = np.arange(len(points))[None, :]
        nodes = np.zeros((len(trees), len(points)), dtype=np.int64)
        while True:
            left = self.left_child[trees, nodes]
            if np.all(left < 0):
                break
            coordinates = points[rows, self.feature[trees, nodes]]
            right = coordinates > self.threshold[trees, nodes]
            nodes = np.where(left < 0, nodes, left + right)

        predictions = self.response[trees, nodes]
        # A binary shift preserves adjacent responses on a large common offset.
        # Center before computing the spread so rounding the mean cannot inflate it.
        exponent = np.frexp(np.max(np.abs(predictions), axis=0))[1]
        scaled = np.ldexp(predictions, -exponent)
        mean = np.mean(scaled, axis=0)
        deviation = np.std(scaled - scaled[0], axis=0)
        return np.ldexp(mean, exponent), np.ldexp(deviation, exponent)


def _best_split(
    points: FloatArray,
    scaled_targets: FloatArray,
    weights: FloatArray,
    rows: IntArray,
    features: IntArray,
    min_samples_leaf: int,
) -> tuple[int, float] | None:
    """Scan all distinct neighboring values with enough training rows on both sides."""
    coordinates = points[np.ix_(rows, features)]
    order = np.argsort(coordinates, axis=0, kind="stable")
    sorted_points = np.take_along_axis(coordinates, order, axis=0)
    cuts = slice(min_samples_leaf - 1, len(rows) - min_samples_leaf)
    lower = sorted_points[:-1][cuts]
    upper = sorted_points[1:][cuts]
    distinct = lower < upper
    if not np.any(distinct):
        return None

    # Prefix sums give the two child means at every cut of every feature.
    # Subtract a common reference to retain small differences on a large offset.
    mass = weights[rows[order]]
    totals = (scaled_targets[order] - scaled_targets[0]) * mass
    cumulative_mass = np.cumsum(mass, axis=0)
    cumulative_total = np.cumsum(totals, axis=0)
    left_mass = cumulative_mass[cuts]
    right_mass = cumulative_mass[-1] - left_mass
    left_mean = cumulative_total[cuts] / left_mass
    right_mean = (cumulative_total[-1] - cumulative_total[cuts]) / right_mass
    gain = left_mass * right_mass * (left_mean - right_mean) ** 2
    gain[~distinct] = -np.inf
    column, cut = np.unravel_index(np.argmax(gain.T), gain.T.shape)
    low = float(lower[cut, column])
    high = float(upper[cut, column])
    midpoint = low / 2 + high / 2
    # The upper row must go right even if rounding puts the midpoint on it.
    return int(features[column]), midpoint if low <= midpoint < high else low


def fit_regression_forest(
    points: FloatArray,
    values: FloatArray,
    *,
    rng: Generator,
    n_trees: int,
    max_features: int | None = None,
    min_samples_leaf: int = 1,
) -> RegressionForest:
    """Grow one regression tree on each bootstrap sample.

    Parameters
    ----------
    points : FloatArray, shape (m, d)
        Finite designs, at least one row.
    values : FloatArray, shape (m,)
        Finite scalar observations.
    rng : Generator
        Stream for the bootstrap draws and feature subsets.
    n_trees : int
        Positive number of independent draws.
    max_features : int or None, default None
        Number of coordinates proposed at each split, from one to d. None uses all.
    min_samples_leaf : int, default 1
        Positive minimum number of distinct training row indices in each child.

    Returns
    -------
    RegressionForest
        Fitted trees with inclusive left thresholds.
    """
    count, dimension = points.shape
    # Each split replaces one leaf with two. No tree can have more leaves than rows.
    shape = (n_trees, 2 * count - 1)
    feature = np.zeros(shape, dtype=np.int64)
    threshold = np.zeros(shape)
    left_child = np.full(shape, -1, dtype=np.int64)
    response = np.zeros(shape)
    all_features = np.arange(dimension, dtype=np.int64)
    for tree in range(n_trees):
        draws = rng.integers(count, size=count)
        weights = np.bincount(draws, minlength=count).astype(float)
        pending = [(0, np.flatnonzero(weights))]
        next_node = 1
        while pending:
            node, rows = pending.pop()
            targets = values[rows]
            if np.all(targets == targets[0]):
                response[tree, node] = targets[0]
                continue

            # Scale within this node only. Descendants can have much smaller responses.
            exponent = np.frexp(np.max(np.abs(targets)))[1]
            scaled = np.ldexp(targets, -exponent)
            split = None
            if len(rows) >= 2 * min_samples_leaf:
                features = all_features
                if max_features is not None and max_features < dimension:
                    features = rng.choice(all_features, size=max_features, replace=False)
                split = _best_split(points, scaled, weights, rows, features, min_samples_leaf)
            if split is None:
                response[tree, node] = np.ldexp(np.average(scaled, weights=weights[rows]), exponent)
                continue

            column, cut = split
            feature[tree, node] = column
            threshold[tree, node] = cut
            left_child[tree, node] = next_node
            left = points[rows, column] <= cut
            pending.append((next_node + 1, rows[~left]))
            pending.append((next_node, rows[left]))
            next_node += 2
    return RegressionForest(feature, threshold, left_child, response)
