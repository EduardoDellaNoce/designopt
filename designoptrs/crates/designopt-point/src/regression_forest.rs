//! Bootstrap regression trees for sequential model-based optimization.
//!
//! Each tree draws as many training rows as the original sample, with
//! replacement. Draw counts give the weights. A split minimizes the squared
//! errors about the child means. Equivalently, it maximizes the product of
//! the child weights times the squared difference of the means.
//!
//! A zero gain can hide an interaction. For example, an exclusive-or response
//! can have identical means on both sides of the first cut. The tree accepts
//! a zero gain on a nonconstant response so later cuts can expose the effect.
//! Each leaf predicts the weighted average of its observations.
//!
//! The forest reports the mean and population standard deviation across trees.
//! Squaring this deviation gives the population variance when representable.
//! The spread measures disagreement. It can vanish far from the observations
//! because every tree predicts a constant within each leaf.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::{Rng, seq::index};

enum Node {
    Leaf(f64),
    Branch {
        feature: usize,
        threshold: f64,
        left: usize,
    },
}

pub(crate) struct RegressionForest {
    trees: Vec<Vec<Node>>,
}

fn tree_prediction(tree: &[Node], point: ArrayView1<'_, f64>) -> f64 {
    let mut node = 0;
    loop {
        match tree[node] {
            Node::Leaf(response) => return response,
            Node::Branch {
                feature,
                threshold,
                left,
            } => {
                node = left + usize::from(point[feature] > threshold);
            }
        }
    }
}

impl RegressionForest {
    /// Each tree needs one entry in the forest even when it contains only a leaf.
    pub(crate) fn fits_tree_count(n_trees: usize) -> bool {
        std::alloc::Layout::array::<Vec<Node>>(n_trees).is_ok()
    }

    /// Predict the mean and population standard deviation without squaring in response units.
    pub(crate) fn predict_mean_std(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> (Array1<f64>, Array1<f64>) {
        let count = self.trees.len() as f64;
        let mut means = Array1::zeros(points.nrows());
        let mut deviations = Array1::zeros(points.nrows());
        let mut predictions = Vec::with_capacity(self.trees.len());
        for (i, point) in points.outer_iter().enumerate() {
            predictions.clear();
            predictions.extend(self.trees.iter().map(|tree| tree_prediction(tree, point)));
            // A binary shift preserves adjacent values on a large offset. Only
            // queried leaves set the scale, so distant outliers cannot erase a local spread.
            let maximum = predictions.iter().map(|v| v.abs()).fold(0., f64::max);
            let exponent = libm::frexp(maximum).1;
            for value in &mut predictions {
                *value = libm::ldexp(*value, -exponent);
            }
            means[i] = libm::ldexp(predictions.iter().sum::<f64>() / count, exponent);
            // Center before taking the mean. Rounding the mean of two adjacent
            // predictions to either endpoint would inflate the apparent spread.
            let first = predictions[0];
            let center = predictions.iter().map(|v| v - first).sum::<f64>() / count;
            let variance = predictions
                .iter()
                .map(|v| ((v - first) - center).powi(2))
                .sum::<f64>()
                / count;
            deviations[i] = libm::ldexp(variance.sqrt(), exponent);
        }
        (means, deviations)
    }
}

/// Scan distinct neighboring coordinates that leave enough rows on both sides.
fn best_split(
    points: ArrayView2<'_, f64>,
    scaled: &[f64],
    weights: &[f64],
    rows: &[usize],
    features: &[usize],
    min_samples_leaf: usize,
) -> Option<(usize, f64)> {
    let mut best = None;
    let mut best_gain = f64::NEG_INFINITY;
    for &feature in features {
        let coordinate = |i: usize| points[(rows[i], feature)];
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| coordinate(a).partial_cmp(&coordinate(b)).unwrap());

        // Prefix sums at a cut give both means. A common reference keeps
        // small differences visible on a large offset.
        let mass = |i: usize| weights[rows[i]];
        let total = |i: usize| (scaled[i] - scaled[0]) * mass(i);
        let full_mass: f64 = order.iter().map(|&i| mass(i)).sum();
        let full_total: f64 = order.iter().map(|&i| total(i)).sum();
        let mut left_mass = 0.0;
        let mut left_total = 0.0;
        for cut in 1..=order.len() - min_samples_leaf {
            let i = order[cut - 1];
            left_mass += mass(i);
            left_total += total(i);
            let low = coordinate(i);
            let high = coordinate(order[cut]);
            if cut < min_samples_leaf || low == high {
                continue;
            }
            let right_mass = full_mass - left_mass;
            let left_mean = left_total / left_mass;
            let right_mean = (full_total - left_total) / right_mass;
            let gain = left_mass * right_mass * (left_mean - right_mean).powi(2);
            if gain > best_gain {
                best_gain = gain;
                // Rounding up to the upper neighbor must keep that row on the right.
                let middle = low / 2.0 + high / 2.0;
                let threshold = if (low..high).contains(&middle) {
                    middle
                } else {
                    low
                };
                best = Some((feature, threshold));
            }
        }
    }
    best
}

/// Grow one tree from the draw counts of a bootstrap sample.
fn grow_tree(
    points: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
    weights: &[f64],
    rng: &mut impl Rng,
    max_features: Option<usize>,
    min_samples_leaf: usize,
) -> Vec<Node> {
    let rows: Vec<_> = (0..points.nrows()).filter(|&i| weights[i] > 0.0).collect();
    let mut pending = vec![(0, rows)];
    let mut tree = vec![Node::Leaf(0.0)];
    let all_features: Vec<_> = (0..points.ncols()).collect();
    while let Some((node, rows)) = pending.pop() {
        let first = values[rows[0]];
        if rows.iter().all(|&i| values[i] == first) {
            tree[node] = Node::Leaf(first);
            continue;
        }
        // Descendants can have much smaller responses. Scale each node separately.
        let maximum = rows.iter().map(|&i| values[i].abs()).fold(0., f64::max);
        let exponent = libm::frexp(maximum).1;
        let scaled: Vec<_> = rows
            .iter()
            .map(|&i| libm::ldexp(values[i], -exponent))
            .collect();
        let mut split = None;
        if rows.len() / 2 >= min_samples_leaf {
            let subset;
            let features = match max_features {
                Some(limit) if limit < points.ncols() => {
                    subset = index::sample(rng, points.ncols(), limit).into_vec();
                    &subset
                }
                _ => &all_features,
            };
            split = best_split(points, &scaled, weights, &rows, features, min_samples_leaf);
        }
        let Some((feature, threshold)) = split else {
            let total = rows
                .iter()
                .zip(scaled)
                .map(|(&i, y)| weights[i] * y)
                .sum::<f64>();
            let mass = rows.iter().map(|&i| weights[i]).sum::<f64>();
            tree[node] = Node::Leaf(libm::ldexp(total / mass, exponent));
            continue;
        };
        let left = tree.len();
        tree[node] = Node::Branch {
            feature,
            threshold,
            left,
        };
        tree.extend([Node::Leaf(0.0), Node::Leaf(0.0)]);
        let (lower, upper) = rows
            .into_iter()
            .partition(|&i| points[(i, feature)] <= threshold);
        pending.push((left + 1, upper));
        pending.push((left, lower));
    }
    tree
}

/// Grow a positive number of trees from nonempty finite training rows.
///
/// Each split proposes `max_features` coordinates without replacement, or all for `None`.
/// Each child needs at least `min_samples_leaf` distinct training row indices.
pub(crate) fn fit_regression_forest(
    points: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
    rng: &mut impl Rng,
    n_trees: usize,
    max_features: Option<usize>,
    min_samples_leaf: usize,
) -> RegressionForest {
    let mut trees = Vec::with_capacity(n_trees);
    for _ in 0..n_trees {
        let mut weights = vec![0.0; points.nrows()];
        for _ in 0..points.nrows() {
            weights[rng.random_range(0..points.nrows())] += 1.0;
        }
        trees.push(grow_tree(
            points,
            values,
            &weights,
            rng,
            max_features,
            min_samples_leaf,
        ));
    }
    RegressionForest { trees }
}

#[cfg(test)]
#[path = "../tests/unit/regression_forest.rs"]
mod tests;
