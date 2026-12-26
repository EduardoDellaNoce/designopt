//! Check weighted regression trees and the spread of bootstrap predictions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{RegressionForest, fit_regression_forest, grow_tree};
use ndarray::{Array1, Array2, Axis, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// A large response unit can preserve the expected gain of a rare improvement.
#[test]
fn forest_gain_survives_a_vanishing_density() {
    // Independent integration of the normal tail at 40 standard deviations.
    let gain = crate::bayesian::expected_gain(0.0, 4e307, 1e306, 0.0);
    // Opposite finite costs can also overflow before standardization.
    let scaled = crate::bayesian::expected_gain(-1.7e308, 1.7e308, 1.7e308, 0.0);
    assert!((scaled / 1.443419444861043e306 - 1.0).abs() < 1e-12);
    let tiny = crate::bayesian::expected_gain(-1.7e308, 1.7e308, 6.33265040044701e306, 0.0);
    assert_eq!(tiny, f64::from_bits(2));
    assert!((gain / 9.128344722912972e-46 - 1.0).abs() < 1e-10);
}

fn forest(points: &Array2<f64>, values: &Array1<f64>, draws: &[&[f64]]) -> RegressionForest {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let trees = draws
        .iter()
        .map(|weights| grow_tree(points.view(), values.view(), weights, &mut rng, None, 1))
        .collect();
    RegressionForest { trees }
}

/// A first split with equal child means can expose an exclusive-or response.
#[test]
fn zero_gain_split_exposes_an_interaction() {
    let points = array![[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
    let values = array![0., 1., 1., 0.];
    let model = forest(&points, &values, &[&[1.; 4]]);
    let (mean, deviation) = model.predict_mean_std(points.view());
    assert_eq!(mean, values);
    assert!(deviation.iter().all(|&s| s == 0.0));
}

/// Rounding the midpoint up must keep the larger coordinate in the right child.
#[test]
fn ties_share_a_leaf_and_adjacent_coordinates_can_split() {
    let low = 1.0_f64.next_down();
    let points = array![[low], [low], [1.]];
    let model = forest(&points, &array![1., 3., 5.], &[&[1.; 3]]);
    assert_eq!(model.predict_mean_std(points.view()).0, array![2., 2., 5.]);
}

/// A repeated design with different responses still gives variable bootstrap means.
#[test]
fn unsplittable_bootstraps_have_the_variance_of_their_sample_means() {
    let points = Array2::ones((3, 1));
    let values = array![-1., 0., 4.];
    let mut rng = ChaCha8Rng::seed_from_u64(19);
    let model = fit_regression_forest(points.view(), values.view(), &mut rng.clone(), 11, None, 1);
    let sample_means = Array1::from_shape_fn(11, |_| {
        (0..3)
            .map(|_| values[rng.random_range(0..values.len())])
            .sum::<f64>()
            / 3.0
    });
    let (mean, deviation) = model.predict_mean_std(array![[0.], [2.]].view());
    for i in 0..2 {
        assert!((mean[i] - sample_means.mean().unwrap()).abs() < 1e-14);
        assert!((deviation[i].powi(2) - sample_means.var(0.)).abs() < 1e-14);
    }
}

/// A faraway outlier must not cause underflow in the variance across trees.
#[test]
fn distant_outlier_preserves_local_disagreement() {
    let points = array![[0.], [1.], [2.]];
    let draws: &[&[f64]] = &[&[0., 2., 1.], &[0., 1., 2.], &[1., 1., 1.]];
    let model = forest(&points, &array![1., 2., 1e200], draws);
    let (mean, deviation) = model.predict_mean_std(points.row(0).insert_axis(Axis(0)));
    assert!((mean[0] - 5. / 3.).abs() < 1e-14);
    assert!((deviation[0].powi(2) - 2. / 9.).abs() < 1e-14);
}

/// Rounding the mean to one of two adjacent predictions must not inflate the variance.
#[test]
fn adjacent_tree_predictions_keep_their_finite_variance() {
    let points = array![[0.], [1.]];
    let base = 1.3e170_f64;
    let high = base.next_up();
    let draws: &[&[f64]] = &[&[0., 2.], &[1., 1.], &[2., 0.], &[1., 1.]];
    let model = forest(&points, &array![base, high], draws);
    let (_, deviation) = model.predict_mean_std(points.row(0).insert_axis(Axis(0)));
    let expected = (high - base) * (3.0_f64.sqrt() / 4.);
    assert!(expected.powi(2).is_finite());
    assert!((deviation[0].powi(2) / expected.powi(2) - 1.).abs() < 1e-14);
}

/// Scaling the whole tree by one large observation can merge distinct small leaf responses.
#[test]
fn small_leaf_responses_remain_distinct_after_an_extreme_split() {
    let points = array![[0.], [1.], [2.]];
    let values = array![-1e-20, 1e-20, 1e308];
    let model = forest(&points, &values, &[&[1.; 3]]);
    assert_eq!(model.predict_mean_std(points.view()).0, values);
}
