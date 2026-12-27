//! Check normalization and sampling of the bounded Gaussian mixtures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{fit_parzen, normal_quantile, standard_normal_cdf, validate_parzen_bounds};
use designopt_core::DesignBox;
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Inversion must keep the smallest sampled probabilities finite in both tails.
#[test]
fn normal_quantiles_recover_the_smaller_probability() {
    for p in [
        f64::MIN_POSITIVE,
        1e-30,
        0.01,
        0.25,
        0.5,
        0.75,
        1.0_f64.next_down(),
    ] {
        let q = normal_quantile(p);
        let tail = if p > 0.5 {
            standard_normal_cdf(-q)
        } else {
            standard_normal_cdf(q)
        };
        assert!((tail / p.min(1.0 - p) - 1.0).abs() < 5e-13);
    }
}

/// Fractional bounds must preserve full integer end bins under both mixture rules.
#[test]
fn integer_draws_match_normalized_design_probabilities() {
    let points = array![[0., 0.], [0., 0.], [1., 1.]];
    let bounds = DesignBox::new(array![-0.6, -0.2], array![1.3, 1.9]).unwrap();
    let bounds = validate_parzen_bounds(&bounds, &[0, 1]).unwrap();
    let grid = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    for joint in [true, false] {
        let model = fit_parzen(points.view(), &bounds, joint);
        let p = model.log_probability(grid.view()).mapv(f64::exp);
        assert!((p.sum() - 1.0).abs() < 1e-14);
        let product = (p[0] + p[1]) * (p[0] + p[2]);
        if joint {
            assert!(p[0] > product);
        } else {
            assert!((p[0] - product).abs() < 1e-14);
        }
        let draws = model.sample(30_000, &mut ChaCha8Rng::seed_from_u64(42));
        for (i, design) in grid.outer_iter().enumerate() {
            let count = draws.outer_iter().filter(|row| row == design).count();
            assert!((count as f64 / draws.nrows() as f64 - p[i]).abs() < 0.012);
        }
        let invalid = array![[0.5, 0.], [0., 2.]];
        assert!(
            model
                .log_probability(invalid.view())
                .iter()
                .all(|&x| x == f64::NEG_INFINITY)
        );
    }
}

/// Duplicate centers and fixed coordinates must not change the total probability.
#[test]
fn density_integrates_to_one_with_ties_and_fixed_coordinates() {
    let points = array![[1., 2., 0.], [1., 2., 0.], [3., 2., 0.]];
    let bounds = DesignBox::new(array![1., 2., -0.1], array![3., 2., 0.4]).unwrap();
    let bounds = validate_parzen_bounds(&bounds, &[2]).unwrap();
    let model = fit_parzen(points.view(), &bounds, true);
    // Simpson's rule on [1, 3].
    let steps = 1024;
    let grid = Array2::from_shape_fn((steps + 1, 3), |(i, j)| match j {
        0 => 1.0 + 2.0 * i as f64 / steps as f64,
        1 => 2.0,
        _ => 0.0,
    });
    let density = model.log_probability(grid.view()).mapv(f64::exp);
    let sum: f64 = (0..steps)
        .step_by(2)
        .map(|i| density[i] + 4.0 * density[i + 1] + density[i + 2])
        .sum();
    assert!((2.0 * sum / (3.0 * steps as f64) - 1.0).abs() < 1e-12);
    let draws = model.sample(20, &mut ChaCha8Rng::seed_from_u64(7));
    assert!(draws.column(1).iter().all(|&x| x == 2.0));
    assert!(draws.column(2).iter().all(|&x| x == 0.0));
}

/// Invalid integer indices must fail before sampling or evaluating a design.
#[test]
fn integer_indices_must_be_distinct_and_in_range() {
    let bounds = DesignBox::new(array![0.], array![1.]).unwrap();
    assert!(validate_parzen_bounds(&bounds, &[0, 0]).is_err());
    assert!(validate_parzen_bounds(&bounds, &[1]).is_err());
}

/// Wide grids keep nonzero masses until half-unit edges become unrepresentable.
#[test]
fn wide_integer_grids_keep_finite_log_masses() {
    let limit = 2.0_f64.powi(52);
    let bounds = DesignBox::new(array![0.], array![limit - 1.]).unwrap();
    let bounds = validate_parzen_bounds(&bounds, &[0]).unwrap();
    let grid = array![[0.], [limit - 1.]];
    let model = fit_parzen(grid.view(), &bounds, true);
    assert!(
        model
            .log_probability(grid.view())
            .iter()
            .all(|x| x.is_finite())
    );
    let invalid = DesignBox::new(array![0.], array![limit]).unwrap();
    assert!(validate_parzen_bounds(&invalid, &[0]).is_err());
}

/// A large offset must not turn a range of draws into half-integer ties.
#[test]
fn integer_rounding_is_unbiased_near_the_bin_limit() {
    let limit = 2.0_f64.powi(52);
    let grid = array![[limit - 2.], [limit - 1.]];
    let bounds = DesignBox::new(grid.row(0).to_owned(), grid.row(1).to_owned()).unwrap();
    let bounds = validate_parzen_bounds(&bounds, &[0]).unwrap();
    let model = fit_parzen(grid.view(), &bounds, true);
    let draws = model.sample(10_000, &mut ChaCha8Rng::seed_from_u64(42));
    let count = draws.iter().filter(|&&x| x == limit - 2.0).count();
    assert!((count as f64 / draws.nrows() as f64 - 0.5).abs() < 0.02);
}

/// A tiny one-coordinate probability can still dominate the joint mixture.
#[test]
fn joint_mixture_preserves_integer_tail_ordering() {
    let dimension = 250;
    let mut points = Array2::zeros((99, dimension));
    points.row_mut(98).fill(1.0);
    let bounds =
        DesignBox::new(Array1::zeros(dimension), Array1::from_elem(dimension, 100.)).unwrap();
    let integers: Vec<_> = (0..dimension).collect();
    let bounds = validate_parzen_bounds(&bounds, &integers).unwrap();
    let model = fit_parzen(points.view(), &bounds, true);
    let mut queries = Array2::zeros((2, dimension));
    queries.column_mut(0).assign(&array![39., 40.]);
    let scores = model.log_probability(queries.view());
    // The broad prior alone would favor 40.
    assert!(scores.iter().all(|x| x.is_finite()));
    assert!(scores[0] > scores[1]);
}
