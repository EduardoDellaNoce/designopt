//! Protect the native Bayesian point search when the caller supplies no initial design rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::bayesian::{BayesianPointOptions, bayesian_point};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the objective-first response rows `[(x - 0.5)^2, 0.04 - (x - 0.5)^2]` of the one-inequality fixture.
///
/// Input: design rows of width one. Output: one row of width two per design row.
fn objective_and_inequality(samples: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((samples.nrows(), 2), |(row, column)| {
        let squared = (samples[(row, 0)] - 0.5).powi(2);
        if column == 0 { squared } else { 0.04 - squared }
    })
}

/// A `(0, 1)` initial design samples and observes all `initial_evaluations` rows inside the box.
///
/// Regression: an empty initial design is rejected, or the run evaluates fewer rows than `initial_evaluations`.
#[test]
fn bayesian_point_samples_every_initial_row_when_none_is_supplied() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut rows = 0;
    let result = bayesian_point(
        |samples| {
            rows += samples.nrows();
            Ok(objective_and_inequality(samples))
        },
        &bounds,
        Array2::<f64>::zeros((0, 1)).view(),
        1,
        &BayesianPointOptions {
            initial_evaluations: 4,
            maximum_rounds: 0,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(3),
    )?;
    assert_eq!(result.initial_points.nrows(), 4);
    assert!(
        bounds
            .contains(result.initial_points.view())?
            .iter()
            .all(|inside| *inside)
    );
    assert_eq!(result.observations.len(), 4);
    assert_eq!(result.counts.objective, 4);
    assert_eq!(rows, 4);
    assert!(result.selected_observation.is_some());
    assert_eq!(result.n_iterations, 0);
    Ok(())
}

/// Zero `initial_evaluations` with an empty design, and an empty design of the wrong width, are input errors.
///
/// Both cases return `InvalidInput` before the response callback runs.
///
/// Regression: the run panics on a missing initial observation, or accepts a design of the wrong width.
#[test]
fn bayesian_point_rejects_an_empty_design_without_initial_rows_to_sample() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let cases = [
        (Array2::<f64>::zeros((0, 1)), 0),
        (Array2::<f64>::zeros((0, 2)), 4),
    ];
    for (initial, initial_evaluations) in cases {
        let mut calls = 0;
        let result = bayesian_point(
            |samples| {
                calls += 1;
                Ok(objective_and_inequality(samples))
            },
            &bounds,
            initial.view(),
            1,
            &BayesianPointOptions {
                initial_evaluations,
                maximum_rounds: 0,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(3),
        );
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
        assert_eq!(calls, 0);
    }
    Ok(())
}
