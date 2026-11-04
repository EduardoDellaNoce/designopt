//! Protect physical incumbent selection and independent work budgets in the native Bayesian workflow.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_examples::bayesian::{
    BayesianAcquisition, BayesianPointOptions, BayesianStop, bayesian_point,
};
use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Keep every incumbent among actual feasible observations while counting initial and subsequent physical rows exactly.
#[test]
fn bayesian_search_returns_observed_feasible_evidence_and_counts_real_work() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut calls = 0;
    let result = bayesian_point(
        |samples| {
            calls += samples.nrows();
            Ok(Array2::from_shape_fn(
                (samples.nrows(), 2),
                |(row, column)| {
                    let squared = (samples[(row, 0)] - 0.5).powi(2);
                    if column == 0 { squared } else { 0.04 - squared }
                },
            ))
        },
        &bounds,
        array![[0.45], [0.55]].view(),
        1,
        &BayesianPointOptions {
            initial_evaluations: 2,
            acquisition_starts: 4,
            retain_surrogates: false,
            maximum_rounds: 3,
            physical_row_budget: 5,
            fit_budget: 3,
            acquisition_row_budget: 500,
            retain_history: true,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(41),
    )?;
    assert_eq!(calls, result.physical_rows);
    assert_eq!(result.physical_rows, result.observations.len());
    assert!(result.physical_rows <= 5 && result.model_fits <= 3 && result.acquisition_rows <= 500);
    assert_eq!(
        result.history.as_ref().unwrap()[0].acquisition_kind,
        BayesianAcquisition::SeekFeasibility
    );
    let incumbent = result
        .incumbent()
        .expect("the seeded bounded study must observe a feasible design");
    assert!(
        incumbent
            .inequalities
            .iter()
            .all(|residual| *residual <= 0.0)
    );
    assert!(incumbent.objective >= 0.04 - 1e-12);
    assert_eq!(incumbent.objective, (incumbent.point[0] - 0.5).powi(2));
    assert!(
        result
            .observations
            .iter()
            .any(|observed| observed.point == incumbent.point && observed.feasible)
    );
    Ok(())
}

/// Zero and exhausted fit budgets preserve earlier physical evidence without creating a fitted or predicted incumbent.
#[test]
fn fit_budget_stops_keep_the_best_actual_feasible_observation() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    for fit_budget in [0, 1] {
        let result = bayesian_point(
            |samples| {
                Ok(Array2::from_shape_fn(
                    (samples.nrows(), 2),
                    |(row, column)| {
                        let squared = (samples[(row, 0)] - 0.5).powi(2);
                        if column == 0 { squared } else { 0.04 - squared }
                    },
                ))
            },
            &bounds,
            array![[0.0], [0.5], [1.0]].view(),
            1,
            &BayesianPointOptions {
                initial_evaluations: 3,
                acquisition_starts: 4,
                retain_surrogates: false,
                fit_budget,
                physical_row_budget: 8,
                maximum_rounds: 4,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(8),
        )?;
        assert_eq!(result.termination, BayesianStop::FitBudget);
        assert_eq!(result.model_fits, fit_budget);
        assert_eq!(result.physical_rows, 3 + fit_budget);
        assert!(
            result
                .incumbent()
                .is_some_and(|observed| observed.feasible && observed.objective >= 0.04 - 1e-12)
        );
    }
    Ok(())
}

/// Enforce zero physical or acquisition work independently without discarding already observed feasible designs.
#[test]
fn physical_and_acquisition_caps_are_independent() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    for (physical_budget, acquisition_budget, expected_rows, expected_stop) in [
        (0, 100, 0, BayesianStop::PhysicalBudget),
        (8, 0, 3, BayesianStop::AcquisitionBudget),
        (8, 1, 4, BayesianStop::AcquisitionBudget),
    ] {
        let result = bayesian_point(
            |samples| {
                Ok(Array2::from_shape_fn(
                    (samples.nrows(), 2),
                    |(row, column)| {
                        let squared = (samples[(row, 0)] - 0.5).powi(2);
                        if column == 0 { squared } else { 0.04 - squared }
                    },
                ))
            },
            &bounds,
            array![[0.0], [0.5], [1.0]].view(),
            1,
            &BayesianPointOptions {
                initial_evaluations: 3,
                acquisition_starts: 4,
                retain_surrogates: false,
                physical_row_budget: physical_budget,
                acquisition_row_budget: acquisition_budget,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(8),
        )?;
        assert_eq!(result.termination, expected_stop);
        assert_eq!(result.physical_rows, expected_rows);
        assert!(result.acquisition_rows <= acquisition_budget);
        assert_eq!(result.incumbent().is_some(), expected_rows > 0);
    }
    Ok(())
}
