//! Protect the optional warm start of the Gaussian-process refits in the native Bayesian workflow.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_examples::bayesian::{BayesianPointOptions, BayesianPointResult, bayesian_point};
use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Run the forbidden-interval quadratic of the Bayesian example with a small budget.
fn forbidden_interval_search(warm_start_hyperparameters: bool) -> Result<BayesianPointResult> {
    bayesian_point(
        |samples| {
            Ok(Array2::from_shape_fn(
                (samples.nrows(), 2),
                |(row, column)| {
                    let squared = (samples[(row, 0)] - 0.5).powi(2);
                    if column == 0 { squared } else { 0.04 - squared }
                },
            ))
        },
        &DesignBox::new(array![0.0], array![1.0])?,
        array![[0.45], [0.55]].view(),
        1,
        &BayesianPointOptions {
            maximum_rounds: 8,
            acquisition_starts: 10,
            warm_start_hyperparameters,
            retain_history: true,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(41),
    )
}

/// Warm-started refits keep one fit record per fit with both outputs and need fewer likelihood
/// evaluations than cold starts, while the search still observes a feasible design.
///
/// Regression: the warm start fitted fewer outputs, lost the fit records, or saved no likelihood work.
#[test]
fn warm_started_refits_keep_both_outputs_with_fewer_likelihood_evaluations() -> Result<()> {
    let cold = forbidden_interval_search(false)?;
    let warm = forbidden_interval_search(true)?;
    assert_eq!(warm.model_fits, cold.model_fits);
    let records = warm.fit_diagnostics.as_ref().expect("history is retained");
    assert_eq!(records.len(), warm.model_fits);
    assert!(records.iter().all(|record| record.outputs.len() == 2));
    assert!(
        warm.likelihood_evaluations < cold.likelihood_evaluations,
        "likelihood evaluations: warm {}, cold {}",
        warm.likelihood_evaluations,
        cold.likelihood_evaluations
    );
    assert_eq!(warm.feasible, Some(true));
    Ok(())
}
