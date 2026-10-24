//! Protect point Bayesian observation identity, model windows, lazy fitting, and final qualification.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use designopt_core::{DesignBox, Result};
use designopt_examples::bayesian::{
    BayesianPointCallbacks, BayesianPointOptions, BayesianStop, bayesian_point,
    bayesian_point_with_callbacks,
};
use designopt_surrogate::{GaussianProcessOptions, Prediction, PredictionModel, UncertaintyKind};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Supply a structural predictor without training state, cloning, debugging, or shared-thread bounds.
struct ConstantPredictor;

impl PredictionModel for ConstantPredictor {
    /// Return finite zero means and unit latent deviations for one scalar output per finite query.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            Array2::zeros((samples.nrows(), 1)),
            Some(Array2::ones((samples.nrows(), 1))),
            Some(UncertaintyKind::Latent),
        )
    }
}

/// Newest-row model windows preserve older observations for selection and novelty.
#[test]
fn training_windows_do_not_truncate_the_observation_ledger() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut training = Vec::new();
    let mut trainer = |samples: ArrayView2<'_, f64>,
                       _: ArrayView2<'_, f64>,
                       _: &GaussianProcessOptions|
     -> Result<Rc<dyn PredictionModel>> {
        training.push(samples.to_owned());
        Ok(Rc::new(ConstantPredictor))
    };
    let mut options = BayesianPointOptions {
        initial_evaluations: 3,
        maximum_rounds: 2,
        acquisition_starts: 1,
        max_training_samples: Some(2),
        ..Default::default()
    };
    options.acquisition.maximum_iterations = 0;
    let result = bayesian_point_with_callbacks(
        |samples| Ok(samples.mapv(|value| value)),
        &bounds,
        array![[0.0], [0.5], [1.0]].view(),
        0,
        &options,
        &mut ChaCha8Rng::seed_from_u64(19),
        &mut BayesianPointCallbacks {
            model_trainer: Some(&mut trainer),
            progress: None,
        },
    )?;
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.observations.len(), 5);
    assert_eq!(result.physical_rows, 5);
    assert_eq!(result.counts.objective_batches, 3);
    assert_eq!(result.counts.constraints, 0);
    assert_eq!(result.incumbent().unwrap().point, array![0.0]);
    assert_eq!(result.training_sample_count, Some(2));
    assert_eq!(training.len(), 3);
    for (fit, window) in training.iter().enumerate() {
        assert_eq!(window.nrows(), 2);
        for row in 0..2 {
            assert_eq!(window.row(row), result.observations[fit + row + 1].point);
        }
    }
    Ok(())
}

/// Observation-only runs do not train when models are not retained, and initial repeats are removed first.
#[test]
fn lazy_zero_round_runs_skip_the_trainer() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut trainer = |_: ArrayView2<'_, f64>,
                       _: ArrayView2<'_, f64>,
                       _: &GaussianProcessOptions|
     -> Result<Rc<dyn PredictionModel>> {
        panic!("observation-only run fitted a model")
    };
    let result = bayesian_point_with_callbacks(
        |samples| Ok(samples.to_owned()),
        &bounds,
        array![[0.5], [0.0], [0.5]].view(),
        0,
        &BayesianPointOptions {
            initial_evaluations: 3,
            maximum_rounds: 0,
            retain_surrogates: false,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut BayesianPointCallbacks {
            model_trainer: Some(&mut trainer),
            progress: None,
        },
    )?;
    assert_eq!(result.initial_points, array![[0.0], [0.5]]);
    assert_eq!(result.physical_rows, 2);
    assert_eq!(result.model_fits, 0);
    assert!(result.surrogate.is_none());
    assert_eq!(result.training_sample_count, None);
    Ok(())
}

/// Empty acquisition rounds are observable, and a callback stop keeps priority over a fresh threshold hit.
#[test]
fn empty_round_callback_stop_survives_fresh_threshold_success() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![0.0])?;
    let mut calls = 0;
    let mut rounds = 0;
    let mut trainer = |_: ArrayView2<'_, f64>,
                       _: ArrayView2<'_, f64>,
                       _: &GaussianProcessOptions|
     -> Result<Rc<dyn PredictionModel>> { Ok(Rc::new(ConstantPredictor)) };
    let mut observer = |record: &designopt_examples::bayesian::BayesianIteration| {
        rounds += 1;
        assert!(record.evaluated_observations.is_empty());
        true
    };
    let result = bayesian_point_with_callbacks(
        |samples| {
            calls += 1;
            Ok(Array2::from_elem(
                (samples.nrows(), 1),
                if calls == 1 { 2.0 } else { 0.5 },
            ))
        },
        &bounds,
        array![[0.0]].view(),
        0,
        &BayesianPointOptions {
            initial_evaluations: 1,
            maximum_rounds: 2,
            acquisition_starts: 1,
            retain_surrogates: false,
            objective_threshold: 1.0,
            reevaluate_final_candidate: true,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut BayesianPointCallbacks {
            model_trainer: Some(&mut trainer),
            progress: Some(&mut observer),
        },
    )?;
    assert_eq!(rounds, 1);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.history.unwrap().len(), 1);
    assert_eq!(result.termination, BayesianStop::Stopped);
    assert_eq!(result.final_reevaluated, Some(true));
    assert_eq!(result.selected_observation, Some(1));
    assert_eq!(result.observations[1].objective, 0.5);
    assert!(!result.success);
    Ok(())
}

/// A fresh selected observation can withdraw earlier threshold success; denied work supplies no final verdict.
#[test]
fn fresh_final_observation_controls_the_returned_threshold_verdict() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    for (fresh, budget, expected, feasible) in [
        (
            [2.0, -1.0],
            2,
            BayesianStop::FinalObjectiveThresholdFailed,
            Some(true),
        ),
        (
            [1.0, 1.0],
            2,
            BayesianStop::FinalFeasibilityFailed,
            Some(false),
        ),
        ([1.0, -1.0], 1, BayesianStop::PhysicalBudget, None),
    ] {
        let mut calls = 0;
        let result = bayesian_point(
            |samples| {
                calls += 1;
                let response = if calls == 1 { [1.0, -1.0] } else { fresh };
                Ok(Array2::from_shape_fn(
                    (samples.nrows(), 2),
                    |(_, column)| response[column],
                ))
            },
            &bounds,
            array![[0.5]].view(),
            1,
            &BayesianPointOptions {
                initial_evaluations: 1,
                maximum_rounds: 0,
                physical_row_budget: budget,
                retain_surrogates: false,
                objective_threshold: 1.5,
                reevaluate_final_candidate: true,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(1),
        )?;
        assert_eq!(result.termination, expected);
        assert_eq!(result.feasible, feasible);
        assert_eq!(result.physical_rows, budget);
        assert_eq!(result.counts.constraints, 0);
        assert_eq!(result.final_reevaluated, Some(budget == 2));
        assert_eq!(result.selected_observation, Some(budget - 1));
        assert_eq!(result.best_feasible, Some(0));
        assert!(!result.success);
    }
    Ok(())
}
