//! The basic Bayesian uncertainty route keeps one optimizer evidence record per acquisition start.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The acquisition search keeps one record per start whose design, objective, rows, and iterations agree with
/// the combined result; an unrefined start keeps the record of a start without a search.
///
/// Fixture: the acquisition `1 - (x - 0.7)^2` on `[0, 1]` and the starts `[[0.1], [0.9]]`. With the default
/// options, both records end with `"step_tolerance"`, each record design and objective equal the batch row and
/// the negative batch score (exact), the record rows sum to `predictor_rows`, the record iterations sum to
/// `optimizer_iterations`, and `converged` is the conjunction of the record flags. With `refined_starts:
/// Some(1)`, the unrefined record has `"not_refined"`, `converged == None`, `iterations == Some(0)`, and
/// `reported_query_rows == Some(1)`.
///
/// Regression: per-start evidence is lost, misaligned with the design rows, or does not sum to the combined counts.
#[test]
fn optimize_acquisition_reports_one_trial_per_start() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let acquisition = |x: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        Ok(x.column(0).mapv(|v| 1.0 - (v - 0.7).powi(2)))
    };
    let starts = array![[0.1], [0.9]];
    let result = optimize_acquisition(
        acquisition,
        &bounds,
        starts.view(),
        &AcquisitionOptimizerOptions::default(),
    )
    .unwrap();
    assert_eq!(result.trials.len(), 2);
    for (row, trial) in result.trials.iter().enumerate() {
        assert_eq!(trial.design, result.designs.row(row));
        assert_eq!(trial.objective, -result.acquisition[row]);
        assert_eq!(trial.termination.as_deref(), Some("step_tolerance"));
        assert!(trial.status_codes.is_empty());
        assert!(trial.history.is_none());
    }
    let rows: usize = result
        .trials
        .iter()
        .map(|trial| trial.reported_query_rows.unwrap())
        .sum();
    let iterations: usize = result
        .trials
        .iter()
        .map(|trial| trial.iterations.unwrap())
        .sum();
    assert_eq!(rows, result.predictor_rows);
    assert_eq!(iterations, result.optimizer_iterations);
    assert_eq!(
        result.converged,
        result
            .trials
            .iter()
            .all(|trial| trial.converged == Some(true))
    );

    let partial = optimize_acquisition(
        acquisition,
        &bounds,
        starts.view(),
        &AcquisitionOptimizerOptions {
            refined_starts: Some(1),
            ..AcquisitionOptimizerOptions::default()
        },
    )
    .unwrap();
    let unrefined = partial
        .trials
        .iter()
        .find(|trial| trial.termination.as_deref() == Some("not_refined"))
        .unwrap();
    assert_eq!(unrefined.converged, None);
    assert_eq!(unrefined.iterations, Some(0));
    assert_eq!(unrefined.reported_query_rows, Some(1));
    let rows: usize = partial
        .trials
        .iter()
        .map(|trial| trial.reported_query_rows.unwrap())
        .sum();
    assert_eq!(rows, partial.predictor_rows);
}

/// A two-output model whose deviation peaks at opposite ends, with output scales 1 and 100.
#[derive(Default)]
struct OppositeScaleModel {
    data: Option<TrainingData>,
}

impl PredictionModel for OppositeScaleModel {
    /// Output 0 deviation `1 - x` peaks at x = 0. Output 1 deviation `100 x` peaks at x = 1.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            Array2::zeros((x.nrows(), 2)),
            Some(Array2::from_shape_fn((x.nrows(), 2), |(row, column)| {
                if column == 0 {
                    1.0 - x[[row, 0]]
                } else {
                    100.0 * x[[row, 0]]
                }
            })),
            Some(UncertaintyKind::Latent),
        )
    }
}

impl TrainableModel for OppositeScaleModel {
    /// Retain paired rows so the strategy can read the response width.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}

impl SurrogateModel for OppositeScaleModel {
    /// Borrow the retained rows.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// The Bayesian uncertainty strategy keeps the start records of every output in its merged round evidence.
///
/// Fixture: one round of `train_bayesian_uncertainty` with the two-output model above, a zero response of two
/// columns, two initial rows, and `starts_per_output = 3`: the round record holds `3 * 2 = 6` start records, in
/// output-major order (the order of the merged design rows, exact).
///
/// Regression: the merge keeps the records of the first output only, or drops them.
#[test]
fn bayesian_uncertainty_strategy_keeps_trials_of_every_output() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut strategy = BayesianUncertaintyStrategy {
        starts_per_output: 3,
        ..BayesianUncertaintyStrategy::default()
    };
    let result = train_bayesian_uncertainty(
        OppositeScaleModel::default,
        |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> { Ok(Array2::zeros((x.nrows(), 2))) },
        &bounds,
        &mut strategy,
        &LearningRunOptions {
            iterations: 1,
            initial_evaluations: 2,
            ..LearningRunOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(5),
    )
    .unwrap();
    let history = result.history.unwrap();
    assert_eq!(history.len(), 1);
    let evidence = history[0].selection.optimizer_result.as_ref().unwrap();
    assert_eq!(evidence.trials.len(), 6);
    for (row, trial) in evidence.trials.iter().enumerate() {
        assert_eq!(trial.design, evidence.designs.row(row));
    }
    let rows: usize = evidence
        .trials
        .iter()
        .map(|trial| trial.reported_query_rows.unwrap())
        .sum();
    assert_eq!(rows, evidence.predictor_rows);
}
