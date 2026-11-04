//! Behavioral qualification for complete per-output Bayesian start/optimizer collaborators.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

#[derive(Default)]
struct TwoOutputModel {
    data: Option<TrainingData>,
}
impl PredictionModel for TwoOutputModel {
    /// Exact two-output mean with different uncertainty maxima at the two domain endpoints.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            Array2::from_shape_fn((x.nrows(), 2), |(row, _)| x[[row, 0]]),
            Some(Array2::from_shape_fn((x.nrows(), 2), |(row, column)| {
                if column == 0 {
                    1.0 + x[[row, 0]]
                } else {
                    2.0 - x[[row, 0]]
                }
            })),
            Some(UncertaintyKind::Latent),
        )
    }
}
impl TrainableModel for TwoOutputModel {
    /// Retain paired finite rows for append learning and source-width checks.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}
impl SurrogateModel for TwoOutputModel {
    /// Borrow the current paired fit observations.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Coordinate-only optimizers retain unknown status, while recomputed deviations select one maximum per output.
#[test]
fn per_output_custom_batches_select_distinct_uncertainty_maxima_and_keep_unknown_evidence() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let sampler_calls = Cell::new(0);
    let mut sampler = |_: &DesignBox, count: usize, _: &mut dyn RngCore| {
        assert_eq!(count, 3);
        sampler_calls.set(sampler_calls.get() + 1);
        Ok(array![[0.0], [0.5], [1.0]])
    };
    let optimizer_calls = Cell::new(0);
    let mut optimizer = |problem: &mut BayesianOptimizationProblem<'_>, _: &mut dyn RngCore| {
        optimizer_calls.set(optimizer_calls.get() + 1);
        Ok(BayesianOptimizationBatch::coordinates(
            problem.starts.to_owned(),
        ))
    };
    let mut strategy = BayesianWorkflowStrategy {
        options: BayesianWorkflowOptions {
            starts_per_output: 3,
            ..Default::default()
        },
        sampler: Some(&mut sampler),
        optimizer: Some(&mut optimizer),
        ..Default::default()
    };
    let mut model = TwoOutputModel::default();
    model
        .fit(array![[0.5]].view(), array![[0.5, 0.5]].view())
        .unwrap();
    let mut options = strategy.options.learning_options();
    options.snapshot.mode = LearningSnapshotMode::MetricsOnly;
    options.run.iterations = 1;
    let result = train_learning_workflow(
        || Ok(TwoOutputModel::default()),
        |x: ArrayView2<'_, f64>| {
            Ok(Array2::from_shape_fn((x.nrows(), 2), |(row, _)| {
                x[[row, 0]]
            }))
        },
        &bounds,
        LearningWorkflowInitialization::Model(model),
        &mut strategy,
        &options,
        &mut LearningWorkflowCallbacks::<TwoOutputModel, (), Vec<BayesianOutputSelection>>::default(
        ),
        &mut ChaCha8Rng::seed_from_u64(7),
    )
    .unwrap();
    assert_eq!((sampler_calls.get(), optimizer_calls.get()), (2, 2));
    assert_eq!(
        result.prediction_work,
        LearningPredictionWork { calls: 2, rows: 6 }
    );
    let history = result.history.unwrap();
    assert_eq!(history[0].designs, array![[1.0], [0.0]]);
    assert_eq!((result.evaluated_rows, result.model_fits), (2, 1));
    for selection in history[0].strategy_diagnostics.iter() {
        let report = selection.optimization.as_ref().unwrap();
        assert_eq!(
            (
                report.converged,
                report.reported_query_rows,
                report.iterations
            ),
            (None, None, None)
        );
    }
}

/// A callback's known refinements stay ineligible; explicit nonconvergence follows the configured policy before evaluation.
#[test]
fn known_refinements_do_not_silently_fall_back_to_novel_starts() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.0], [1.0]]);
    let mut optimizer = |_: &mut BayesianOptimizationProblem<'_>, _: &mut dyn RngCore| {
        let mut result = BayesianOptimizationBatch::coordinates(array![[0.5], [0.5]]);
        result.converged = Some(false);
        Ok(result)
    };
    let mut strategy = BayesianWorkflowStrategy {
        options: BayesianWorkflowOptions {
            starts_per_output: 2,
            ..Default::default()
        },
        sampler: Some(&mut sampler),
        optimizer: Some(&mut optimizer),
        ..Default::default()
    };
    let mut model = TwoOutputModel::default();
    model
        .fit(array![[0.5]].view(), array![[0.5, 0.5]].view())
        .unwrap();
    let ledger = array![[0.5]];
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let selected = strategy.propose(&request, 1, &mut rng).unwrap();
    assert!(
        selected
            .iter()
            .all(|selection| selection.selection.designs.nrows() == 0)
    );
    strategy.options.nonconvergence = SamplingNonconvergence::Error;
    assert!(
        matches!(strategy.propose(&request, 1, &mut rng), Err(DesignOptError::Numerical(message)) if message.contains("nonconvergence"))
    );
}

/// The native backend reports actual objective rows; grown initialization uses domain-scaled expansion with clipping.
#[test]
fn native_batch_search_and_grown_initial_region_have_checked_evidence() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let region = DesignBox::new(array![0.4], array![0.6]).unwrap();
    let grown = grown_initial_sampling_region(&bounds, Some(&region), 0.1).unwrap();
    assert!((grown.lower()[0] - 0.3).abs() < 1e-15 && (grown.upper()[0] - 0.7).abs() < 1e-15);
    assert!(grown_initial_sampling_region(&bounds, Some(&region), -0.1).is_err());
    let actual = Cell::new(0);
    let mut objective = |x: ArrayView2<'_, f64>| {
        actual.set(actual.get() + x.nrows());
        Ok(x.column(0).mapv(|v| 2.0 - (v - 0.7).powi(2)))
    };
    let options = AcquisitionOptimizerOptions::default();
    let starts = array![[0.1], [0.9]];
    let mut problem = BayesianOptimizationProblem {
        bounds: &bounds,
        starts: starts.view(),
        acquisition: &mut objective,
        options: &options,
    };
    let result =
        native_bayesian_batch_optimizer(&mut problem, &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    assert_eq!(result.converged, Some(true));
    assert_eq!(result.reported_query_rows, Some(actual.get()));
    assert!(
        result
            .designs
            .column(0)
            .iter()
            .all(|v| (v - 0.7).abs() < 3e-6)
    );
    assert_eq!(result.trials.unwrap().len(), 2);
}

/// The workflow options report the default row cap, not the start count, because all proposals are evaluated.
/// This protects against a reported `batch_size` that equals `starts_per_output` and states a false physical batch.
#[test]
fn bayesian_workflow_options_keep_start_count_out_of_batch_size() {
    let options = BayesianWorkflowOptions {
        starts_per_output: 7,
        ..Default::default()
    }
    .learning_options();
    assert_eq!(options.batch_policy, LearningBatchPolicy::AllProposals);
    assert_eq!(
        options.run.batch_size,
        LearningRunOptions::default().batch_size
    );
}
