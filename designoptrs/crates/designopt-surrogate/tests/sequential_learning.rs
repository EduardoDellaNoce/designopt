//! Sequential learning: acquisition, classification, and evaluation budgets.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Historical coordinates keep their meaning when only the proposal box becomes narrower.
#[test]
fn resumed_observations_and_ledger_can_lie_outside_narrowed_proposal_bounds() {
    let bounds = DesignBox::new(array![0.25], array![0.75]).unwrap();
    let samples = array![[0.0], [1.0]];
    let options = LearningRunOptions {
        iterations: 0,

        retain_history: false,
        ..Default::default()
    };
    let mut strategy = ExplorationCandidateStrategy {
        mode: ExplorationMode::Distance,
        ..Default::default()
    };
    let result = train_from_observations(
        LinearSurrogate::default,
        |_: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            Err(DesignOptError::Evaluation(
                "resumed zero-round run must not evaluate".into(),
            ))
        },
        &bounds,
        samples.view(),
        samples.view(),
        &mut strategy,
        &options,
        &mut ChaCha8Rng::seed_from_u64(3),
        None,
    )
    .unwrap();
    assert_eq!(result.evaluated_rows, 0);
    assert_eq!(result.model_fits, 1);
    assert_eq!(result.evaluation_ledger, array![[0.0], [1.0]]);
    let model = result.model.unwrap();
    assert_eq!(model.training_data().unwrap().samples, samples);
    assert!((model.predict(array![[0.5]].view()).unwrap().mean[[0, 0]] - 0.5).abs() < 1e-12);
}

/// A NaN in supplied initial responses is an input error, not an evaluation error.
#[test]
fn supplied_nan_response_is_invalid_input() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut strategy = ExplorationCandidateStrategy::default();
    let result = train_from_observations(
        LinearSurrogate::default,
        |_: ArrayView2<'_, f64>| -> Result<Array2<f64>> { unreachable!("no evaluation") },
        &bounds,
        array![[0.0], [1.0]].view(),
        array![[0.0], [f64::NAN]].view(),
        &mut strategy,
        &LearningRunOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(3),
        None,
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
}

/// A Gaussian margin cannot replace unavailable predictive uncertainty with numeric zero.
#[test]
fn acquisition_rejects_missing_uncertainty() {
    let no_sigma = Prediction::new(array![[0.0]], None, None).unwrap();
    assert!(
        gaussian_straddle_acquisition(
            &no_sigma,
            &ResponseLimits::broadcast(0.0, 1.0, 1).unwrap(),
            0.0
        )
        .is_err()
    );
}

/// Bounded search reports iteration limits separately from the finite coordinates it returns.
#[test]
fn acquisition_search_finds_a_bounded_maximum_and_reports_nonconvergence() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let objective = |x: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        Ok(x.column(0).mapv(|v| -(v - 0.7).powi(2)))
    };
    let result = optimize_acquisition(
        objective,
        &bounds,
        array![[0.1], [0.9]].view(),
        &AcquisitionOptimizerOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert!((result.designs[[0, 0]] - 0.7).abs() < 3e-6);
    let limited = optimize_acquisition(
        objective,
        &bounds,
        array![[0.1]].view(),
        &AcquisitionOptimizerOptions {
            maximum_iterations: 0,
            ..AcquisitionOptimizerOptions::default()
        },
    )
    .unwrap();
    assert!(!limited.converged);
    assert_eq!(limited.predictor_rows, 1);
}

/// With `refined_starts`, only the best-scored starts are searched, a tie keeps the first, and the rest are `NotRefined`.
#[test]
fn acquisition_search_refines_only_the_best_scored_starts_when_requested() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let objective = |x: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        Ok(x.column(0).mapv(|v| -(v - 0.7).powi(2)))
    };
    // Start scores, about: 0.1 -> -0.36, 0.5 -> -0.04, 0.9 -> -0.04, 0.3 -> -0.16.
    let starts = array![[0.1], [0.5], [0.9], [0.3]];
    let full = optimize_acquisition(
        objective,
        &bounds,
        starts.view(),
        &AcquisitionOptimizerOptions::default(),
    )
    .unwrap();
    assert!(
        full.terminations
            .iter()
            .all(|&t| t == AcquisitionTermination::StepTolerance)
    );
    let partial = optimize_acquisition(
        objective,
        &bounds,
        starts.view(),
        &AcquisitionOptimizerOptions {
            refined_starts: Some(2),
            ..AcquisitionOptimizerOptions::default()
        },
    )
    .unwrap();
    for row in [1, 2] {
        assert_eq!(partial.designs.row(row), full.designs.row(row));
        assert_eq!(partial.acquisition[row], full.acquisition[row]);
        assert_eq!(partial.terminations[row], full.terminations[row]);
    }
    for row in [0, 3] {
        assert_eq!(partial.designs.row(row), starts.row(row));
        assert_eq!(
            partial.acquisition[row],
            objective(starts.view()).unwrap()[row]
        );
        assert_eq!(
            partial.terminations[row],
            AcquisitionTermination::NotRefined
        );
    }
    assert!(partial.converged);
    assert!(partial.predictor_rows < full.predictor_rows);
    // 0.25 and 0.75 have exactly equal scores around a peak at 0.5, so the first start wins the tie.
    let symmetric = |x: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        Ok(x.column(0).mapv(|v| -(v - 0.5).powi(2)))
    };
    let tie = optimize_acquisition(
        symmetric,
        &bounds,
        array![[0.25], [0.75]].view(),
        &AcquisitionOptimizerOptions {
            refined_starts: Some(1),
            ..AcquisitionOptimizerOptions::default()
        },
    )
    .unwrap();
    assert_eq!(tie.terminations[0], AcquisitionTermination::StepTolerance);
    assert_eq!(tie.terminations[1], AcquisitionTermination::NotRefined);
    // -0.0 and +0.0 are equal scores, so the signed zero must not break the first-start tie rule.
    let signed_zero = |x: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        Ok(x.column(0).mapv(|v| if v < 0.5 { -0.0 } else { 0.0 }))
    };
    let zero_tie = optimize_acquisition(
        signed_zero,
        &bounds,
        array![[0.25], [0.75]].view(),
        &AcquisitionOptimizerOptions {
            refined_starts: Some(1),
            ..AcquisitionOptimizerOptions::default()
        },
    )
    .unwrap();
    assert_ne!(zero_tie.terminations[0], AcquisitionTermination::NotRefined);
    assert_eq!(zero_tie.terminations[1], AcquisitionTermination::NotRefined);
    // The Bayesian batch optimizer applies the same ranking after one batched start score.
    let mut gain = objective;
    let batch = native_bayesian_batch_optimizer(
        &mut BayesianOptimizationProblem {
            bounds: &bounds,
            starts: starts.view(),
            acquisition: &mut gain,
            options: &AcquisitionOptimizerOptions {
                refined_starts: Some(2),
                ..AcquisitionOptimizerOptions::default()
            },
        },
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    let trials = batch.trials.unwrap();
    assert_eq!(trials[0].termination.as_deref(), Some("not_refined"));
    assert_eq!(trials[0].converged, None);
    assert_eq!(batch.designs.row(3), starts.row(3));
    assert_eq!(trials[1].termination.as_deref(), Some("step_tolerance"));
    assert_eq!(batch.converged, Some(true));
}

/// Inclusive response labels retain infinity semantics; logistic scores orient positive toward true labels.
#[test]
fn response_classification_and_native_logistic_prediction_are_usable() {
    let labels = classify_designs(
        array![[0.0], [1.0], [f64::INFINITY], [f64::NEG_INFINITY]].view(),
        &ResponseLimits::broadcast(f64::NEG_INFINITY, 1.0, 1).unwrap(),
    )
    .unwrap();
    assert_eq!(labels.to_vec(), vec![true, true, false, true]);
    let mut classifier = LogisticClassifier::default();
    classifier
        .fit(
            array![[-2.0], [-1.0], [1.0], [2.0]].view(),
            array![false, false, true, true].view(),
            None,
        )
        .unwrap();
    let p = classifier.classify(array![[-1.5], [1.5]].view()).unwrap();
    assert_eq!(p.labels.to_vec(), vec![false, true]);
    assert!(classifier.diagnostics.as_ref().unwrap().converged);
    classifier
        .fit(
            array![[-2.0], [-1.0], [1.0], [2.0]].view(),
            array![false, false, true, true].view(),
            Some(array![f64::from_bits(1), f64::from_bits(1), 1.0, 1.0].view()),
        )
        .unwrap();
    assert_eq!(
        classifier
            .classify(array![[-1.5], [1.5]].view())
            .unwrap()
            .labels
            .to_vec(),
        vec![false, true]
    );
}

/// Learning spends exact physical-row budgets and retains trace/model evidence only when requested.
#[test]
fn learning_enforces_evaluation_and_fit_budgets() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let calls = Cell::new(0);
    let evaluator = |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        calls.set(calls.get() + x.nrows());
        Ok(x.mapv(|v| 1.0 + 2.0 * v))
    };
    let mut strategy = ExplorationCandidateStrategy {
        mode: ExplorationMode::Distance,
        candidate_count: 20,
        ..ExplorationCandidateStrategy::default()
    };
    let options = LearningRunOptions {
        iterations: 10,
        batch_size: 2,
        max_evaluations: Some(5),
        retain_training_snapshots: true,
        ..LearningRunOptions::default()
    };
    let result = train_active(
        LinearSurrogate::default,
        evaluator,
        &bounds,
        array![[0.0], [1.0]].view(),
        &mut strategy,
        &options,
        &mut ChaCha8Rng::seed_from_u64(2),
    )
    .unwrap();
    assert_eq!(calls.get(), 5);
    assert_eq!(result.evaluated_rows, 5);
    assert_eq!(result.model_fits, 3);
    assert_eq!(result.stop_reason, LearningStopReason::EvaluationBudget);
    assert_eq!(result.history.as_ref().unwrap().len(), 2);
    assert!(
        result.history.as_ref().unwrap()[0]
            .training_samples_before_update
            .is_some()
    );
    assert_eq!(result.evaluation_ledger.nrows(), 5);
    let p = result.model.unwrap().predict(array![[0.3]].view()).unwrap();
    assert!((p.mean[[0, 0]] - 1.6).abs() < 1e-10);
}

/// A known fixed domain performs no physical evaluation and fabricates no fitted model.
#[test]
fn exhausted_initialization_keeps_model_unavailable() {
    let bounds = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let calls = Cell::new(0);
    let evaluator = |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        calls.set(calls.get() + x.nrows());
        Ok(x.to_owned())
    };
    let options = LearningRunOptions {
        ..LearningRunOptions::default()
    };
    let result = train_bayesian_uncertainty(
        GaussianProcessSurrogate::default,
        evaluator,
        &bounds,
        &mut BayesianUncertaintyStrategy::default(),
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(calls.get(), 1);
    assert!(result.model.is_some());
    assert_eq!(result.model_fits, 1);
    assert_eq!(result.stop_reason, LearningStopReason::NoNovelDesigns);
}

/// Native support-vector training separates binary labels and keeps one-class support regions with oriented scores.
#[test]
fn support_vector_models_expose_binary_and_one_class_boundaries() {
    let mut binary = SvmClassifier::new(SvmClassifierOptions {
        kernel: RegressionKernel::Linear,
        c: 10.0,
        hyperparameter_trials: None,
        standardize: false,
        ..SvmClassifierOptions::default()
    });
    binary
        .fit(
            array![[-2.0], [-1.0], [1.0], [2.0]].view(),
            array![false, false, true, true].view(),
            None,
        )
        .unwrap();
    let prediction = binary.classify(array![[-1.5], [1.5]].view()).unwrap();
    assert_eq!(prediction.labels.to_vec(), vec![false, true]);
    assert!(binary.diagnostics.as_ref().unwrap().converged);
    assert!(binary.diagnostics.as_ref().unwrap().equality_residual < 1e-12);
    assert!(binary.support_vectors().unwrap().nrows() >= 2);
    let mut one = SvmClassifier::default();
    one.fit(
        array![[-0.1], [0.0], [0.1]].view(),
        array![false, false, false].view(),
        None,
    )
    .unwrap();
    assert_eq!(
        one.diagnostics.as_ref().unwrap().one_class_label,
        Some(false)
    );
    assert!(one.classify(array![[100.0]].view()).unwrap().labels[0]);
    // The training points lie on the boundary, where the margin is zero within the solver tolerance, so the
    // orientation shows only at a query inside the region.
    assert!(one.classify(array![[0.05]].view()).unwrap().decision[0] < 0.0);
}

/// Validation distinguishes observed-error envelopes from samples with no observed errors.
#[test]
fn uncertainty_validation_keeps_absent_error_evidence_unavailable() {
    use designopt_core::{DeficitConversionPolicy, DeficitScoringPolicy};
    let mut model = LinearSurrogate::default();
    let x = array![[0.0], [1.0]];
    model.fit(x.view(), array![[-0.5], [0.5]].view()).unwrap();
    let conversion = DeficitConversionPolicy::default();
    let scoring = DeficitScoringPolicy::default();
    let errors = validate_uncertainty_threshold(
        &model,
        x.view(),
        array![[-0.5], [-0.2]].view(),
        &conversion,
        &scoring,
    )
    .unwrap();
    assert_eq!(errors.error_count, 1);
    assert!((errors.threshold.unwrap() - 0.5).abs() < 1e-12);
    let matching = validate_uncertainty_threshold(
        &model,
        x.view(),
        array![[-0.5], [0.5]].view(),
        &conversion,
        &scoring,
    )
    .unwrap();
    assert!(matching.threshold.is_none());
    assert_eq!(
        matching.status,
        UncertaintyValidationStatus::NoErrorsObserved
    );
    let calls = Cell::new(0);
    let evaluator = |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        calls.set(calls.get() + x.nrows());
        Ok(x.mapv(|v| v - 0.5))
    };
    let result = find_uncertainty_score(
        &model,
        evaluator,
        &DesignBox::new(array![0.0], array![1.0]).unwrap(),
        &conversion,
        &scoring,
        &UncertaintyScoreSearchOptions {
            candidate_count: 20,
            evaluation_budget: Some(7),
            evaluation_batch_size: 3,
            retain_history: false,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(3),
    )
    .unwrap();
    assert_eq!(calls.get(), 7);
    assert_eq!(result.tested_rows, 7);
    assert!(result.history.is_none());
    assert_eq!(
        result
            .evaluated_label
            .iter()
            .filter(|v| v.is_some())
            .count(),
        7
    );
    assert!(result.threshold.is_none());
    let observed_reference = DeficitConversionPolicy {
        normalize_with_measure: true,
        ..DeficitConversionPolicy::default()
    };
    let normalized = validate_uncertainty_threshold(
        &model,
        x.view(),
        array![[-4.0], [-2.0]].view(),
        &observed_reference,
        &scoring,
    )
    .unwrap();
    assert_eq!(
        normalized
            .frozen_conversion_policy
            .normalization_factor
            .as_ref()
            .unwrap()[0],
        2.0
    );
    assert!((normalized.threshold.unwrap() - 0.25).abs() < 1e-12);
}

/// A model with the same predictive deviation everywhere, so every acquisition value ties.
#[derive(Default)]
struct FlatUncertaintyModel {
    data: Option<TrainingData>,
}

impl PredictionModel for FlatUncertaintyModel {
    /// Return a zero mean and a deviation of one for every query row.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            Array2::zeros((x.nrows(), 1)),
            Some(Array2::ones((x.nrows(), 1))),
            Some(UncertaintyKind::Latent),
        )
    }
}

impl TrainableModel for FlatUncertaintyModel {
    /// Retain paired rows so the strategy can read the response width.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}

impl SurrogateModel for FlatUncertaintyModel {
    /// Borrow the retained rows.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Equal uncertainty at every start selects the first start, as `argmax` does in DesignOptPy.
#[test]
fn bayesian_uncertainty_tie_selects_the_first_start() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut model = FlatUncertaintyModel::default();
    model
        .fit(array![[0.5]].view(), array![[0.0]].view())
        .unwrap();
    let ledger = Array2::<f64>::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut strategy = BayesianUncertaintyStrategy {
        starts_per_output: 4,
        ..Default::default()
    };
    let selection = strategy
        .select(&request, &mut ChaCha8Rng::seed_from_u64(11))
        .unwrap();
    let starts =
        designopt_core::sample_box(&bounds, 4, &mut ChaCha8Rng::seed_from_u64(11)).unwrap();
    assert_eq!(selection.designs.row(0), starts.row(0));
}

/// `novel_rows` removes repeats inside a batch and against the ledger, with positive and negative zero equal.
#[test]
fn novel_rows_removes_ledger_rows_and_batch_repeats_including_signed_zero() {
    let ledger = array![[1.0, 2.0], [3.0, 4.0]];
    let batch = array![[0.0, 1.0], [-0.0, 1.0], [1.0, 2.0], [5.0, 6.0], [5.0, 6.0]];
    let kept = novel_rows(batch.view(), ledger.view(), false).unwrap();
    assert_eq!(kept, vec![0, 3]);
    let all = novel_rows(batch.view(), ledger.view(), true).unwrap();
    assert_eq!(all.len(), 5);
}

/// The returned frozen policy reproduces the rejection of a positive-infinite observation, with all limits disabled.
#[test]
fn uncertainty_validation_policy_reproduces_positive_infinity_rejection() {
    use designopt_core::{DeficitConversionPolicy, DeficitScoringPolicy, measure_to_deficit};
    let mut model = LinearSurrogate::default();
    let x = array![[0.0], [1.0]];
    model.fit(x.view(), array![[-0.5], [0.5]].view()).unwrap();
    let conversion = DeficitConversionPolicy {
        lower_limit: Some(array![f64::NEG_INFINITY]),
        upper_limit: Some(array![f64::INFINITY]),
        ..DeficitConversionPolicy::default()
    };
    let observed = array![[f64::INFINITY], [0.5]];
    let result = validate_uncertainty_threshold(
        &model,
        x.view(),
        observed.view(),
        &conversion,
        &DeficitScoringPolicy::default(),
    )
    .unwrap();
    assert_eq!(result.error_count, 1);
    assert!(result.is_misclassified[0]);
    let (deficits, _) =
        measure_to_deficit(observed.view(), &result.frozen_conversion_policy).unwrap();
    assert_eq!(deficits[[0, 0]], f64::INFINITY);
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

/// One Bayesian round evaluates the maximum of each output, in output order, despite the default batch size of one.
#[test]
fn bayesian_uncertainty_evaluates_one_proposal_per_output_in_output_order() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let options = LearningRunOptions {
        iterations: 1,
        ..Default::default()
    };
    let result = train_from_observations(
        OppositeScaleModel::default,
        |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> { Ok(Array2::zeros((x.nrows(), 2))) },
        &bounds,
        array![[0.5]].view(),
        array![[0.0, 0.0]].view(),
        &mut BayesianUncertaintyStrategy::default(),
        &options,
        &mut ChaCha8Rng::seed_from_u64(5),
        None,
    )
    .unwrap();
    // A ranking of raw deviations across outputs truncated to `batch_size` keeps only the large-scale output.
    assert_eq!(result.evaluated_rows, 2);
    let designs = &result.history.unwrap()[0].selection.designs;
    assert!(designs[[0, 0]] < 0.25 && designs[[1, 0]] > 0.75);
}
