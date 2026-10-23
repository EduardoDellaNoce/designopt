//! Behavioral qualification of acquisition, classification, and evaluation budgets.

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
        initial_evaluation_ledger: Some(array![[-1.0], [2.0]]),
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
    assert_eq!(
        result.evaluation_ledger,
        array![[-1.0], [2.0], [0.0], [1.0]]
    );
    let model = result.model.unwrap();
    assert_eq!(model.training_data().unwrap().samples, samples);
    assert!((model.predict(array![[0.5]].view()).unwrap().mean[[0, 0]] - 0.5).abs() < 1e-12);
}

/// Gaussian tail probabilities retain representable mass and deterministic boundaries have no classification risk.
#[test]
fn acquisition_preserves_gaussian_tails_and_distinguishes_missing_uncertainty() {
    let p = Prediction::new(array![[0.0]], Some(array![[1.0]]), None).unwrap();
    let positive = gaussian_misclassification_probability(
        &p,
        &ResponseLimits::broadcast(9.0, 10.0, 1).unwrap(),
    )
    .unwrap()[0];
    let negative = gaussian_misclassification_probability(
        &p,
        &ResponseLimits::broadcast(-10.0, -9.0, 1).unwrap(),
    )
    .unwrap()[0];
    assert!(positive > 1e-20);
    assert!((positive / negative - 1.0).abs() < 1e-12);
    let deterministic = Prediction::new(array![[0.0]], Some(array![[0.0]]), None).unwrap();
    assert_eq!(
        gaussian_misclassification_probability(
            &deterministic,
            &ResponseLimits::broadcast(0.0, 0.0, 1).unwrap()
        )
        .unwrap()[0],
        0.0
    );
    let no_sigma = Prediction::new(array![[0.0]], None, None).unwrap();
    assert!(
        gaussian_misclassification_acquisition(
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
        initial_evaluation_ledger: Some(array![[0.5]]),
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
    assert_eq!(calls.get(), 0);
    assert!(result.model.is_none());
    assert_eq!(result.model_fits, 0);
    assert_eq!(result.stop_reason, LearningStopReason::NoNovelDesigns);
}

/// Native support-vector training separates binary labels and retains one-class support regions with oriented scores.
#[test]
fn support_vector_models_expose_binary_and_one_class_boundaries() {
    let mut binary = SvmClassifier::new(SvmClassifierOptions {
        kernel: RegressionKernel::Linear,
        c: 10.0,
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
    assert!(one.classify(array![[0.0]].view()).unwrap().decision[0] < 0.0);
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
            evaluation_budget: 7,
            evaluation_batch_size: 3,
            retain_history: false,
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
