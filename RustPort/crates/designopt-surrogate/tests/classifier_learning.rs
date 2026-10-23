//! Behavioral qualification of boundary selection, one-class initialization, and physical work accounting.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Native classifier learning spends only permitted physical rows and fits and retains one-class initialization.
#[test]
fn svm_learning_obeys_physical_fit_and_proposal_budgets() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let rows = Cell::new(0);
    let evaluate = |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        rows.set(rows.get() + x.nrows());
        Ok(x.mapv(|v| v - 0.5))
    };
    let options = SvmActiveLearningOptions {
        learning: ClassifierActiveLearningOptions {
            run: LearningRunOptions {
                iterations: 10,
                batch_size: 2,
                max_evaluations: Some(5),
                retain_training_snapshots: true,
                ..LearningRunOptions::default()
            },
            candidate_count: 20,
            ..ClassifierActiveLearningOptions::default()
        },
        ..SvmActiveLearningOptions::default()
    };
    let result = train_svm_active(
        evaluate,
        &bounds,
        &limits,
        ClassifierInitialization::Designs(array![[0.0], [1.0]].view()),
        &options,
        &mut ChaCha8Rng::seed_from_u64(4),
    )
    .unwrap();
    assert_eq!(rows.get(), 5);
    assert_eq!(result.evaluated_rows, 5);
    assert_eq!(result.model_fits, 3);
    assert_eq!(result.completed_rounds, 2);
    assert_eq!(result.predictor_rows, 40);
    assert_eq!(result.candidate_pools, 2);
    assert_eq!(result.stop_reason, LearningStopReason::EvaluationBudget);
    assert_eq!(result.evaluation_ledger.nrows(), 5);
    assert!(
        result.history.as_ref().unwrap()[0]
            .training_samples_before_update
            .is_some()
    );
    let only_initial = SvmActiveLearningOptions {
        learning: ClassifierActiveLearningOptions {
            run: LearningRunOptions {
                maximum_model_fits: Some(1),
                ..LearningRunOptions::default()
            },
            ..ClassifierActiveLearningOptions::default()
        },
        ..SvmActiveLearningOptions::default()
    };
    let result = train_svm_active(
        |x| Ok(x.mapv(|v| v - 0.5)),
        &bounds,
        &limits,
        ClassifierInitialization::Designs(array![[0.1]].view()),
        &only_initial,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(
        result.model.unwrap().diagnostics.unwrap().one_class_label,
        Some(true)
    );
    assert_eq!(result.stop_reason, LearningStopReason::FitBudget);
    assert_eq!(result.evaluated_rows, 1);
    assert_eq!(result.completed_rounds, 0);
}

/// An analytic classifier exposes the learning workflow's margin ranking independently of numerical boundary fitting.
struct KnownBoundary;

impl ClassifierModel for KnownBoundary {
    /// Return a fixed positive-for-true decision x minus one half for finite single-coordinate rows.
    fn classify(&self, x: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        let decision = x.column(0).mapv(|v| v - 0.5);
        Ok(ClassificationPrediction {
            labels: decision.mapv(|v| v >= 0.0),
            decision,
            probability_true: None,
        })
    }
}

impl TrainableClassifier for KnownBoundary {
    /// Accept supplied Boolean observations without changing the analytic boundary used to test proposal ranking.
    fn fit_labels(
        &mut self,
        _x: ArrayView2<'_, f64>,
        _y: ArrayView1<'_, bool>,
        _weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Boundary learning selects the smallest absolute decision margin, which does not require a probability estimate.
#[test]
fn classifier_candidates_are_ranked_by_absolute_margin() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let options = ClassifierActiveLearningOptions {
        run: LearningRunOptions {
            iterations: 1,
            ..LearningRunOptions::default()
        },
        candidate_count: 12,
        retain_candidates: true,
        ..ClassifierActiveLearningOptions::default()
    };
    let fits = Cell::new(0);
    let result = train_classifier_active(
        || {
            fits.set(fits.get() + 1);
            KnownBoundary
        },
        |x| Ok(x.mapv(|v| v - 0.5)),
        &bounds,
        &limits,
        ClassifierInitialization::Observations {
            samples: array![[0.0], [1.0]].view(),
            measures: array![[-0.5], [0.5]].view(),
        },
        &options,
        &mut ChaCha8Rng::seed_from_u64(9),
    )
    .unwrap();
    assert_eq!(fits.get(), result.model_fits);
    assert_eq!(result.evaluated_rows, 1);
    let record = &result.history.as_ref().unwrap()[0];
    let minimum = record
        .candidate_decisions
        .as_ref()
        .unwrap()
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min);
    assert_eq!(record.decision_before_update[0].abs(), minimum);
    assert!(![0.0, 1.0].contains(&record.evaluated_designs[[0, 0]]));
}

/// Exhausted fixed-domain initialization invokes no physical evaluator and returns no fabricated classifier.
#[test]
fn known_fixed_domain_exhausts_classifier_initialization() {
    let bounds = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let calls = Cell::new(0);
    let options = SvmActiveLearningOptions {
        learning: ClassifierActiveLearningOptions {
            run: LearningRunOptions {
                initial_evaluation_ledger: Some(array![[0.5]]),
                ..LearningRunOptions::default()
            },
            ..ClassifierActiveLearningOptions::default()
        },
        ..SvmActiveLearningOptions::default()
    };
    let result = train_svm_active(
        |x| {
            calls.set(calls.get() + x.nrows());
            Ok(x.to_owned())
        },
        &bounds,
        &limits,
        ClassifierInitialization::Uniform,
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert!(result.model.is_none());
    assert_eq!(result.evaluated_rows, 0);
    assert_eq!(result.model_fits, 0);
    assert_eq!(calls.get(), 0);
    assert_eq!(result.stop_reason, LearningStopReason::NoNovelDesigns);
    let resumed = ClassifierActiveLearningOptions {
        run: LearningRunOptions {
            maximum_model_fits: Some(0),
            ..LearningRunOptions::default()
        },
        ..ClassifierActiveLearningOptions::default()
    };
    let result = train_classifier_active(
        || KnownBoundary,
        |x| Ok(x.to_owned()),
        &bounds,
        &limits,
        ClassifierInitialization::Observations {
            samples: array![[0.5]].view(),
            measures: array![[f64::INFINITY]].view(),
        },
        &resumed,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(result.design_samples.nrows(), 1);
    assert_eq!(result.evaluation_ledger.nrows(), 1);
    assert_eq!(result.labels.to_vec(), vec![false]);
    assert!(result.model.is_none());
}
