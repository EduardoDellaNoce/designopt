//! Behavioral qualification of boundary selection, one-class initialization, and physical work accounting.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Native classifier learning spends only permitted physical rows and retains one-class initialization.
#[test]
fn svm_learning_obeys_physical_and_proposal_budgets() {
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
                iterations: 0,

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
    assert_eq!(result.stop_reason, LearningStopReason::IterationsCompleted);
    assert_eq!(result.evaluated_rows, 1);
    assert_eq!(result.completed_rounds, 0);
}

/// Opt-in search reuse refits with the pair of the last search and reports no search work for those fits.
/// It protects the default (a search at every fit) and the diagnostics of a reused fit.
#[test]
fn svm_learning_reuses_the_searched_pair_only_when_requested() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let samples = array![[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]];
    let measures = samples.mapv(|v| v - 0.5);
    let run = |reuse_search_fits| {
        let options = SvmActiveLearningOptions {
            learning: ClassifierActiveLearningOptions {
                run: LearningRunOptions {
                    iterations: 2,
                    ..LearningRunOptions::default()
                },
                candidate_count: 20,
                ..ClassifierActiveLearningOptions::default()
            },
            reuse_search_fits,
            ..SvmActiveLearningOptions::default()
        };
        train_svm_active(
            |x| Ok(x.mapv(|v| v - 0.5)),
            &bounds,
            &limits,
            ClassifierInitialization::Observations {
                samples: samples.view(),
                measures: measures.view(),
            },
            &options,
            &mut ChaCha8Rng::seed_from_u64(1),
        )
        .unwrap()
    };
    let mut initial = SvmClassifier::default();
    let labels = classify_designs(measures.view(), &limits).unwrap();
    initial.fit(samples.view(), labels.view(), None).unwrap();
    let searched = initial.diagnostics.unwrap();
    assert!(searched.search_trials > 0);
    let reused = run(usize::MAX);
    assert_eq!(reused.completed_rounds, 2);
    let evidence = reused.model.unwrap().diagnostics.unwrap();
    assert_eq!(evidence.search_trials, 0);
    assert_eq!(evidence.search_score, None);
    assert_eq!(evidence.estimator_fits, 1);
    assert_eq!(evidence.box_constraint, searched.box_constraint);
    assert_eq!(evidence.kernel_scale, searched.kernel_scale);
    let default = run(0).model.unwrap().diagnostics.unwrap();
    assert!(default.search_trials > 0);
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

/// A fixed domain evaluates one distinct initial design and stops after its exhausted classifier retry.
#[test]
fn fixed_domain_initializes_once_then_exhausts_classifier_retry() {
    let bounds = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let calls = Cell::new(0);
    let options = SvmActiveLearningOptions::default();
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
    assert!(result.model.is_some());
    assert_eq!(result.evaluated_rows, 1);
    assert_eq!(result.model_fits, 1);
    assert_eq!(calls.get(), 1);
    assert_eq!(result.stop_reason, LearningStopReason::NoNovelDesigns);
    let resumed = ClassifierActiveLearningOptions::default();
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
    assert!(result.model.is_some());
}

/// The classifier result counts every round that requested proposals, also a final round without a novel
/// candidate, independently of the retained history; a round that the budget prevents is not counted.
///
/// Fixtures: the SVM trainer on `[0, 1]` with the response `x - 0.5`, the initial designs `[0]` and `[1]`, one
/// design per round, and pools of 20 rows: three rounds without stop give `proposal_rounds == 3` with and
/// without a retained history; `max_evaluations` equal to the two initial rows gives `proposal_rounds == 0`.
/// The fixed domain `[0.5, 0.5]` of `fixed_domain_initializes_once_then_exhausts_classifier_retry`: every pool
/// row equals the evaluated initial design, so the pool and the retry pool hold only known rows, and the run
/// gives `proposal_rounds == 1`, `completed_rounds == 0`, and `candidate_pools == 2`.
///
/// Regression: the counter is missing, skips the empty round, counts retry pools as rounds, counts a
/// budget-prevented round, or depends on history retention.
#[test]
fn classifier_result_counts_proposal_rounds() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let run = |retain_history: bool, max_evaluations: Option<usize>| {
        let options = SvmActiveLearningOptions {
            learning: ClassifierActiveLearningOptions {
                run: LearningRunOptions {
                    iterations: 3,
                    batch_size: 1,
                    max_evaluations,
                    retain_history,
                    ..LearningRunOptions::default()
                },
                candidate_count: 20,
                ..ClassifierActiveLearningOptions::default()
            },
            ..SvmActiveLearningOptions::default()
        };
        train_svm_active(
            |x: ArrayView2<'_, f64>| Ok(x.mapv(|v| v - 0.5)),
            &bounds,
            &limits,
            ClassifierInitialization::Designs(array![[0.0], [1.0]].view()),
            &options,
            &mut ChaCha8Rng::seed_from_u64(4),
        )
        .unwrap()
    };
    for retain_history in [true, false] {
        let result = run(retain_history, None);
        assert_eq!(result.proposal_rounds, 3);
        assert_eq!(result.completed_rounds, 3);
        if let Some(history) = &result.history {
            assert_eq!(history.len(), result.proposal_rounds);
        }
    }
    let prevented = run(true, Some(2));
    assert_eq!(prevented.proposal_rounds, 0);
    assert_eq!(prevented.stop_reason, LearningStopReason::EvaluationBudget);

    let fixed = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let exhausted = train_svm_active(
        |x| Ok(x.to_owned()),
        &fixed,
        &limits,
        ClassifierInitialization::Uniform,
        &SvmActiveLearningOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(exhausted.stop_reason, LearningStopReason::NoNovelDesigns);
    assert_eq!(exhausted.proposal_rounds, 1);
    assert_eq!(exhausted.completed_rounds, 0);
    assert_eq!(exhausted.candidate_pools, 2);
}
