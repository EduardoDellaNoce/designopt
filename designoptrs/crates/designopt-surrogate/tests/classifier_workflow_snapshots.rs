//! Full classifier snapshots, physical infinity signals, and retry work use the shared native learning controls.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

#[derive(Default)]
struct BoundaryModel {
    samples: Array2<f64>,
    labels: Array1<bool>,
}
impl ClassifierModel for BoundaryModel {
    /// The exact boundary is x=0.5, with signed decisions positive toward the true class.
    fn classify(&self, x: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        let decision = x.column(0).mapv(|value| value - 0.5);
        Ok(ClassificationPrediction {
            labels: decision.mapv(|value| value >= 0.0),
            decision,
            probability_true: None,
        })
    }
}
impl TrainableClassifier for BoundaryModel {
    /// Own finite designs and Boolean labels. No Clone implementation is required for this classifier.
    fn fit_labels(
        &mut self,
        x: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        _: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.samples = x.to_owned();
        self.labels = labels.to_owned();
        Ok(())
    }
}

/// A resumed classifier cannot mix labels from different physical response channels.
#[test]
fn classifier_resume_rejects_changed_channel_before_sampler_evaluator_or_factory() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap();
    let fitted = ClassifierWorkflowModel::from_fitted(
        BoundaryModel::default(),
        array![[0.0]].view(),
        array![false].view(),
        ClassificationPredicate::new(
            LearningResponseChoice::Performance,
            limits.lower.clone(),
            limits.upper.clone(),
        )
        .unwrap(),
    )
    .unwrap();
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
        panic!("mismatched provenance must fail before sampling")
    };
    let mut strategy = ClassifierBoundaryStrategy {
        sampler: Some(&mut sampler),
        ..Default::default()
    };
    let result = train_classifier_workflow(
        || -> Result<BoundaryModel> { panic!("mismatched provenance must fail before fitting") },
        |_: ArrayView2<'_, f64>| -> Result<LearningEvaluation<()>> {
            panic!("mismatched provenance must fail before physical evaluation")
        },
        &bounds,
        &limits,
        MappingLearningInitialization::Model(fitted),
        &mut strategy,
        &LearningWorkflowOptions::default(),
        MappingLearningCallbacks::<
            ClassifierWorkflowModel<BoundaryModel>,
            (),
            ClassifierBoundaryDiagnostics,
        >::default(),
        LearningResponseChoice::PhysicalFeasibility,
        &mut ChaCha8Rng::seed_from_u64(0),
    );
    assert!(result.is_err());
}

/// Full checkpoints use an explicit independent provider. An exhausted first pool predicts every row before retrying.
#[test]
fn classifier_full_snapshot_retry_and_metadata_need_no_clone_bound() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let history = array![[-1.0], [0.1], [0.9], [2.0]];
    let labels = array![false, false, true, true];
    let mut classifier = BoundaryModel::default();
    classifier
        .fit_labels(history.view(), labels.view(), None)
        .unwrap();
    let fitted = ClassifierWorkflowModel::from_fitted(
        classifier,
        history.view(),
        labels.view(),
        ClassificationPredicate::new(
            LearningResponseChoice::Performance,
            array![f64::NEG_INFINITY],
            array![0.0],
        )
        .unwrap(),
    )
    .unwrap();
    let sampler_calls = Cell::new(0);
    let mut sampler = |_: &DesignBox, count: usize, _: &mut dyn RngCore| {
        sampler_calls.set(sampler_calls.get() + 1);
        Ok(if count == 2 {
            array![[0.1], [0.9]]
        } else {
            assert_eq!(count, 20);
            Array2::from_shape_fn((count, 1), |(row, _)| if row % 2 == 0 { 0.4 } else { 0.6 })
        })
    };
    let mut strategy = ClassifierBoundaryStrategy {
        options: ClassifierBoundaryOptions {
            candidate_count: 2,
            ..Default::default()
        },
        sampler: Some(&mut sampler),
        ..Default::default()
    };
    let mut provider = |wrapped: &ClassifierWorkflowModel<BoundaryModel>| {
        wrapped.snapshot_with(&mut |original: &BoundaryModel| {
            Ok(BoundaryModel {
                samples: original.samples.clone(),
                labels: original.labels.clone(),
            })
        })
    };
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 1,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::FullModels,
            ..Default::default()
        },
        ..Default::default()
    };
    let callbacks = MappingLearningCallbacks {
        learning: LearningWorkflowCallbacks {
            model_snapshotter: Some(&mut provider),
            ..Default::default()
        },
        ..MappingLearningCallbacks::<
            ClassifierWorkflowModel<BoundaryModel>,
            (),
            ClassifierBoundaryDiagnostics,
            String,
        >::default()
    };
    let result = train_classifier_workflow(
        || Ok(BoundaryModel::default()),
        |x: ArrayView2<'_, f64>| {
            LearningEvaluation::new(
                Some(Array2::from_elem((x.nrows(), 1), f64::INFINITY)),
                None,
                Some(String::from("physical rejection")),
            )
        },
        &bounds,
        &ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap(),
        MappingLearningInitialization::Model(fitted),
        &mut strategy,
        &options,
        callbacks,
        LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(5),
    )
    .unwrap();
    assert_eq!(
        (
            sampler_calls.get(),
            result.learning.evaluated_rows,
            result.learning.model_fits
        ),
        (2, 1, 1)
    );
    assert_eq!(
        result.learning.prediction_work,
        LearningPredictionWork { calls: 2, rows: 22 }
    );
    let records = result.learning.history.as_ref().unwrap();
    assert_eq!(
        (
            records[0].strategy_diagnostics.candidate_pools,
            records[0].strategy_diagnostics.proposed_rows,
            records[0].strategy_diagnostics.novel_rows
        ),
        (2, 22, 2)
    );
    let checkpoint = result.learning.final_checkpoint.as_ref().unwrap();
    match checkpoint.snapshot.as_ref().unwrap() {
        LearningWorkflowSnapshot::Model(model) => {
            assert_eq!(model.labels().unwrap().len(), 4);
            assert_eq!(model.classifier().samples.nrows(), 4);
        }
        _ => panic!("complete classifier snapshot expected"),
    }
    assert_eq!(
        result
            .learning
            .model
            .as_ref()
            .unwrap()
            .labels()
            .unwrap()
            .len(),
        5
    );
    let physical = result.evaluation_history.as_ref().unwrap()[0]
        .evaluation
        .as_ref()
        .unwrap();
    assert!(physical.performance.as_ref().unwrap()[[0, 0]].is_infinite());
    assert_eq!(physical.metadata.as_deref(), Some("physical rejection"));
    assert!(
        result.performance.is_none(),
        "resumed complete historical physical channels remain unavailable"
    );
}

/// Native support-vector learning starts from one class and fits both labels after the selected physical evaluation.
#[test]
fn native_classifier_one_class_bootstrap_preserves_infinite_physical_responses() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut sampler = |_: &DesignBox, count: usize, _: &mut dyn RngCore| {
        assert_eq!(count, 1);
        Ok(array![[0.9]])
    };
    let mut strategy = ClassifierBoundaryStrategy {
        options: ClassifierBoundaryOptions {
            candidate_count: 1,
            ..Default::default()
        },
        sampler: Some(&mut sampler),
        ..Default::default()
    };
    let mut provider = |model: &ClassifierWorkflowModel<SvmClassifier>| {
        Ok(model
            .classifier()
            .diagnostics
            .as_ref()
            .unwrap()
            .one_class_label)
    };
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 1,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Parameters,
            ..Default::default()
        },
        ..Default::default()
    };
    let callbacks = MappingLearningCallbacks {
        learning: LearningWorkflowCallbacks {
            parameter_snapshotter: Some(&mut provider),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = train_classifier_workflow(
        || Ok(SvmClassifier::default()),
        |x: ArrayView2<'_, f64>| {
            LearningEvaluation::<()>::new(
                Some(x.mapv(|value| if value < 0.5 { f64::INFINITY } else { -1.0 })),
                None,
                None,
            )
        },
        &bounds,
        &ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap(),
        MappingLearningInitialization::Designs(array![[0.0], [0.1]]),
        &mut strategy,
        &options,
        callbacks,
        LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(
        (result.learning.evaluated_rows, result.learning.model_fits),
        (3, 2)
    );
    match result
        .learning
        .final_checkpoint
        .as_ref()
        .unwrap()
        .snapshot
        .as_ref()
        .unwrap()
    {
        LearningWorkflowSnapshot::Parameters(label) => assert_eq!(*label, Some(false)),
        _ => panic!("pre-update one-class state expected"),
    }
    let final_model = result.learning.model.as_ref().unwrap();
    assert_eq!(final_model.labels().unwrap(), array![false, false, true]);
    assert_eq!(
        final_model
            .classifier()
            .diagnostics
            .as_ref()
            .unwrap()
            .one_class_label,
        None
    );
    assert!(result.performance.as_ref().unwrap()[[0, 0]].is_infinite());
}

/// An exhausted retry predicts both full pools but creates no update snapshot or physical evaluation.
#[test]
fn exhausted_classifier_retry_keeps_no_checkpoint_or_fake_physical_evidence() {
    let bounds = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let mut model = BoundaryModel::default();
    model
        .fit_labels(array![[0.5]].view(), array![true].view(), None)
        .unwrap();
    let fitted = ClassifierWorkflowModel::from_fitted(
        model,
        array![[0.5]].view(),
        array![true].view(),
        ClassificationPredicate::new(
            LearningResponseChoice::Performance,
            array![f64::NEG_INFINITY],
            array![0.0],
        )
        .unwrap(),
    )
    .unwrap();
    let mut strategy = ClassifierBoundaryStrategy {
        options: ClassifierBoundaryOptions {
            candidate_count: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut provider = |model: &ClassifierWorkflowModel<BoundaryModel>| Ok(model.labels().unwrap());
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 1,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Parameters,
            ..Default::default()
        },
        ..Default::default()
    };
    let callbacks = MappingLearningCallbacks {
        learning: LearningWorkflowCallbacks {
            parameter_snapshotter: Some(&mut provider),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = train_classifier_workflow(
        || Ok(BoundaryModel::default()),
        |_: ArrayView2<'_, f64>| -> Result<LearningEvaluation<()>> {
            panic!("exhausted fixed domain must not evaluate")
        },
        &bounds,
        &ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1).unwrap(),
        MappingLearningInitialization::Model(fitted),
        &mut strategy,
        &options,
        callbacks,
        LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(
        (result.learning.evaluated_rows, result.learning.model_fits),
        (0, 0)
    );
    assert_eq!(
        result.learning.prediction_work,
        LearningPredictionWork { calls: 2, rows: 22 }
    );
    assert_eq!(
        (
            strategy.last_diagnostics.candidate_pools,
            strategy.last_diagnostics.proposed_rows
        ),
        (2, 22)
    );
    assert!(result.learning.final_checkpoint.is_none());
    assert!(result.final_checkpoint_evaluation.is_none());
    assert_eq!(result.learning.history.as_ref().unwrap().len(), 1);
    assert!(
        result.learning.history.as_ref().unwrap()[0]
            .snapshot
            .is_none()
    );
}
