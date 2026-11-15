//! Behavior regressions for raw evaluations, accepted training rows, and final update checkpoints.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::{Cell, RefCell};

#[derive(Clone, Default)]
struct RetainedModel {
    data: Option<TrainingData>,
}
impl PredictionModel for RetainedModel {
    /// Return the analytic coordinate response; uncertainty is unavailable.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(x.to_owned(), None, None)
    }
}
impl TrainableModel for RetainedModel {
    /// Fit complete finite rows. Infinite raw observations remain outside the retained model.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}
impl SurrogateModel for RetainedModel {
    /// Borrow accepted paired rows after the latest successful fit.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

struct Proposals {
    next: usize,
}
impl LearningWorkflowStrategy for Proposals {
    type RoundState = ();
    /// This controlled strategy has no diagnostic payload.
    fn snapshot_state(&self) {}
    /// Propose two novel coordinates, then repeat the last one to isolate the final-update rule.
    fn propose(
        &mut self,
        _: &CandidateRequest<'_>,
        _: usize,
        _: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        let value = [0.5, 0.75, 0.75][self.next.min(2)];
        self.next += 1;
        Ok(vec![
            CandidateSelection {
                designs: array![[value]],
                acquisition: None,
                candidates: None,
                candidate_acquisition: None,
                optimizer_result: None,
                used_region_fallback: None,
            }
            .into(),
        ])
    }
}

/// An off-cadence update stays the final checkpoint when a later round evaluates no design.
#[test]
fn final_checkpoint_keeps_last_update_without_changing_streamed_cadence_records() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut model = RetainedModel::default();
    model
        .fit(array![[0.25]].view(), array![[0.25]].view())
        .unwrap();
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 3,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Checkpoints,
            cadence: 10,
            retain_final: true,
        },
        ..LearningWorkflowOptions::top_down()
    };
    let copies = Cell::new(0);
    let mut provider = |current: &RetainedModel| {
        copies.set(copies.get() + 1);
        Ok(current.clone())
    };
    let streamed = RefCell::new(Vec::new());
    let mut trace = |record: &LearningWorkflowIteration<RetainedModel, (), ()>| {
        streamed
            .borrow_mut()
            .push((record.iteration, record.snapshot.is_some()));
        Ok(())
    };
    let callbacks = LearningWorkflowCallbacks {
        model_snapshotter: Some(&mut provider),
        trace_sink: Some(&mut trace),
        ..LearningWorkflowCallbacks::<RetainedModel>::default()
    };
    let mapped = train_mapping_workflow(
        || Ok(RetainedModel::default()),
        |x: ArrayView2<'_, f64>| LearningEvaluation::new(Some(x.to_owned()), None, Some(x[[0, 0]])),
        &bounds,
        MappingLearningInitialization::Model(model),
        &mut Proposals { next: 0 },
        &options,
        MappingLearningCallbacks {
            learning: callbacks,
            trace_sink: None,
        },
        &mut LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    let physical = mapped.final_checkpoint_evaluation.as_ref().unwrap();
    assert_eq!(physical.iteration, 2);
    assert_eq!(physical.evaluation.as_ref().unwrap().metadata, Some(0.75));
    let result = mapped.learning;
    assert_eq!(result.completed_rounds, 2);
    assert_eq!(result.stop_reason, LearningStopReason::IterationsCompleted);
    let records = result.history.as_ref().unwrap();
    assert_eq!(
        records
            .iter()
            .map(|record| record.snapshot.is_some())
            .collect::<Vec<_>>(),
        vec![true, false, false]
    );
    assert_eq!(copies.get(), 2);
    assert_eq!(*streamed.borrow(), vec![(1, true), (2, false), (3, false)]);
    let checkpoint = result.final_checkpoint.as_ref().unwrap();
    assert_eq!(checkpoint.iteration, 2);
    match checkpoint.snapshot.as_ref().unwrap() {
        LearningWorkflowSnapshot::Model(model) => assert_eq!(
            model.training_data().unwrap().samples,
            array![[0.25], [0.5]]
        ),
        _ => panic!("independent model checkpoint expected"),
    }
}

/// Raw infinity remains in physical records and the ledger, while results return the model's accepted finite rows.
#[test]
fn rejected_initial_rows_remain_physical_evidence_without_entering_training_results() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 0,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    let result = train_mapping_workflow(
        || Ok(RetainedModel::default()),
        |_: ArrayView2<'_, f64>| {
            LearningEvaluation::<()>::new(
                Some(array![[0.25], [0.5], [f64::INFINITY]]),
                Some(array![
                    [f64::NEG_INFINITY],
                    [f64::INFINITY],
                    [f64::INFINITY]
                ]),
                None,
            )
        },
        &bounds,
        MappingLearningInitialization::Designs(array![[0.25], [0.5], [0.75]]),
        &mut Proposals { next: 0 },
        &options,
        MappingLearningCallbacks::<RetainedModel>::default(),
        &mut LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(result.learning.design_samples, array![[0.25], [0.5]]);
    assert_eq!(
        result.learning.evaluation_ledger,
        array![[0.25], [0.5], [0.75]]
    );
    assert_eq!(result.learning.evaluated_rows, 3);
    assert_eq!(
        result
            .initial_evaluation
            .as_ref()
            .unwrap()
            .performance
            .as_ref()
            .unwrap()[[2, 0]],
        f64::INFINITY
    );
    assert_eq!(
        result
            .initial_evaluation
            .as_ref()
            .unwrap()
            .physical_feasibility
            .as_ref()
            .unwrap()[[0, 0]],
        f64::NEG_INFINITY
    );
}

/// An infinite new row can leave a fresh fit valid, but cannot perform an append update by itself.
#[test]
fn rejected_new_batch_preserves_fresh_fit_history_but_fails_append_update() {
    for append in [false, true] {
        let options = LearningWorkflowOptions {
            run: LearningRunOptions {
                iterations: 1,
                ..Default::default()
            },
            snapshot: LearningSnapshotPolicy {
                mode: LearningSnapshotMode::MetricsOnly,
                ..Default::default()
            },
            fit_policy: if append {
                LearningFitPolicy::AppendUpdate
            } else {
                LearningFitPolicy::FreshFit
            },
            retain_accepted_training_rows: append,
            ..Default::default()
        };
        let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
        let result = train_learning_workflow(
            || Ok(RetainedModel::default()),
            |_: ArrayView2<'_, f64>| Ok(array![[f64::INFINITY]]),
            &bounds,
            LearningWorkflowInitialization::Observations {
                samples: array![[0.0], [1.0]],
                measures: array![[0.0], [1.0]],
            },
            &mut Proposals { next: 0 },
            &options,
            &mut LearningWorkflowCallbacks::<RetainedModel>::default(),
            &mut ChaCha8Rng::seed_from_u64(0),
        );
        if append {
            assert!(result.is_err());
        } else {
            let result = result.unwrap();
            assert_eq!(
                result
                    .model
                    .as_ref()
                    .unwrap()
                    .training_data()
                    .unwrap()
                    .samples,
                array![[0.0], [1.0]]
            );
            assert_eq!(result.evaluation_ledger, array![[0.0], [1.0], [0.5]]);
            assert_eq!(result.measures[[2, 0]], f64::INFINITY);
            assert_eq!((result.evaluated_rows, result.completed_rounds), (1, 1));
        }
    }
}

/// Scalar and vector limits identify the same rule only after normalization and channel matching.
#[test]
fn classifier_predicates_normalize_absent_bounds_and_compare_channels() {
    let scalar = ClassificationPredicate::new(
        LearningResponseChoice::Performance,
        array![f64::NAN],
        array![0.0],
    )
    .unwrap();
    let vector = ClassificationPredicate::new(
        LearningResponseChoice::Performance,
        array![f64::NEG_INFINITY, f64::NEG_INFINITY],
        array![0.0, 0.0],
    )
    .unwrap();
    assert!(scalar.matches(&vector));
    let other = ClassificationPredicate::new(
        LearningResponseChoice::PhysicalFeasibility,
        array![f64::NEG_INFINITY],
        array![0.0],
    )
    .unwrap();
    assert!(!scalar.matches(&other));
}

/// Default counts and bounded retry counts are arithmetic decisions; testing them allocates no large candidate pools.
/// The two-ray defaults protect the per-ray prediction budget: the pool count divided by 85 (limit) or 84 (exploration).
#[test]
fn sampler_defaults_and_classifier_retries_follow_dimension_rules() {
    for (dimension, count) in [
        (1, 1_000_000),
        (15, 1_000_000),
        (16, 958_698),
        (20, 789_516),
    ] {
        assert_eq!(default_candidate_count(dimension).unwrap(), count);
    }
    assert!(default_candidate_count(0).is_err());
    // A width of one million leaves a pool of 17 rows, so the ray rule keeps its minimum of one ray.
    for (dimension, limit, exploration) in [
        (15, 11_764, 11_904),
        (16, 11_278, 11_413),
        (1_000_000, 1, 1),
    ] {
        assert_eq!(
            default_ray_count(dimension, RegionalSamplingMode::Limit).unwrap(),
            limit
        );
        assert_eq!(
            default_ray_count(dimension, RegionalSamplingMode::Exploration).unwrap(),
            exploration
        );
    }
    assert!(default_ray_count(0, RegionalSamplingMode::Limit).is_err());
    assert_eq!(classifier_retry_count(2, 1).unwrap(), 20);
    assert_eq!(classifier_retry_count(300_000, 1).unwrap(), 2_000_000);
    assert_eq!(classifier_retry_count(3, 1_000_000).unwrap(), 22);
    assert_eq!(classifier_retry_count(3_000_000, 1).unwrap(), 3_000_000);
    assert_eq!(
        NeuralNetworkOptions::cascade_forward().l2_regularization,
        0.0
    );
}
