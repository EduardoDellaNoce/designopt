//! Complete physical learning channels retain missingness and typed metadata independently of selected numerical responses.

use designopt_core::{DesignBox, MappingResponse, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::{Cell, RefCell};

struct Metadata {
    batch: usize,
}
struct FixedCoordinate(f64);
impl CandidateStrategy for FixedCoordinate {
    /// Propose a deterministic novel coordinate without fabricating score evidence.
    fn select(
        &mut self,
        _: &CandidateRequest<'_>,
        _: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let value = self.0;
        self.0 += 0.5;
        Ok(CandidateSelection {
            designs: array![[value]],
            acquisition: None,
            candidates: None,
            candidate_acquisition: None,
            optimizer_result: None,
            used_region_fallback: None,
        })
    }
}

/// Metadata streams without Clone or retained history; a missing batch prevents a false complete-channel aggregate.
#[test]
fn mapping_metadata_and_missing_channels_remain_truthful_without_retained_history() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let calls = Cell::new(0);
    let evaluator = |x: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        LearningEvaluation::new(
            Some(x.to_owned()),
            if calls.get() == 1 {
                Some(Array2::from_elem((x.nrows(), 1), f64::INFINITY))
            } else {
                None
            },
            Some(Metadata { batch: calls.get() }),
        )
    };
    let streamed = RefCell::new(Vec::new());
    let mut sink = |event: &MappingLearningEvent<'_, LinearSurrogate, usize, (), Metadata>| {
        streamed.borrow_mut().push((
            event.round.iteration,
            event.evaluation.unwrap().metadata.as_ref().unwrap().batch,
            event.round.snapshot.is_some(),
        ));
        Ok(())
    };
    let mut parameters =
        |model: &LinearSurrogate| Ok(model.training_data().unwrap().samples.nrows());
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 2,
            retain_history: false,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Parameters,
            cadence: 10,
            retain_final: true,
        },
        ..Default::default()
    };
    let callbacks = MappingLearningCallbacks {
        learning: LearningWorkflowCallbacks {
            parameter_snapshotter: Some(&mut parameters),
            ..Default::default()
        },
        trace_sink: Some(&mut sink),
    };
    let result = train_mapping_workflow(
        || Ok(LinearSurrogate::default()),
        evaluator,
        &bounds,
        MappingLearningInitialization::Designs(array![[0.0], [1.0]]),
        &mut FixedCoordinate(0.25),
        &options,
        callbacks,
        &mut LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(calls.get(), 3);
    // Update one keeps the initial model. Final retention also keeps the known final update.
    assert_eq!(*streamed.borrow(), vec![(1, 2, true), (2, 3, true)]);
    assert!(result.learning.history.is_none() && result.evaluation_history.is_none());
    assert_eq!(result.performance.unwrap().nrows(), 4);
    assert!(result.physical_feasibility.is_none());
    let initial = result.initial_evaluation.unwrap();
    assert_eq!(initial.metadata.as_ref().unwrap().batch, 1);
    assert!(initial.physical_feasibility.as_ref().unwrap()[[0, 0]].is_infinite());
    let checkpoint = result.final_checkpoint_evaluation.unwrap();
    assert_eq!(checkpoint.iteration, 2);
    assert_eq!(
        checkpoint
            .evaluation
            .unwrap()
            .metadata
            .as_ref()
            .unwrap()
            .batch,
        3
    );
}

/// Resumed selected observations cannot imply unavailable historical full physical channels.
#[test]
fn resumed_mapping_channels_stay_unavailable_for_complete_history() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut fitted = LinearSurrogate::default();
    fitted
        .fit(array![[0.0], [1.0]].view(), array![[0.0], [2.0]].view())
        .unwrap();
    let options = LearningWorkflowOptions {
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        run: LearningRunOptions {
            iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = train_mapping_workflow(
        || Ok(LinearSurrogate::default()),
        |x: ArrayView2<'_, f64>| {
            LearningEvaluation::new(
                Some(x.to_owned()),
                Some(x.mapv(|v| 2.0 * v)),
                Some(Metadata { batch: 1 }),
            )
        },
        &bounds,
        MappingLearningInitialization::Model(fitted),
        &mut FixedCoordinate(0.25),
        &options,
        MappingLearningCallbacks::<LinearSurrogate, (), (), Metadata>::default(),
        &mut LearningResponseChoice::PhysicalFeasibility,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert!(
        result.initial_evaluation.is_none()
            && result.performance.is_none()
            && result.physical_feasibility.is_none()
    );
    let history = result.evaluation_history.unwrap();
    assert_eq!(
        history[0]
            .evaluation
            .as_ref()
            .unwrap()
            .physical_feasibility
            .as_ref()
            .unwrap(),
        &array![[0.5]]
    );
    assert_eq!(result.learning.model_fits, 1);
}

/// A present zero-column channel differs from a missing channel, and physical NaN is always rejected.
#[test]
fn core_mapping_adapter_preserves_present_empty_channels() {
    let core = MappingResponse::new(array![[1.0], [2.0]], Array2::zeros((2, 0))).unwrap();
    let adapted = LearningEvaluation::<()>::from_core(&core, None);
    assert_eq!(adapted.physical_feasibility.as_ref().unwrap().dim(), (2, 0));
    assert!(LearningEvaluation::<()>::new(Some(array![[f64::NAN]]), None, None).is_err());
    assert!(
        LearningEvaluation::<()>::new(Some(array![[1.0]]), Some(array![[2.0], [3.0]]), None)
            .is_err()
    );
}
