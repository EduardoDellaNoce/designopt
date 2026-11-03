//! Behavior checks for resumed models, single-draw initialization, snapshots, and per-output request schedules.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::{Cell, RefCell};

/// Return one unscored coordinate without inventing optimizer or regional evidence.
fn proposal(value: f64) -> CandidateSelection {
    CandidateSelection {
        designs: array![[value]],
        acquisition: None,
        candidates: None,
        candidate_acquisition: None,
        optimizer_result: None,
        used_region_fallback: None,
    }
}

/// Predict exact coordinates while making response and latent uncertainty distinguishable.
#[derive(Clone, Default)]
struct ResponseModel {
    data: Option<TrainingData>,
}

impl PredictionModel for ResponseModel {
    /// Response uncertainty includes noise and exceeds the latent deviation.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            x.to_owned(),
            Some(Array2::from_elem(x.dim(), 4.0)),
            Some(UncertaintyKind::Response),
        )
    }
    /// Latent uncertainty is one for every finite query row.
    fn predict_latent(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            x.to_owned(),
            Some(Array2::ones(x.dim())),
            Some(UncertaintyKind::Latent),
        )
    }
}
impl TrainableModel for ResponseModel {
    /// Retain finite paired observations, independently of their current proposal-domain membership.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}
impl SurrogateModel for ResponseModel {
    /// Return the current finite fit observations.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

struct NextCoordinate(f64);
impl CandidateStrategy for NextCoordinate {
    /// Predict once through the request view, then propose the next coordinate.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        _rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let prediction = request.model.predict(array![[self.0]].view())?;
        assert_eq!(prediction.uncertainty_kind, Some(UncertaintyKind::Latent));
        assert_eq!(prediction.standard_deviation.unwrap()[[0, 0]], 1.0);
        let selection = proposal(self.0);
        self.0 += 0.25;
        Ok(selection)
    }
}

/// Reusing a fitted model needs neither Clone nor another fit when the new-evaluation budget is zero.
#[test]
fn fitted_model_resume_keeps_exterior_history_without_initial_work() {
    let mut fitted: Box<dyn SurrogateModel> = Box::new(ResponseModel::default());
    fitted
        .fit(array![[-1.0], [2.0]].view(), array![[-1.0], [2.0]].view())
        .unwrap();
    let bounds = DesignBox::new(array![0.25], array![0.75]).unwrap();
    let options = LearningWorkflowOptions {
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        run: LearningRunOptions {
            max_evaluations: Some(0),

            ..Default::default()
        },
        ..Default::default()
    };
    let result = train_learning_workflow(
        || -> Result<Box<dyn SurrogateModel>> { panic!("resumed model must not call factory") },
        |_: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            panic!("resumed model must not evaluate")
        },
        &bounds,
        LearningWorkflowInitialization::Model(fitted),
        &mut NextCoordinate(0.5),
        &options,
        &mut LearningWorkflowCallbacks::<Box<dyn SurrogateModel>>::default(),
        &mut ChaCha8Rng::seed_from_u64(4),
    )
    .unwrap();
    assert_eq!(
        (
            result.evaluated_rows,
            result.model_fits,
            result.evaluator_calls
        ),
        (0, 0, 0)
    );
    assert_eq!(result.design_samples, array![[-1.0], [2.0]]);
    assert!(result.model.is_some());
    assert_eq!(result.stop_reason, LearningStopReason::EvaluationBudget);
}

/// Initial sampling draws once and retains its first distinct row. Final parameter snapshots occur before update and stream without retained history.
#[test]
fn distinct_initialization_and_final_snapshot_preserve_actual_work() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let sampler_calls = Cell::new(0);
    let mut sampler = |_: &DesignBox, count: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
        assert_eq!(count, 2);
        sampler_calls.set(sampler_calls.get() + 1);
        Ok(if sampler_calls.get() < 3 {
            array![[0.0], [0.0]]
        } else {
            array![[0.0], [0.25]]
        })
    };
    let stages = RefCell::new(Vec::new());
    let mut fitter = |model: &mut ResponseModel,
                      x: ArrayView2<'_, f64>,
                      y: ArrayView2<'_, f64>,
                      stage: LearningFitStage|
     -> Result<()> {
        stages
            .borrow_mut()
            .push((stage.operation, stage.iteration, x.nrows()));
        if stage.operation == LearningFitOperation::Append {
            model.update(x, y)
        } else {
            model.fit(x, y)
        }
    };
    let snapshots = Cell::new(0);
    let mut snapshotter = |model: &ResponseModel| -> Result<Array2<f64>> {
        snapshots.set(snapshots.get() + 1);
        Ok(model.training_data().unwrap().samples.clone())
    };
    let streamed = RefCell::new(Vec::new());
    let mut sink =
        |record: &LearningWorkflowIteration<ResponseModel, Array2<f64>, ()>| -> Result<()> {
            streamed.borrow_mut().push((
                record.iteration,
                record.evaluated_rows,
                record.snapshot.is_some(),
            ));
            Ok(())
        };
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 4,
            initial_evaluations: 2,
            max_evaluations: Some(3),

            retain_history: false,
            retain_training_snapshots: true,
            ..Default::default()
        },
        fit_policy: LearningFitPolicy::AppendUpdate,
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Parameters,
            cadence: 10,
            retain_final: true,
        },
        ..Default::default()
    };
    let mut callbacks = LearningWorkflowCallbacks {
        initial_sampler: Some(&mut sampler),
        fitter: Some(&mut fitter),
        parameter_snapshotter: Some(&mut snapshotter),
        model_snapshotter: None,
        trace_sink: Some(&mut sink),
    };
    let evaluated = Cell::new(0);
    let result = train_learning_workflow(
        || Ok(ResponseModel::default()),
        |x: ArrayView2<'_, f64>| {
            evaluated.set(evaluated.get() + x.nrows());
            Ok(x.to_owned())
        },
        &bounds,
        LearningWorkflowInitialization::Sample { region: None },
        &mut NextCoordinate(0.5),
        &options,
        &mut callbacks,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(
        (result.initial_sampling_calls, result.initial_proposed_rows),
        (1, 2)
    );
    assert_eq!(
        (
            result.evaluated_rows,
            result.evaluator_calls,
            result.model_fits,
            result.completed_rounds
        ),
        (3, 3, 3, 2)
    );
    assert_eq!(evaluated.get(), 3);
    assert_eq!(
        result.prediction_work,
        LearningPredictionWork { calls: 2, rows: 2 }
    );
    assert_eq!(*streamed.borrow(), vec![(1, 2, true), (2, 3, true)]);
    assert_eq!(
        *stages.borrow(),
        vec![
            (LearningFitOperation::Initial, None, 1),
            (LearningFitOperation::Append, Some(1), 1),
            (LearningFitOperation::Append, Some(2), 1)
        ]
    );
    assert_eq!(snapshots.get(), 2);
    assert!(result.history.is_none());
    assert_eq!(
        result
            .final_checkpoint
            .as_ref()
            .unwrap()
            .training_samples_before_update,
        Some(array![[0.0], [0.5]])
    );
    match result
        .final_checkpoint
        .as_ref()
        .unwrap()
        .snapshot
        .as_ref()
        .unwrap()
    {
        LearningWorkflowSnapshot::Parameters(x) => assert_eq!(x, &array![[0.0], [0.5]]),
        _ => panic!("parameter snapshot expected"),
    }
    assert_eq!(
        result
            .model
            .unwrap()
            .training_data()
            .unwrap()
            .samples
            .nrows(),
        3
    );
}

/// Split requests preserve source ordering; all requests share one ledger and the runner removes cross-request duplicates.
#[test]
fn scheduled_limits_and_exteriors_share_ledger_and_continue_empty_rounds() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let calls = RefCell::new(Vec::new());
    let selector = |request: &ScheduledRegionalRequest<'_, '_>,
                    _: &mut dyn RngCore|
     -> Result<LearningWorkflowSelection> {
        calls.borrow_mut().push((
            request.iteration,
            request.mode,
            request.target.lower,
            request.target.upper,
            request.base.evaluation_ledger.nrows(),
        ));
        let x = match (request.mode, request.target.lower, request.target.upper) {
            (RegionalSamplingMode::Limit, None, _) => 0.8,
            (RegionalSamplingMode::Limit, _, None) => 0.2,
            (RegionalSamplingMode::Exploration, Some(_), Some(_)) => 0.5,
            (RegionalSamplingMode::Exploration, None, _) => 0.9,
            _ => 0.1,
        };
        Ok(proposal(x).into())
    };
    // Use a shared callback object through RefCell for the two independent selector slots.
    let shared = RefCell::new(selector);
    let mut limit = |request: &ScheduledRegionalRequest<'_, '_>, rng: &mut dyn RngCore| {
        (*shared.borrow_mut())(request, rng)
    };
    let mut exploration = |request: &ScheduledRegionalRequest<'_, '_>, rng: &mut dyn RngCore| {
        (*shared.borrow_mut())(request, rng)
    };
    let mut strategy =
        ScheduledTopDownStrategy::new(ResponseLimits::broadcast(0.2, 0.8, 1).unwrap());
    strategy.individual_limit_cadence = IndividualLimitCadence::Every(1);
    strategy.exploration_cadence = Some(1);
    strategy.limit_selector = Some(&mut limit);
    strategy.exploration_selector = Some(&mut exploration);
    let mut fitted = ResponseModel::default();
    fitted
        .fit(array![[0.0]].view(), array![[0.0]].view())
        .unwrap();
    let options = LearningWorkflowOptions {
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        run: LearningRunOptions {
            iterations: 4,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    let result = train_learning_workflow(
        || Ok(ResponseModel::default()),
        |x: ArrayView2<'_, f64>| Ok(x.to_owned()),
        &bounds,
        LearningWorkflowInitialization::Model(fitted),
        &mut strategy,
        &options,
        &mut LearningWorkflowCallbacks::<ResponseModel>::default(),
        &mut ChaCha8Rng::seed_from_u64(9),
    )
    .unwrap();
    assert_eq!(
        (
            result.evaluated_rows,
            result.model_fits,
            result.completed_rounds,
            result.proposal_rounds
        ),
        (5, 1, 1, 4)
    );
    assert_eq!(result.stop_reason, LearningStopReason::IterationsCompleted);
    let history = result.history.unwrap();
    assert_eq!(history.len(), 4);
    assert_eq!(
        history[0].designs,
        array![[0.8], [0.2], [0.5], [0.9], [0.1]]
    );
    assert_eq!(history[1].skipped_repeated_rows, 5);
    assert!(calls.borrow()[..5].iter().all(|row| row.4 == 1));
    assert!(calls.borrow()[5..].iter().all(|row| row.4 == 6));
}

/// Skipped rounds do no acquisition work. The final checkpoint belongs to the last productive scheduled round.
#[test]
fn skipped_schedule_keeps_last_requesting_checkpoint_independent_of_updates() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut selector = |request: &ScheduledRegionalRequest<'_, '_>, _: &mut dyn RngCore| {
        Ok(proposal(if request.iteration == 3 { 0.3 } else { 0.6 }).into())
    };
    let mut copy_model = |model: &ResponseModel| Ok(model.clone());
    let mut strategy = ScheduledTopDownStrategy::new(
        ResponseLimits::broadcast(f64::NEG_INFINITY, f64::INFINITY, 1).unwrap(),
    );
    strategy.individual_limit_cadence = IndividualLimitCadence::Disabled;
    strategy.exploration_cadence = Some(3);
    strategy.exploration_selector = Some(&mut selector);
    let mut fitted = ResponseModel::default();
    fitted
        .fit(array![[0.0]].view(), array![[0.0]].view())
        .unwrap();
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 7,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Checkpoints,
            cadence: 10,
            retain_final: true,
        },
        ..LearningWorkflowOptions::top_down()
    };
    let mut callbacks = LearningWorkflowCallbacks {
        model_snapshotter: Some(&mut copy_model),
        ..LearningWorkflowCallbacks::<ResponseModel>::default()
    };
    let result = train_learning_workflow(
        || Ok(ResponseModel::default()),
        |x: ArrayView2<'_, f64>| Ok(x.to_owned()),
        &bounds,
        LearningWorkflowInitialization::Model(fitted),
        &mut strategy,
        &options,
        &mut callbacks,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!((result.proposal_rounds, result.completed_rounds), (2, 2));
    assert_eq!(result.final_checkpoint.as_ref().unwrap().iteration, 6);
    match result
        .final_checkpoint
        .as_ref()
        .unwrap()
        .snapshot
        .as_ref()
        .unwrap()
    {
        LearningWorkflowSnapshot::Model(model) => {
            assert_eq!(model.training_data().unwrap().samples, array![[0.0], [0.3]])
        }
        _ => panic!("independent complete model expected"),
    }
    assert_eq!(
        result
            .model
            .unwrap()
            .training_data()
            .unwrap()
            .samples
            .nrows(),
        3
    );
}

/// Regression: top-down `stop_without_progress` must stop at an empty requested round, never at an unscheduled round.
/// Rounds 2, 4, and 6 explore; round 4 repeats the design of round 2. The default reaches round 6.
#[test]
fn top_down_stop_without_progress_ends_only_at_an_empty_requested_round() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for stop_without_progress in [false, true] {
        let mut selector = |request: &ScheduledRegionalRequest<'_, '_>, _: &mut dyn RngCore| {
            Ok(proposal(if request.iteration == 6 { 0.75 } else { 0.25 }).into())
        };
        let mut strategy = ScheduledTopDownStrategy::new(
            ResponseLimits::broadcast(f64::NEG_INFINITY, f64::INFINITY, 1).unwrap(),
        );
        strategy.individual_limit_cadence = IndividualLimitCadence::Disabled;
        strategy.exploration_cadence = Some(2);
        strategy.exploration_selector = Some(&mut selector);
        let mut fitted = ResponseModel::default();
        fitted
            .fit(array![[0.0]].view(), array![[0.0]].view())
            .unwrap();
        let options = LearningWorkflowOptions {
            run: LearningRunOptions {
                iterations: 6,
                ..Default::default()
            },
            snapshot: LearningSnapshotPolicy {
                mode: LearningSnapshotMode::MetricsOnly,
                ..Default::default()
            },
            stop_without_progress,
            ..LearningWorkflowOptions::top_down()
        };
        let result = train_learning_workflow(
            || Ok(ResponseModel::default()),
            |x: ArrayView2<'_, f64>| Ok(x.to_owned()),
            &bounds,
            LearningWorkflowInitialization::Model(fitted),
            &mut strategy,
            &options,
            &mut LearningWorkflowCallbacks::<ResponseModel>::default(),
            &mut ChaCha8Rng::seed_from_u64(0),
        )
        .unwrap();
        let expected = if stop_without_progress {
            (2, 1, 1, LearningStopReason::NoNovelDesigns)
        } else {
            (3, 2, 2, LearningStopReason::IterationsCompleted)
        };
        assert_eq!(
            (
                result.proposal_rounds,
                result.completed_rounds,
                result.evaluated_rows,
                result.stop_reason
            ),
            expected
        );
    }
}

/// Mean-only exploration honors an explicit 1000-row pool and selects interval and strict exterior members.
#[test]
fn default_scheduled_exploration_uses_point_model_distance_with_truthful_membership() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut fitted = LinearSurrogate::default();
    fitted
        .fit(array![[0.0], [1.0]].view(), array![[0.0], [1.0]].view())
        .unwrap();
    let mut strategy =
        ScheduledTopDownStrategy::new(ResponseLimits::broadcast(0.4, 0.6, 1).unwrap());
    strategy.individual_limit_cadence = IndividualLimitCadence::Disabled;
    strategy.exploration_cadence = Some(1);
    strategy.candidate_count = Some(1000);
    let options = LearningWorkflowOptions {
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        run: LearningRunOptions {
            iterations: 1,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    let result = train_learning_workflow(
        || Ok(LinearSurrogate::default()),
        |x: ArrayView2<'_, f64>| Ok(x.to_owned()),
        &bounds,
        LearningWorkflowInitialization::Model(fitted),
        &mut strategy,
        &options,
        &mut LearningWorkflowCallbacks::<LinearSurrogate>::default(),
        &mut ChaCha8Rng::seed_from_u64(5),
    )
    .unwrap();
    assert_eq!(result.evaluated_rows, 3);
    assert_eq!(
        result.prediction_work,
        LearningPredictionWork {
            calls: 3,
            rows: 3000
        }
    );
    let history = result.history.unwrap();
    assert!((0.4..=0.6).contains(&history[0].designs[[0, 0]]));
    assert!(history[0].designs[[1, 0]] > 0.6);
    assert!(history[0].designs[[2, 0]] < 0.4);
    assert!(history[0].selections.iter().all(|selection| {
        selection.is_in_requested_region.as_ref().unwrap()[0]
            && selection.selection.used_region_fallback == Some(false)
    }));
}

struct RepeatedBatch;
impl CandidateStrategy for RepeatedBatch {
    /// Propose one historical row and a duplicated new coordinate before the physical budget truncates the batch.
    fn select(
        &mut self,
        _: &CandidateRequest<'_>,
        _: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let mut selected = proposal(0.0);
        selected.designs = array![[0.0], [0.5], [0.5]];
        Ok(selected)
    }
}

/// Deliberate repeats count only physically evaluated rows; budget-truncated proposals are not evaluations.
#[test]
fn repeated_evaluation_counts_exclude_truncated_duplicate_proposals() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut fitted = ResponseModel::default();
    fitted
        .fit(array![[0.0]].view(), array![[0.0]].view())
        .unwrap();
    let options = LearningWorkflowOptions {
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        run: LearningRunOptions {
            iterations: 2,
            max_evaluations: Some(2),
            allow_repeated_evaluations: true,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    let result = train_learning_workflow(
        || Ok(ResponseModel::default()),
        |x: ArrayView2<'_, f64>| Ok(x.to_owned()),
        &bounds,
        LearningWorkflowInitialization::Model(fitted),
        &mut RepeatedBatch,
        &options,
        &mut LearningWorkflowCallbacks::<ResponseModel>::default(),
        &mut ChaCha8Rng::seed_from_u64(2),
    )
    .unwrap();
    assert_eq!(result.evaluation_ledger, array![[0.0], [0.5]]);
    assert_eq!(result.evaluated_rows, 2);
    let history = result.history.unwrap();
    assert_eq!(history[0].repeated_evaluation_rows, 1);
    assert_eq!(history[0].truncated_rows, 1);
}

/// A failed independent snapshot provider propagates before any physical update; no successful snapshot is fabricated.
#[test]
fn snapshot_provider_failure_prevents_physical_evaluation() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut fitted = ResponseModel::default();
    fitted
        .fit(array![[0.0]].view(), array![[0.0]].view())
        .unwrap();
    let mut provider = |_: &ResponseModel| -> Result<()> {
        Err(DesignOptError::Evaluation(
            "snapshot provider failed".into(),
        ))
    };
    let options = LearningWorkflowOptions {
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Parameters,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut callbacks = LearningWorkflowCallbacks {
        parameter_snapshotter: Some(&mut provider),
        ..LearningWorkflowCallbacks::<ResponseModel>::default()
    };
    let evaluated = Cell::new(0);
    let result = train_learning_workflow(
        || Ok(ResponseModel::default()),
        |x: ArrayView2<'_, f64>| {
            evaluated.set(evaluated.get() + x.nrows());
            Ok(x.to_owned())
        },
        &bounds,
        LearningWorkflowInitialization::Model(fitted),
        &mut NextCoordinate(0.5),
        &options,
        &mut callbacks,
        &mut ChaCha8Rng::seed_from_u64(5),
    );
    assert!(
        matches!(result, Err(DesignOptError::Evaluation(message)) if message == "snapshot provider failed")
    );
    assert_eq!(evaluated.get(), 0);
}

struct RepeatedCoordinate(f64);
impl CandidateStrategy for RepeatedCoordinate {
    /// Repeat one coordinate so a final requested round can contain no novel physical design.
    fn select(
        &mut self,
        _: &CandidateRequest<'_>,
        _: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        Ok(proposal(self.0))
    }
}

/// Empty rounds retain the last productive checkpoint and create none when there was no update.
#[test]
fn final_checkpoint_retention_is_independent_of_empty_round_history() {
    for mode in [
        LearningSnapshotMode::Parameters,
        LearningSnapshotMode::Checkpoints,
        LearningSnapshotMode::FullModels,
    ] {
        for retain_history in [false, true] {
            for productive_first in [false, true] {
                let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
                let mut fitted = ResponseModel::default();
                fitted
                    .fit(array![[0.0]].view(), array![[0.0]].view())
                    .unwrap();
                let options = LearningWorkflowOptions {
                    run: LearningRunOptions {
                        iterations: if productive_first { 2 } else { 1 },
                        retain_history,

                        ..Default::default()
                    },
                    snapshot: LearningSnapshotPolicy {
                        mode,
                        cadence: if productive_first || mode == LearningSnapshotMode::FullModels {
                            1
                        } else {
                            3
                        },
                        retain_final: true,
                    },
                    retain_empty_rounds: false,
                    ..Default::default()
                };
                let provider_calls = Cell::new(0);
                let mut parameters = |model: &ResponseModel| {
                    provider_calls.set(provider_calls.get() + 1);
                    Ok(model.training_data().unwrap().samples.nrows())
                };
                let mut copy_model = |model: &ResponseModel| {
                    provider_calls.set(provider_calls.get() + 1);
                    Ok(model.clone())
                };
                let trace_calls = Cell::new(0);
                let mut sink = |_: &LearningWorkflowIteration<ResponseModel, usize, ()>| {
                    trace_calls.set(trace_calls.get() + 1);
                    Ok(())
                };
                let mut callbacks = LearningWorkflowCallbacks {
                    parameter_snapshotter: if mode == LearningSnapshotMode::Parameters {
                        Some(&mut parameters)
                    } else {
                        None
                    },
                    model_snapshotter: if mode != LearningSnapshotMode::Parameters {
                        Some(&mut copy_model)
                    } else {
                        None
                    },
                    trace_sink: Some(&mut sink),
                    ..Default::default()
                };
                let physical_rows = Cell::new(0);
                let result = train_learning_workflow(
                    || Ok(ResponseModel::default()),
                    |x: ArrayView2<'_, f64>| {
                        physical_rows.set(physical_rows.get() + x.nrows());
                        Ok(x.to_owned())
                    },
                    &bounds,
                    LearningWorkflowInitialization::Model(fitted),
                    &mut RepeatedCoordinate(if productive_first { 0.5 } else { 0.0 }),
                    &options,
                    &mut callbacks,
                    &mut ChaCha8Rng::seed_from_u64(0),
                )
                .unwrap();
                let productive = usize::from(productive_first);
                assert_eq!(
                    (
                        result.evaluated_rows,
                        physical_rows.get(),
                        result.model_fits,
                        result.completed_rounds
                    ),
                    (productive, productive, productive, productive)
                );
                assert_eq!(
                    trace_calls.get(),
                    productive,
                    "omitted empty rounds must not fabricate streamed history"
                );
                if let Some(history) = &result.history {
                    assert_eq!(history.len(), productive);
                }
                assert_eq!(provider_calls.get(), productive);
                if productive_first {
                    let checkpoint = result.final_checkpoint.as_ref().unwrap();
                    assert_eq!(checkpoint.iteration, 1);
                    assert_eq!(checkpoint.designs.nrows(), 1);
                    let saved_rows = match checkpoint.snapshot.as_ref().unwrap() {
                        LearningWorkflowSnapshot::Parameters(rows) => *rows,
                        LearningWorkflowSnapshot::Model(model) => {
                            model.training_data().unwrap().samples.nrows()
                        }
                    };
                    assert_eq!(saved_rows, 1);
                } else {
                    assert!(result.final_checkpoint.is_none());
                }
                assert_eq!(result.stop_reason, LearningStopReason::NoNovelDesigns);
            }
        }
    }
}
