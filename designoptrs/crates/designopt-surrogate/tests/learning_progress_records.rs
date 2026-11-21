//! Protect the progress records that the learning workflow writes through the `log` facade.
//!
//! `log::set_logger` installs one backend for the whole test process and cannot be undone,
//! so this file holds exactly one test. No other test of this binary sees the capture or its level.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Mutex;

use designopt_core::{DesignBox, Result};
use designopt_surrogate::{
    CandidateSelection, IndividualLimitCadence, LearningRunOptions, LearningStopReason,
    LearningWorkflowCallbacks, LearningWorkflowInitialization, LearningWorkflowOptions,
    LearningWorkflowSelection, Prediction, PredictionModel, ResponseLimits,
    ScheduledRegionalRequest, ScheduledTopDownStrategy, SurrogateModel, TrainableModel,
    TrainingData, train_learning_workflow,
};
use log::{Level, LevelFilter, Log, Metadata, Record};
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Every record of the process as (level, target, message), in write order.
static RECORDS: Mutex<Vec<(Level, String, String)>> = Mutex::new(Vec::new());

/// A `log` backend that keeps every record in [`RECORDS`].
struct Capture;

impl Log for Capture {
    /// Accept every record. The test sets the process threshold to `Trace`.
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    /// Keep the level, the target, and the formatted message of the record.
    fn log(&self, record: &Record<'_>) {
        RECORDS.lock().unwrap().push((
            record.level(),
            record.target().to_owned(),
            record.args().to_string(),
        ));
    }

    /// Do nothing: the records stay in memory.
    fn flush(&self) {}
}

/// The capture backend that the test installs.
static CAPTURE: Capture = Capture;

/// A model that predicts the design coordinates and keeps its finite training rows.
#[derive(Clone, Default)]
struct EchoModel {
    data: Option<TrainingData>,
}

impl PredictionModel for EchoModel {
    /// Predict each design as its own response, with unit uncertainty.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(x.to_owned(), Some(Array2::ones(x.dim())), None)
    }
}

impl TrainableModel for EchoModel {
    /// Keep the finite paired rows as the fit.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}

impl SurrogateModel for EchoModel {
    /// Return the rows of the last fit.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Return true when `text` is one stage time: a nonnegative finite number in the general format.
/// The token may hold only the characters `0-9 . e + -`, as the `%.3g` text of DesignOptPy does.
fn is_stage_time(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '+' | '-'))
        && text
            .parse::<f64>()
            .is_ok_and(|value| value.is_finite() && value >= 0.0)
}

/// Replace each stage time `<number> s` in `message` with `T s`, and check that each replaced token is a stage time.
/// A stage time follows `evaluation `, `fitting `, or `proposal ` and precedes ` s`.
fn mask_stage_times(message: &str) -> String {
    let mut masked = String::new();
    let mut rest = message;
    while let Some(position) = ["proposal ", "evaluation ", "fitting "]
        .iter()
        .filter_map(|label| rest.find(label).map(|index| index + label.len()))
        .min()
    {
        masked.push_str(&rest[..position]);
        rest = &rest[position..];
        let end = rest.find(" s").expect("a stage time ends with ' s'");
        assert!(
            is_stage_time(&rest[..end]),
            "stage time {:?} in {message:?}",
            &rest[..end]
        );
        masked.push('T');
        rest = &rest[end..];
    }
    masked.push_str(rest);
    masked
}

/// A top-down workflow writes the DesignOptPy learner records in the DesignOptPy order: the initial fit with its
/// stage times, a warning for the round without a scheduled request, the start and end of the requesting round
/// with its three stage times, and the summary with the stop reason.
///
/// Fixture: the unit box, the initial design `0.5`, the upper limit `0.5`, two iterations, no limit requests, and
/// exploration every second iteration. The two exploration requests of iteration 2 (interval and upper exterior)
/// both return `0.25`, so the novelty filter keeps one design. The evaluator returns the design as its response.
/// Each stage time `T` must be a nonnegative finite number in the general format. The rest of each text is exact.
///
/// Regression: lost round progress, lost stage times, a lost skip warning, or a text that differs from DesignOptPy.
#[test]
fn top_down_workflow_records_skipped_rounds_and_round_stage_times() {
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(LevelFilter::Trace);
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut selector = |_: &ScheduledRegionalRequest<'_, '_>, _: &mut dyn RngCore| {
        Ok(LearningWorkflowSelection::from(CandidateSelection {
            designs: array![[0.25]],
            acquisition: None,
            candidates: None,
            candidate_acquisition: None,
            optimizer_result: None,
            used_region_fallback: None,
        }))
    };
    let mut strategy = ScheduledTopDownStrategy::new(
        ResponseLimits::broadcast(f64::NEG_INFINITY, 0.5, 1).unwrap(),
    );
    strategy.individual_limit_cadence = IndividualLimitCadence::Disabled;
    strategy.exploration_cadence = Some(2);
    strategy.exploration_selector = Some(&mut selector);
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 2,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    // The default snapshot policy keeps every pre-update model, so the run needs a model copy.
    let mut copy_model = |model: &EchoModel| Ok(model.clone());
    let mut callbacks = LearningWorkflowCallbacks {
        model_snapshotter: Some(&mut copy_model),
        ..LearningWorkflowCallbacks::<EchoModel>::default()
    };

    let result = train_learning_workflow(
        || Ok(EchoModel::default()),
        |x: ArrayView2<'_, f64>| Ok(x.to_owned()),
        &bounds,
        LearningWorkflowInitialization::Designs(array![[0.5]]),
        &mut strategy,
        &options,
        &mut callbacks,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();

    assert_eq!(result.stop_reason, LearningStopReason::IterationsCompleted);
    let records: Vec<(Level, String)> = RECORDS
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, target, _)| target == "designopt_surrogate::learning_controls")
        .map(|(level, _, message)| (*level, mask_stage_times(message)))
        .collect();
    let expected = [
        (
            Level::Info,
            "Initial model fitted: new evaluations 1; evaluation T s, fitting T s",
        ),
        (
            Level::Warn,
            "No candidate request scheduled. Skipping iteration 1.",
        ),
        (Level::Info, "Starting iteration 2..."),
        (
            Level::Info,
            "Done with iteration 2: new evaluations 1; proposal T s, evaluation T s, fitting T s",
        ),
        (Level::Info, "Completed 1 rounds; iterations-completed"),
    ];
    let expected: Vec<(Level, String)> = expected
        .iter()
        .map(|(level, text)| (*level, (*text).to_owned()))
        .collect();
    assert_eq!(records, expected);
}
