//! Check that the model work of projection pairs on several threads changes no output.
//! The results, records, progress counts, and first errors must equal those of one worker.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_core::parallel::WorkerCount;
use designopt_xray::{
    EvaluatorRegistry, InputSnapshot, JobControl, JobKind, JobProgress, JobResult, MarkerCriterion,
    MeasuresEvaluator, ProjectionResult, ProjectionSampler, ProjectionSampling, ProjectionView,
    Result, SamplingOutcome, XRayConfig, XRayDomain, XRayError, XRayEvaluation, XRayEvaluator,
    XRayWorker, compute_projections_in_parallel, demo,
};
use ndarray::{Array2, ArrayView2};
use rand::RngCore;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The model of one run: the demo measures, or a model that fails or panics at a third coordinate outside the box.
#[derive(Clone, Copy)]
enum Fixture {
    Measures,
    // Only the pairs that show the third coordinate draw such rows, so the second drawn pair stops.
    Fails,
    Panics,
}

/// The error text of the model that rejects a third coordinate outside the box.
const REJECTED: &str =
    "invalid X-Ray input: fixture model rejects a third coordinate outside the box";

/// Evaluate the demo measures, and reject every batch with a third coordinate outside the box.
fn measures_inside_third_box(
    samples: ArrayView2<'_, f64>,
    config: &XRayConfig,
) -> Result<XRayEvaluation> {
    if samples.column(2).iter().any(|value| value.abs() > 0.3) {
        return Err(XRayError::InvalidInput(
            "fixture model rejects a third coordinate outside the box".into(),
        ));
    }
    MeasuresEvaluator {
        evaluator: demo::measures,
    }
    .evaluate(samples, config)
}

/// Evaluate the demo measures, and panic for a batch with a third coordinate outside the box.
fn measures_or_panic(samples: ArrayView2<'_, f64>, config: &XRayConfig) -> Result<XRayEvaluation> {
    assert!(
        samples.column(2).iter().all(|value| value.abs() <= 0.3),
        "fixture model panics for a third coordinate outside the box"
    );
    MeasuresEvaluator {
        evaluator: demo::measures,
    }
    .evaluate(samples, config)
}

/// Return one new model instance of `fixture`.
fn model(fixture: Fixture) -> Box<dyn XRayEvaluator + Send> {
    match fixture {
        Fixture::Measures => Box::new(MeasuresEvaluator {
            evaluator: demo::measures,
        }),
        Fixture::Fails => Box::new(measures_inside_third_box),
        Fixture::Panics => Box::new(measures_or_panic),
    }
}

/// Return the demo configuration with three drawn matrix pairs of three batches each and three pairs that reuse them.
fn matrix_configuration() -> XRayConfig {
    let mut config = demo::configuration().unwrap();
    config.projection_view = ProjectionView::Matrix;
    config.samples_per_pair = 40;
    // 40 samples in batches of 16 give batches of 16, 16, and 8 rows.
    config.batch_size = 16;
    config
}

/// Return a result as JSON without its elapsed time, which is the only field that depends on time.
fn comparable(result: ProjectionResult) -> serde_json::Value {
    let mut value = serde_json::to_value(result).unwrap();
    value.as_object_mut().unwrap().remove("elapsed_seconds");
    value
}

/// Return the progress counts: evaluated rows, completed pairs, sampler calls, and returned sampler rows.
fn counts(progress: &JobProgress) -> [usize; 4] {
    [
        progress.evaluated_rows,
        progress.completed_pairs,
        progress.sampling.calls,
        progress.sampling.returned_rows,
    ]
}

/// Compute the projections with `workers` threads; return the comparable result or the error text, and the counts.
fn run(
    domain: &XRayDomain,
    workers: usize,
    fixture: Fixture,
) -> (std::result::Result<serde_json::Value, String>, [usize; 4]) {
    run_with_control(domain, workers, fixture, &JobControl::new(30.0).unwrap())
}

/// Compute the projections as `run` does, with the job control `control`.
fn run_with_control(
    domain: &XRayDomain,
    workers: usize,
    fixture: Fixture,
    control: &JobControl,
) -> (std::result::Result<serde_json::Value, String>, [usize; 4]) {
    let mut first = model(fixture);
    let more = || Ok(model(fixture));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compute_projections_in_parallel(
            domain,
            first.as_mut(),
            &more,
            11,
            control,
            WorkerCount::new(workers).unwrap(),
        )
    }));
    let result = match result {
        Ok(result) => result.map(comparable).map_err(|error| error.to_string()),
        Err(_) => Err("panic".into()),
    };
    (result, counts(&control.progress().unwrap()))
}

/// Run one projection job with `workers` threads, as the window does; return the comparable result or error, and the counts.
fn run_job(
    domain: &XRayDomain,
    registry: &EvaluatorRegistry,
    workers: usize,
) -> (std::result::Result<serde_json::Value, String>, [usize; 4]) {
    let mut worker = XRayWorker::default();
    worker.set_workers(WorkerCount::new(workers).unwrap());
    worker
        .start(JobKind::Projections, domain, registry, 11)
        .unwrap();
    let start = Instant::now();
    let completion = loop {
        if let Some(completion) = worker.poll_completion() {
            break completion;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "projection job did not finish"
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    let result = completion
        .result
        .map(|result| match result {
            JobResult::Projections(result) => comparable(*result),
            _ => panic!("a projection job returned another result"),
        })
        .map_err(|error| error.to_string());
    (result, counts(&completion.progress.unwrap()))
}

/// Three workers give the samples, labels, records, counts, and first error of one worker, also with Random markers.
#[test]
fn three_workers_give_the_results_counts_and_first_error_of_one_worker() {
    // Joining pairs in finishing order, drawing in another order, or counting work after the first failure changes an output.
    let mut config = matrix_configuration();
    let domain = XRayDomain::new(config.clone()).unwrap();
    let (serial, serial_counts) = run(&domain, 1, Fixture::Measures);
    let (parallel, parallel_counts) = run(&domain, 3, Fixture::Measures);
    assert!(serial.is_ok());
    assert_eq!(serial, parallel);
    assert_eq!(serial_counts, [120, 6, 3, 120]);
    assert_eq!(parallel_counts, serial_counts);

    // The second drawn pair stops at its first batch: the first pair and one sampler call more count.
    for (fixture, message) in [(Fixture::Fails, REJECTED), (Fixture::Panics, "panic")] {
        let (serial, serial_counts) = run(&domain, 1, fixture);
        let (parallel, parallel_counts) = run(&domain, 3, fixture);
        assert_eq!(serial, Err(message.into()));
        assert_eq!(parallel, serial);
        assert_eq!(serial_counts, [40, 1, 2, 80]);
        assert_eq!(parallel_counts, serial_counts);
    }

    // Random markers come from their own stream, so more workers give the result of one worker.
    config.marker_criterion = Some(MarkerCriterion::Random);
    let random = XRayDomain::new(config).unwrap();
    let (serial, serial_counts) = run(&random, 1, Fixture::Measures);
    let (parallel, parallel_counts) = run(&random, 3, Fixture::Measures);
    assert!(serial.is_ok());
    assert_eq!(parallel, serial);
    assert_eq!(serial_counts, [120, 6, 3, 120]);
    assert_eq!(parallel_counts, serial_counts);
}

/// With two workers, a later pair that panics leaves a model instance for every earlier pair (review finding B2-003).
#[test]
fn a_later_panic_leaves_a_model_instance_for_every_earlier_pair() {
    let domain = XRayDomain::new(matrix_configuration()).unwrap();
    let serial = run(&domain, 1, Fixture::Panics);
    assert_eq!(serial, (Err("panic".into()), [40, 1, 2, 80]));
    // The exact race needs the operating system to pause the first thread; this runs the schedule without that pause.
    assert_eq!(run(&domain, 2, Fixture::Panics), serial);
}

/// A cancellation after some reported progress stops three workers where one worker stops (review finding B2-004).
#[test]
fn a_cancellation_after_reported_progress_stops_where_one_worker_stops() {
    /// Return whether the progress has reached the state after which the observer cancels.
    type Reached = fn(&JobProgress) -> bool;
    let domain = XRayDomain::new(matrix_configuration()).unwrap();
    // The observer cancels right after a state, before the next check, so each case has one exact serial stop.
    // The state after which the observer cancels, and the counts at the stop of one worker.
    let cases: [(Reached, [usize; 4]); 4] = [
        (|progress| progress.completed_pairs == 1, [40, 1, 1, 40]),
        (|progress| progress.sampling.calls == 2, [40, 1, 2, 80]),
        (|progress| progress.evaluated_rows == 56, [56, 1, 2, 80]),
        (|progress| progress.completed_pairs == 6, [120, 6, 3, 120]),
    ];
    for (reached, stop) in cases {
        for workers in [1, 3] {
            let control = JobControl::new(30.0).unwrap();
            let canceller = control.clone();
            let control = control.with_progress_observer(Arc::new(move |progress| {
                if reached(progress) {
                    canceller.cancel();
                }
            }));
            assert_eq!(
                run_with_control(&domain, workers, Fixture::Measures, &control),
                (Err(XRayError::Cancelled.to_string()), stop),
                "{workers} workers"
            );
        }
    }
}

/// A `measures_inside_third_box` model whose accepted batches wait for a rejection by any instance.
struct WaitsForLaterFailure {
    failed: Arc<(Mutex<bool>, Condvar)>,
}

impl XRayEvaluator for WaitsForLaterFailure {
    /// Evaluate as `measures_inside_third_box`, after the wait for an accepted batch.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        let (failed, changed) = &*self.failed;
        if samples.column(2).iter().any(|value| value.abs() > 0.3) {
            *failed.lock().unwrap() = true;
            changed.notify_all();
        } else {
            // The time limit only keeps a broken run from waiting forever.
            let guard = failed.lock().unwrap();
            let waited =
                changed.wait_timeout_while(guard, Duration::from_secs(10), |failed| !*failed);
            drop(waited.unwrap());
            // The worker of the failed pair records its failure after the model returns.
            std::thread::sleep(Duration::from_millis(50));
        }
        measures_inside_third_box(samples, config)
    }
}

/// A later pair that fails while the first pair still runs lets the first pair finish (review finding B1-003).
#[test]
fn a_later_failed_pair_lets_every_earlier_pair_finish() {
    let mut config = matrix_configuration();
    config.evaluator_id = "test.third-inside".into();
    let domain = XRayDomain::new(config).unwrap();
    let mut serial_registry = EvaluatorRegistry::default();
    serial_registry
        .register(
            "test.third-inside",
            "1",
            Arc::new(|| Box::new(measures_inside_third_box)),
        )
        .unwrap();
    let failed = Arc::new((Mutex::new(false), Condvar::new()));
    let mut waiting_registry = EvaluatorRegistry::default();
    waiting_registry
        .register(
            "test.third-inside",
            "1",
            Arc::new(move || {
                Box::new(WaitsForLaterFailure {
                    failed: Arc::clone(&failed),
                })
            }),
        )
        .unwrap();
    // The waiting model evaluates the later batches of the first pair only after the second drawn pair fails.
    let serial = run_job(&domain, &serial_registry, 1);
    assert_eq!(serial, (Err(REJECTED.into()), [40, 1, 2, 80]));
    assert_eq!(run_job(&domain, &waiting_registry, 3), serial);
}

/// A custom sampler that returns the box midpoint and cancels the job in its second call.
struct CancelsInSecondCall {
    calls: usize,
}

impl ProjectionSampler for CancelsInSecondCall {
    /// Return `count` midpoint rows of `bounds`. The second call also cancels `control`.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        _rng: &mut dyn RngCore,
        _configuration: &ProjectionSampling,
        control: &JobControl,
    ) -> Result<SamplingOutcome> {
        self.calls += 1;
        if self.calls == 2 {
            control.cancel();
        }
        let samples = Array2::from_shape_fn((count, bounds.dimension()), |(_, column)| {
            0.5 * (bounds.lower()[column] + bounds.upper()[column])
        });
        Ok(SamplingOutcome::untracked(samples))
    }
}

/// A custom sampler that cancels the job stops three workers where one worker stops (review finding B1-004).
#[test]
fn a_cancelling_custom_sampler_stops_where_one_worker_stops() {
    let mut config = matrix_configuration();
    config.projection_sampling = ProjectionSampling {
        id: "test.cancels-in-second-call".into(),
        version: "1".into(),
        options: serde_json::json!({}),
    };
    let domain = XRayDomain::new(config).unwrap();
    let mut registry = demo::registry().unwrap();
    registry
        .samplers
        .register(
            "test.cancels-in-second-call",
            "1",
            Arc::new(
                |_: &ProjectionSampling| -> Result<Box<dyn ProjectionSampler + Send>> {
                    Ok(Box::new(CancelsInSecondCall { calls: 0 }))
                },
            ),
        )
        .unwrap();
    // One worker evaluates the first pair before it draws the second one, so it does not stop at [0, 0, 1, 40].
    let serial = run_job(&domain, &registry, 1);
    assert_eq!(
        serial,
        (Err(XRayError::Cancelled.to_string()), [40, 1, 2, 80])
    );
    assert_eq!(run_job(&domain, &registry, 3), serial);
}

/// One call of the observer test: the observer or the model, and the name of its thread.
type Call = (&'static str, Option<String>);

/// Return the name of the current thread.
fn thread_name() -> Option<String> {
    std::thread::current().name().map(str::to_owned)
}

/// The demo measures, with a record of each call and its thread.
struct RecordedMeasures {
    calls: Arc<Mutex<Vec<Call>>>,
}

impl XRayEvaluator for RecordedMeasures {
    /// Record the call, then evaluate the demo measures.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        self.calls.lock().unwrap().push(("model", thread_name()));
        MeasuresEvaluator {
            evaluator: demo::measures,
        }
        .evaluate(samples, config)
    }
}

/// A live input observer runs on the job thread, in the call order of one worker (review finding B1-005).
#[test]
fn a_live_input_observer_runs_on_the_job_thread_in_serial_order() {
    let calls: Arc<Mutex<Vec<Call>>> = Arc::default();
    let mut config = matrix_configuration();
    config.evaluator_id = "test.recorded".into();
    let mut domain = XRayDomain::new(config).unwrap();
    let observer_calls = Arc::clone(&calls);
    domain
        .set_evaluator_input_provider(Some(Arc::new(move || {
            observer_calls
                .lock()
                .unwrap()
                .push(("observer", thread_name()));
            InputSnapshot::new("recorded-v1", serde_json::json!({}), true)
        })))
        .unwrap();
    let mut registry = EvaluatorRegistry::default();
    let model_calls = Arc::clone(&calls);
    registry
        .register(
            "test.recorded",
            "1",
            Arc::new(move || {
                Box::new(RecordedMeasures {
                    calls: Arc::clone(&model_calls),
                })
            }),
        )
        .unwrap();
    let mut runs = Vec::new();
    for workers in [1, 3] {
        calls.lock().unwrap().clear();
        let (result, counts) = run_job(&domain, &registry, workers);
        assert!(result.is_ok());
        runs.push((result, counts, std::mem::take(&mut *calls.lock().unwrap())));
    }
    let job_thread = Some("designopt-xray".to_owned());
    assert!(runs[0].2.iter().all(|(_, thread)| *thread == job_thread));
    assert!(runs[0].2.contains(&("observer", job_thread)));
    assert_eq!(runs[1].2, runs[0].2);
    assert_eq!(runs[1], runs[0]);
}
