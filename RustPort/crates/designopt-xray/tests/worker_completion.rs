//! Preserve final work independently of success, cancellation, and calculation failures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignEvaluation;
use designopt_xray::{
    EvaluatorRegistry, JobCompletion, JobKind, JobResult, PredictionWork, Result, XRayConfig,
    XRayDomain, XRayError, XRayEvaluation, XRayEvaluator, XRayWorker, demo,
};
use ndarray::{Array2, ArrayView2};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Return one pair with five rows and batches of two rows for a compiled fixture model.
fn small_domain() -> XRayDomain {
    let mut config = demo::configuration().unwrap();
    config.evaluator_id = "test.completion".into();
    config.desired_pairs = vec![[0, 1]];
    config.samples_per_pair = 5;
    config.batch_size = 2;
    XRayDomain::new(config).unwrap()
}

/// Return two satisfied performance deficits per input row and no physical deficits.
fn satisfied(samples: ArrayView2<'_, f64>) -> Result<XRayEvaluation> {
    Ok(XRayEvaluation::deficits(DesignEvaluation::new(
        Array2::zeros((samples.nrows(), 2)),
        Array2::zeros((samples.nrows(), 0)),
    )?))
}

/// Poll without reading live progress; fail if the released fixture does not finish within three seconds.
fn await_completion(worker: &mut XRayWorker) -> JobCompletion {
    let start = Instant::now();
    loop {
        if let Some(completion) = worker.poll_completion() {
            return completion;
        }
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "native X-Ray fixture did not finish"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Notify the test when the fast model leaves its completed calculation.
struct FinishingModel(mpsc::Sender<()>);

impl XRayEvaluator for FinishingModel {
    /// Return two satisfied deficits for every finite fixture input row.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        _config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        satisfied(samples)
    }
}

impl Drop for FinishingModel {
    /// Signal calculation completion without inspecting worker implementation state.
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

/// Final rows and sampler evidence survive a fast calculation and a deliberately delayed poll.
#[test]
fn finished_work_keeps_final_counts_and_excludes_polling_delay() {
    let (sender, receiver) = mpsc::channel();
    let mut registry = EvaluatorRegistry::default();
    registry
        .register(
            "test.completion",
            "1",
            Arc::new(move || Box::new(FinishingModel(sender.clone()))),
        )
        .unwrap();
    let mut worker = XRayWorker::default();
    let start = Instant::now();
    worker
        .start(JobKind::Projections, &small_domain(), &registry, 0)
        .unwrap();
    receiver.recv_timeout(Duration::from_secs(3)).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let completion = await_completion(&mut worker);
    let elapsed = start.elapsed().as_secs_f64();
    let result = match completion.result.unwrap() {
        JobResult::Projections(result) => result,
        _ => panic!("projection fixture returned optimization evidence"),
    };
    let progress = completion.progress.unwrap();
    assert_eq!(progress.evaluated_rows, 5);
    assert_eq!(progress.completed_pairs, 1);
    assert_eq!(progress.completed_iterations, 0);
    assert_eq!(progress.sampling, result.sampling);
    assert_eq!(progress.sampling.calls, 1);
    assert_eq!(progress.sampling.returned_rows, 5);
    assert_eq!(
        progress.sampling.prediction_work,
        Some(PredictionWork::default())
    );
    assert_eq!(result.evaluation_batches, 3);
    assert!(progress.elapsed_seconds.is_finite() && progress.elapsed_seconds >= 0.0);
    assert!(
        progress.elapsed_seconds + 0.1 < elapsed,
        "final elapsed time must exclude the deliberate 200 ms polling delay"
    );
    assert!(!worker.is_busy());
    assert!(worker.progress().unwrap().is_none());
    assert!(worker.poll_completion().is_none());
    assert!(worker.poll().is_none());
}

/// An ordinary error or caught evaluator panic retains previously returned rows and sampler work.
#[test]
fn calculation_failures_keep_completed_work_independently() {
    for panic_on_second_batch in [false, true] {
        let mut registry = EvaluatorRegistry::default();
        registry
            .register(
                "test.completion",
                "1",
                Arc::new(move || {
                    let mut calls = 0;
                    Box::new(move |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
                        calls += 1;
                        if calls == 2 {
                            assert!(!panic_on_second_batch, "fixture evaluator panic");
                            return Err(XRayError::InvalidInput("fixture evaluation error".into()));
                        }
                        satisfied(samples)
                    })
                }),
            )
            .unwrap();
        let mut worker = XRayWorker::default();
        worker
            .start(JobKind::Projections, &small_domain(), &registry, 0)
            .unwrap();
        let completion = await_completion(&mut worker);
        if panic_on_second_batch {
            assert!(matches!(completion.result, Err(XRayError::Worker(message))
                if message == "registered evaluator or calculation panicked"));
        } else {
            assert!(
                matches!(completion.result, Err(XRayError::InvalidInput(message))
                if message == "fixture evaluation error")
            );
        }
        let progress = completion.progress.unwrap();
        assert_eq!(progress.evaluated_rows, 2);
        assert_eq!(progress.completed_pairs, 0);
        assert_eq!(progress.sampling.calls, 1);
        assert_eq!(progress.sampling.returned_rows, 5);
        assert!(!worker.is_busy());
    }
}

/// Cancellation keeps ownership until the blocked model returns and retains its actual returned rows.
#[test]
fn cancelled_work_keeps_returned_rows_and_sampler_counts() {
    let (sender, receiver) = mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let worker_gate = gate.clone();
    let mut registry = EvaluatorRegistry::default();
    registry
        .register(
            "test.completion",
            "1",
            Arc::new(move || {
                let gate = worker_gate.clone();
                let sender = sender.clone();
                Box::new(move |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
                    let _ = sender.send(());
                    let (lock, condition) = &*gate;
                    let mut released = lock.lock().unwrap();
                    while !*released {
                        released = condition.wait(released).unwrap();
                    }
                    satisfied(samples)
                })
            }),
        )
        .unwrap();
    let mut worker = XRayWorker::default();
    worker
        .start(JobKind::Projections, &small_domain(), &registry, 0)
        .unwrap();
    let started = receiver.recv_timeout(Duration::from_secs(3));
    worker.cancel();
    let incomplete = worker.poll_completion().is_none();
    let busy = worker.is_busy();
    // Release the fixture before any assertion can unwind the test.
    {
        let (lock, condition) = &*gate;
        *lock.lock().unwrap() = true;
        condition.notify_all();
    }
    let completion = await_completion(&mut worker);
    assert!(started.is_ok());
    assert!(incomplete && busy);
    assert!(matches!(completion.result, Err(XRayError::Cancelled)));
    let progress = completion.progress.unwrap();
    assert_eq!(progress.evaluated_rows, 2);
    assert_eq!(progress.completed_pairs, 0);
    assert_eq!(progress.sampling.calls, 1);
    assert_eq!(progress.sampling.returned_rows, 5);
    assert!(!worker.is_busy());
}
