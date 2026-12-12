//! Preserve final work independently of success, cancellation, and calculation failures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignEvaluation;
use designopt_xray::{
    EvaluatorRegistry, JobCompletion, JobKind, JobResult, PredictionWork, Result, XRayConfig,
    XRayDomain, XRayError, XRayEvaluation, XRayWorker, demo,
};
use ndarray::{Array2, ArrayView2};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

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

/// Poll without reading live progress until the released fixture finishes.
fn await_completion(worker: &mut XRayWorker) -> JobCompletion {
    loop {
        if let Some(completion) = worker.poll_completion() {
            return completion;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Wait until the fixture model signals entry; panic with the job result if the job ends first.
///
/// The wait has no time limit, but it ends with the job, so a job that fails before it calls the model fails
/// the test instead of hanging it.
fn await_entry(entered: &mpsc::Receiver<()>, worker: &mut XRayWorker) {
    while entered.try_recv().is_err() {
        if let Some(completion) = worker.poll_completion() {
            // The fixture model blocks after entry, so a finished job never entered it.
            panic!(
                "the job ended before its model was entered: {:?}",
                completion.result
            );
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Final rows and sampler evidence of a finished calculation survive in its completion.
#[test]
fn finished_work_keeps_final_counts() {
    let mut registry = EvaluatorRegistry::default();
    registry
        .register(
            "test.completion",
            "1",
            Arc::new(|| {
                Box::new(|samples: ArrayView2<'_, f64>, _config: &XRayConfig| satisfied(samples))
            }),
        )
        .unwrap();
    let mut worker = XRayWorker::default();
    worker
        .start(JobKind::Projections, &small_domain(), &registry, 0)
        .unwrap();
    let completion = await_completion(&mut worker);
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
    await_entry(&receiver, &mut worker);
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
    assert!(incomplete && busy);
    assert!(matches!(completion.result, Err(XRayError::Cancelled)));
    let progress = completion.progress.unwrap();
    assert_eq!(progress.evaluated_rows, 2);
    assert_eq!(progress.completed_pairs, 0);
    assert_eq!(progress.sampling.calls, 1);
    assert_eq!(progress.sampling.returned_rows, 5);
    assert!(!worker.is_busy());
}
