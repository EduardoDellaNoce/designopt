//! Protect single-worker ownership while a cooperative evaluator is blocked inside its model call.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignEvaluation;
use designopt_xray::{
    EvaluatorRegistry, JobKind, XRayConfig, XRayDomain, XRayError, XRayEvaluation, XRayWorker, demo,
};
use ndarray::{Array2, ArrayView2};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

/// A cancellation request does not release model ownership until the running call actually returns.
#[test]
fn cancelling_blocked_model_preserves_worker_ownership_until_return() {
    let (started_sender, started_receiver) = mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let worker_gate = gate.clone();
    let mut registry = EvaluatorRegistry::default();
    registry
        .register(
            "test.blocked",
            "1",
            Arc::new(move || {
                let gate = worker_gate.clone();
                let started = started_sender.clone();
                Box::new(move |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
                    let _ = started.send(());
                    let (lock, condition) = &*gate;
                    let mut released = lock.lock().unwrap();
                    while !*released {
                        released = condition.wait(released).unwrap();
                    }
                    Ok(XRayEvaluation::deficits(DesignEvaluation::new(
                        Array2::zeros((samples.nrows(), 2)),
                        Array2::zeros((samples.nrows(), 0)),
                    )?))
                })
            }),
        )
        .unwrap();
    let mut config = demo::configuration().unwrap();
    config.evaluator_id = "test.blocked".into();
    config.desired_pairs = vec![[0, 1]];
    config.samples_per_pair = 2;
    config.batch_size = 2;
    let domain = XRayDomain::new(config).unwrap();
    let mut worker = XRayWorker::default();
    worker
        .start(JobKind::Projections, &domain, &registry, 0)
        .unwrap();
    let started = started_receiver.recv_timeout(Duration::from_secs(60));
    // Always release our own blocked model before any assertion can unwind this test.
    let second_start = worker.start(JobKind::Projections, &domain, &registry, 1);
    worker.cancel();
    let busy = worker.is_busy();
    let incomplete = worker.poll().is_none();
    {
        let (lock, condition) = &*gate;
        *lock.lock().unwrap() = true;
        condition.notify_all();
    }
    let start = Instant::now();
    let answer = loop {
        if let Some(answer) = worker.poll() {
            break answer;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "native X-Ray worker did not return after its model gate opened"
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    assert!(started.is_ok());
    assert!(second_start.is_err());
    assert!(busy);
    assert!(incomplete);
    assert!(matches!(answer, Err(XRayError::Cancelled)));
    assert!(!worker.is_busy());
}
