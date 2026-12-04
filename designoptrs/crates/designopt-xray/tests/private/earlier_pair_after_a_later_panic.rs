//! Protect the model instance of an earlier projection pair after a later pair panics (review finding B2-003).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::evaluate_drawn_pair;
use crate::{
    JobControl, MeasuresEvaluator, Result, XRayConfig, XRayDomain, XRayEvaluation, XRayEvaluator,
    demo,
};
use ndarray::{Array2, ArrayView2};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Evaluate the demo measures, and panic for a batch with a third coordinate outside the box.
struct PanicsOutsideThirdBox;

impl XRayEvaluator for PanicsOutsideThirdBox {
    /// Return the demo measures of `samples`. Panic when a third coordinate lies outside `[-0.3, 0.3]`.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        assert!(
            samples.column(2).iter().all(|value| value.abs() <= 0.3),
            "fixture model panics for a third coordinate outside the box"
        );
        MeasuresEvaluator {
            evaluator: demo::measures,
        }
        .evaluate(samples, config)
    }
}

/// An earlier pair that borrows an instance only after a later pair panicked still evaluates every batch.
#[test]
fn an_earlier_pair_that_waits_until_a_later_panic_still_runs() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 40;
    // 40 samples in batches of 16 give batches of 16, 16, and 8 rows.
    config.batch_size = 16;
    let domain = XRayDomain::new(config).unwrap();
    let control = JobControl::new(30.0).unwrap();
    let stamp = domain.stamp_checked(&control).unwrap();
    let inside = Array2::zeros((40, 3));
    let outside = Array2::from_elem((40, 3), 0.9);
    // Two threads hold one instance each, and each pair takes an instance from this pool.
    let (mut first, mut second) = (PanicsOutsideThirdBox, PanicsOutsideThirdBox);
    let instances = Mutex::new(vec![
        &mut first as &mut (dyn XRayEvaluator + Send),
        &mut second as &mut (dyn XRayEvaluator + Send),
    ]);
    let first_failure = AtomicUsize::new(usize::MAX);
    // The forced schedule: the thread of pair 0 waits before it borrows. Meanwhile, the other
    // thread evaluates pair 1, which panics and loses its instance, records the failure as
    // `compute_projections_in_parallel` does, and then takes pair 2.
    for (index, samples) in [(1, &outside), (2, &outside)] {
        let evaluation = evaluate_drawn_pair(
            &instances,
            index,
            &first_failure,
            samples,
            &domain,
            &stamp,
            &control,
        );
        assert!(evaluation.failure.is_some(), "pair {index}");
        first_failure.fetch_min(index, Ordering::AcqRel);
    }
    // Pair 2 stopped before it borrowed, so one instance is left for pair 0.
    let earlier = evaluate_drawn_pair(
        &instances,
        0,
        &first_failure,
        &inside,
        &domain,
        &stamp,
        &control,
    );
    assert!(earlier.failure.is_none());
    assert_eq!(earlier.batches.len(), 3);
}
