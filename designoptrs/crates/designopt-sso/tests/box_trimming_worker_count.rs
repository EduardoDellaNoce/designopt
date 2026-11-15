//! Protect the results of box trimming when its anchored passes run on several workers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_sso::{
    PARALLEL_BOX_WORK, TrimOptions, TrimResult, TrimmingPasses, box_measure_volume, trim_box,
    trim_box_with_measure, trim_box_with_sync_measure,
};
use ndarray::{Array1, Array2};
use std::collections::HashSet;

/// Return 120 rows in the unit cube with one third rejected rows, from a fixed formula.
/// The anchored passes of Full mode exceed `PARALLEL_BOX_WORK`, so the worker threads run.
fn fixture() -> (Array2<f64>, Array1<bool>, Vec<Vec<usize>>) {
    let rows = 120;
    let samples = Array2::from_shape_fn((rows, 3), |(i, j)| {
        ((i * (7 + 3 * j) + 5 * j) % 127) as f64 / 127.0
    });
    let viable = Array1::from_shape_fn(rows, |i| i % 3 != 0);
    let rejected: Vec<usize> = (0..rows).filter(|&i| !viable[i]).collect();
    let mut descending = rejected.clone();
    descending.reverse();
    (samples, viable, vec![rejected, descending])
}

/// Return the bit patterns of the lower and upper bounds of a box.
fn box_key(candidate: &DesignBox) -> Vec<u64> {
    candidate
        .lower()
        .iter()
        .chain(candidate.upper())
        .map(|value| value.to_bits())
        .collect()
}

/// Require equal boxes, measures, pass counts, completion flags, and residual counts, bit for bit.
fn assert_same(serial: &TrimResult, parallel: &TrimResult) {
    assert_eq!(serial.candidate_box, parallel.candidate_box);
    assert_eq!(serial.measure.to_bits(), parallel.measure.to_bits());
    assert_eq!(serial.passes_completed, parallel.passes_completed);
    assert_eq!(serial.search_complete, parallel.search_complete);
    assert_eq!(serial.residual_exclusions, parallel.residual_exclusions);
}

/// Full-mode trimming with three workers gives the result of one worker, also under pass caps.
/// Protects against a parallel fold that changes the tie order, the pass count, or the completion flag.
#[test]
fn anchored_box_passes_give_the_serial_result_for_three_workers() -> Result<()> {
    let (samples, viable, orders) = fixture();
    let bounds = DesignBox::new(Array1::zeros(3), Array1::ones(3))?;
    let three = WorkerCount::new(3).expect("three is positive");
    let anchors = (0..samples.nrows()).filter(|&i| viable[i]).count();
    assert!(anchors * orders.len() * samples.len() >= PARALLEL_BOX_WORK);
    for cap in [None, Some(1), Some(2), Some(3), Some(150)] {
        let serial_options = TrimOptions {
            passes: TrimmingPasses::Full,
            maximum_passes: cap,
            ..TrimOptions::default()
        };
        let parallel_options = TrimOptions {
            workers: three,
            ..serial_options.clone()
        };
        let serial = trim_box(
            samples.view(),
            viable.view(),
            &orders,
            &bounds,
            &serial_options,
        )?;
        let parallel = trim_box(
            samples.view(),
            viable.view(),
            &orders,
            &bounds,
            &parallel_options,
        )?;
        assert_same(&serial, &parallel);
    }
    Ok(())
}

/// A shared measure error is the error of the serial search, and a plain measure refuses several workers.
/// Protects against a parallel search that reports another pass's error or silently runs serially.
#[test]
fn box_trimming_workers_keep_serial_errors_and_need_a_shared_measure() -> Result<()> {
    let (samples, viable, orders) = fixture();
    let bounds = DesignBox::new(Array1::zeros(3), Array1::ones(3))?;
    // Record every box that the unanchored passes measure. They are the passes of Single mode.
    let unanchored_boxes = std::cell::RefCell::new(HashSet::new());
    let recording = |candidate: &DesignBox, fraction: Option<f64>| {
        unanchored_boxes.borrow_mut().insert(box_key(candidate));
        box_measure_volume(candidate, fraction.unwrap_or(1.0))
    };
    trim_box_with_measure(
        samples.view(),
        viable.view(),
        &orders,
        &bounds,
        &TrimOptions {
            passes: TrimmingPasses::Single,
            ..TrimOptions::default()
        },
        &recording,
    )?;
    let unanchored_boxes = unanchored_boxes.into_inner();
    // The measure fails for every box that only an anchored pass measures. Each message names its box,
    // so an error of another pass differs.
    let failing = |candidate: &DesignBox, fraction: Option<f64>| {
        if unanchored_boxes.contains(&box_key(candidate)) {
            box_measure_volume(candidate, fraction.unwrap_or(1.0))
        } else {
            Err(DesignOptError::Evaluation(format!(
                "fixture failure at {:?} to {:?}",
                candidate.lower(),
                candidate.upper()
            )))
        }
    };
    let serial = trim_box_with_sync_measure(
        samples.view(),
        viable.view(),
        &orders,
        &bounds,
        &TrimOptions::default(),
        &failing,
    );
    let parallel = trim_box_with_sync_measure(
        samples.view(),
        viable.view(),
        &orders,
        &bounds,
        &TrimOptions {
            workers: WorkerCount::new(3).expect("three is positive"),
            ..TrimOptions::default()
        },
        &failing,
    );
    assert!(
        serial.is_err(),
        "the fixture measure must fail in the search"
    );
    assert_eq!(serial.unwrap_err(), parallel.unwrap_err());
    let refused = trim_box_with_measure(
        samples.view(),
        viable.view(),
        &orders,
        &bounds,
        &TrimOptions {
            workers: WorkerCount::new(3).expect("three is positive"),
            ..TrimOptions::default()
        },
        &failing,
    );
    assert!(matches!(refused, Err(DesignOptError::InvalidInput(_))));
    Ok(())
}
