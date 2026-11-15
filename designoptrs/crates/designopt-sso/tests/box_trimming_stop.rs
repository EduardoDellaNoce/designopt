//! Protect the stop predicate of box trimming, which ends a cancelled trim at its next pass.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignBox, Result};
use designopt_sso::{TrimOptions, TrimmingPasses, trim_box, trim_box_until};
use ndarray::{Array1, Array2};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Return 60 rows in the unit cube with one third rejected rows, from a fixed formula, and two
/// exclusion orders of the rejected rows.
fn fixture() -> (Array2<f64>, Array1<bool>, Vec<Vec<usize>>) {
    let rows = 60;
    let samples = Array2::from_shape_fn((rows, 3), |(i, j)| {
        ((i * (7 + 3 * j) + 5 * j) % 61) as f64 / 61.0
    });
    let viable = Array1::from_shape_fn(rows, |i| i % 3 != 0);
    let rejected: Vec<usize> = (0..rows).filter(|&i| !viable[i]).collect();
    let mut descending = rejected.clone();
    descending.reverse();
    (samples, viable, vec![rejected, descending])
}

/// A predicate that never asks to stop gives the result of `trim_box`, and the search calls it
/// once per logical pass. A predicate that asks to stop at its third call ends the search without
/// a box, for one and for three workers. This protects against a cancelled trim that runs all its
/// remaining passes, or that returns the box of an unfinished search.
#[test]
fn trimming_stops_at_the_pass_where_the_predicate_asks() -> Result<()> {
    let (samples, viable, orders) = fixture();
    let bounds = DesignBox::new(Array1::zeros(3), Array1::ones(3))?;
    let options = TrimOptions {
        passes: TrimmingPasses::Full,
        ..TrimOptions::default()
    };
    let plain = trim_box(samples.view(), viable.view(), &orders, &bounds, &options)?;
    let calls = AtomicUsize::new(0);
    let never = trim_box_until(
        samples.view(),
        viable.view(),
        &orders,
        &bounds,
        &options,
        &|| {
            calls.fetch_add(1, Ordering::SeqCst);
            false
        },
    )?
    .expect("a predicate that never asks to stop gives a result");
    assert_eq!(never.candidate_box, plain.candidate_box);
    assert_eq!(never.measure.to_bits(), plain.measure.to_bits());
    assert_eq!(never.passes_completed, plain.passes_completed);
    assert_eq!(never.search_complete, plain.search_complete);
    assert_eq!(calls.load(Ordering::SeqCst), plain.passes_completed);
    assert!(plain.passes_completed > 3);
    for workers in [
        WorkerCount::ONE,
        WorkerCount::new(3).expect("three is positive"),
    ] {
        let calls = AtomicUsize::new(0);
        let options = TrimOptions {
            workers,
            ..options.clone()
        };
        let stopped = trim_box_until(
            samples.view(),
            viable.view(),
            &orders,
            &bounds,
            &options,
            &|| calls.fetch_add(1, Ordering::SeqCst) >= 2,
        )?;
        assert!(stopped.is_none());
    }
    Ok(())
}
