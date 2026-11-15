//! Protect the opt-in parallel loops: outputs in input order, the serial first error, and fixed item streams.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::{WorkerCount, item_stream, map_ordered, try_map_ordered};
use rand::Rng;

/// Outputs keep the input order and do not depend on the worker count.
/// Regression: a parallel loop that collected outputs in completion order would reorder them.
#[test]
fn parallel_map_keeps_input_order_for_any_worker_count() {
    let items: Vec<u64> = (0..200).collect();
    // Uneven work per item makes the completion order differ from the input order.
    let work = |index: usize, item: &u64| {
        let mut value = *item;
        for _ in 0..(index % 7) * 1000 {
            value = value.wrapping_mul(6364136223846793005).wrapping_add(1);
        }
        (index, value)
    };
    let serial = map_ordered(WorkerCount::ONE, &items, work);
    for workers in [2, 3, 8] {
        let parallel = map_ordered(WorkerCount::new(workers).unwrap(), &items, work);
        assert_eq!(parallel, serial);
    }
    assert!(WorkerCount::new(0).is_none());
    assert_eq!(WorkerCount::default(), WorkerCount::ONE);
}

/// A failing loop returns the error of the lowest failing index, as the serial loop does.
/// Regression: a parallel loop that returned the first error in time would depend on the schedule.
#[test]
fn parallel_try_map_returns_the_serial_first_error() {
    let items: Vec<usize> = (0..300).collect();
    let work = |_: usize, item: &usize| {
        if *item % 97 == 50 {
            Err(*item)
        } else {
            Ok(*item * 2)
        }
    };
    let serial = try_map_ordered(WorkerCount::ONE, &items, work);
    assert_eq!(serial, Err(50));
    for workers in [2, 4, 12] {
        assert_eq!(
            try_map_ordered(WorkerCount::new(workers).unwrap(), &items, work),
            serial
        );
    }
    let fine: Vec<usize> = (0..40).collect();
    assert_eq!(
        try_map_ordered(WorkerCount::new(4).unwrap(), &fine, |_, item| Ok::<_, ()>(
            *item + 1
        )),
        Ok((1..41).collect::<Vec<_>>())
    );
}

/// Each work item gets a fixed stream; item zero repeats the plain seeded stream.
#[test]
fn item_streams_are_fixed_per_item() {
    use rand::SeedableRng;
    let draws = |mut stream: rand_chacha::ChaCha8Rng| -> Vec<u64> {
        (0..4).map(|_| stream.random()).collect()
    };
    assert_eq!(draws(item_stream(7, 3)), draws(item_stream(7, 3)));
    assert_ne!(draws(item_stream(7, 3)), draws(item_stream(7, 4)));
    assert_eq!(
        draws(item_stream(7, 0)),
        draws(rand_chacha::ChaCha8Rng::seed_from_u64(7))
    );
}
