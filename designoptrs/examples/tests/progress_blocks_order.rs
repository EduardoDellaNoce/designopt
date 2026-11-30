//! Protect the item order of the outputs, progress blocks, and first error of the parallel study loops.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignOptError, Result};
use designopt_examples::progress_blocks::map_with_progress;

/// Run eight items that each print two lines; the items listed in `failing` return an error.
/// Later items sleep less, so with several workers they tend to finish first.
fn run(workers: usize, failing: &[usize]) -> (Vec<String>, Result<Vec<usize>>) {
    let mut lines = Vec::new();
    let outputs = map_with_progress(
        WorkerCount::new(workers).unwrap(),
        8,
        |index, progress| {
            progress(&format!("item {index} starts"));
            std::thread::sleep(std::time::Duration::from_millis(2 * (8 - index as u64)));
            progress(&format!("item {index} ends"));
            if failing.contains(&index) {
                return Err(DesignOptError::Evaluation(format!("item {index} failed")));
            }
            Ok(10 * index)
        },
        &mut |line| lines.push(line.to_string()),
    );
    (lines, outputs)
}

/// With three workers, the outputs, the progress lines, and the returned error equal those of one worker.
/// Regression: outputs or progress blocks in completion order, or a later error returned in place of
/// the first error of the item order.
#[test]
fn parallel_loop_keeps_the_item_order_and_the_first_error() {
    let (serial_lines, serial) = run(1, &[]);
    let (parallel_lines, parallel) = run(3, &[]);
    assert_eq!(
        serial.unwrap(),
        (0..8).map(|index| 10 * index).collect::<Vec<_>>()
    );
    assert_eq!(
        parallel.unwrap(),
        (0..8).map(|index| 10 * index).collect::<Vec<_>>()
    );
    assert_eq!(serial_lines, parallel_lines);

    let (serial_lines, serial) = run(1, &[3, 6]);
    let (parallel_lines, parallel) = run(3, &[3, 6]);
    let message = |result: Result<Vec<usize>>| result.unwrap_err().to_string();
    assert_eq!(message(serial), message(parallel));
    // The serial loop stops after item 3; its block is the last one printed.
    assert_eq!(serial_lines.last().unwrap(), "item 3 ends");
    assert_eq!(serial_lines, parallel_lines);
}
