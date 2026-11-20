//! Protect the progress records that cross-validation writes through the `log` facade.
//!
//! `log::set_logger` installs one backend for the whole test process and cannot be undone,
//! so this file holds exactly one test. No other test of this binary sees the capture or its level.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Mutex;

use designopt_core::parallel::WorkerCount;
use designopt_surrogate::{
    CrossValidationOptions, LinearSurrogate, cross_validate, cross_validate_parallel,
};
use log::{Level, LevelFilter, Log, Metadata, Record};
use ndarray::array;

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

/// Remove and return the `Info` messages of the validation target that were written since the last call.
fn take_validation_messages() -> Vec<String> {
    RECORDS
        .lock()
        .unwrap()
        .drain(..)
        .filter(|(level, target, _)| {
            *level == Level::Info && target == "designopt_surrogate::validation"
        })
        .map(|(_, _, message)| message)
        .collect()
}

/// Both cross-validation entry points write one `Info` record before each fold fit and one before the final
/// fit on all rows. With one worker the records follow the fold order. With two workers each record appears
/// when its fit starts, so only the set of texts is fixed.
///
/// Fixture: four rows `x = 0, 1, 2, 3` with `y = 2x + 1`, a linear model, two folds without shuffling.
///
/// Regression: missing fold progress, a missing final-fit record, or a record that changes order with one worker.
#[test]
fn cross_validation_reports_each_fold_and_the_final_fit() {
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(LevelFilter::Trace);
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = x.mapv(|value| 2.0 * value + 1.0);
    let options = CrossValidationOptions {
        folds: 2,
        shuffle: false,
        ..Default::default()
    };
    let expected = [
        "Training cross-validation fold 1/2",
        "Training cross-validation fold 2/2",
        "Training the final model on all 4 rows",
    ];

    cross_validate(LinearSurrogate::default, x.view(), y.view(), &options).unwrap();
    assert_eq!(take_validation_messages(), expected);

    let parallel = CrossValidationOptions {
        workers: WorkerCount::new(2).unwrap(),
        ..options
    };
    cross_validate_parallel(LinearSurrogate::default, x.view(), y.view(), &parallel).unwrap();
    let mut messages = take_validation_messages();
    messages.sort();
    assert_eq!(messages, expected);
}
