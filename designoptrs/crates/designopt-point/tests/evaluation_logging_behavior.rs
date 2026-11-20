//! Protect the counting and retention rules of the evaluation loggers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::Objective;
use designopt_point::constrained::{ConstraintCallback, ConstraintResiduals};
use designopt_point::workflow::{ConstraintLogger, ObjectiveLogger};
use ndarray::{ArrayView1, array};

/// A failed call counts as attempted work and adds no history entry.
///
/// An objective and a constraint callback each fail on their second one-row call.
/// Regression: failed model work disappears from the counts, or a failed call enters the history.
#[test]
fn loggers_count_failed_calls_but_record_only_successful_calls() {
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls += 1;
        if calls == 2 {
            return Err(DesignOptError::Evaluation("objective failure".into()));
        }
        Ok(x[0])
    };
    let mut logger = ObjectiveLogger::new(&mut objective, None);
    assert!(logger.evaluate(array![1.0].view()).is_ok());
    assert!(logger.evaluate(array![2.0].view()).is_err());
    let log = logger.history();
    assert_eq!(log.number_of_calls, 2);
    assert_eq!(log.number_of_evaluations, 2);
    assert_eq!(log.inputs.len(), 1);
    assert_eq!(log.samples(), array![[1.0]]);
    assert_eq!(log.objectives(), array![1.0]);

    let mut constraint_calls = 0;
    let mut residuals = |x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
        constraint_calls += 1;
        if constraint_calls == 2 {
            return Err(DesignOptError::Evaluation("constraint failure".into()));
        }
        ConstraintResiduals::new(array![x[0] - 1.0], array![])
    };
    let mut logger = ConstraintLogger::new(&mut residuals, None);
    assert!(logger.evaluate(array![3.0].view()).is_ok());
    assert!(logger.evaluate(array![4.0].view()).is_err());
    let log = logger.history();
    assert_eq!(log.number_of_calls, 2);
    assert_eq!(log.number_of_evaluations, 2);
    assert_eq!(log.values.len(), 1);
    assert_eq!(log.inequality(), array![[2.0]]);
    assert!(!log.truncated);
}

/// A history limit keeps the newest calls, and the counters keep every call and row.
///
/// Three calls (one row, a two-row batch, one row) with a limit of two.
/// Regression: the limit drops the newest calls, or truncation lowers the counters.
#[test]
fn logger_history_limit_keeps_newest_calls_and_full_counts() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(2.0 * x[0]) };
    let mut logger = ObjectiveLogger::new(&mut objective, Some(2));
    logger.evaluate(array![1.0].view()).unwrap();
    logger.evaluate_rows(array![[2.0], [3.0]].view()).unwrap();
    logger.evaluate(array![4.0].view()).unwrap();
    let log = logger.history();
    assert_eq!(log.number_of_calls, 3);
    assert_eq!(log.number_of_evaluations, 4);
    assert!(log.truncated);
    assert_eq!(log.samples(), array![[2.0], [3.0], [4.0]]);
    assert_eq!(log.objectives(), array![4.0, 6.0, 8.0]);

    logger.reset();
    let log = logger.history();
    assert_eq!((log.number_of_calls, log.number_of_evaluations), (0, 0));
    assert!(log.inputs.is_empty() && !log.truncated);
}
