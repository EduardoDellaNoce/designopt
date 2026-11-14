//! Keep inner merit allowance separate from actual physical callback rows in pattern polling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{PatternSearchOptions, pattern_search_counted};
use crate::evaluation::CountedObjective;
use crate::{EvaluationBudget, EvaluationLedger, OptimizationStatus, PointBounds};
use designopt_core::Result;
use ndarray::{Array1, ArrayView1, ArrayView2, array};
use std::cell::Cell;

/// The counted body uses the supplied merit adapter, without adding an objective row or applying another solver cap.
#[test]
fn transformed_pattern_counts_its_own_boundary_and_keeps_physical_work_separate() -> Result<()> {
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(2) });
    let physical = ledger.clone();
    let objective_calls = Cell::new(0);
    let constraint_calls = Cell::new(0);
    let objective = |point: ArrayView1<'_, f64>| -> Result<f64> {
        objective_calls.set(objective_calls.get() + 1);
        Ok(point.dot(&point))
    };
    let constraints = |_: ArrayView1<'_, f64>| -> Result<f64> {
        constraint_calls.set(constraint_calls.get() + 1);
        Ok(-1.0)
    };
    let mut merit = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
        let Ok(mut objective_rows) = physical.reserve(points.nrows(), 0) else {
            return Ok(None);
        };
        let mut values = Array1::zeros(points.nrows());
        for (row, point) in points.rows().into_iter().enumerate() {
            objective_rows.begin_objective(1)?;
            values[row] = objective(point)?;
        }
        let Ok(mut constraint_rows) = physical.reserve(0, points.nrows()) else {
            return Ok(None);
        };
        for (row, point) in points.rows().into_iter().enumerate() {
            constraint_rows.begin_constraints(1)?;
            values[row] += constraints(point)?.max(0.0).powi(2);
        }
        Ok(Some(values))
    };
    let mut calls = CountedObjective::transformed(&mut merit, ledger.clone(), Some(1), false);
    let result = pattern_search_counted(
        &mut calls,
        array![0.0].view(),
        &PointBounds::new(array![-1.0], array![1.0])?,
        &PatternSearchOptions {
            max_evaluations: Some(0),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.counts.objective, 1);
    assert_eq!(result.counts.objective_batches, 1);
    assert_eq!(result.counts.constraints, 0);
    assert_eq!(ledger.counts().objective, 1);
    assert_eq!(ledger.counts().constraints, 1);
    assert_eq!(ledger.counts().objective, objective_calls.get());
    assert_eq!(ledger.counts().constraints, constraint_calls.get());
    assert!(!ledger.exhausted());
    Ok(())
}
