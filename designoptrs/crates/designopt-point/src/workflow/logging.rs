//! Record objective and constraint callback calls in separate loggers.
//!
//! Behavior: a logger wraps one callback. Each call first counts the call and its design rows,
//! then invokes the callback, then keeps the inputs and outputs of a successful call. A failed
//! call stays counted and adds no history entry. `history_limit` keeps the newest calls; the
//! counters keep every call. A logger forwards the row-batch choice of its callback, so a logged
//! run makes the same callback calls as an unlogged run.
//!
//! Theory: the counts describe attempted model work, as the accounting boundary of a solver counts
//! it. The solvers reserve budget rows before they call, so a budget-denied batch never reaches a
//! logger. This record of calls is an evaluation response recorder; it is not a `log` crate record.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;

use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};

use crate::Objective;
use crate::constrained::{ConstraintCallback, ConstraintResiduals};

/// Keep the newest calls of one logger within an optional cap.
#[derive(Clone, Debug)]
struct CallHistory<T> {
    /// Retained call inputs, oldest first.
    inputs: VecDeque<Array2<f64>>,
    /// Retained call outputs, aligned with `inputs`.
    values: VecDeque<T>,
    /// Cap on retained calls; `None` keeps every call.
    limit: Option<usize>,
    /// Attempted calls, including failed calls and calls dropped from the history.
    calls: usize,
    /// Attempted design rows, including failed calls and calls dropped from the history.
    rows: usize,
    /// True when a successful call was dropped or not retained because of the cap.
    truncated: bool,
}

impl<T> CallHistory<T> {
    /// Start an empty history with an optional cap on retained calls.
    fn new(limit: Option<usize>) -> Self {
        Self {
            inputs: VecDeque::new(),
            values: VecDeque::new(),
            limit,
            calls: 0,
            rows: 0,
            truncated: false,
        }
    }

    /// Count one attempted call of `rows` design rows, before the callback runs.
    fn count(&mut self, rows: usize) {
        self.calls += 1;
        self.rows += rows;
    }

    /// Retain one successful call and drop the oldest call above the cap.
    fn record(&mut self, input: Array2<f64>, value: T) {
        if self.limit == Some(0) {
            self.truncated = true;
            return;
        }
        self.inputs.push_back(input);
        self.values.push_back(value);
        if self.limit.is_some_and(|limit| self.inputs.len() > limit) {
            self.inputs.pop_front();
            self.values.pop_front();
            self.truncated = true;
        }
    }

    /// Clear every retained call and counter, keeping the cap.
    fn clear(&mut self) {
        self.inputs.clear();
        self.values.clear();
        self.calls = 0;
        self.rows = 0;
        self.truncated = false;
    }
}

/// Keep the calls of one objective callback: inputs, outputs, and counts.
///
/// `number_of_calls` and `number_of_evaluations` count every attempted call and its design rows,
/// including failed calls and calls dropped from the retained history.
#[derive(Clone, Debug)]
pub struct ObjectiveLog {
    /// Design rows of each retained call, one design per row, in call order.
    pub inputs: Vec<Array2<f64>>,
    /// Objective values of each retained call, one value per input row.
    pub values: Vec<Array1<f64>>,
    /// Attempted calls, including failed calls and dropped calls.
    pub number_of_calls: usize,
    /// Attempted design rows, including failed calls and dropped calls.
    pub number_of_evaluations: usize,
    /// True when the history cap dropped at least one successful call.
    pub truncated: bool,
}

impl ObjectiveLog {
    /// Stack the design rows of every retained call, in call order.
    ///
    /// Output: one design per row; a `(0, 0)` matrix when no call is retained.
    pub fn samples(&self) -> Array2<f64> {
        stack_rows(&self.inputs)
    }

    /// Concatenate the objective values of every retained call, aligned with `samples`.
    pub fn objectives(&self) -> Array1<f64> {
        let views: Vec<ArrayView1<'_, f64>> =
            self.values.iter().map(|values| values.view()).collect();
        concatenate(Axis(0), &views).unwrap_or_else(|_| Array1::zeros(0))
    }

    /// Merge the logs of two sequential phases in call order under one retained-call cap.
    ///
    /// Inputs: the logs of the first and the second phase, either absent, and the cap of the
    /// workflow. Output: `None` when both logs are absent. The counters are the sums; `truncated`
    /// holds when either log was truncated or the cap drops a call of the merged log.
    pub(crate) fn merged(
        first: Option<Self>,
        second: Option<Self>,
        limit: Option<usize>,
    ) -> Option<Self> {
        let (inputs, values, calls, rows, truncated) = merge_parts(
            first.map(|log| {
                (
                    log.inputs,
                    log.values,
                    log.number_of_calls,
                    log.number_of_evaluations,
                    log.truncated,
                )
            }),
            second.map(|log| {
                (
                    log.inputs,
                    log.values,
                    log.number_of_calls,
                    log.number_of_evaluations,
                    log.truncated,
                )
            }),
            limit,
        )?;
        Some(Self {
            inputs,
            values,
            number_of_calls: calls,
            number_of_evaluations: rows,
            truncated,
        })
    }
}

/// Keep the calls of one constraint callback: inputs, residual records, and counts.
///
/// A native `ConstraintCallback` always returns both residual groups, so every retained call holds
/// inequality and equality residuals for each of its rows.
#[derive(Clone, Debug)]
pub struct ConstraintLog {
    /// Design rows of each retained call, one design per row, in call order.
    pub inputs: Vec<Array2<f64>>,
    /// Residual records of each retained call, one record per input row.
    pub values: Vec<Vec<ConstraintResiduals>>,
    /// Attempted calls, including failed calls and dropped calls.
    pub number_of_calls: usize,
    /// Attempted design rows, including failed calls and dropped calls.
    pub number_of_evaluations: usize,
    /// True when the history cap dropped at least one successful call.
    pub truncated: bool,
}

impl ConstraintLog {
    /// Stack the design rows of every retained call, in call order.
    ///
    /// Output: one design per row; a `(0, 0)` matrix when no call is retained.
    pub fn samples(&self) -> Array2<f64> {
        stack_rows(&self.inputs)
    }

    /// Stack the inequality residuals of every retained record, aligned with `samples`.
    ///
    /// Output: one record per row. Records of one callback have one width; a `(0, 0)` matrix when
    /// no record is retained.
    pub fn inequality(&self) -> Array2<f64> {
        stack_records(&self.values, |record| &record.inequality)
    }

    /// Stack the equality residuals of every retained record, aligned with `samples`.
    pub fn equality(&self) -> Array2<f64> {
        stack_records(&self.values, |record| &record.equality)
    }

    /// Merge the logs of two sequential phases in call order under one retained-call cap.
    ///
    /// The rules of `ObjectiveLog::merged` apply.
    pub(crate) fn merged(
        first: Option<Self>,
        second: Option<Self>,
        limit: Option<usize>,
    ) -> Option<Self> {
        let (inputs, values, calls, rows, truncated) = merge_parts(
            first.map(|log| {
                (
                    log.inputs,
                    log.values,
                    log.number_of_calls,
                    log.number_of_evaluations,
                    log.truncated,
                )
            }),
            second.map(|log| {
                (
                    log.inputs,
                    log.values,
                    log.number_of_calls,
                    log.number_of_evaluations,
                    log.truncated,
                )
            }),
            limit,
        )?;
        Some(Self {
            inputs,
            values,
            number_of_calls: calls,
            number_of_evaluations: rows,
            truncated,
        })
    }
}

/// Parts of one log: inputs, values, calls, rows, and the truncation flag.
type LogParts<T> = (Vec<Array2<f64>>, Vec<T>, usize, usize, bool);

/// Concatenate two optional logs in phase order and apply the cap to the merged calls.
fn merge_parts<T>(
    first: Option<LogParts<T>>,
    second: Option<LogParts<T>>,
    limit: Option<usize>,
) -> Option<LogParts<T>> {
    let mut parts = [first, second].into_iter().flatten();
    let (mut inputs, mut values, mut calls, mut rows, mut truncated) = parts.next()?;
    for (more_inputs, more_values, more_calls, more_rows, more_truncated) in parts {
        inputs.extend(more_inputs);
        values.extend(more_values);
        calls += more_calls;
        rows += more_rows;
        truncated |= more_truncated;
    }
    if let Some(limit) = limit
        && inputs.len() > limit
    {
        let first_kept = inputs.len() - limit;
        inputs.drain(..first_kept);
        values.drain(..first_kept);
        truncated = true;
    }
    Some((inputs, values, calls, rows, truncated))
}

/// Stack row matrices with equal column counts; an empty list gives a `(0, 0)` matrix.
fn stack_rows(inputs: &[Array2<f64>]) -> Array2<f64> {
    let views: Vec<ArrayView2<'_, f64>> = inputs.iter().map(|rows| rows.view()).collect();
    concatenate(Axis(0), &views).unwrap_or_else(|_| Array2::zeros((0, 0)))
}

/// Stack one residual group of every record, one record per row.
fn stack_records(
    values: &[Vec<ConstraintResiduals>],
    group: impl Fn(&ConstraintResiduals) -> &Array1<f64>,
) -> Array2<f64> {
    let records: Vec<&ConstraintResiduals> = values.iter().flatten().collect();
    let width = records.first().map_or(0, |record| group(record).len());
    let mut stacked = Array2::zeros((records.len(), width));
    for (mut row, record) in stacked.rows_mut().into_iter().zip(&records) {
        if group(record).len() == width {
            row.assign(group(record));
        }
    }
    stacked
}

/// Record the calls of one objective callback without changing its inputs, outputs, or layout.
///
/// A single-design `evaluate` call is logged as a one-row input matrix; an `evaluate_rows` call
/// as its whole matrix. The logger forwards `accepts_row_batches`, so solvers send it the same
/// batches as the wrapped objective.
pub struct ObjectiveLogger<'a> {
    /// Wrapped objective.
    objective: &'a mut dyn Objective,
    /// Retained calls and counts.
    history: CallHistory<Array1<f64>>,
}

impl<'a> ObjectiveLogger<'a> {
    /// Wrap `objective` and keep at most `history_limit` calls.
    ///
    /// `None` keeps every call; `Some(0)` keeps none. The counters keep every call in both cases.
    pub fn new(objective: &'a mut dyn Objective, history_limit: Option<usize>) -> Self {
        Self {
            objective,
            history: CallHistory::new(history_limit),
        }
    }

    /// Return a copy of the retained calls and the counters.
    pub fn history(&self) -> ObjectiveLog {
        ObjectiveLog {
            inputs: self.history.inputs.iter().cloned().collect(),
            values: self.history.values.iter().cloned().collect(),
            number_of_calls: self.history.calls,
            number_of_evaluations: self.history.rows,
            truncated: self.history.truncated,
        }
    }

    /// Clear the retained calls and the counters, keeping the objective and the cap.
    pub fn reset(&mut self) {
        self.history.clear();
    }
}

impl Objective for ObjectiveLogger<'_> {
    /// Count the call, evaluate one design, and retain it as a one-row call after success.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        self.history.count(1);
        let value = self.objective.evaluate(point)?;
        self.history.record(
            point.to_owned().insert_axis(Axis(0)),
            Array1::from_elem(1, value),
        );
        Ok(value)
    }

    /// Forward the row-batch choice of the wrapped objective.
    fn accepts_row_batches(&self) -> bool {
        self.objective.accepts_row_batches()
    }

    /// Count the call and its rows, evaluate the batch, and retain it after success.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self.history.count(points.nrows());
        let values = self.objective.evaluate_rows(points)?;
        self.history.record(points.to_owned(), values.clone());
        Ok(values)
    }
}

/// Record the calls of one constraint callback without changing its inputs, outputs, or layout.
///
/// The logging rules of `ObjectiveLogger` apply. The logger records the raw callback output; the
/// constraint source that wraps the logger still validates every record.
pub struct ConstraintLogger<'a> {
    /// Wrapped residual callback.
    constraints: &'a mut dyn ConstraintCallback,
    /// Retained calls and counts.
    history: CallHistory<Vec<ConstraintResiduals>>,
}

impl<'a> ConstraintLogger<'a> {
    /// Wrap `constraints` and keep at most `history_limit` calls.
    ///
    /// `None` keeps every call; `Some(0)` keeps none. The counters keep every call in both cases.
    pub fn new(constraints: &'a mut dyn ConstraintCallback, history_limit: Option<usize>) -> Self {
        Self {
            constraints,
            history: CallHistory::new(history_limit),
        }
    }

    /// Return a copy of the retained calls and the counters.
    pub fn history(&self) -> ConstraintLog {
        ConstraintLog {
            inputs: self.history.inputs.iter().cloned().collect(),
            values: self.history.values.iter().cloned().collect(),
            number_of_calls: self.history.calls,
            number_of_evaluations: self.history.rows,
            truncated: self.history.truncated,
        }
    }

    /// Clear the retained calls and the counters, keeping the callback and the cap.
    pub fn reset(&mut self) {
        self.history.clear();
    }
}

impl ConstraintCallback for ConstraintLogger<'_> {
    /// Count the call, evaluate one design, and retain it as a one-row call after success.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        self.history.count(1);
        let residuals = self.constraints.evaluate(point)?;
        self.history.record(
            point.to_owned().insert_axis(Axis(0)),
            vec![residuals.clone()],
        );
        Ok(residuals)
    }

    /// Forward the row-batch choice of the wrapped callback.
    fn accepts_row_batches(&self) -> bool {
        self.constraints.accepts_row_batches()
    }

    /// Count the call and its rows, evaluate the batch, and retain it after success.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        self.history.count(points.nrows());
        let records = self.constraints.evaluate_rows(points)?;
        self.history.record(points.to_owned(), records.clone());
        Ok(records)
    }
}
