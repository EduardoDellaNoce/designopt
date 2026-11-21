//! Plain trajectories of point-optimization results, for result figures.
//!
//! Behavior: [`RetainedTrajectory::trajectory`] copies the initial design of a result and every
//! retained record into one [`PointTrajectory`] of plain arrays. Row 0 is the initial design at
//! iteration 0; row `k` is record `k - 1` with its own one-based iteration number. The method copies
//! the recorded designs, scalars, retained gradients, and feasibility verdicts. It makes no model
//! call and changes no count. A result without retained records gives one row, the initial design.
//!
//! Theory: a solver can keep a sparse history, for example every second record
//! (`history_stride: 2`). The retained iteration numbers then have gaps, such as 1, 2, 4, 6.
//! The trajectory keeps these numbers unchanged. Renumbering the rows 0, 1, 2, 3 would compress the
//! solver work between retained records and would draw the progress per iteration wrongly.
//!
//! An unavailable value is `None` (the crate rule), never NaN or zero: the initial scalar is
//! `None` when the solver could not evaluate the initial design. The figures of
//! `designopt-plotting` take plain `f64` slices, in which a nonfinite value marks a missing value.
//! Convert at that boundary:
//!
//! ```
//! # use designopt_point::trajectory::PointTrajectory;
//! # fn convert(trajectory: &PointTrajectory) -> Vec<f64> {
//! let objective_values: Vec<f64> =
//!     trajectory.objective_values.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
//! # objective_values
//! # }
//! ```
//!
//! These result types implement [`RetainedTrajectory`]:
//!
//! | Result type | Retained gradient of record `k` | Feasibility of record `k` |
//! | --- | --- | --- |
//! | [`GradientOptimizationResult`] (steepest descent, conjugate gradients, quasi-Newton, modified Newton) | `record.gradient` at `record.starting_point`, when retained | `None` |
//! | [`OptimizationResult`] (projected limited-memory BFGS) | `record.gradient` at `record.starting_point` | `None` |
//! | [`TrustRegionResult`] | `record.gradient` at `record.starting_point`, when retained | `None` |
//! | [`LeastSquaresResult`] (Gauss-Newton, Levenberg-Marquardt) | `record.gradient` at `record.starting_point` | `None` |
//! | [`NelderMeadResult`] | `None` | `None` |
//! | [`PatternSearchResult`] | `None` | `None` |
//! | [`ConstrainedPatternSearchResult`] | `None` | `Some(record.feasible)` |
//!
//! The initial row has no retained gradient and no recorded verdict (`None`). A caller of another
//! result type (population, constrained, or programming methods) builds a [`PointTrajectory`] from
//! the public fields of that result.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::gradient_methods::GradientOptimizationResult;
use crate::least_squares::LeastSquaresResult;
use crate::nelder_mead::NelderMeadResult;
use crate::trust_region::TrustRegionResult;
use crate::{ConstrainedPatternSearchResult, OptimizationResult, PatternSearchResult};
use ndarray::{Array1, Array2, ArrayView1};

/// One retained gradient and the design at which the solver evaluated it.
#[derive(Clone, Debug)]
pub struct RetainedGradient {
    /// Design before the step (the record's `starting_point`), shape (n,).
    pub origin: Array1<f64>,
    /// Gradient of the solver scalar at `origin`, shape (n,). A least-squares record stores the
    /// gradient of its sum-of-squares objective, `J^T r`.
    pub gradient: Array1<f64>,
}

/// Initial design followed by every retained record, as plain arrays for figures.
///
/// All vectors have one entry per row of `points`.
#[derive(Clone, Debug)]
pub struct PointTrajectory {
    /// 0 for the initial design, then each record's one-based iteration number. Strictly
    /// increasing for the implementing solver results. Retained numbers keep their gaps.
    pub iterations: Vec<f64>,
    /// Initial design, then each record's design; one row per entry of `iterations`, shape
    /// (rows, n).
    pub points: Array2<f64>,
    /// Recorded scalar per row. `None` marks an unavailable value (the result's
    /// `initial_objective_value: None`).
    pub objective_values: Vec<Option<f64>>,
    /// Retained gradient per row; `None` for the initial row and when the record keeps no
    /// gradient (for example with `retain_derivatives: false`).
    pub gradients: Vec<Option<RetainedGradient>>,
    /// Recorded feasibility verdict per row; `None` when the result records none. The initial row
    /// is always `None`: no record holds a verdict of the initial design.
    pub feasible: Vec<Option<bool>>,
}

/// Results that can list their retained trajectory.
pub trait RetainedTrajectory {
    /// Return the initial design followed by every retained record. Makes no model call.
    ///
    /// Output: a [`PointTrajectory`] with `1 + history.len()` rows. The iteration numbers, designs,
    /// and scalars are copied unchanged from the result.
    fn trajectory(&self) -> PointTrajectory;
}

/// One record as the trajectory reads it: iteration number, design, scalar, retained gradient,
/// and feasibility verdict.
type RecordRow<'a> = (
    usize,
    ArrayView1<'a, f64>,
    f64,
    Option<RetainedGradient>,
    Option<bool>,
);

/// Build a trajectory from the initial design and the records in order.
///
/// Inputs: the initial design (shape (n,)), its scalar (`None` when unavailable), and the records.
/// Output: the trajectory with the initial row first. The function copies values only.
fn build<'a>(
    initial_point: ArrayView1<'_, f64>,
    initial_objective_value: Option<f64>,
    records: impl ExactSizeIterator<Item = RecordRow<'a>>,
) -> PointTrajectory {
    let rows = records.len() + 1;
    let mut points = Array2::zeros((rows, initial_point.len()));
    points.row_mut(0).assign(&initial_point);
    let mut iterations = Vec::with_capacity(rows);
    let mut objective_values = Vec::with_capacity(rows);
    let mut gradients = Vec::with_capacity(rows);
    let mut feasible = Vec::with_capacity(rows);
    iterations.push(0.0);
    objective_values.push(initial_objective_value);
    gradients.push(None);
    feasible.push(None);
    for (row, (iteration, point, value, gradient, verdict)) in records.enumerate() {
        points.row_mut(row + 1).assign(&point);
        iterations.push(iteration as f64);
        objective_values.push(Some(value));
        gradients.push(gradient);
        feasible.push(verdict);
    }
    PointTrajectory {
        iterations,
        points,
        objective_values,
        gradients,
        feasible,
    }
}

/// Pair a retained gradient with the design at which it was evaluated.
fn retained(origin: &Array1<f64>, gradient: &Array1<f64>) -> RetainedGradient {
    RetainedGradient {
        origin: origin.clone(),
        gradient: gradient.clone(),
    }
}

impl RetainedTrajectory for GradientOptimizationResult {
    /// Copy the records of a gradient method. A record keeps its gradient only when the run
    /// retained derivatives.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    record
                        .gradient
                        .as_ref()
                        .map(|gradient| retained(&record.starting_point, gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for OptimizationResult {
    /// Copy the records of projected limited-memory BFGS. Every record holds its starting gradient.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    Some(retained(&record.starting_point, &record.gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for TrustRegionResult {
    /// Copy the records of the trust-region method. A record keeps its gradient only when the run
    /// retained derivatives.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    record
                        .gradient
                        .as_ref()
                        .map(|gradient| retained(&record.starting_point, gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for LeastSquaresResult {
    /// Copy the records of a least-squares method. Every record holds the gradient `J^T r` of its
    /// sum-of-squares objective at the starting design.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    Some(retained(&record.starting_point, &record.gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for NelderMeadResult {
    /// Copy the best vertex of each Nelder-Mead record. The method uses no gradient.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    None,
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for PatternSearchResult {
    /// Copy the incumbent of each pattern-search record. The method uses no gradient.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    None,
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for ConstrainedPatternSearchResult {
    /// Copy the incumbent of each constrained pattern-search record with its feasibility verdict.
    /// The initial row has no verdict, also when the result holds initial constraint values.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    None,
                    Some(record.feasible),
                )
            }),
        )
    }
}
