//! Results of derivative-free searches that fit models to sampled costs.
//!
//! The solver retains its own iteration type. A final radius describes the
//! resolution of the search. It does not certify stationarity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::Array1;

use crate::constrained::ConstraintResiduals;
use crate::{EvaluationCounts, OptimizationStatus};

/// Accepted design and evidence from a search with interpolation models.
///
/// A geometry step can sample a point that violates constraints. The returned
/// design keeps its own cost and residuals, even if a later trial ran out of budget.
#[derive(Clone, Debug, serde::Serialize)]
pub struct InterpolationResult<I> {
    /// Returned design, or the start if the initial observation was denied.
    pub point: Array1<f64>,
    /// Cost of the returned design, absent without an observation.
    pub objective_value: Option<f64>,
    /// Design used to start the search.
    pub initial_point: Array1<f64>,
    /// Initial cost, absent when the budget prevented its evaluation.
    pub initial_objective_value: Option<f64>,
    /// Observed residuals of the returned design, if available.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Stop reason after checking the returned design.
    pub status: OptimizationStatus,
    /// Solver decision before the feasibility check.
    pub solver_status: OptimizationStatus,
    /// True only when the radius test passed at a feasible design.
    pub success: bool,
    /// Feasibility of the returned design, absent without sufficient evidence.
    pub feasible: Option<bool>,
    /// Largest raw violation, absent when feasibility is unknown.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop reason.
    pub message: String,
    /// Number of completed iterations before history thinning.
    pub n_iterations: usize,
    /// Callback rows, batches and subproblems, including interrupted work.
    pub counts: EvaluationCounts,
    /// Total wall time in seconds, including callbacks.
    pub elapsed_seconds: f64,
    /// Selected iterations in chronological order.
    pub history: Vec<I>,
}
