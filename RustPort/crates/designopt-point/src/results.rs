//! Store termination evidence separately from retained diagnostic history.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::line_search::LineSearchPhase;
use ndarray::Array1;

/// Describe why a solver stopped. The result type defines its convergence criterion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizationStatus {
    /// The method's convergence test passed. Read the result message for its numerical evidence.
    Converged,
    /// A method-specific mathematical optimum certificate was established.
    Optimal,
    /// A feasible observed objective reached the requested finite threshold.
    ObjectiveThreshold,
    /// The attempted-step limit was reached without a stationarity certificate.
    MaxIterations,
    /// The next evaluation would exceed a hard objective or constraint-call budget.
    MaxEvaluations,
    /// No feasible solution was obtained, or the method certified infeasibility.
    Infeasible,
    /// The method established an improving ray without a finite objective lower bound.
    Unbounded,
    /// The line-search policy selected no usable feasible step.
    NoFeasibleStep,
    /// The selected nonstationary step cannot change the stored coordinates.
    NoRepresentableProgress,
    /// A progress stop rule fired while the stationarity check still failed.
    Stalled,
    /// The progress callback requested termination.
    Stopped,
    /// Internal arithmetic could not produce finite stationarity or descent evidence.
    NumericalError,
}

impl OptimizationStatus {
    /// Return the stable lowercase status name used by external interfaces.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::Optimal => "optimal",
            Self::ObjectiveThreshold => "objective_threshold",
            Self::MaxIterations => "max_iterations",
            Self::MaxEvaluations => "max_evaluations",
            Self::Infeasible => "infeasible",
            Self::Unbounded => "unbounded",
            Self::NoFeasibleStep => "no_feasible_step",
            Self::NoRepresentableProgress => "no_representable_progress",
            Self::Stalled => "stalled",
            Self::Stopped => "stopped",
            Self::NumericalError => "numerical_error",
        }
    }
}

/// Count invoked objective calls and attempted gradient calculations.
///
/// Each objective call evaluates one design. Numerical probes count as objective calls.
/// A gradient attempt can be incomplete when the objective budget is exhausted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EvaluationCounts {
    /// Number of calls that reached the mutable objective callback.
    pub objective: usize,
    /// Number of analytic calls or numerical gradient calculations started.
    pub gradient: usize,
    /// Number of invoked general-constraint callback evaluations.
    pub constraints: usize,
    /// Number of analytic calls or numerical Hessian calculations started.
    pub hessian: usize,
    /// Number of mathematical subproblems solved or attempted by the method.
    pub subproblems: usize,
}

/// Store one displacement and its gradient change, in design coordinates.
///
/// Positive relative curvature permits a positive inverse-Hessian approximation.
#[derive(Clone, Debug)]
pub struct CurvaturePair {
    /// Accepted displacement, `x_new - x`, with one entry per design variable.
    pub step: Array1<f64>,
    /// Gradient change, `g_new - g`, with the same dimension.
    pub gradient_change: Array1<f64>,
}

/// Store one evaluated line trial or an unevaluated proposal. A record need not be selected.
#[derive(Clone, Debug)]
pub struct LineSearchIteration {
    /// Phase-local iteration number, including zero for an initial value or final proposal.
    pub iteration: usize,
    /// Search mechanism or custom callback label that produced this record.
    pub phase: LineSearchPhase,
    /// Finite trial multiplier. Custom traces may include rejected probes outside the selected interval.
    pub step_size: f64,
    /// Finite trial design. A custom callback owns its probe domain.
    pub point: Array1<f64>,
    /// Finite observed scalar, or None when this proposal has not been evaluated.
    pub objective_value: Option<f64>,
    /// Actual finite ordered working interval reported by the search.
    pub working_interval: (f64, f64),
}

/// Describe a selected step and optional evaluated trials of one search attempt.
///
/// Limited-memory BFGS uses Armijo evidence. Custom local searches define their own completion test.
#[derive(Clone, Debug)]
pub struct LineSearchResult {
    /// Selected multiplier, or zero when the search selects no movement.
    pub step_size: f64,
    /// True when the search's completion test passed. This does not certify optimization convergence.
    pub converged: bool,
    /// Reported evaluated-trial count. Enclosing solvers count actual scalar callback calls separately.
    pub n_trials: usize,
    /// Ordered evaluated trials and unevaluated proposals when diagnostics are requested.
    pub iterations: Vec<LineSearchIteration>,
}

/// Explain one attempted projected limited-memory BFGS step.
///
/// Arrays own their data. Later solver steps cannot change retained records.
/// `gradient` belongs to `starting_point`; `point` is the retained design after this attempt.
#[derive(Clone, Debug)]
pub struct LimitedMemoryBfgsIteration {
    /// One-based attempted optimization step number.
    pub iteration: usize,
    /// Design before the search.
    pub starting_point: Array1<f64>,
    /// Retained design after the search.
    pub point: Array1<f64>,
    /// Objective at the retained design.
    pub objective_value: f64,
    /// Finite gradient at the starting design.
    pub gradient: Array1<f64>,
    /// Final projected direction, after any memory restart.
    pub search_direction: Array1<f64>,
    /// Accepted multiplier, or zero on failure.
    pub step_size: f64,
    /// Final search attempt.
    pub line_search: LineSearchResult,
    /// Pairs used by the final direction, in oldest-first order.
    pub memory: Vec<CurvaturePair>,
    /// Scalar identity scale used by the two-loop inverse-Hessian calculation.
    pub initial_inverse_scale: f64,
    /// True when the descent safeguard or failed-search restart cleared the memory.
    pub memory_reset: bool,
    /// Failed memory direction before a projected-gradient restart, when present.
    pub discarded_search_direction: Option<Array1<f64>>,
    /// Failed memory search before a projected-gradient restart, when present.
    pub discarded_line_search: Option<LineSearchResult>,
    /// Accepted displacement dotted with its gradient change, when available.
    pub curvature: Option<f64>,
    /// True when the curvature guard admitted the new pair.
    pub update_applied: bool,
    /// Stored pair count after the attempt and any oldest-pair removal.
    pub next_memory_size: usize,
    /// Projected-gradient infinity norm at the retained design, when calculated.
    pub projected_gradient_norm: Option<f64>,
    /// Cumulative invoked work after this attempt.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe each attempted search and return true to request a stop.
///
/// Observation does not require retained history. A budget stop takes precedence.
/// No `Send` or `Sync` bound is required, so callbacks can hold local mutable state.
pub type ProgressCallback<'a> = dyn FnMut(&LimitedMemoryBfgsIteration) -> bool + 'a;

/// Return the retained design, numerical evidence, and optional diagnostic records.
///
/// `feasible` certifies only the supplied box. This solver has no general constraints.
/// Stationarity is local first-order evidence. It does not certify a global minimum.
#[derive(Clone, Debug)]
pub struct OptimizationResult {
    /// Finite retained design inside the supplied box.
    pub point: Array1<f64>,
    /// Scalar at `point`; absent only when a zero budget prevented initial evaluation.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, absent when no initial evaluation was possible.
    pub initial_objective_value: Option<f64>,
    /// Termination reason, independent of diagnostic retention.
    pub status: OptimizationStatus,
    /// True only for `Converged` with verified box feasibility.
    pub success: bool,
    /// True when all retained coordinates satisfy the inclusive box bounds.
    pub feasible: bool,
    /// Human-readable termination evidence.
    pub message: String,
    /// Attempted searches, including an unsuccessful or budget-interrupted attempt.
    pub n_iterations: usize,
    /// Actual invoked objective work and attempted gradient work.
    pub counts: EvaluationCounts,
    /// Final stationarity measure; absent when no final gradient is available.
    pub projected_gradient_norm: Option<f64>,
    /// Total wall-clock seconds, including callback time.
    pub elapsed_seconds: f64,
    /// Selected records. Empty when `retain_history` is false.
    pub history: Vec<LimitedMemoryBfgsIteration>,
}
