//! Store termination evidence separately from retained diagnostic history.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::line_search::LineSearchPhase;
use designopt_core::{DesignOptError, Result, StencilDerivativeResult};
use ndarray::{Array1, ArrayView1};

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
    /// The next complete operation would exceed the shared objective and constraint row budget.
    MaxEvaluations,
    /// A sampling sweep processed every supplied design without reaching its objective threshold.
    EvaluationsCompleted,
    /// No candidate had a finite objective suitable for the method's selection rule.
    NoFiniteCandidate,
    /// A fresh final observation failed the previously reached objective threshold.
    FinalObjectiveThresholdFailed,
    /// The model explicitly rejected the observation that qualifies the returned design.
    RejectedDesign,
    /// The observation used for final qualification violates a required constraint.
    FinalFeasibilityFailed,
    /// An earlier best feasible observation replaced the solver's final design.
    BestFeasibleSelected,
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
    /// The model-fit budget of a surrogate-based solver denied a model fit
    /// (`BayesianOptions::max_model_fits`). A work budget of the surrogate stopped the run; it is not
    /// a convergence or budget success. It is independent of the evaluation budget (`MaxEvaluations`).
    MaxModelFits,
    /// The acquisition-row budget of a surrogate-based solver denied an acquisition request
    /// (`BayesianOptions::max_acquisition_rows`). A work budget of the surrogate stopped the run; it is
    /// not a convergence or budget success. It is independent of the evaluation budget.
    MaxAcquisitionRows,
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
            Self::EvaluationsCompleted => "evaluations_completed",
            Self::NoFiniteCandidate => "no_finite_candidate",
            Self::FinalObjectiveThresholdFailed => "final_objective_threshold_failed",
            Self::RejectedDesign => "rejected_design",
            Self::FinalFeasibilityFailed => "final_feasibility_failed",
            Self::BestFeasibleSelected => "best_feasible_selected",
            Self::Infeasible => "infeasible",
            Self::Unbounded => "unbounded",
            Self::NoFeasibleStep => "no_feasible_step",
            Self::NoRepresentableProgress => "no_representable_progress",
            Self::Stalled => "stalled",
            Self::Stopped => "stopped",
            Self::NumericalError => "numerical_error",
            Self::MaxModelFits => "max_model_fits",
            Self::MaxAcquisitionRows => "max_acquisition_rows",
        }
    }
}

/// Count invoked callback rows and batches separately from solver derivative work.
///
/// Each native scalar callback evaluates one design. Numerical probes consume callback rows.
/// Numerical sweeps report completed calculations. Analytic attempt counts include failed calls.
/// Optional analytic counts distinguish an absent callback from an available unused callback.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EvaluationCounts {
    /// Number of design rows that reached an objective callback, including failed callbacks.
    pub objective: usize,
    /// Number of actual objective callback invocations, independent of batch size.
    pub objective_batches: usize,
    /// Number of gradient evaluations reported by the method, including completed numerical sweeps.
    pub gradient: usize,
    /// Number of design rows that reached nonlinear constraint callbacks, including failures.
    pub constraints: usize,
    /// Number of nonlinear constraint callback invocations. Separate callbacks count separately.
    pub constraint_batches: usize,
    /// Number of Hessian evaluations reported by the method, including completed numerical sweeps.
    pub hessian: usize,
    /// Number of mathematical subproblems solved or attempted by the method.
    pub subproblems: usize,
    /// Analytic gradient attempts, or `None` when no analytic gradient callback is available.
    pub analytic_gradient: Option<usize>,
    /// Analytic Hessian attempts, or `None` when no analytic Hessian callback is available.
    pub analytic_hessian: Option<usize>,
    /// Analytic constraint Jacobian attempts, or `None` when no such callback is available.
    pub analytic_constraint_jacobian: Option<usize>,
}

impl EvaluationCounts {
    /// Iterate named counters in workflow output order, followed by the total callback rows.
    /// Actual counters and the total are Some, including zero. Unavailable analytic counters remain None.
    /// This allocation-free projection shares field names without choosing a host value representation.
    pub fn named_counts(&self) -> impl Iterator<Item = (&'static str, Option<usize>)> {
        [
            ("objective", Some(self.objective)),
            ("objective_batches", Some(self.objective_batches)),
            ("gradient", Some(self.gradient)),
            ("constraints", Some(self.constraints)),
            ("constraint_batches", Some(self.constraint_batches)),
            ("hessian", Some(self.hessian)),
            ("subproblems", Some(self.subproblems)),
            ("analytic_gradient", self.analytic_gradient),
            ("analytic_hessian", self.analytic_hessian),
            (
                "analytic_constraint_jacobian",
                self.analytic_constraint_jacobian,
            ),
            ("total", Some(self.total())),
        ]
        .into_iter()
    }

    /// Return objective plus nonlinear constraint callback rows, excluding derivative attempt counts.
    /// Saturate only when callers manually construct counts exceeding the counter's integer domain.
    pub fn total(&self) -> usize {
        self.objective.saturating_add(self.constraints)
    }
}

/// Keep qualification evidence from the exact observation accepted by a solver.
///
/// Equal coordinates can have different observations when callbacks hold state or contain noise.
/// Keep this value with the accepted candidate. Do not replace it with the latest callback result.
/// This witness stores the feasibility decision; solver-owned residual fields retain its full data.
#[derive(Clone, Debug)]
pub struct ObservationWitness {
    /// Finite design coordinates of this observation.
    pub point: Array1<f64>,
    /// Observed scalar, including non-finite values when the method permits them.
    pub objective_value: Option<f64>,
    /// Observed domain and constraint feasibility, independent of objective finiteness.
    pub feasible: bool,
    /// Nonnegative physical constraint violation, or `None` when it was not measured.
    pub constraint_violation: Option<f64>,
}

impl ObservationWitness {
    /// Own one observed finite nonempty design, scalar, feasibility verdict, and optional violation.
    ///
    /// The scalar domain belongs to the consuming method. NaN and infinities do not discard
    /// independently verified constraint evidence. Reject NaN or negative violation measures.
    pub fn new(
        point: Array1<f64>,
        objective_value: Option<f64>,
        feasible: bool,
        constraint_violation: Option<f64>,
    ) -> Result<Self> {
        if point.is_empty() || point.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "an observation witness requires nonempty finite design coordinates".into(),
            ));
        }
        if constraint_violation.is_some_and(|value| value.is_nan() || value < 0.0) {
            return Err(DesignOptError::InvalidInput(
                "an observed constraint violation must be nonnegative and not NaN".into(),
            ));
        }
        Ok(Self {
            point,
            objective_value,
            feasible,
            constraint_violation,
        })
    }

    /// Check exact coordinate and scalar agreement before attaching this accepted observation.
    ///
    /// Match NaN scalars only when their bit patterns agree. This check cannot infer observation
    /// identity from equal coordinates; the caller must retain the selected witness itself.
    pub fn matches(&self, point: ArrayView1<'_, f64>, objective_value: Option<f64>) -> bool {
        let same_scalar = match (self.objective_value, objective_value) {
            (Some(left), Some(right)) => {
                left == right
                    || (left.is_nan() && right.is_nan() && left.to_bits() == right.to_bits())
            }
            (None, None) => true,
            _ => false,
        };
        self.point.view() == point && same_scalar
    }
}

/// Reuse coordinate-matched verified observations only when every matching verdict agrees.
///
/// Return `None` for no match or conflicting observations. Then obtain a fresh final observation.
/// Objective finiteness does not affect this constraint-evidence fallback. An accepted witness
/// takes precedence because it identifies the observation that supplied the retained objective.
pub fn observed_feasibility(
    point: ArrayView1<'_, f64>,
    observations: &[ObservationWitness],
) -> Option<bool> {
    let mut verdict = None;
    for observation in observations {
        if observation.point.view() == point {
            if verdict.is_some_and(|previous| previous != observation.feasible) {
                return None;
            }
            verdict = Some(observation.feasible);
        }
    }
    verdict
}

/// Describe whether required final evidence is available without inventing a feasibility verdict.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QualificationEvidence {
    /// A completed observation, or an exact domain check without nonlinear callbacks, gives a verdict.
    Known(bool),
    /// The budget denied initialization or a required final observation.
    BudgetDenied,
}

/// Store final qualification, solver status, and optional feasibility evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResultQualification {
    /// Public termination after qualification and sticky budget-denial checks.
    pub status: OptimizationStatus,
    /// Solver termination, corrected to `Infeasible` when completed physical evidence rejects nominal convergence.
    /// Budget denial preserves the nominal solver termination.
    pub solver_status: OptimizationStatus,
    /// Solver success retained only with available positive feasibility and no budget denial.
    pub success: bool,
    /// Completed verdict, or `None` when a required observation could not be obtained.
    pub feasible: Option<bool>,
}

/// Qualify a solver decision with final evidence and the shared ledger's sticky denial flag.
///
/// A denied required observation gives `MaxEvaluations`, unavailable feasibility, and no success.
/// A swallowed denial also prevents false convergence, while preserving any completed verdict.
/// Completed infeasibility replaces nominal `Converged` or `Optimal` in both status fields with `Infeasible`.
/// Budget denial or unavailable qualification preserves nominal solver status. Other method stop statuses remain.
/// Method-specific model rejection and threshold decisions belong to the solver before this call.
pub fn qualify_result(
    solver_status: OptimizationStatus,
    solver_success: bool,
    evidence: QualificationEvidence,
    budget_exhausted: bool,
) -> ResultQualification {
    let feasible = match evidence {
        QualificationEvidence::Known(value) => Some(value),
        QualificationEvidence::BudgetDenied => None,
    };
    let denied = budget_exhausted || matches!(evidence, QualificationEvidence::BudgetDenied);
    let status = if denied {
        OptimizationStatus::MaxEvaluations
    } else if feasible == Some(false)
        && matches!(
            solver_status,
            OptimizationStatus::Converged | OptimizationStatus::Optimal
        )
    {
        OptimizationStatus::Infeasible
    } else {
        solver_status
    };
    let solver_status = if status == OptimizationStatus::Infeasible {
        OptimizationStatus::Infeasible
    } else {
        solver_status
    };
    ResultQualification {
        status,
        solver_status,
        success: solver_success
            && feasible == Some(true)
            && !denied
            && matches!(
                status,
                OptimizationStatus::Converged
                    | OptimizationStatus::Optimal
                    | OptimizationStatus::ObjectiveThreshold
            ),
        feasible,
    }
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
    /// Finite-difference record of `gradient`, with `retain_derivative_records`.
    ///
    /// None without the switch and for an analytic gradient. The gradient at the start of an
    /// iteration is computed at the end of the previous one, so its record belongs here.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Final projected direction, after any memory restart.
    pub search_direction: Array1<f64>,
    /// Accepted multiplier, or zero on failure.
    pub step_size: f64,
    /// Final search attempt.
    pub line_search: LineSearchResult,
    /// Pairs used by the final direction, in oldest-first order. Empty when `retain_memory` is false.
    pub memory: Vec<CurvaturePair>,
    /// Scalar identity scale used by the two-loop inverse-Hessian calculation.
    pub initial_inverse_scale: f64,
    /// True when the descent safeguard or failed-search restart cleared the memory.
    pub memory_reset: bool,
    /// True when a non-descent quasi-Newton direction was replaced by projected steepest descent.
    /// A failed-search memory restart alone does not set this numerical safeguard flag.
    pub descent_fallback: bool,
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

/// Read-only state of one completed iteration that a custom stop rule receives.
///
/// Behavior: a gradient method or a constrained method builds this state after each completed iteration and passes it
/// to its custom convergence callback, which returns true to request a stop. The state holds both designs and both
/// objectives of the iteration, so a rule can test the displacement, a coordinate, or the objective change.
/// Gradient methods call the rule only after a changed endpoint. A constrained method then still requires its own
/// gates (for example feasibility), and a feasible stop runs the final stationarity check.
///
/// Theory: a small objective change or a small displacement detects stagnation. Neither proves stationarity, so the
/// solvers verify a requested stop with independent first-order evidence.
///
/// For example, a displacement rule is
/// `|state: &ConvergenceState<'_>| (&state.point - &state.starting_point).iter().all(|d| d.abs() <= 1e-6)`.
/// DesignOptPy `ConvergenceState` has the same fields.
#[derive(Clone, Copy, Debug)]
pub struct ConvergenceState<'a> {
    /// One-based completed iteration.
    pub iteration: usize,
    /// Accepted design after the iteration.
    pub point: ArrayView1<'a, f64>,
    /// Accepted design before the iteration; equal to `point` after a zero step. For the augmented Lagrangian and
    /// penalty methods, the design before the inner solve.
    pub starting_point: ArrayView1<'a, f64>,
    /// Original objective at `point`.
    pub objective_value: f64,
    /// Original objective at `starting_point`, the known value of the accepted design before the iteration.
    pub starting_objective_value: f64,
    /// Absolute objective-change tolerance of the method: `objective_tolerance`, or for a constrained method
    /// `ConstrainedCallbacks::convergence_tolerance` when it is supplied.
    pub tolerance: f64,
    /// Physical residuals at `point`; `None` for unconstrained gradient methods.
    pub constraints: Option<&'a crate::constrained::ConstraintResiduals>,
}

/// Return the retained design, numerical evidence, and optional diagnostic records.
///
/// `limited_memory_bfgs` certifies only the supplied box. `limited_memory_bfgs_with_constraints` also
/// checks the residuals of its constraints, and its `objective_value` is the minimized merit.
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
    /// Solver termination, corrected for completed physical infeasibility after nominal convergence.
    /// A denied required observation preserves the nominal solver termination.
    pub solver_status: OptimizationStatus,
    /// True only for `Converged` with verified feasibility: the box for `limited_memory_bfgs`, the box
    /// and the constraint residuals for `limited_memory_bfgs_with_constraints`.
    pub success: bool,
    /// Feasibility, or `None` when the budget prevented the evidence.
    ///
    /// `limited_memory_bfgs` reports box feasibility. `limited_memory_bfgs_with_constraints` reports the
    /// box and the residual tolerances of the returned design.
    pub feasible: Option<bool>,
    /// Human-readable termination evidence.
    pub message: String,
    /// Attempted searches, including an unsuccessful or budget-interrupted attempt.
    pub n_iterations: usize,
    /// Actual invoked objective work and attempted gradient work.
    pub counts: EvaluationCounts,
    /// Final stationarity measure; absent when no final gradient is available.
    pub projected_gradient_norm: Option<f64>,
    /// Largest raw constraint excess (tolerance zero) of the evidence that decided `feasible`, in
    /// residual units, or `None` when `feasible` is `None`.
    ///
    /// `limited_memory_bfgs` returns designs inside the box and checks no constraint, so it reports
    /// `Some(0.0)` whenever `feasible` is `Some(true)`. `limited_memory_bfgs_with_constraints` reports
    /// the violation of the residuals that decided feasibility. DesignOptPy has the same field.
    pub constraint_violation: Option<f64>,
    /// Total wall-clock seconds, including callback time.
    pub elapsed_seconds: f64,
    /// Selected records. Empty when `retain_history` is false.
    pub history: Vec<LimitedMemoryBfgsIteration>,
}
