//! Shared result types: statuses, counts, observation witnesses, and the L-BFGS result.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::line_search::{LineSearchPhase, WolfeAcceptance, WolfeOptions};
use designopt_core::{DesignOptError, Result, StencilDerivativeResult};
use ndarray::{Array1, ArrayView1};

/// Keep the first, stride-aligned and latest iterations, subject to the newest-record cap.
///
/// A record between strides stays only until its successor arrives. A deque drops
/// that temporary record or the oldest record in constant time.
pub(crate) fn retain_record<T>(
    history: &mut std::collections::VecDeque<T>,
    record: T,
    stride: usize,
    limit: Option<usize>,
    iteration: impl FnOnce(&T) -> usize,
) {
    if let Some(last) = history.back() {
        let index = iteration(last);
        if index != 1 && !index.is_multiple_of(stride) {
            history.pop_back();
        }
    }
    history.push_back(record);
    if limit.is_some_and(|cap| history.len() > cap) {
        history.pop_front();
    }
}

/// Reason a point solver stopped.
///
/// Each variant states the meaning of its status for every solver that returns it. A solver
/// documents only its own convergence test. [`as_str`](Self::as_str) gives the stable name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizationStatus {
    /// The method's convergence test passed. Read the result message for its numerical evidence.
    Converged,
    /// The method verified an optimality certificate under its assumptions.
    /// A global gap certificate requires a feasible design and a valid lower bound
    /// within tolerance of its objective.
    Optimal,
    /// A feasible observed objective reached the requested finite threshold.
    ObjectiveThreshold,
    /// The attempted-step limit was reached without a stationarity certificate.
    MaxIterations,
    /// The next complete operation would exceed the shared objective and constraint row budget.
    MaxEvaluations,
    /// A sampling sweep or fixed schedule finished before a budget limit or objective threshold
    /// stopped the run. Both `success` and `budget_exhausted` are false.
    EvaluationsCompleted,
    /// No candidate had a finite objective suitable for the method's selection rule.
    NoFiniteCandidate,
    /// A fresh final observation failed the objective threshold that the search had reached.
    FinalObjectiveThresholdFailed,
    /// The model explicitly rejected the observation that qualifies the returned design.
    RejectedDesign,
    /// The observation used for final qualification violates a required constraint.
    FinalFeasibilityFailed,
    /// An earlier best feasible observation replaced the solver's final design.
    BestFeasibleSelected,
    /// No feasible solution was obtained, or the method certified infeasibility.
    Infeasible,
    /// A verified improving ray proves dual infeasibility. No feasible origin was verified.
    /// The primal program may itself be infeasible. This status never indicates success.
    DualInfeasible,
    /// The method verified a feasible point and a ray along which the cost decreases without bound.
    Unbounded,
    /// No usable feasible step remained before the stationarity test passed, for example after a
    /// rejected line search, at the radius or damping limit, or for an infeasible subproblem. SLP
    /// and MMA also report it when the subproblem returned a zero step while the stopping rule
    /// failed. In Bayesian optimization, the acquisition returned no unevaluated design.
    NoFeasibleStep,
    /// The selected nonstationary step cannot change the stored coordinates.
    NoRepresentableProgress,
    /// A progress stop rule fired while the stationarity check still failed.
    Stalled,
    /// The residual exceeds the root tolerance. A fresh Jacobian confirms stationarity of
    /// half the squared residual norm within the bounds. This is not a successful root solve.
    ResidualStationary,
    /// The number of candidate minima stayed constant across refinements.
    /// Their locations can change. This heuristic sets both `success` and `budget_exhausted` to false.
    PoolSizeStable,
    /// The progress callback requested termination.
    Stopped,
    /// Internal arithmetic could not produce finite stationarity or descent evidence.
    NumericalError,
    /// The model-fit budget of a surrogate-based solver denied a model fit
    /// ([`BayesianOptions::max_model_fits`](crate::bayesian::BayesianOptions::max_model_fits)).
    /// This budget is independent of the evaluation budget ([`MaxEvaluations`](Self::MaxEvaluations)).
    /// The stop is not a success.
    MaxModelFits,
    /// The acquisition-row budget of a surrogate-based solver denied an acquisition request
    /// ([`BayesianOptions::max_acquisition_rows`](crate::bayesian::BayesianOptions::max_acquisition_rows)).
    /// This budget is independent of the evaluation budget. The stop is not a success.
    MaxAcquisitionRows,
}

impl OptimizationStatus {
    /// Return the stable lowercase name of the status, for example `"max_evaluations"`.
    ///
    /// External interfaces use this name.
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
            Self::DualInfeasible => "dual_infeasible",
            Self::Unbounded => "unbounded",
            Self::NoFeasibleStep => "no_feasible_step",
            Self::NoRepresentableProgress => "no_representable_progress",
            Self::Stalled => "stalled",
            Self::ResidualStationary => "residual_stationary",
            Self::PoolSizeStable => "pool_size_stable",
            Self::Stopped => "stopped",
            Self::NumericalError => "numerical_error",
            Self::MaxModelFits => "max_model_fits",
            Self::MaxAcquisitionRows => "max_acquisition_rows",
        }
    }
}

impl serde::Serialize for OptimizationStatus {
    /// Keep the same diagnostic name in native and external records.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Work counters of one solver call.
///
/// A row is one design sent to a callback; a batch is one callback invocation. Finite-difference
/// probes count as objective or constraint rows. Derivative counters count completed numerical
/// sweeps or analytic attempts, including failed analytic calls. An analytic counter is `None`
/// when no such callback exists, and `Some(0)` when the callback exists but was not used.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EvaluationCounts {
    /// Design rows that reached an objective callback, including rows of failed calls.
    pub objective: usize,
    /// Objective callback invocations.
    pub objective_batches: usize,
    /// Completed gradients, including numerical sweeps and the gradients of rejected trials.
    /// Matrix-free trust-region and truncated Newton solves count each gradient callback
    /// on entry, including calls that later fail.
    /// Stochastic solvers count sample rows sent to the gradient callback.
    pub gradient: usize,
    /// Design rows that reached a nonlinear constraint callback, including rows of failed calls.
    pub constraints: usize,
    /// Nonlinear constraint callback invocations. Each separate callback counts separately.
    pub constraint_batches: usize,
    /// Hessian evaluations, including completed numerical sweeps.
    pub hessian: usize,
    /// Completed matrix-free Hessian products with nonzero vectors. Gradient probes count separately.
    pub hessian_vector_products: usize,
    /// Mathematical subproblems solved or attempted.
    pub subproblems: usize,
    /// Analytic callback entries, including calls interrupted by a budget denial. None without a callback.
    pub analytic_gradient: Option<usize>,
    /// Analytic Hessian attempts, or `None` when no analytic Hessian callback is available.
    pub analytic_hessian: Option<usize>,
    /// Analytic constraint Jacobian attempts, or `None` when no such callback is available.
    pub analytic_constraint_jacobian: Option<usize>,
}

impl EvaluationCounts {
    /// Iterate `(field name, value)` pairs in field order, then `("total", total())`.
    ///
    /// The non-analytic counters and the total are always `Some`, also when zero. An analytic
    /// counter is `None` when it is unavailable.
    pub fn named_counts(&self) -> impl Iterator<Item = (&'static str, Option<usize>)> {
        [
            ("objective", Some(self.objective)),
            ("objective_batches", Some(self.objective_batches)),
            ("gradient", Some(self.gradient)),
            ("constraints", Some(self.constraints)),
            ("constraint_batches", Some(self.constraint_batches)),
            ("hessian", Some(self.hessian)),
            (
                "hessian_vector_products",
                Some(self.hessian_vector_products),
            ),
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

    /// Return the objective rows plus the nonlinear constraint rows, saturating at `usize::MAX`.
    ///
    /// Derivative and analytic attempt counters are not included.
    pub fn total(&self) -> usize {
        self.objective.saturating_add(self.constraints)
    }
}

impl serde::Serialize for EvaluationCounts {
    /// Include the computed total and preserve unavailable analytic counters.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_map(self.named_counts())
    }
}

/// Feasibility evidence of the exact observation that a solver accepted.
///
/// A callback with state or noise can give different observations at equal coordinates. Keep
/// the witness with the accepted candidate. Do not replace it with a later callback result.
/// The witness stores the feasibility decision only; the solver result keeps the residuals.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ObservationWitness {
    /// Finite design coordinates of this observation.
    pub point: Array1<f64>,
    /// Observed scalar. It can be non-finite when the method permits that.
    pub objective_value: Option<f64>,
    /// Observed domain and constraint feasibility, independent of objective finiteness.
    pub feasible: bool,
    /// Nonnegative physical constraint violation, or `None` when it was not measured.
    pub constraint_violation: Option<f64>,
}

impl ObservationWitness {
    /// Create a witness from one observation.
    ///
    /// The scalar is not checked: a NaN or infinite scalar keeps its constraint evidence.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when `point` is empty or not finite, or when
    /// `constraint_violation` is NaN or negative.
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

    /// Return true when `point` and `objective_value` equal this observation exactly.
    ///
    /// Two NaN scalars match only when their bit patterns agree. A match does not prove that both
    /// values come from the same observation; keep the selected witness itself.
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

/// Return the feasibility verdict of the observations at `point`, when they all agree.
///
/// Returns `None` when no observation has these exact coordinates, or when matching observations
/// disagree. The caller then needs a fresh final observation. Objective values are ignored.
/// Prefer an accepted [`ObservationWitness`] when one exists: it identifies the observation that
/// supplied the retained objective.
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

/// Final feasibility evidence passed to [`qualify_result`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QualificationEvidence {
    /// A completed observation, or an exact domain check when there are no nonlinear callbacks,
    /// gives this verdict.
    Known(bool),
    /// The evaluation budget denied the initial evaluation or a required final observation.
    BudgetDenied,
}

/// Public status, solver status, success, and feasibility returned by [`qualify_result`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResultQualification {
    /// Status after the qualification rules of [`qualify_result`].
    pub status: OptimizationStatus,
    /// Status of the solver itself. It changes only from `Converged` or `Optimal` to `Infeasible`.
    pub solver_status: OptimizationStatus,
    /// Success after the qualification rules of [`qualify_result`].
    pub success: bool,
    /// Feasibility verdict, or `None` when a required observation could not be obtained.
    pub feasible: Option<bool>,
}

/// Combine a solver decision with the final feasibility evidence and the budget state.
///
/// `budget_exhausted` is true when the evaluation budget denied any request during the run, also
/// one that the solver recovered from. The rules, in order:
///
/// 1. A budget denial (`budget_exhausted` or [`QualificationEvidence::BudgetDenied`]) gives
///    `status` [`MaxEvaluations`](OptimizationStatus::MaxEvaluations). `solver_status` is
///    unchanged, and a [`Known`](QualificationEvidence::Known) verdict is kept.
/// 2. Otherwise, an infeasible verdict changes `Converged` or `Optimal` to `Infeasible` in both
///    status fields.
/// 3. Otherwise, both fields keep `solver_status`.
///
/// `success` is true only when `solver_success` is true, the design is feasible, no budget denial
/// occurred, and `status` is `Converged`, `Optimal`, or `ObjectiveThreshold`. The solver makes
/// its method-specific decisions (model rejection, objective threshold) before this call.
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

/// One curvature pair of limited-memory BFGS, in design coordinates.
///
/// A pair with positive curvature (`step · gradient_change > 0`) keeps the inverse-Hessian
/// approximation positive definite.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CurvaturePair {
    /// Accepted displacement, `x_new - x`, with one entry per design variable.
    pub step: Array1<f64>,
    /// Gradient change, `g_new - g`, with the same dimension.
    pub gradient_change: Array1<f64>,
}

/// One evaluated line-search trial, or one proposal that was not evaluated.
///
/// A record is not necessarily the selected step.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LineSearchIteration {
    /// Iteration number within the phase. Zero marks an initial value or a final proposal.
    pub iteration: usize,
    /// Search mechanism or custom callback label that produced this record.
    pub phase: LineSearchPhase,
    /// Finite trial multiplier. A custom search can record rejected probes outside its interval.
    pub step_size: f64,
    /// Finite trial design. A custom callback owns its probe domain.
    pub point: Array1<f64>,
    /// Observed scalar (possibly an infinite barrier), or `None` when this proposal was not evaluated.
    pub objective_value: Option<f64>,
    /// Slope along the search direction. None when the trial has no measured slope.
    pub directional_derivative: Option<f64>,
    /// Working interval `(low, high)` of the search, with `low <= high`.
    pub working_interval: (f64, f64),
}

/// Selected step and optional trial records of one line-search attempt.
///
/// Limited-memory BFGS uses Armijo by default. A custom
/// search defines its own completion test.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct LineSearchResult {
    /// Selected multiplier, or zero when the search selects no movement.
    pub step_size: f64,
    /// True when the completion test of the search passed. This is not optimization convergence.
    pub converged: bool,
    /// Evaluated trials reported by the search. [`EvaluationCounts`] counts callback rows separately.
    pub n_trials: usize,
    /// Trial records in order. Empty unless the caller retains diagnostics.
    pub iterations: Vec<LineSearchIteration>,
    /// Counted gradient requests during a Wolfe search, otherwise None.
    pub n_gradient_evaluations: Option<usize>,
    /// Controls for reproducing the Wolfe tests, otherwise None.
    pub wolfe_options: Option<WolfeOptions>,
    /// The accepting test of a Wolfe search, otherwise None.
    pub acceptance_condition: Option<WolfeAcceptance>,
    /// Accepted trial, independent of trace retention. None when unavailable or rejected.
    pub accepted_trial: Option<LineSearchIteration>,
    /// Last trial after a rejection. None on acceptance or without a trial.
    pub last_rejected_trial: Option<LineSearchIteration>,
}

/// Diagnostic record of one attempted projected limited-memory BFGS step.
///
/// The arrays are owned copies, so later steps do not change a retained record.
#[derive(Clone, Debug, serde::Serialize)]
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
    /// Finite-difference record of `gradient`. `None` unless
    /// [`retain_derivative_records`](crate::LimitedMemoryBfgsOptions::retain_derivative_records)
    /// is true, and always `None` for an analytic gradient.
    ///
    /// The solver computes this gradient at the end of the previous iteration; the record is
    /// kept here, with the iteration that uses it.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Final projected direction, after any memory restart.
    pub search_direction: Array1<f64>,
    /// Accepted multiplier, or zero on failure.
    pub step_size: f64,
    /// Final search attempt.
    pub line_search: LineSearchResult,
    /// Pairs used by the final direction, oldest first. Empty when
    /// [`retain_memory`](crate::LimitedMemoryBfgsOptions::retain_memory) is false.
    pub memory: Vec<CurvaturePair>,
    /// Scalar identity scale used by the two-loop inverse-Hessian calculation.
    pub initial_inverse_scale: f64,
    /// True when the descent safeguard or failed-search restart cleared the memory.
    pub memory_reset: bool,
    /// True when projected steepest descent replaced a quasi-Newton direction that was not a
    /// descent direction. A memory restart after a failed search does not set this flag.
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
    /// Cumulative work after this attempt.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Progress callback of limited-memory BFGS: it receives each attempted step and returns true to
/// request a stop.
///
/// The callback also runs when the history is not retained. A budget stop takes precedence over
/// a requested stop. The callback needs no `Send` or `Sync` bound, so it can hold local mutable
/// state.
pub type ProgressCallback<'a> = dyn FnMut(&LimitedMemoryBfgsIteration) -> bool + 'a;

/// State of one completed iteration, passed to a custom convergence rule.
///
/// A gradient method or a constrained method passes this state to its custom convergence
/// callback after each completed iteration. The callback returns true to request a stop. The
/// state holds both designs and both objectives of the iteration, so a rule can test the
/// displacement, a coordinate, or the objective change. Gradient methods call the rule only when
/// the design changed. A constrained method applies its own conditions (for example feasibility)
/// before it stops.
///
/// A small objective change or a small displacement detects stagnation, but neither proves
/// stationarity. The solvers therefore check a requested stop with independent first-order
/// evidence.
///
/// For example, a displacement rule is
/// `|state: &ConvergenceState<'_>| (&state.point - &state.starting_point).iter().all(|d| d.abs() <= 1e-6)`.
#[derive(Clone, Copy, Debug)]
pub struct ConvergenceState<'a> {
    /// One-based completed iteration.
    pub iteration: usize,
    /// Accepted design after the iteration.
    pub point: ArrayView1<'a, f64>,
    /// Accepted design before the iteration; equal to `point` after a zero step. For the augmented
    /// Lagrangian and penalty methods, the design before the inner solve.
    pub starting_point: ArrayView1<'a, f64>,
    /// Original objective at `point`.
    pub objective_value: f64,
    /// Original objective at `starting_point`.
    pub starting_objective_value: f64,
    /// Absolute objective-change tolerance of the method: its `objective_tolerance`, or for a
    /// constrained method
    /// [`ConstrainedCallbacks::convergence_tolerance`](crate::constrained::ConstrainedCallbacks::convergence_tolerance)
    /// when it is supplied.
    pub tolerance: f64,
    /// Physical feasibility residuals at `point`; `None` for unconstrained gradient methods.
    pub constraints: Option<&'a crate::constrained::ConstraintResiduals>,
}

/// Result of [`limited_memory_bfgs`](crate::limited_memory_bfgs) and
/// [`limited_memory_bfgs_with_constraints`](crate::limited_memory_bfgs_with_constraints).
///
/// The first solver checks only the supplied box. The second also checks the residuals of its
/// constraints, and its `objective_value` is the minimized merit. Stationarity is local
/// first-order evidence; it does not certify a global minimum.
#[derive(Clone, Debug, serde::Serialize)]
pub struct OptimizationResult {
    /// Finite retained design inside the supplied box.
    pub point: Array1<f64>,
    /// Scalar at `point`; absent only when a zero budget prevented initial evaluation.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, absent when no initial evaluation was possible.
    pub initial_objective_value: Option<f64>,
    /// Termination reason. Diagnostic retention does not change it.
    pub status: OptimizationStatus,
    /// Status of the solver itself, with the infeasibility correction of
    /// [`ResultQualification::solver_status`].
    pub solver_status: OptimizationStatus,
    /// True only for `Converged` with verified feasibility: the box for `limited_memory_bfgs`, the box
    /// and the constraint residuals for `limited_memory_bfgs_with_constraints`.
    pub success: bool,
    /// Feasibility, or `None` when the budget prevented the evidence.
    ///
    /// `limited_memory_bfgs` reports box feasibility. `limited_memory_bfgs_with_constraints` reports the
    /// box and the residual tolerances of the returned design.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess (tolerance zero) of the evidence that decided `feasible`, in
    /// residual units, or `None` when `feasible` is `None`.
    ///
    /// `limited_memory_bfgs` returns designs inside the box and checks no constraint, so it reports
    /// `Some(0.0)` whenever `feasible` is `Some(true)`. `limited_memory_bfgs_with_constraints` reports
    /// the violation of the residuals that decided feasibility.
    pub constraint_violation: Option<f64>,
    /// Human-readable termination evidence.
    pub message: String,
    /// Attempted searches, including an unsuccessful or budget-interrupted attempt.
    pub n_iterations: usize,
    /// Objective work and attempted gradient work.
    pub counts: EvaluationCounts,
    /// Final stationarity measure; absent when no final gradient is available.
    pub projected_gradient_norm: Option<f64>,
    /// Total wall-clock seconds, including callback time.
    pub elapsed_seconds: f64,
    /// Selected records. Empty when
    /// [`retain_history`](crate::LimitedMemoryBfgsOptions::retain_history) is false.
    pub history: Vec<LimitedMemoryBfgsIteration>,
}
