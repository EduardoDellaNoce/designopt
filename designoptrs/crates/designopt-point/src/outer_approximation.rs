//! Outer approximation for convex mixed-integer nonlinear programs.
//!
//! Fixing the integers leaves a continuous nonlinear program. A feasible
//! design gives an upper bound. If a violation remains, a second solve
//! minimizes squared excesses at the same integers. Neither a positive
//! violation nor local convergence proves anything about other assignments.
//!
//! The tangent of a differentiable convex function underestimates that
//! function. For a tangent point `a`, the linear master requires
//! `f(a) + grad f(a) @ (x - a) <= t` for each objective tangent. It minimizes
//! the extra variable `t` with the original bounds and integer restrictions.
//! Inequality tangents must meet each row's tolerance. Affine equalities
//! contribute both signs. The cuts therefore keep every feasible design
//! with `t = f(x)`. A checked lower bound of this master also bounds the
//! original minimum.
//!
//! Each master proposes another design. Cuts at both this design and its
//! continuous endpoint can improve the model when the integers repeat.
//! The search rounds cut offsets outward from exact rational arithmetic
//! on the supplied binary values. It requires deterministic callbacks.
//! Numerical derivatives or nonconvex functions can invalidate tangents.
//! Their master estimates can guide the search but cannot prove a gap.
//! The master can be unbounded even for a bounded original minimum.
//! See Duran and Grossmann (1986) and Fletcher and Leyffer (1994).
//!
//! # Examples
//!
//! ```
//! use designopt_point::{OptimizationStatus, PointBounds};
//! use designopt_point::constrained::ConstrainedCallbacks;
//! use designopt_point::outer_approximation::{OuterApproximationOptions, outer_approximation_with_callbacks};
//! use designopt_point::workflow::PointProblem;
//! use ndarray::{ArrayView1, array};
//!
//! let mut f = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.25).powi(2));
//! let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 1.25)]);
//! let bounds = PointBounds::new(array![0.0], array![3.0])?;
//! let mut problem = PointProblem::new(&mut f, bounds, array![0.0].view());
//! problem.integer_variables = vec![0];
//! let options = OuterApproximationOptions { assume_convex: true, ..Default::default() };
//! let mut callbacks = ConstrainedCallbacks { gradient: Some(&mut gradient), ..Default::default() };
//! let result = outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
//! assert_eq!(result.status, OptimizationStatus::Optimal);
//! assert_eq!(result.point, array![1.0]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod master;

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView2, Axis, Slice};
use serde::Serialize;

use crate::branch_and_bound::{BranchAndBoundOptions, BranchAndBoundResult, branch_and_bound};
use crate::constrained::{
    ConstrainedCallbacks, ConstraintResiduals, ConstraintTolerances, StationarityEvidence,
};
use crate::nonlinear_branch_and_bound::{
    add_local_counts, check_stationarity, checked_gaps, checked_linear_witness, continuous_problem,
    evaluate_constraints, evaluate_objective, fixed_bounds, integer_start, linear_feasible,
    linearize, solve_relaxation, tolerances, tree_counts, validate_search_callbacks,
    validate_search_options,
};
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver, SolveResult, SolverDetails};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, LocalRunRecord, ObservationWitness,
    OptimizationStatus, PointBounds, QualificationEvidence, RowBatchObjective, qualify_result,
};
use master::Cuts;

/// Controls for [`outer_approximation()`] and [`outer_approximation_with_callbacks`].
#[derive(Clone, Debug)]
pub struct OuterApproximationOptions {
    /// Assert convexity of the scalar cost and inequalities, and affine equalities.
    /// A false assertion can invalidate the result. Default false.
    pub assume_convex: bool,
    /// Continuous solver and options for fixed assignments and feasibility searches.
    /// Use sequential quadratic programming (SQP, the default) or interior point.
    /// Set the row cap on the outer options.
    pub local_solver: Box<PointSolver>,
    /// Controls for each linear master. None uses the branch-and-bound defaults.
    pub master_options: Option<BranchAndBoundOptions>,
    /// Finite nonnegative absolute gap limit. Default 1e-5.
    /// Tradeoff: a larger limit can save iterations but increase objective error.
    pub absolute_gap: f64,
    /// Finite nonnegative relative gap limit. Default 1e-6.
    /// Either gap limit can close the search.
    pub relative_gap: f64,
    /// Maximum master solves. Zero allows only the initial observation. Default 1000.
    pub max_iterations: usize,
    /// Maximum combined objective and constraint callback rows. Default 100000.
    pub max_evaluations: usize,
    /// Keep iteration records independently of the progress callback. Default true.
    pub retain_history: bool,
    /// Positive record spacing. The first and newest records also stay. Default 1.
    pub history_stride: usize,
    /// Maximum retained iterations. Some(0) keeps none. Default None keeps all selected.
    /// Local solves keep separate histories.
    pub history_limit: Option<usize>,
}

impl Default for OuterApproximationOptions {
    fn default() -> Self {
        Self {
            assume_convex: false,
            local_solver: Box::new(PointSolver::Sqp(Default::default())),
            master_options: None,
            absolute_gap: 1e-5,
            relative_gap: 1e-6,
            max_iterations: 1000,
            max_evaluations: 100_000,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl OuterApproximationOptions {
    /// Check all controls before calling the model.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or an unsupported local solver.
    pub fn validate(&self) -> Result<()> {
        validate_search_options(
            &self.local_solver,
            self.absolute_gap,
            self.relative_gap,
            self.history_stride,
        )?;
        if let Some(master) = &self.master_options {
            master.validate()?;
        }
        Ok(())
    }
}

/// One completed master and the incumbent, or the start before feasibility.
#[derive(Clone, Debug, Serialize)]
pub struct OuterApproximationIteration {
    /// One-based number of the master solve.
    pub iteration: usize,
    /// Best feasible design or the start.
    pub point: Array1<f64>,
    /// Cost of this design.
    pub objective_value: f64,
    /// Original residuals at this design.
    pub constraints: ConstraintResiduals,
    /// Linear master result. Its last coordinate represents cost.
    /// Its status and bounds apply to the master alone.
    pub master: BranchAndBoundResult,
    /// True if the continuous solve left a violation and required a feasibility search.
    pub feasibility_search: bool,
    /// Strongest checked nonlinear lower bound, or None without a certificate.
    pub lower_bound: Option<f64>,
    /// Cumulative work, including continuous solves.
    pub counts: EvaluationCounts,
    /// Wall time through this master solve in seconds.
    pub elapsed_seconds: f64,
}

/// Return true to stop after the completed master and before the gap test.
pub type OuterApproximationProgressCallback<'a> =
    dyn FnMut(&OuterApproximationIteration) -> bool + 'a;

/// Best feasible design and its evidence, or the start before feasibility.
///
/// `Optimal` requires a checked global gap within tolerance. `Infeasible`
/// requires an empty master with valid cuts. With unchecked cuts, `Converged`
/// requires an optimal master proposing the incumbent integers, a small
/// estimated gap and a passed stationarity check with those integers fixed.
/// This is a local test only. `Stalled` means the master gave no new design.
#[derive(Clone, Debug)]
pub struct OuterApproximationResult {
    /// Incumbent or initial design.
    pub point: Array1<f64>,
    /// Observed scalar. None after a denied initial objective or unrepresentable
    /// exact linear violation.
    pub objective_value: Option<f64>,
    /// Accepted residuals. None without a complete observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Status of the returned design.
    pub status: OptimizationStatus,
    /// Status before final qualification.
    pub solver_status: OptimizationStatus,
    /// True for a qualified optimal or locally converged result.
    pub success: bool,
    /// Original feasibility. None without a complete observation.
    pub feasible: Option<bool>,
    /// Largest raw excess, or None without a feasibility verdict.
    pub constraint_violation: Option<f64>,
    /// Human-readable reason for stopping.
    pub message: String,
    /// Number of completed masters before history thinning.
    pub n_iterations: usize,
    /// Work of the search. Subproblems count continuous solves and master solves.
    pub counts: EvaluationCounts,
    /// Projected initial design.
    pub initial_point: Array1<f64>,
    /// Observed starting cost. None when the budget denied it.
    pub initial_objective_value: Option<f64>,
    /// Retained iterations in solve order.
    pub history: Vec<OuterApproximationIteration>,
    /// Fixed assignments and feasibility searches in solve order.
    /// If a probe overflows, the failed run keeps the start and its observed
    /// merit. Zero iterations then means the iteration count is unavailable.
    pub local_runs: Vec<LocalRunRecord>,
    /// Zero-based indices of feasibility searches in `local_runs`. These runs
    /// minimize squared excesses. If the starting sum could overflow, each
    /// excess is divided by the largest starting excess throughout that run.
    pub feasibility_runs: Vec<usize>,
    /// Strongest checked master lower bound from valid cuts. None if unavailable.
    pub lower_bound: Option<f64>,
    /// Incumbent cost minus the checked lower bound, rounded up. None if unavailable.
    pub absolute_gap: Option<f64>,
    /// Gap divided by the larger of one and the absolute incumbent cost,
    /// rounded up. None if unavailable.
    pub relative_gap: Option<f64>,
    /// Estimated absolute gap with unchecked cuts. None without ordered finite estimates.
    pub heuristic_gap: Option<f64>,
    /// Independent fixed-integer check, when performed.
    pub stationarity_evidence: Option<StationarityEvidence>,
    /// Total wall time in seconds.
    pub elapsed_seconds: f64,
}

/// Compare only integral observations with their own original residuals.
struct Incumbent {
    witness: ObservationWitness,
    residuals: ConstraintResiduals,
}

impl Incumbent {
    fn upper(&self) -> f64 {
        self.witness
            .objective_value
            .filter(|v| self.witness.feasible && v.is_finite())
            .unwrap_or(f64::INFINITY)
    }

    fn consider(
        &mut self,
        problem: &PointProblem<'_, '_>,
        point: &Array1<f64>,
        cost: f64,
        residuals: &ConstraintResiduals,
        limits: &ConstraintTolerances,
    ) -> Result<bool> {
        let linear = problem.constraints.as_ref().and_then(|c| c.linear_rows());
        let feasible = problem.bounds.contains(point.view())
            && problem
                .integer_variables
                .iter()
                .all(|&j| point[j].fract() == 0.0)
            && residuals.feasible(limits)?
            && linear_feasible(linear, point.view(), limits);
        if feasible && cost.is_finite() && cost < self.upper() {
            self.witness = ObservationWitness::new(
                point.clone(),
                Some(cost),
                true,
                Some(residuals.violation()),
            )?;
            self.residuals = residuals.clone();
        }
        Ok(feasible)
    }
}

/// A zero excess means the row lies in its own accepted interval.
fn excesses<'a>(
    rows: &'a ConstraintResiduals,
    limits: &'a ConstraintTolerances,
) -> impl Iterator<Item = f64> + 'a {
    rows.inequality
        .iter()
        .zip(&limits.inequality)
        .map(|(r, t)| (r - t).max(0.0))
        .chain(
            rows.equality
                .iter()
                .zip(&limits.equality)
                .map(|(r, t)| (r.abs() - t).max(0.0)),
        )
}

const RECOVERY_OVERFLOW: &str = "The scaled squared violation exceeds the finite range.";

/// Return the recovery record and whether a probe overflowed before solver exit.
/// Each transformed objective row calls the original constraint source once.
/// A private ledger limits the local solver to the remaining real model rows.
/// The model ledger counts these calls as constraint rows only.
fn feasibility_search(
    problem: &mut PointProblem<'_, '_>,
    bounds: PointBounds,
    start: &Array1<f64>,
    residuals: &ConstraintResiduals,
    solver: &PointSolver,
    ledger: &EvaluationLedger,
) -> Result<Option<(LocalRunRecord, bool)>> {
    let Some(source) = problem.constraints.as_deref_mut() else {
        return Ok(None);
    };
    let limits = source.tolerances.clone();
    let count = residuals.inequality.len() + residuals.equality.len();
    let largest = excesses(residuals, &limits).fold(0.0, f64::max);
    if !largest.is_finite() {
        return Ok(None);
    }
    let scale = if count > 0 && largest >= (f64::MAX / count as f64).sqrt() {
        largest
    } else {
        1.0
    };
    let mut solver = solver.clone();
    if let PointSolver::Sqp(options) = &mut solver {
        options.initial_inequality_multipliers = None;
        options.initial_equality_multipliers = None;
    }
    let local_ledger = EvaluationLedger::new(EvaluationBudget {
        total: ledger.remaining(),
    });
    let started = Instant::now();
    let mut initial = None;
    let mut overflow = false;
    let solved = {
        let mut violation = RowBatchObjective::new(|points: ArrayView2<'_, f64>| {
            let mut reservation = ledger.reserve(0, points.nrows()).map_err(|_| {
                DesignOptError::Numerical("The recovery row budget was exhausted.".into())
            })?;
            let observed = source.evaluate_channel(points, &mut reservation)?;
            let values = Array1::from_iter(observed.iter().map(|row| {
                excesses(row, &limits)
                    .map(|r| (r / scale).powi(2))
                    .sum::<f64>()
            }));
            if values.iter().any(|v| !v.is_finite()) {
                overflow = true;
                return Err(DesignOptError::Numerical(RECOVERY_OVERFLOW.into()));
            }
            if initial.is_none() && points.nrows() == 1 && points.row(0) == start.view() {
                initial = Some(values[0]);
            }
            Ok(values)
        });
        let mut recovery = PointProblem::new(&mut violation, bounds, start.view());
        solve_relaxation(
            &mut recovery,
            &solver,
            &mut ConstrainedCallbacks::default(),
            &local_ledger,
        )
    };
    if !overflow {
        return solved.map(|run| Some((run, false)));
    }
    // The local solver exited inside the callback, before it could return a result.
    let counts = local_ledger.counts();
    let mut result = SolveResult::new(start.clone(), SolverDetails::Custom);
    result.status = OptimizationStatus::NumericalError;
    result.solver_status = result.status;
    result.message = RECOVERY_OVERFLOW.into();
    result.initial_objective_value = initial;
    result.objective_value = initial;
    result.counts = counts;
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    let run = LocalRunRecord {
        start: start.clone(),
        result,
        counts,
    };
    Ok(Some((run, true)))
}

/// Alternate fixed-integer continuous solves with linear masters using numerical derivatives.
///
/// The first argument supplies one start and at least one integer variable.
/// The optional progress callback receives each completed master. The returned
/// result can give a local stationarity check. Global certificates require
/// [`outer_approximation_with_callbacks`] with exact first derivatives.
///
/// # Errors
///
/// Returns `InvalidInput` for an invalid problem or options. Model errors propagate.
pub fn outer_approximation(
    problem: &mut PointProblem<'_, '_>,
    options: &OuterApproximationOptions,
    progress: Option<&mut OuterApproximationProgressCallback<'_>>,
) -> Result<OuterApproximationResult> {
    outer_approximation_with_callbacks(
        problem,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Minimize a scalar objective with integer and continuous variables.
///
/// Supply one finite start and integer bounds in `[-2^53, 2^53]`.
/// The model must accept fractional inputs for numerical differentiation.
/// The callbacks can supply an exact gradient and exact constraint Jacobians
/// in all coordinates. Explicit linear rows supply their own derivatives.
/// A global certificate requires these derivatives and `assume_convex = true`.
/// The progress callback sees every completed master even without history.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, incompatible dimensions or
/// unsupported callbacks. Errors of model and derivative callbacks propagate.
pub fn outer_approximation_with_callbacks(
    problem: &mut PointProblem<'_, '_>,
    options: &OuterApproximationOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut OuterApproximationProgressCallback<'_>>,
) -> Result<OuterApproximationResult> {
    let started = Instant::now();
    options.validate()?;
    validate_search_callbacks(callbacks)?;
    let (_, initial_point) = integer_start(problem)?;
    let integers = problem.integer_variables.clone();
    let bounds = problem.bounds.clone();
    let linear = problem
        .constraints
        .as_ref()
        .and_then(|c| c.linear_rows())
        .cloned();
    let certified = options.assume_convex
        && callbacks.gradient.is_some()
        && (problem.constraints.is_none() || linear.is_some() || callbacks.jacobian.is_some());
    let limit = problem
        .evaluation_budget
        .total
        .unwrap_or(usize::MAX)
        .min(options.max_evaluations);
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let mut work = EvaluationCounts {
        analytic_gradient: callbacks.gradient.is_some().then_some(0),
        analytic_constraint_jacobian: (callbacks.jacobian.is_some() || linear.is_some())
            .then_some(0),
        ..Default::default()
    };
    let mut history = VecDeque::new();
    let mut local_runs = Vec::new();
    let mut feasibility_runs = Vec::new();
    let mut n_iterations = 0;
    let mut best = None;
    let mut estimate: Option<f64> = None;
    let mut lower_bound = None;
    let mut evidence = None;
    let mut proposal = initial_point.clone();
    let mut visited = Vec::new();
    let mut cuts = Cuts::default();
    let master_options = options.master_options.clone().unwrap_or_default();
    let initial_objective_value = evaluate_objective(problem, &initial_point, &ledger)?;
    let mut fallback = initial_objective_value;
    use OptimizationStatus::*;
    let budget_stop = (
        MaxEvaluations,
        "The evaluation budget denied a model batch.",
    );
    let (status, message) = 'search: {
        let Some(initial_cost) = initial_objective_value else {
            break 'search budget_stop;
        };
        let Some(initial_rows) = evaluate_constraints(problem, &initial_point, &ledger)? else {
            break 'search budget_stop;
        };
        let limits = tolerances(problem);
        let Some(initial_rows) =
            checked_linear_witness(linear.as_ref(), initial_point.view(), &limits, initial_rows)
        else {
            fallback = None;
            break 'search (
                NumericalError,
                "The exact linear violation exceeds the finite range.",
            );
        };
        let observed = ObservationWitness::new(
            initial_point.clone(),
            Some(initial_cost),
            initial_rows.feasible(&limits)?,
            Some(initial_rows.violation()),
        )?;
        let incumbent = best.insert(Incumbent {
            witness: observed,
            residuals: initial_rows,
        });
        if let Some(source) = &linear
            && cuts.linear(source, &limits).is_none()
        {
            break 'search (NumericalError, "A linear cut exceeds the finite range.");
        }
        while n_iterations < options.max_iterations {
            // Fixed integers turn the proposed assignment into a continuous problem.
            visited.push(proposal.clone());
            let fixed = fixed_bounds(&bounds, &proposal, &integers)?;
            let mut local_problem = continuous_problem(problem, fixed.clone(), &proposal);
            let run = solve_relaxation(
                &mut local_problem,
                &options.local_solver,
                callbacks,
                &ledger,
            )?;
            add_local_counts(&mut work, &run.counts);
            let index = local_runs.len();
            local_runs.push(run);
            let local = &local_runs[index].result;
            let mut point = local.point.clone();
            let mut cost = local.objective_value;
            let mut rows = local.final_constraints.clone();
            let feasible = if let (Some(value), Some(residuals)) = (cost, &rows) {
                incumbent.consider(problem, &point, value, residuals, &limits)?
            } else {
                false
            };
            if local.status == MaxEvaluations {
                break 'search budget_stop;
            }
            let trial_cost = local.initial_objective_value;

            // Failure does not exclude the assignment. Seek a constraint tangent
            // that improves the master, then evaluate the original cost again.
            if !feasible {
                let Some(residuals) = &rows else {
                    break 'search (NumericalError, "The fixed solve returned no residuals.");
                };
                let Some((recovery, overflow)) = feasibility_search(
                    problem,
                    fixed,
                    &point,
                    residuals,
                    &options.local_solver,
                    &ledger,
                )?
                else {
                    break 'search (
                        NumericalError,
                        "The scaled feasibility objective is unavailable.",
                    );
                };
                feasibility_runs.push(local_runs.len());
                add_local_counts(&mut work, &recovery.counts);
                point = recovery.result.point.clone();
                let interrupted = recovery.result.status == MaxEvaluations;
                local_runs.push(recovery);
                if overflow {
                    break 'search (NumericalError, RECOVERY_OVERFLOW);
                }
                if interrupted {
                    break 'search budget_stop;
                }
                cost = evaluate_objective(problem, &point, &ledger)?;
                let Some(value) = cost else {
                    break 'search budget_stop;
                };
                let Some(residuals) = evaluate_constraints(problem, &point, &ledger)? else {
                    break 'search budget_stop;
                };
                incumbent.consider(problem, &point, value, &residuals, &limits)?;
                rows = Some(residuals);
            }
            let (Some(cost), Some(rows)) = (cost.filter(|v| v.is_finite()), rows) else {
                break 'search (
                    NumericalError,
                    "The fixed assignment supplied no finite tangent.",
                );
            };

            // Original bounds permit nonzero numerical slopes along integer axes.
            let mut anchors = vec![(point, cost, rows)];
            if anchors[0].0 != proposal
                && let Some(value) = trial_cost.filter(|v| v.is_finite())
            {
                let Some(rows) = evaluate_constraints(problem, &proposal, &ledger)? else {
                    break 'search budget_stop;
                };
                incumbent.consider(problem, &proposal, value, &rows, &limits)?;
                anchors.push((proposal.clone(), value, rows));
            }
            for (point, value, residuals) in anchors {
                let mut continuous = continuous_problem(problem, bounds.clone(), &point);
                let Some(derivatives) = linearize(
                    &mut continuous,
                    &point,
                    value,
                    &residuals,
                    callbacks,
                    &ledger,
                    &mut work,
                )?
                else {
                    if ledger.exhausted() {
                        break 'search budget_stop;
                    }
                    break 'search (
                        NumericalError,
                        "A derivative for a master cut is unavailable.",
                    );
                };
                if cuts
                    .tangents(value, &residuals, &derivatives, &limits, linear.as_ref())
                    .is_none()
                {
                    break 'search (NumericalError, "A tangent cut exceeds the finite range.");
                }
            }

            // A master incumbent suggests a design. Only its lower bound can
            // certify a gap, and only if every cut is a valid underestimator.
            let master = branch_and_bound(&cuts.program(&bounds, &integers)?, &master_options)?;
            work.subproblems += 1;
            if master.lower_bound > estimate {
                estimate = master.lower_bound;
            }
            let empty = master.status == Infeasible;
            let upper = incumbent.upper();
            let contradiction = (empty && upper.is_finite()) || estimate.is_some_and(|v| v > upper);
            lower_bound = estimate.filter(|_| certified && !empty && !contradiction);
            n_iterations += 1;
            let master_status = master.status;
            let has_proposal = master.feasible == Some(true);
            proposal = master
                .point
                .slice_axis(Axis(0), Slice::from(..bounds.dimension()))
                .to_owned();
            let record = OuterApproximationIteration {
                iteration: n_iterations,
                point: incumbent.witness.point.clone(),
                objective_value: incumbent
                    .witness
                    .objective_value
                    .expect("initial observation"),
                constraints: incumbent.residuals.clone(),
                master,
                feasibility_search: !feasible,
                lower_bound,
                counts: tree_counts(&ledger, work),
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            let stop = progress.as_mut().is_some_and(|callback| callback(&record));
            if options.retain_history {
                retain_record(
                    &mut history,
                    record,
                    options.history_stride,
                    options.history_limit,
                    |r| r.iteration,
                );
            }
            if stop || master_status == Stopped {
                break 'search (Stopped, "Stopped by callback.");
            }
            if certified && contradiction {
                break 'search (
                    NumericalError,
                    "The master contradicts a feasible observation.",
                );
            }
            if certified && empty {
                break 'search (
                    Infeasible,
                    "The checked master excludes every feasible design.",
                );
            }
            let (absolute, relative) = checked_gaps(upper, estimate);
            let small_gap = absolute.is_some_and(|v| v <= options.absolute_gap)
                || relative.is_some_and(|v| v <= options.relative_gap);
            if certified && small_gap {
                break 'search (Optimal, "The checked global gap meets the tolerance.");
            }
            if master_status == MaxIterations {
                break 'search (MaxIterations, "The master reached its node limit.");
            }
            let repeated = visited.contains(&proposal);
            let point = &incumbent.witness.point;
            if !certified
                && small_gap
                && master_status == Optimal
                && integers.iter().all(|&j| proposal[j] == point[j])
            {
                let fixed = fixed_bounds(&bounds, point, &integers)?;
                let mut checked = continuous_problem(problem, fixed, point);
                let (verdict, stationarity) = check_stationarity(
                    &mut checked,
                    point,
                    upper,
                    &incumbent.residuals,
                    callbacks,
                    &ledger,
                    &mut work,
                )?;
                if verdict != Stalled || repeated {
                    evidence = stationarity;
                    break 'search (
                        verdict,
                        match verdict {
                            Converged => {
                                "The incumbent integers repeated with a small estimated gap and a stationary continuous design."
                            }
                            MaxEvaluations => {
                                "The evaluation budget interrupted the stationarity check."
                            }
                            _ => "The fixed-integer stationarity check failed.",
                        },
                    );
                }
            }
            if !has_proposal || repeated {
                break 'search (Stalled, "The master supplied no new design.");
            }
        }
        (MaxIterations, "The search reached the master solve limit.")
    };

    let upper = best.as_ref().map_or(f64::INFINITY, Incumbent::upper);
    let (absolute_gap, relative_gap) = checked_gaps(upper, lower_bound);
    let qualification = best.as_ref().map(|incumbent| {
        qualify_result(
            status,
            matches!(status, Optimal | Converged),
            QualificationEvidence::Known(incumbent.witness.feasible),
            ledger.exhausted(),
        )
    });
    let (point, objective_value, final_constraints, constraint_violation) = match best {
        Some(incumbent) => (
            incumbent.witness.point,
            incumbent.witness.objective_value,
            Some(incumbent.residuals),
            incumbent.witness.constraint_violation,
        ),
        None => (initial_point.clone(), fallback, None, None),
    };
    Ok(OuterApproximationResult {
        point,
        objective_value,
        final_constraints,
        status: qualification.map_or(status, |q| q.status),
        solver_status: qualification.map_or(status, |q| q.solver_status),
        success: qualification.is_some_and(|q| q.success),
        feasible: qualification.and_then(|q| q.feasible),
        constraint_violation,
        message: message.into(),
        n_iterations,
        counts: tree_counts(&ledger, work),
        initial_point,
        initial_objective_value,
        history: history.into(),
        local_runs,
        feasibility_runs,
        lower_bound,
        absolute_gap,
        relative_gap,
        heuristic_gap: if certified {
            None
        } else {
            checked_gaps(upper, estimate).0
        },
        stationarity_evidence: evidence,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}
