//! Nonlinear branch and bound for mixed-integer designs.
//!
//! Each node relaxes integer coordinates to real intervals. An integral,
//! feasible observation improves the incumbent, the best design seen so far.
//! The search splits the most fractional coordinate at the neighboring integers.
//! An integral relaxation can still miss a better assignment. The search then
//! bisects the widest integer range unless a checked bound rules out improvement.
//!
//! A convex function lies above its tangent. With affine equalities, each
//! signed constraint also gives a supporting plane. A nonnegative weighted
//! sum of tolerance-adjusted constraint planes cannot be positive at a feasible
//! design. A strictly positive minimum therefore excludes the node. Adding
//! the sum to the objective plane gives a lower bound when minimized on the box.
//! A linear program proposes weights. Exact rational arithmetic checks the
//! planes from the supplied observations and derivatives before pruning.
//!
//! These guarantees require convexity and correct first derivatives over
//! the entire relaxation. A local solve or a finite difference alone gives
//! no global bound. An unresolved leaf stays in the global minimum even
//! after the search has exhausted its integer assignments.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod evidence;
mod relaxation;

pub(crate) use crate::constrained::node_derivatives::{check_stationarity, linearize};
pub(crate) use evidence::{
    affine_residual, checked_gaps, checked_linear_witness, exact, linear_feasible, tangent_bound,
    upward,
};
pub(crate) use relaxation::{
    add_local_counts, continuous_problem, evaluate_constraints, evaluate_objective, fixed_bounds,
    integer_start, solve_relaxation, tolerances, tree_counts, validate_search_callbacks,
    validate_search_options,
};

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::Result;
use ndarray::Array1;

use crate::constrained::{
    ConstrainedCallbacks, ConstraintResiduals, ConstraintTolerances, StationarityEvidence,
};
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver, SolverDetails};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, LocalRunRecord, ObservationWitness,
    OptimizationStatus, PointBounds, QualificationEvidence, qualify_result,
};

/// Controls for [nonlinear_branch_and_bound()].
#[derive(Clone, Debug)]
pub struct NonlinearBranchAndBoundOptions {
    /// Assert a convex objective, convex inequalities and affine equalities.
    /// A false assertion can discard better designs and invalidate the gap. Default false.
    pub assume_convex: bool,
    /// Continuous solver with its own options. Use sequential quadratic programming
    /// (`Sqp`, the default) or `InteriorPoint`. Leave its row cap unset.
    pub local_solver: Box<PointSolver>,
    /// Finite nonnegative gap in objective units. Default 1e-5.
    /// Increasing either gap limit can save nodes but permit a larger error.
    pub absolute_gap: f64,
    /// Finite nonnegative relative gap. Either limit closes the search. Default 1e-6.
    pub relative_gap: f64,
    /// Maximum completed nodes. Zero evaluates the initial design only. Default 1000.
    pub max_iterations: usize,
    /// Combined objective and constraint row cap across all nodes. Default 100000.
    pub max_evaluations: usize,
    /// Keep node history independently of progress calls. Default true.
    pub retain_history: bool,
    /// Positive spacing between records. Also keep the first and latest. Default 1.
    pub history_stride: usize,
    /// Cap on recent records. None keeps all selected records by default.
    /// Local runs retain their own histories independently.
    pub history_limit: Option<usize>,
}

impl Default for NonlinearBranchAndBoundOptions {
    fn default() -> Self {
        Self {
            assume_convex: false,
            local_solver: Box::new(PointSolver::Sqp(Default::default())),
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

impl NonlinearBranchAndBoundOptions {
    /// Check the controls before evaluating the model.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for unsupported local solver options,
    /// nonfinite or negative gap limits, or a zero history stride.
    pub fn validate(&self) -> Result<()> {
        validate_search_options(
            &self.local_solver,
            self.absolute_gap,
            self.relative_gap,
            self.history_stride,
        )
    }

    fn gap_met(&self, upper: f64, lower: Option<f64>) -> bool {
        let (absolute, relative) = checked_gaps(upper, lower);
        absolute.is_some_and(|gap| gap <= self.absolute_gap)
            || relative.is_some_and(|gap| gap <= self.relative_gap)
    }
}

/// One completed node and its incumbent, or the initial design before feasibility.
#[derive(Clone, Debug, serde::Serialize)]
pub struct NonlinearBranchAndBoundIteration {
    /// Completed nodes, starting at one.
    pub iteration: usize,
    /// Best feasible integer design so far, or the projected start.
    pub point: Array1<f64>,
    /// Objective observed at `point`.
    pub objective_value: f64,
    /// Residuals observed at `point`.
    pub constraints: ConstraintResiduals,
    /// Number of splits from the root.
    pub depth: usize,
    /// Nodes awaiting a solve.
    pub open_nodes: usize,
    /// Checked lower bound including any inherited bound, when available.
    pub node_bound: Option<f64>,
    /// A checked combination of constraints excludes this node.
    pub excluded: bool,
    /// Global lower bound after this node, when available.
    pub lower_bound: Option<f64>,
    /// Cumulative work through this node.
    pub counts: EvaluationCounts,
    /// Wall time since the search started.
    pub elapsed_seconds: f64,
}

/// Return true to stop after a completed node, before the gap test.
pub type NonlinearBranchAndBoundProgressCallback<'a> =
    dyn FnMut(&NonlinearBranchAndBoundIteration) -> bool + 'a;

/// Best feasible design or, before feasibility, the projected start.
#[derive(Clone, Debug)]
pub struct NonlinearBranchAndBoundResult {
    /// One coordinate per variable.
    pub point: Array1<f64>,
    /// Objective at `point`. None before evaluation or on linear witness overflow.
    pub objective_value: Option<f64>,
    /// Residuals at `point`. None for an incomplete observation. An exact linear
    /// violation beyond the finite range gives `NumericalError` with unknown feasibility.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Qualified stop. `Optimal` requires a closed checked gap.
    /// `Infeasible` requires exclusion of the whole tree.
    /// `NoFeasibleStep` leaves feasibility undecided.
    pub status: OptimizationStatus,
    /// Stop reason before qualification.
    pub solver_status: OptimizationStatus,
    /// True for a feasible `Optimal` or `Converged` result.
    pub success: bool,
    /// Observed feasibility, unknown without a complete observation.
    pub feasible: Option<bool>,
    /// Largest raw constraint violation when available.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed nodes before history thinning.
    pub n_iterations: usize,
    /// Total work. Each node solve and supporting-plane program counts as a subproblem.
    pub counts: EvaluationCounts,
    /// Projected start.
    pub initial_point: Array1<f64>,
    /// Objective at the start if evaluated.
    pub initial_objective_value: Option<f64>,
    /// Retained completed nodes.
    pub history: Vec<NonlinearBranchAndBoundIteration>,
    /// Every attempted relaxation in visit order, including interrupted runs.
    pub local_runs: Vec<LocalRunRecord>,
    /// Checked global lower bound. None if any unresolved region lacks a bound.
    pub lower_bound: Option<f64>,
    /// Incumbent objective minus lower bound, rounded up. None when unavailable.
    pub absolute_gap: Option<f64>,
    /// Gap divided by `max(1, abs(incumbent objective))`, rounded up. None when unavailable.
    pub relative_gap: Option<f64>,
    /// Nonnegative difference from the lowest feasible relaxation objective seen.
    /// None without both observations or on overflow. This estimate never prunes a node.
    pub heuristic_gap: Option<f64>,
    /// `Converged` requires a completed tree and stationarity with the winning integers fixed.
    /// It gives no global guarantee. `Stalled` signals a failed check or an unresolved global gap.
    pub stationarity_evidence: Option<StationarityEvidence>,
    /// Total wall time.
    pub elapsed_seconds: f64,
}

/// Keep the accepted objective, feasibility verdict and residuals from the same observation.
fn observation(
    point: Array1<f64>,
    cost: f64,
    residuals: ConstraintResiduals,
    tolerance: &ConstraintTolerances,
) -> Result<(ObservationWitness, ConstraintResiduals)> {
    let witness = ObservationWitness::new(
        point,
        Some(cost),
        residuals.feasible(tolerance)?,
        Some(residuals.violation()),
    )?;
    Ok((witness, residuals))
}

struct Node {
    bounds: PointBounds,
    start: Array1<f64>,
    depth: usize,
    lower: f64,
}

impl Node {
    /// Push the nearer child last so that depth-first search visits it first.
    fn children(
        &self,
        integers: &[usize],
        point: &Array1<f64>,
        lower: f64,
    ) -> Result<Option<[Node; 2]>> {
        let lo = self.bounds.lower();
        let hi = self.bounds.upper();
        let free = integers.iter().copied().filter(|&j| lo[j] < hi[j]);
        let fraction = |j: usize| (point[j] - point[j].round_ties_even()).abs();
        let Some(mut j) = free
            .clone()
            .rev()
            .max_by(|&j, &k| fraction(j).total_cmp(&fraction(k)))
        else {
            return Ok(None);
        };
        let split = if fraction(j) > 0.0 {
            point[j].floor()
        } else {
            j = free
                .rev()
                .max_by(|&j, &k| (hi[j] - lo[j]).total_cmp(&(hi[k] - lo[k])))
                .expect("a free coordinate");
            // Integer addition preserves the midpoint near the exact f64 limit.
            (lo[j] as i64 + hi[j] as i64).div_euclid(2) as f64
        };
        let mut left = hi.clone();
        let mut right = lo.clone();
        left[j] = split;
        right[j] = split + 1.0;
        let child = |bounds: PointBounds| -> Result<Node> {
            Ok(Node {
                start: bounds.clip(point.view())?,
                bounds,
                lower,
                depth: self.depth + 1,
            })
        };
        let mut children = [
            child(PointBounds::new(lo.clone(), left)?)?,
            child(PointBounds::new(right, hi.clone())?)?,
        ];
        if point[j] - split <= 0.5 {
            children.reverse();
        }
        Ok(Some(children))
    }
}

/// Search mixed-integer designs with numerical derivatives.
///
/// Supply one bounded start and at least one integer index. Integer bounds
/// must lie in `[-2^53, 2^53]`. Callbacks must accept fractional coordinates.
/// Progress sees every completed node. For checked global bounds use
/// [nonlinear_branch_and_bound_with_callbacks].
///
/// # Errors
///
/// Invalid controls, bounds, starts and callback errors propagate to the caller.
pub fn nonlinear_branch_and_bound(
    problem: &mut PointProblem<'_, '_>,
    options: &NonlinearBranchAndBoundOptions,
    progress: Option<&mut NonlinearBranchAndBoundProgressCallback<'_>>,
) -> Result<NonlinearBranchAndBoundResult> {
    nonlinear_branch_and_bound_with_callbacks(
        problem,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Search as in [nonlinear_branch_and_bound()] with optional analytic first derivatives.
///
/// Only `gradient` and `jacobian` are supported. Checked bounds require
/// `assume_convex` and exact first derivatives. Explicit linear rows supply
/// their own Jacobian. Missing derivatives use numerical probes for local work.
///
/// # Errors
///
/// Returns the same errors as [nonlinear_branch_and_bound()] and rejects
/// unsupported callbacks or invalid derivative outputs.
pub fn nonlinear_branch_and_bound_with_callbacks(
    problem: &mut PointProblem<'_, '_>,
    options: &NonlinearBranchAndBoundOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut NonlinearBranchAndBoundProgressCallback<'_>>,
) -> Result<NonlinearBranchAndBoundResult> {
    use OptimizationStatus::*;
    let started = Instant::now();
    options.validate()?;
    validate_search_callbacks(callbacks)?;
    let (bounds, initial_point) = integer_start(problem)?;
    let integers = problem.integer_variables.clone();
    let linear = problem
        .constraints
        .as_ref()
        .and_then(|c| c.linear_rows())
        .cloned();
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
    let mut pending = vec![Node {
        bounds,
        start: initial_point.clone(),
        depth: 0,
        lower: f64::NEG_INFINITY,
    }];
    // An unbounded or unchecked region acts as minus infinity. A proven
    // empty region contributes nothing to the minimum.
    let mut finished_lower = f64::INFINITY;
    let mut lower_bound = None;
    let mut estimate = f64::INFINITY;
    let mut upper = f64::INFINITY;
    let mut history = VecDeque::new();
    let mut local_runs = Vec::new();
    let mut n_iterations = 0;
    let mut stationarity_evidence = None;

    let initial_objective_value = evaluate_objective(problem, &initial_point, &ledger)?;
    let mut fallback = initial_objective_value;
    let initial = if initial_objective_value.is_some() {
        evaluate_constraints(problem, &initial_point, &ledger)?
    } else {
        None
    };
    let tolerance = tolerances(problem);
    let has_rows = !tolerance.inequality.is_empty() || !tolerance.equality.is_empty();
    let check_bounds = options.assume_convex
        && callbacks.gradient.is_some()
        && (!has_rows || linear.is_some() || callbacks.jacobian.is_some());
    let mut accepted = None;
    let denied = (MaxEvaluations, "The evaluation budget denied a model call.");
    let (solver_status, message) = 'search: {
        let (Some(initial), Some(initial_cost)) = (initial, initial_objective_value) else {
            break 'search denied;
        };
        let Some(initial) =
            checked_linear_witness(linear.as_ref(), initial_point.view(), &tolerance, initial)
        else {
            fallback = None;
            break 'search (
                NumericalError,
                "The exact linear violation has no finite representation.",
            );
        };
        let (best, rows) = accepted.insert(observation(
            initial_point.clone(),
            initial_cost,
            initial,
            &tolerance,
        )?);
        if best.feasible {
            upper = initial_cost;
        }
        while n_iterations < options.max_iterations {
            let node = pending.last().expect("an open node");
            let mut relaxation = continuous_problem(problem, node.bounds.clone(), &node.start);
            let run = solve_relaxation(&mut relaxation, &options.local_solver, callbacks, &ledger)?;
            add_local_counts(&mut work, &run.counts);
            local_runs.push(run);
            let local = &local_runs.last().expect("the latest run").result;
            let x = &local.point;
            let integral = integers.iter().all(|&j| x[j].fract() == 0.0);
            let cost = local.objective_value.filter(|value| value.is_finite());
            if let (Some(value), Some(residuals)) = (cost, local.final_constraints.as_ref())
                && local.feasible == Some(true)
                && node.bounds.contains(x.view())
                && linear_feasible(linear.as_ref(), x.view(), &tolerance)
            {
                estimate = estimate.min(value);
                if integral && value < upper {
                    (*best, *rows) = observation(x.clone(), value, residuals.clone(), &tolerance)?;
                    upper = value;
                }
            }
            if local.status == MaxEvaluations {
                break 'search (
                    MaxEvaluations,
                    "The evaluation budget interrupted a continuous relaxation.",
                );
            }
            let Some(residuals) = local
                .final_constraints
                .as_ref()
                .filter(|_| node.bounds.contains(x.view()))
            else {
                break 'search (
                    NumericalError,
                    "The relaxation returned no usable design and residuals.",
                );
            };
            // A rounded candidate needs its own observation before it can become the incumbent.
            if !integral {
                let mut rounded = x.clone();
                for &j in &integers {
                    rounded[j] = x[j].round_ties_even();
                }
                let Some(trial) = evaluate_objective(&mut relaxation, &rounded, &ledger)? else {
                    break 'search denied;
                };
                if trial < upper && linear_feasible(linear.as_ref(), rounded.view(), &tolerance) {
                    let Some(observed) = evaluate_constraints(&mut relaxation, &rounded, &ledger)?
                    else {
                        break 'search denied;
                    };
                    let candidate = observation(rounded, trial, observed, &tolerance)?;
                    if candidate.0.feasible {
                        (*best, *rows) = candidate;
                        upper = trial;
                    }
                }
            }
            let mut node_lower = node.lower;
            let mut excluded = false;
            if check_bounds && let Some(value) = cost {
                let known = match &local.details {
                    SolverDetails::Constrained(details) => details
                        .stationarity_evidence
                        .as_ref()
                        .and_then(|check| check.linearization.as_ref()),
                    _ => None,
                };
                // On a fixed assignment a second tangent at the start can tighten
                // the bound when a nonlinear endpoint lies close to a constraint.
                let leaf = integers
                    .iter()
                    .all(|&j| node.bounds.lower()[j] == node.bounds.upper()[j]);
                let second = local.initial_objective_value.filter(|v| {
                    v.is_finite() && leaf && has_rows && linear.is_none() && x != node.start
                });
                for (anchor, price) in
                    std::iter::once((x, value)).chain(second.map(|v| (&node.start, v)))
                {
                    let extra;
                    let observed = if anchor == x {
                        residuals
                    } else {
                        let Some(record) = evaluate_constraints(&mut relaxation, anchor, &ledger)?
                        else {
                            break 'search denied;
                        };
                        extra = record;
                        &extra
                    };
                    let derivative;
                    let planes = if let Some(saved) = known.filter(|d| d.point == *anchor) {
                        saved
                    } else {
                        let Some(d) = linearize(
                            &mut relaxation,
                            anchor,
                            price,
                            observed,
                            callbacks,
                            &ledger,
                            &mut work,
                        )?
                        else {
                            if ledger.exhausted() {
                                break 'search denied;
                            }
                            continue;
                        };
                        derivative = d;
                        &derivative
                    };
                    if !observed.inequality.is_empty() || !observed.equality.is_empty() {
                        work.subproblems += 1;
                    }
                    let (bound, empty) = tangent_bound(
                        &node.bounds,
                        price,
                        observed,
                        &tolerance,
                        planes,
                        linear.as_ref(),
                    );
                    excluded = empty;
                    if let Some(bound) = bound {
                        node_lower = node_lower.max(bound);
                    }
                    if excluded || node_lower >= upper || options.gap_met(upper, Some(node_lower)) {
                        break;
                    }
                }
            }

            let node = pending.pop().expect("the current node");
            if !excluded {
                if node_lower < upper
                    && let Some(children) = node.children(&integers, x, node_lower)?
                {
                    pending.extend(children);
                } else {
                    finished_lower = finished_lower.min(node_lower);
                }
            }
            // An improved incumbent can also close siblings with inherited bounds.
            while let Some(sibling) = pending.pop_if(|next| next.lower >= upper) {
                finished_lower = finished_lower.min(sibling.lower);
            }
            let minimum = pending
                .iter()
                .map(|n| n.lower)
                .fold(finished_lower, f64::min);
            lower_bound = minimum.is_finite().then_some(minimum);
            n_iterations += 1;
            let record = NonlinearBranchAndBoundIteration {
                iteration: n_iterations,
                point: best.point.clone(),
                objective_value: best.objective_value.expect("observed objective"),
                constraints: rows.clone(),
                depth: node.depth,
                open_nodes: pending.len(),
                node_bound: node_lower.is_finite().then_some(node_lower),
                excluded,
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
            if stop {
                break 'search (Stopped, "Stopped by callback.");
            }
            if minimum > upper {
                lower_bound = None;
                break 'search (
                    NumericalError,
                    "The lower bound contradicts a feasible observation.",
                );
            }
            if options.gap_met(upper, lower_bound) {
                break 'search (Optimal, "The checked global gap meets the tolerance.");
            }
            if pending.is_empty() {
                if minimum == f64::INFINITY {
                    break 'search (Infeasible, "Checked constraints exclude every assignment.");
                }
                if !upper.is_finite() {
                    break 'search (
                        NoFeasibleStep,
                        "No local solve found a feasible integer assignment.",
                    );
                }
                if check_bounds {
                    break 'search (Stalled, "The search finished with no closed global gap.");
                }
                let fixed = fixed_bounds(&problem.bounds, &best.point, &integers)?;
                let mut winner = continuous_problem(problem, fixed, &best.point);
                let (status, evidence) = check_stationarity(
                    &mut winner,
                    &best.point,
                    upper,
                    rows,
                    callbacks,
                    &ledger,
                    &mut work,
                )?;
                stationarity_evidence = evidence;
                let message = match status {
                    Converged => {
                        "The tree is complete and the continuous stationarity check passed."
                    }
                    MaxEvaluations => "The evaluation budget interrupted the stationarity check.",
                    _ => "The continuous stationarity check did not pass.",
                };
                break 'search (status, message);
            }
        }
        (MaxIterations, "The search reached the node limit.")
    };
    let feasible = accepted.as_ref().map(|(best, _)| best.feasible);
    let (point, objective_value, constraint_violation, final_constraints) = match accepted {
        Some((best, rows)) => (
            best.point,
            best.objective_value,
            best.constraint_violation,
            Some(rows),
        ),
        None => (initial_point.clone(), fallback, None, None),
    };
    let qualified = feasible.map(|valid| {
        qualify_result(
            solver_status,
            matches!(solver_status, Converged | Optimal),
            QualificationEvidence::Known(valid),
            ledger.exhausted(),
        )
    });
    let (absolute_gap, relative_gap) = checked_gaps(upper, lower_bound);
    let difference = upper - estimate;
    Ok(NonlinearBranchAndBoundResult {
        point,
        objective_value,
        constraint_violation,
        final_constraints,
        status: qualified.as_ref().map_or(solver_status, |q| q.status),
        solver_status,
        success: qualified.is_some_and(|q| q.success),
        feasible,
        message: message.into(),
        n_iterations,
        counts: tree_counts(&ledger, work),
        initial_point,
        initial_objective_value,
        history: history.into(),
        local_runs,
        lower_bound,
        absolute_gap,
        relative_gap,
        heuristic_gap: difference.is_finite().then_some(difference.max(0.0)),
        stationarity_evidence,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}
