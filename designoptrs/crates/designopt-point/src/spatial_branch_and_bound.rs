//! Spatial branch-and-bound with alphaBB convex underestimators.
//!
//! On a finite box [l, u], add `alpha * sum((x_i - l_i) * (x_i - u_i))`
//! to a twice continuously differentiable function. The correction is
//! nonpositive on the box for nonnegative alpha. It raises every Hessian
//! eigenvalue by twice alpha. If m bounds the least eigenvalue from below
//! everywhere in the box, `alpha = max(0, -m/2)` gives a convex underestimator.
//!
//! Apply this construction to the objective, each nonlinear inequality and
//! both signs of each nonlinear equality. Both signs keep the original
//! tolerance. Explicit linear rows stay unchanged. A continuous relaxation
//! proposes a point. The [supporting plane check](crate::nonlinear_branch_and_bound)
//! gives a lower bound from the original observations and derivatives.
//! Exact arithmetic accounts for the shift and the rounding error of each slope.
//! A separate local solve uses the original functions, with rounded integers
//! fixed, to search for a feasible upper bound.
//!
//! The search visits the box with the lowest inherited bound first. It
//! bisects the widest integer range, then the widest continuous interval.
//! Shorter intervals reduce the maximum correction when curvature stays
//! bounded. Sampled Hessians can miss negative curvature. Estimates guide
//! the local search but never justify pruning or certify the optimum.
//! See Androulakis, Maranas and Floudas (1995) and Adjiman et al. (1998).
//!
//! # Example
//!
//! ```
//! use designopt_point::{OptimizationStatus,PointBounds,constrained::ConstrainedCallbacks,
//!     intervals::Interval,workflow::PointProblem};
//! use designopt_point::spatial_branch_and_bound::spatial_branch_and_bound_with_callbacks;
//! use ndarray::{ArrayView1,array};
//!
//! let bounds=PointBounds::new(array![-1.], array![1.])?;
//! let mut cost=|x:ArrayView1<'_,f64>| Ok(-x[0].powi(2));
//! let mut problem=PointProblem::new(&mut cost,bounds,array![1.].view());
//! let result=spatial_branch_and_bound_with_callbacks(
//!     &mut problem, &Default::default(),
//!     &mut ConstrainedCallbacks{
//!         gradient:Some(&mut |x:ArrayView1<'_,f64>|Ok(-2. * &x)),
//!         ..Default::default()
//!     },
//!     Some(&mut |_|Ok(vec![array![[Interval::new(-2.,-2.)?]]])),None,
//! )?;
//! assert_eq!(result.status,OptimizationStatus::Optimal);
//! assert_eq!(result.lower_bound,Some(-1.));
//! # Ok::<(),designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod curvature;
mod relaxation;

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2};

use crate::constrained::{ConstrainedCallbacks, ConstraintResiduals};
use crate::intervals::Interval;
use crate::nonlinear_branch_and_bound::{
    add_local_counts, checked_gaps, checked_linear_witness, continuous_problem,
    evaluate_constraints, evaluate_objective, fixed_bounds, integer_start, linear_feasible,
    linearize, solve_relaxation, tolerances, tree_counts, validate_search_callbacks,
    validate_search_options,
};
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, LocalRunRecord, OptimizationStatus,
    PointBounds, QualificationEvidence, qualify_result,
};
use curvature::{checked_bound, shifts};
use relaxation::solve_shifted;

/// Controls for [spatial_branch_and_bound()].
#[derive(Clone, Debug)]
pub struct SpatialBranchAndBoundOptions {
    /// Continuous solver with its options. Use sequential quadratic programming
    /// (`Sqp`, the default) or `InteriorPoint`. Leave its row cap unset.
    /// Supply multiplier seeds in the original row order. The relaxation splits
    /// each nonlinear equality multiplier between its two signs.
    pub local_solver: Box<PointSolver>,
    /// Finite nonnegative gap in objective units. Default 1e-5.
    /// Larger gap limits can save nodes but permit a larger error.
    pub absolute_gap: f64,
    /// Finite nonnegative relative gap. Either limit closes the search. Default 1e-6.
    pub relative_gap: f64,
    /// Maximum processed boxes. Zero evaluates the start only. Default 100.
    pub max_iterations: usize,
    /// Combined objective and residual row cap for the entire tree. Default 100000.
    pub max_evaluations: usize,
    /// Keep completed box records independently of progress calls. Default true.
    pub retain_history: bool,
    /// Positive record spacing. Also keep the first and latest. Default 1.
    pub history_stride: usize,
    /// Cap on recent records. None keeps all selected records by default.
    /// Local solves keep their own histories independently.
    pub history_limit: Option<usize>,
}

impl Default for SpatialBranchAndBoundOptions {
    fn default() -> Self {
        Self {
            local_solver: Box::new(PointSolver::Sqp(Default::default())),
            absolute_gap: 1e-5,
            relative_gap: 1e-6,
            max_iterations: 100,
            max_evaluations: 100_000,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl SpatialBranchAndBoundOptions {
    /// Validate the search options before evaluating a design.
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
}

/// One processed box and the best feasible observation, or the start before feasibility.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SpatialBranchAndBoundIteration {
    /// Number of completed boxes, starting at one.
    pub iteration: usize,
    /// Best feasible design so far, or the projected start.
    pub point: Array1<f64>,
    /// Observed objective at `point`.
    pub objective_value: f64,
    /// Observed residuals at `point`.
    pub constraints: ConstraintResiduals,
    /// Box before splitting.
    pub bounds: PointBounds,
    /// Number of splits from the original box.
    pub depth: usize,
    /// Boxes awaiting a solve.
    pub open_nodes: usize,
    /// Shifts for the objective, nonlinear inequalities, equalities and negated
    /// equalities in that order. Unavailable curvature or an overflowing
    /// correction uses zero as an estimate.
    pub alpha: Array1<f64>,
    /// Checked lower bound including inheritance. None if unavailable or excluded.
    pub node_bound: Option<f64>,
    /// True if a checked combination of constraint planes excludes the box.
    pub excluded: bool,
    /// Global lower bound after this box, when available.
    pub lower_bound: Option<f64>,
    /// Cumulative work through this box.
    pub counts: EvaluationCounts,
    /// Wall time since the search started.
    pub elapsed_seconds: f64,
}

/// Return one interval Hessian per scalar objective and nonlinear residual.
/// Each square matrix must enclose all second derivatives on the supplied
/// box. Return the objective first, then inequalities, then equalities.
/// Omit explicit linear rows.
pub type IntervalHessians<'a> = dyn FnMut(&[Interval]) -> Result<Vec<Array2<Interval>>> + 'a;

/// Return true to stop after each completed box before testing the gap.
pub type SpatialBranchAndBoundProgressCallback<'a> =
    dyn FnMut(&SpatialBranchAndBoundIteration) -> bool + 'a;

/// Best feasible design or, before feasibility, the projected start.
#[derive(Clone, Debug)]
pub struct SpatialBranchAndBoundResult {
    /// One coordinate per variable.
    pub point: Array1<f64>,
    /// Objective at `point`. None before evaluation or on linear witness overflow.
    pub objective_value: Option<f64>,
    /// Residuals at `point`. None without a complete observation. An exact linear
    /// violation beyond the finite range gives `NumericalError` with unknown feasibility.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Qualified stop. `Optimal` requires a closed checked gap. `Infeasible`
    /// requires exclusion of the whole domain. `Stalled` means no box can split.
    pub status: OptimizationStatus,
    /// Stop reason before qualification.
    pub solver_status: OptimizationStatus,
    /// True for a feasible `Optimal` result.
    pub success: bool,
    /// Observed feasibility, unknown without a complete observation.
    pub feasible: Option<bool>,
    /// Largest raw constraint violation when available.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed boxes before history thinning.
    pub n_iterations: usize,
    /// Total work. Each local solve and supporting-plane program counts as a
    /// subproblem. The Hessian count includes one curvature batch per box.
    pub counts: EvaluationCounts,
    /// Projected start.
    pub initial_point: Array1<f64>,
    /// Initial objective when observed.
    pub initial_objective_value: Option<f64>,
    /// Retained completed boxes.
    pub history: Vec<SpatialBranchAndBoundIteration>,
    /// Shifted continuous solves in visit order, including interrupted attempts.
    pub relaxation_runs: Vec<LocalRunRecord>,
    /// Solves with original functions and rounded integers fixed. Excluded
    /// or interrupted boxes can lack a local run.
    pub local_runs: Vec<LocalRunRecord>,
    /// True when all processed boxes have checked bounds or exclusion proofs.
    /// A missing enclosure or first derivative clears this flag for the search.
    pub bound_rigorous: bool,
    /// Checked global lower bound. None if infeasible or unavailable.
    pub lower_bound: Option<f64>,
    /// Incumbent cost minus the lower bound, rounded up. None when unavailable.
    pub absolute_gap: Option<f64>,
    /// Gap divided by `max(1, abs(incumbent cost))`, rounded up. None when unavailable.
    pub relative_gap: Option<f64>,
    /// Total wall time.
    pub elapsed_seconds: f64,
}

struct Node {
    bounds: PointBounds,
    depth: usize,
    lower: f64,
    order: usize,
}

// Reverse both keys for the max heap. Equal bounds visit boxes in insertion order.
impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lower
            .partial_cmp(&self.lower)
            .expect("a bound cannot be NaN")
            .then_with(|| other.order.cmp(&self.order))
    }
}
impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Node {}

fn midpoint(bounds: &PointBounds) -> Array1<f64> {
    Array1::from_shape_fn(bounds.dimension(), |j| {
        let (lo, hi) = (bounds.lower()[j], bounds.upper()[j]);
        (lo / 2.0 + hi / 2.0).clamp(lo, hi)
    })
}

/// Split an integer range exactly, then a continuous interval with an interior float.
fn children(bounds: &PointBounds, integers: &[usize]) -> Result<Option<[PointBounds; 2]>> {
    let (lo, hi) = (bounds.lower(), bounds.upper());
    let mut left = hi.clone();
    let mut right = lo.clone();
    let widest = |j: &usize, k: &usize| (hi[*j] - lo[*j]).total_cmp(&(hi[*k] - lo[*k]));
    if let Some(j) = integers
        .iter()
        .copied()
        .rev()
        .filter(|&j| lo[j] < hi[j])
        .max_by(widest)
    {
        let split = (lo[j] as i64 + hi[j] as i64).div_euclid(2);
        left[j] = split as f64;
        right[j] = (split + 1) as f64;
    } else {
        let center = midpoint(bounds);
        let Some(j) = (0..bounds.dimension())
            .rev()
            .filter(|&j| lo[j] < center[j] && center[j] < hi[j])
            .max_by(widest)
        else {
            return Ok(None);
        };
        left[j] = center[j];
        right[j] = center[j];
    }
    Ok(Some([
        PointBounds::new(lo.clone(), left)?,
        PointBounds::new(right, hi.clone())?,
    ]))
}

/// The nominal one-sided stencil can have a step of one quarter of the
/// width. Limit rounding to one part per million of this step for local
/// probes only. Branching and evidence retain the full box.
fn probe_box(bounds: &PointBounds, start: &Array1<f64>) -> Result<PointBounds> {
    let mut lo = bounds.lower().clone();
    let mut hi = bounds.upper().clone();
    for j in 0..start.len() {
        let scale = lo[j].abs().max(hi[j].abs());
        if lo[j] < hi[j] && hi[j] - lo[j] < 4e6 * (scale - scale.next_down()) {
            lo[j] = start[j];
            hi[j] = start[j];
        }
    }
    PointBounds::new(lo, hi)
}

/// Search a finite box with numerical derivatives and estimated curvature.
///
/// Supply one start. Integer endpoints must lie in `[-2^53, 2^53]`.
/// Callbacks must accept fractional coordinates. Progress sees every
/// completed box. This path cannot certify the minimum. Supply exact
/// derivatives and interval Hessians to [spatial_branch_and_bound_with_callbacks]
/// for checked bounds.
///
/// # Errors
///
/// Invalid starts, bounds, options or callback outputs return errors.
/// Callback errors propagate to the caller.
pub fn spatial_branch_and_bound(
    problem: &mut PointProblem<'_, '_>,
    options: &SpatialBranchAndBoundOptions,
    progress: Option<&mut SpatialBranchAndBoundProgressCallback<'_>>,
) -> Result<SpatialBranchAndBoundResult> {
    spatial_branch_and_bound_with_callbacks(
        problem,
        options,
        &mut ConstrainedCallbacks::default(),
        None,
        progress,
    )
}

/// Search as in [spatial_branch_and_bound()] with analytic and interval callbacks.
///
/// Only `gradient` and `jacobian` are supported in `callbacks`. Certification
/// assumes exact deterministic values, residuals and first derivatives.
/// Explicit linear rows supply their own derivatives. Each [IntervalHessians]
/// call must enclose the curvature throughout the box. Missing providers
/// use finite differences for local work and prevent certification.
///
/// # Errors
///
/// Returns the same errors as [spatial_branch_and_bound()] and rejects
/// unsupported callbacks, invalid Hessian shapes or derivative outputs.
pub fn spatial_branch_and_bound_with_callbacks(
    problem: &mut PointProblem<'_, '_>,
    options: &SpatialBranchAndBoundOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut interval_hessians: Option<&mut IntervalHessians<'_>>,
    mut progress: Option<&mut SpatialBranchAndBoundProgressCallback<'_>>,
) -> Result<SpatialBranchAndBoundResult> {
    use OptimizationStatus::*;
    let started = Instant::now();
    options.validate()?;
    validate_search_callbacks(callbacks)?;
    if !problem
        .bounds
        .lower()
        .iter()
        .chain(problem.bounds.upper())
        .all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "spatial_branch_and_bound requires finite bounds".into(),
        ));
    }
    let integers = problem.integer_variables.clone();
    let linear = problem
        .constraints
        .as_ref()
        .and_then(|c| c.linear_rows())
        .cloned();
    let (bounds, initial_point) = if integers.is_empty() {
        if problem.initial_design.nrows() != 1
            || !problem.bounds.contains(problem.initial_design.row(0))
        {
            return Err(DesignOptError::InvalidInput(
                "Supply one finite initial design inside the bounds".into(),
            ));
        }
        if let Some(rows) = &linear {
            rows.validate(problem.bounds.dimension())?;
        }
        (
            problem.bounds.clone(),
            problem.initial_design.row(0).to_owned(),
        )
    } else {
        integer_start(problem)?
    };
    let mut rigorous = callbacks.gradient.is_some()
        && interval_hessians.is_some()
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
        analytic_hessian: interval_hessians.is_some().then_some(0),
        ..Default::default()
    };
    let mut pending = BinaryHeap::from([Node {
        bounds,
        depth: 0,
        lower: f64::NEG_INFINITY,
        order: 0,
    }]);
    let mut finished_lower = f64::INFINITY;
    let mut lower_bound = None;
    let mut upper = f64::INFINITY;
    let mut point = initial_point.clone();
    let mut history = VecDeque::new();
    let mut relaxation_runs = Vec::new();
    let mut local_runs = Vec::new();
    let mut n_iterations = 0;
    let initial_objective_value = evaluate_objective(problem, &point, &ledger)?;
    let mut objective_value = initial_objective_value;
    let initial = if objective_value.is_some() {
        evaluate_constraints(problem, &point, &ledger)?
    } else {
        None
    };
    let tolerance = tolerances(problem);
    let mut final_constraints = None;
    let denied = (MaxEvaluations, "The evaluation budget denied a model call.");
    let (solver_status, message) = 'search: {
        let Some(initial) = initial else {
            break 'search denied;
        };
        let Some(witness) =
            checked_linear_witness(linear.as_ref(), point.view(), &tolerance, initial)
        else {
            objective_value = None;
            break 'search (
                NumericalError,
                "The exact linear violation has no finite representation.",
            );
        };
        if witness.feasible(&tolerance)? {
            upper = initial_objective_value.expect("a complete observation");
        }
        final_constraints = Some(witness);
        while n_iterations < options.max_iterations {
            let node = pending.pop().expect("an open box");
            let start = if node.depth == 0 {
                initial_point.clone()
            } else {
                midpoint(&node.bounds)
            };
            let probes = probe_box(&node.bounds, &start)?;
            let mut original = continuous_problem(problem, node.bounds.clone(), &start);
            let Some((alpha, enclosed)) = shifts(
                &mut original,
                &probes,
                &mut interval_hessians,
                &ledger,
                &mut work,
            )?
            else {
                break 'search denied;
            };
            rigorous &= enclosed;
            let run = solve_shifted(
                &mut original,
                &probes,
                &alpha,
                &options.local_solver,
                callbacks,
                &ledger,
            )?;
            add_local_counts(&mut work, &run.counts);
            relaxation_runs.push(run);
            let proposal = &relaxation_runs
                .last()
                .expect("the latest relaxation")
                .result;
            if proposal.status == MaxEvaluations {
                break 'search (
                    MaxEvaluations,
                    "The evaluation budget interrupted a relaxation.",
                );
            }
            let x = &proposal.point;
            if !node.bounds.contains(x.view()) {
                break 'search (
                    NumericalError,
                    "The relaxation returned a point outside the box.",
                );
            }

            // Re-evaluate the original functions. A shifted value is never an incumbent.
            let Some(cost) = evaluate_objective(&mut original, x, &ledger)? else {
                break 'search denied;
            };
            let Some(rows) = evaluate_constraints(&mut original, x, &ledger)? else {
                break 'search denied;
            };
            let mut consider =
                |design: &Array1<f64>, value: f64, residuals: &ConstraintResiduals| -> Result<()> {
                    if value.is_finite()
                        && value < upper
                        && node.bounds.contains(design.view())
                        && integers.iter().all(|&j| design[j].fract() == 0.0)
                        && residuals.feasible(&tolerance)?
                        && linear_feasible(linear.as_ref(), design.view(), &tolerance)
                    {
                        point = design.clone();
                        objective_value = Some(value);
                        final_constraints = Some(residuals.clone());
                        upper = value;
                    }
                    Ok(())
                };
            consider(x, cost, &rows)?;
            let mut excluded = false;
            let mut node_lower = node.lower;
            if rigorous && cost.is_finite() {
                let derivatives =
                    linearize(&mut original, x, cost, &rows, callbacks, &ledger, &mut work)?;
                if ledger.exhausted() {
                    break 'search denied;
                }
                if let Some(planes) = derivatives {
                    if !rows.inequality.is_empty() || !rows.equality.is_empty() {
                        work.subproblems += 1;
                    }
                    let (bound, empty) = checked_bound(
                        &node.bounds,
                        cost,
                        &rows,
                        &tolerance,
                        planes,
                        linear.as_ref(),
                        &alpha,
                    );
                    excluded = empty;
                    if let Some(bound) = bound {
                        node_lower = node_lower.max(bound);
                    } else if !empty {
                        rigorous = false;
                    }
                } else {
                    rigorous = false;
                }
            } else {
                rigorous = false;
            }

            // A local solve seeks an upper bound with rounded integer coordinates fixed.
            if !excluded {
                let mut rounded = x.clone();
                for &j in &integers {
                    rounded[j] = x[j].round_ties_even();
                }
                let fixed = fixed_bounds(&probes, &rounded, &integers)?;
                let mut local_problem = continuous_problem(&mut original, fixed, &rounded);
                let run = solve_relaxation(
                    &mut local_problem,
                    &options.local_solver,
                    callbacks,
                    &ledger,
                )?;
                add_local_counts(&mut work, &run.counts);
                local_runs.push(run);
                let local = &local_runs.last().expect("the latest local solve").result;
                if let (Some(value), Some(residuals)) =
                    (local.objective_value, local.final_constraints.as_ref())
                {
                    consider(&local.point, value, residuals)?;
                }
                if local.status == MaxEvaluations {
                    break 'search (
                        MaxEvaluations,
                        "The evaluation budget interrupted a local solve.",
                    );
                }
                if (node_lower < upper || !rigorous)
                    && let Some(parts) = children(&node.bounds, &integers)?
                {
                    for (i, bounds) in parts.into_iter().enumerate() {
                        pending.push(Node {
                            bounds,
                            depth: node.depth + 1,
                            lower: node_lower,
                            order: 2 * n_iterations + i + 1,
                        });
                    }
                } else {
                    finished_lower = finished_lower.min(node_lower);
                }
            }
            let minimum = finished_lower.min(pending.peek().map_or(f64::INFINITY, |n| n.lower));
            let contradiction = rigorous
                && (minimum > upper
                    || (upper.is_finite()
                        && node.bounds.contains(point.view())
                        && (excluded || node_lower > upper)));
            rigorous &= !contradiction;
            lower_bound = (rigorous && minimum.is_finite()).then_some(minimum);
            n_iterations += 1;
            if options.retain_history || progress.is_some() {
                let record = SpatialBranchAndBoundIteration {
                    iteration: n_iterations,
                    point: point.clone(),
                    objective_value: objective_value.expect("an observation"),
                    constraints: final_constraints.clone().expect("observed residuals"),
                    bounds: node.bounds,
                    depth: node.depth,
                    open_nodes: pending.len(),
                    alpha,
                    node_bound: (rigorous && !excluded).then_some(node_lower),
                    excluded: excluded && rigorous,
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
            }
            if contradiction {
                break 'search (
                    NumericalError,
                    "The checked lower bound contradicts a feasible observation.",
                );
            }
            let (absolute, relative) = checked_gaps(upper, lower_bound);
            if absolute.is_some_and(|v| v <= options.absolute_gap)
                || relative.is_some_and(|v| v <= options.relative_gap)
            {
                break 'search (Optimal, "The checked global gap meets the tolerance.");
            }
            if pending.is_empty() {
                if rigorous && minimum == f64::INFINITY {
                    break 'search (Infeasible, "Checked constraints exclude every box.");
                }
                break 'search (Stalled, "No box can split further.");
            }
        }
        (MaxIterations, "The search reached the box limit.")
    };
    rigorous &= n_iterations > 0 && lower_bound.is_none_or(|bound| bound <= upper);
    if !rigorous {
        lower_bound = None;
    }
    let (absolute_gap, relative_gap) = checked_gaps(upper, lower_bound);
    let feasible = final_constraints
        .as_ref()
        .map(|rows| rows.feasible(&tolerance))
        .transpose()?;
    let qualified = feasible.map(|valid| {
        qualify_result(
            solver_status,
            solver_status == Optimal,
            QualificationEvidence::Known(valid),
            ledger.exhausted(),
        )
    });
    Ok(SpatialBranchAndBoundResult {
        point,
        objective_value,
        constraint_violation: final_constraints
            .as_ref()
            .map(ConstraintResiduals::violation),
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
        relaxation_runs,
        local_runs,
        bound_rigorous: rigorous,
        lower_bound,
        absolute_gap,
        relative_gap,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}
