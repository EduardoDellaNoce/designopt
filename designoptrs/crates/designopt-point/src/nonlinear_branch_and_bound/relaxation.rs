//! Continuous node solves and model accounting for mixed-integer searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Axis};

use crate::constrained::interior_point::interior_point_with_callbacks;
use crate::constrained::node_derivatives::with_derivatives;
use crate::constrained::{
    ConstrainedCallbacks, ConstraintResiduals, ConstraintTolerances,
    sequential_quadratic_programming_with_callbacks,
};
use crate::workflow::{PointProblem, PointSolver, SolverDetails, run_constrained, run_custom};
use crate::{EvaluationCounts, EvaluationLedger, LocalRunRecord, PointBounds};

pub(crate) fn validate_search_options(
    solver: &PointSolver,
    absolute_gap: f64,
    relative_gap: f64,
    history_stride: usize,
) -> Result<()> {
    let cap = match solver {
        PointSolver::Sqp(o) => {
            o.validate()?;
            o.common.max_evaluations
        }
        PointSolver::InteriorPoint(o) => {
            o.validate()?;
            o.common.max_evaluations
        }
        _ => {
            return Err(DesignOptError::InvalidInput(
                "local_solver must be sqp or interior-point".into(),
            ));
        }
    };
    if cap.is_some() {
        return Err(DesignOptError::InvalidInput(
            "Set max_evaluations on the outer search only".into(),
        ));
    }
    if !absolute_gap.is_finite()
        || absolute_gap < 0.0
        || !relative_gap.is_finite()
        || relative_gap < 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "absolute_gap and relative_gap must be finite and nonnegative".into(),
        ));
    }
    if history_stride == 0 {
        return Err(DesignOptError::InvalidInput(
            "history_stride must be positive".into(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_search_callbacks(callbacks: &ConstrainedCallbacks<'_>) -> Result<()> {
    if callbacks.lagrangian_hessian.is_some()
        || callbacks.hessian.is_some()
        || callbacks.hessian_model != Default::default()
        || callbacks.linear_solver.is_some()
        || callbacks.quadratic_solver.is_some()
        || callbacks.line_search.is_some()
        || callbacks.move_limits.is_some()
        || callbacks.convergence.is_some()
        || callbacks.convergence_tolerance.is_some()
        || callbacks.inner_optimizer.is_some()
        || callbacks.penalty_update.is_some()
        || callbacks.mma_solver.is_some()
    {
        return Err(DesignOptError::InvalidInput(
            "Mixed-integer relaxations accept only gradient and jacobian callbacks".into(),
        ));
    }
    Ok(())
}

/// Tighten integer bounds to the first and last admissible integers.
pub(crate) fn integer_start(problem: &PointProblem<'_, '_>) -> Result<(PointBounds, Array1<f64>)> {
    if problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "At least one integer variable is required".into(),
        ));
    }
    if problem.initial_design.nrows() != 1
        || !problem.bounds.contains(problem.initial_design.row(0))
    {
        return Err(DesignOptError::InvalidInput(
            "Supply one finite initial design inside the bounds".into(),
        ));
    }
    let n = problem.bounds.dimension();
    if let Some(rows) = problem.constraints.as_ref().and_then(|c| c.linear_rows()) {
        rows.validate(n)?;
    }
    let mut lo = problem.bounds.lower().clone();
    let mut hi = problem.bounds.upper().clone();
    let mut start = problem.initial_design.row(0).to_owned();
    let mut used = vec![false; n];
    for &j in &problem.integer_variables {
        if j >= n || used[j] {
            return Err(DesignOptError::InvalidInput(
                "Integer indices must be distinct and below the dimension".into(),
            ));
        }
        used[j] = true;
        const LIMIT: f64 = 9_007_199_254_740_992.0;
        lo[j] = lo[j].ceil();
        hi[j] = hi[j].floor();
        if lo[j] < -LIMIT || hi[j] > LIMIT || lo[j] > hi[j] {
            return Err(DesignOptError::InvalidInput(
                "Integer intervals must contain an integer and lie within [-2^53, 2^53]".into(),
            ));
        }
        start[j] = start[j].round_ties_even().clamp(lo[j], hi[j]);
    }
    Ok((PointBounds::new(lo, hi)?, start))
}

pub(crate) fn fixed_bounds(
    bounds: &PointBounds,
    point: &Array1<f64>,
    integers: &[usize],
) -> Result<PointBounds> {
    let mut lo = bounds.lower().clone();
    let mut hi = bounds.upper().clone();
    for &j in integers {
        lo[j] = point[j];
        hi[j] = point[j];
    }
    PointBounds::new(lo, hi)
}

pub(crate) fn continuous_problem<'a, 'c>(
    source: &'a mut PointProblem<'_, 'c>,
    bounds: PointBounds,
    start: &Array1<f64>,
) -> PointProblem<'a, 'c> {
    PointProblem {
        objective: &mut *source.objective,
        constraints: source.constraints.as_deref_mut(),
        bounds,
        initial_design: start.clone().insert_axis(Axis(0)),
        integer_variables: Vec::new(),
        evaluation_budget: source.evaluation_budget,
    }
}

pub(crate) fn tolerances(problem: &PointProblem<'_, '_>) -> ConstraintTolerances {
    match problem.constraints.as_ref() {
        Some(c) => c.tolerances.clone(),
        None => ConstraintTolerances {
            inequality: Array1::zeros(0),
            equality: Array1::zeros(0),
        },
    }
}

pub(crate) fn evaluate_objective(
    problem: &mut PointProblem<'_, '_>,
    point: &Array1<f64>,
    ledger: &EvaluationLedger,
) -> Result<Option<f64>> {
    let Ok(mut reservation) = ledger.reserve(1, 0) else {
        return Ok(None);
    };
    reservation.begin_objective(1)?;
    let value = problem.objective.evaluate(point.view())?;
    if let Some(c) = problem.constraints.as_ref() {
        c.checked_objective(value)?;
    } else if !value.is_finite() {
        return Err(DesignOptError::Evaluation(
            "The objective must be finite".into(),
        ));
    }
    Ok(Some(value))
}

pub(crate) fn evaluate_constraints(
    problem: &mut PointProblem<'_, '_>,
    point: &Array1<f64>,
    ledger: &EvaluationLedger,
) -> Result<Option<ConstraintResiduals>> {
    let Some(c) = problem.constraints.as_deref_mut() else {
        return Ok(Some(ConstraintResiduals {
            inequality: Array1::zeros(0),
            equality: Array1::zeros(0),
        }));
    };
    let Ok(mut reservation) = ledger.reserve(0, 1) else {
        return Ok(None);
    };
    reservation.begin_constraints(1)?;
    c.evaluate(point.view()).map(Some)
}

/// Use the constrained solver's local stopping rules and the tree's remaining row budget.
pub(crate) fn solve_relaxation(
    problem: &mut PointProblem<'_, '_>,
    solver: &PointSolver,
    callbacks: &mut ConstrainedCallbacks<'_>,
    ledger: &EvaluationLedger,
) -> Result<LocalRunRecord> {
    let start = problem.initial_design.row(0).to_owned();
    let linear = problem
        .constraints
        .as_ref()
        .and_then(|c| c.linear_rows())
        .cloned();
    let bound_only = problem.constraints.is_none();
    let mut local = |counted: &mut PointProblem<'_, '_>| {
        // A bound-only solve checks an internal empty residual once. No user row is needed.
        let remaining = counted.evaluation_budget.total.map(|n| {
            if bound_only && n != 0 {
                n.saturating_add(1)
            } else {
                n
            }
        });
        run_constrained(counted, |objective, start, bounds, constraints| {
            with_derivatives(linear.as_ref(), callbacks, |providers| match solver {
                PointSolver::Sqp(options) => {
                    let mut o = options.clone();
                    o.common.max_evaluations = remaining;
                    sequential_quadratic_programming_with_callbacks(
                        objective,
                        start,
                        bounds,
                        constraints,
                        &o,
                        providers,
                        None,
                    )
                }
                PointSolver::InteriorPoint(options) => {
                    let mut o = options.clone();
                    o.common.max_evaluations = remaining;
                    interior_point_with_callbacks(
                        objective,
                        start,
                        bounds,
                        constraints,
                        &o,
                        providers,
                        None,
                    )
                }
                _ => Err(DesignOptError::InvalidInput(
                    "local_solver must be sqp or interior-point".into(),
                )),
            })
        })
    };
    let mut result = run_custom(problem, &mut local, ledger)?;
    if let SolverDetails::Constrained(details) = &mut result.details {
        result.elapsed_seconds = details.elapsed_seconds;
        if bound_only {
            result.counts.constraints = 0;
            result.counts.constraint_batches = 0;
            details.counts = result.counts;
            for record in &mut details.history {
                record.counts.constraints = 0;
                record.counts.constraint_batches = 0;
            }
        }
    }
    Ok(LocalRunRecord {
        start,
        counts: result.counts,
        result,
    })
}

/// Count each node as a subproblem. Its own result keeps the nested subproblem count.
pub(crate) fn add_local_counts(counts: &mut EvaluationCounts, local: &EvaluationCounts) {
    counts.gradient += local.gradient;
    counts.hessian += local.hessian;
    counts.hessian_vector_products += local.hessian_vector_products;
    counts.subproblems += 1;
    for (total, part) in [
        (&mut counts.analytic_gradient, local.analytic_gradient),
        (&mut counts.analytic_hessian, local.analytic_hessian),
        (
            &mut counts.analytic_constraint_jacobian,
            local.analytic_constraint_jacobian,
        ),
    ] {
        if let Some(n) = part {
            *total.get_or_insert(0) += n;
        }
    }
}

pub(crate) fn tree_counts(ledger: &EvaluationLedger, work: EvaluationCounts) -> EvaluationCounts {
    let rows = ledger.counts();
    EvaluationCounts {
        objective: rows.objective,
        objective_batches: rows.objective_batches,
        constraints: rows.constraints,
        constraint_batches: rows.constraint_batches,
        ..work
    }
}
