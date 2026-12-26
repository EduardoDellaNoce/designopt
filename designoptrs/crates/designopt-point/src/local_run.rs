//! Start a local solver at a design chosen by another method.
//!
//! The local solver receives the remaining row budget. It applies its own limits and
//! checks the bounds, constraints and stopping conditions of its problem. The outer
//! ledger counts each objective and constraint batch as it starts. This keeps the
//! cost of each run available without letting later starts reuse those rows.
//!
//! Local convergence gives no evidence that other starts cannot do better.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, Axis};

use crate::workflow::{
    PointProblem, PointSolver, SolveResult, SolverDetails, SolverSelection, WorkflowOptions,
    run_custom, solve,
};
use crate::{EvaluationBudget, EvaluationCounts, EvaluationLedger};

/// Keep the start, result and cost of one local solve.
#[derive(Clone, Debug)]
pub struct LocalRunRecord {
    /// Design supplied to the local solver, with one coordinate per variable.
    pub start: Array1<f64>,
    /// Local status, evidence and elapsed time. [`SolveResult::details`] holds the retained history.
    /// If the model budget interrupts a callback before the solver returns a result,
    /// the record keeps the start with no objective or feasibility verdict.
    /// The status is `MaxEvaluations`. Zero iterations indicate an unavailable count in this case.
    pub result: SolveResult,
    /// Work of this run alone. The outer ledger already includes its callback rows.
    pub counts: EvaluationCounts,
}

impl PointSolver {
    /// Return whether the solver can run a local search from one supplied design.
    ///
    /// Covariance matrix adaptation uses that design as its initial mean.
    /// Each solver still requires compatible bounds, constraints and options.
    ///
    /// ```
    /// use designopt_point::workflow::PointSolver;
    /// assert!(PointSolver::from_name("nelder-mead").unwrap().is_local());
    /// assert!(!PointSolver::from_name("sampling").unwrap().is_local());
    /// ```
    pub const fn is_local(&self) -> bool {
        self.local_budget().is_some()
    }

    /// Only eligible solvers have a local budget. That budget can be unlimited.
    const fn local_budget(&self) -> Option<EvaluationBudget> {
        let total = match self {
            Self::Sqp(o) => o.common.max_evaluations,
            Self::Slp(o) => o.common.max_evaluations,
            Self::AugmentedLagrangian(o) => o.common.max_evaluations,
            Self::MovingAsymptotes(o) => o.common.max_evaluations,
            Self::FeasibleDirections(o) => o.common.max_evaluations,
            Self::GradientProjection(o) => o.common.max_evaluations,
            Self::PatternSearch(o) => o.search.max_evaluations,
            Self::NelderMead(o) => o.max_evaluations,
            Self::TruncatedNewton(s) => s.options.max_evaluations,
            Self::SpectralProjectedGradient(s) => s.options.max_evaluations,
            Self::PowellConjugateDirections(o) => Some(o.max_evaluations),
            Self::Subplex(o) => Some(o.max_evaluations),
            Self::Cobyla(o) => Some(o.max_evaluations),
            Self::Uobyqa(o) => Some(o.max_evaluations),
            Self::Newuoa(o) => Some(o.max_evaluations),
            Self::Bobyqa(o) => Some(o.max_evaluations),
            Self::Lincoa(o) => Some(o.max_evaluations),
            Self::ImplicitFiltering(o) => Some(o.max_evaluations),
            Self::CovarianceMatrixAdaptation(s) => Some(s.options.max_evaluations),
            Self::SteepestDescent(s) => s.options.max_evaluations,
            Self::ConjugateGradient(s) => s.options.local.max_evaluations,
            Self::QuasiNewton(s) => s.options.local.max_evaluations,
            Self::ModifiedNewton(s) => s.options.local.max_evaluations,
            Self::LimitedMemoryBfgs(s) => s.options.max_evaluations,
            Self::TrustRegion(s) => s.options.max_evaluations,
            _ => return None,
        };
        Some(EvaluationBudget { total })
    }
}

/// Return the solver's own row limit before the outer budget restricts it.
pub(crate) fn local_row_cap(solver: &PointSolver) -> Result<Option<usize>> {
    solver
        .local_budget()
        .map(|budget| budget.total)
        .ok_or_else(|| {
            DesignOptError::InvalidInput(format!(
                "local_solver must name a local scalar solver, got {}",
                solver.as_str()
            ))
        })
}

/// Reject an ineligible solver or invalid settings before the outer method samples starts.
pub(crate) fn validate_local_solver(solver: &PointSolver) -> Result<()> {
    local_row_cap(solver)?;
    solver.check_options()
}

/// Solve from one bounded start with the original callbacks and the outer ledger.
///
/// The ledger supplies the budget of this problem. A transformed problem whose rows
/// differ from model rows uses a separate ledger and charges the model in its callbacks.
/// Invalid starts, invalid solver settings and callback errors propagate to the caller.
pub(crate) fn run_local(
    problem: &mut PointProblem<'_, '_>,
    start: ArrayView1<'_, f64>,
    solver: &PointSolver,
    ledger: &EvaluationLedger,
) -> Result<LocalRunRecord> {
    // The workflow checks the solver options against the local problem.
    local_row_cap(solver)?;
    if !problem.bounds.contains(start) {
        return Err(DesignOptError::InvalidInput(
            "start must be one finite design inside the bounds".into(),
        ));
    }
    // The counted problem borrows the callbacks only during this solve. The caller
    // keeps its original start rows and can inspect the result without further charges.
    let mut local = |counted: &mut PointProblem<'_, '_>| {
        counted.initial_design = start.to_owned().insert_axis(Axis(0));
        solve(
            counted,
            SolverSelection::Native(solver),
            &WorkflowOptions::default(),
        )
    };
    let result = run_custom(problem, &mut local, ledger)?;
    Ok(LocalRunRecord {
        start: start.to_owned(),
        counts: result.counts,
        result,
    })
}

/// Preserve completed local work when the model budget denied a transformed callback.
///
/// A raw model observation cannot establish the local merit or feasibility.
pub(crate) fn denied_local_run(
    start: ArrayView1<'_, f64>,
    counts: EvaluationCounts,
    elapsed_seconds: f64,
) -> LocalRunRecord {
    let mut result = SolveResult::new(start.to_owned(), SolverDetails::Custom);
    result.message = "The model budget denied a batch before the local solver returned.".into();
    result.counts = counts;
    result.elapsed_seconds = elapsed_seconds;
    LocalRunRecord {
        start: start.to_owned(),
        result,
        counts,
    }
}

#[cfg(test)]
#[path = "../tests/unit/local_run.rs"]
mod tests;
