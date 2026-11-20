//! Apply the workflow policies of `solve`: best-feasible selection, returned-design checks, and
//! the phase selection of a two-phase solve.
//!
//! Behavior: every policy check that needs residuals reserves its constraint rows on the ledger
//! of the solve before the call, so the budget covers it and `counts` reports it. A denied
//! reservation runs no callback and leaves the verdict unavailable.
//!
//! Theory: a solver's stopping test certifies the design where it stopped. A policy that returns
//! another design must therefore judge that design again, with the constraint tolerances of the
//! problem, and must never report convergence for it.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::dispatch::{PointProblem, SolveResult, SolverDetails, budget_error};
use crate::accounting::EvaluationLedger;
use crate::constrained::{ConstraintResiduals, ConstraintTolerances, NonlinearConstraints};
use crate::results::{QualificationEvidence, qualify_result};
use crate::{OptimizationStatus, PointBounds};

/// One design that the best-feasible selection can return.
struct Candidate {
    /// Evaluated design.
    point: Array1<f64>,
    /// Finite objective observed at the design.
    objective: f64,
    /// Residuals observed with the objective, when a record holds them.
    residuals: Option<ConstraintResiduals>,
}

/// Return whether a design lies inside the bounds and on the integer lattice.
pub(super) fn in_domain(
    point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    integers: &[usize],
) -> bool {
    bounds.contains(point) && integers.iter().all(|&index| point[index].fract() == 0.0)
}

/// Evaluate the residuals of design rows after reserving their constraint rows on the ledger.
///
/// Output: one record per row, or `None` when the ledger denied the rows; then no callback ran.
pub(super) fn counted_residuals(
    constraints: &mut NonlinearConstraints<'_>,
    points: ArrayView2<'_, f64>,
    ledger: &EvaluationLedger,
) -> Result<Option<Vec<ConstraintResiduals>>> {
    if points.nrows() == 0 {
        return Ok(Some(Vec::new()));
    }
    let Ok(mut reservation) = ledger.reserve(0, points.nrows()) else {
        return Ok(None);
    };
    constraints
        .evaluate_channel(points, &mut reservation)
        .map(Some)
}

/// Return whether stored residuals have the widths of the tolerance vectors.
fn same_layout(residuals: &ConstraintResiduals, tolerances: &ConstraintTolerances) -> bool {
    residuals.inequality.len() == tolerances.inequality.len()
        && residuals.equality.len() == tolerances.equality.len()
}

/// Collect the start, the retained history, and the final design of a result as candidates.
///
/// A design without a finite objective is not a candidate. A custom solver gives the start and
/// the final design only. Without `reuse`, no stored residual is kept.
fn candidates(result: &SolveResult, custom: bool, reuse: bool) -> Vec<Candidate> {
    let mut list = Vec::new();
    let mut push =
        |point: &Array1<f64>, objective: Option<f64>, residuals: Option<&ConstraintResiduals>| {
            if let Some(objective) = objective.filter(|value| value.is_finite()) {
                list.push(Candidate {
                    point: point.clone(),
                    objective,
                    residuals: residuals.filter(|_| reuse).cloned(),
                });
            }
        };
    let start_residuals = if custom {
        None
    } else {
        match &result.details {
            SolverDetails::PatternSearch(record) => record.initial_constraints.as_ref(),
            SolverDetails::Population(record) => record
                .initial_population
                .as_ref()
                .and_then(|rows| rows.iter().find(|row| row.point == result.initial_point))
                .map(|row| &row.residuals),
            _ => None,
        }
    };
    push(
        &result.initial_point,
        result.initial_objective_value,
        start_residuals,
    );
    if !custom {
        match &result.details {
            SolverDetails::Constrained(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        Some(&item.constraints),
                    );
                }
            }
            SolverDetails::PatternSearch(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        Some(&item.constraints),
                    );
                }
            }
            SolverDetails::UnconstrainedPatternSearch(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::NelderMead(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Population(record) => {
                for item in &record.history {
                    // The incumbent of a generation: the best feasible member, else the least violation.
                    if let Some(best) = item.best_feasible.as_ref().or(item.best_violation.as_ref())
                    {
                        push(&best.point, best.objective_value, Some(&best.residuals));
                    }
                }
            }
            SolverDetails::Sequential | SolverDetails::Custom => {}
        }
    }
    push(
        &result.point,
        result.objective_value,
        result.final_constraints.as_ref(),
    );
    list
}

/// Return the best feasible candidate when it improves the result or replaces an infeasible design.
///
/// Inputs: the problem with the caller's callbacks, the solver result, whether a custom solver
/// produced it, the residual-reuse switch, and the solve ledger. Output: the result (unchanged or
/// replaced) and `true` after a replacement. The candidates without stored residuals are evaluated
/// in one counted batch. A replacement has status `BestFeasibleSelected`, `success == false`, the
/// objective and residuals of its candidate, and no verdict yet: the caller qualifies it.
///
/// Errors: callback errors, and an `Evaluation` error with the denial message when the budget
/// denies the batch. The denied rows run no callback. DesignOptPy raises
/// `EvaluationBudgetExceededError` at this point, so the denial is not a budget-stop result.
pub(super) fn select_best_feasible(
    problem: &mut PointProblem<'_, '_>,
    mut result: SolveResult,
    custom: bool,
    reuse: bool,
    ledger: &EvaluationLedger,
) -> Result<(SolveResult, bool)> {
    let mut list = candidates(&result, custom, reuse);
    if list.is_empty() {
        return Ok((result, false));
    }
    let final_index = result
        .objective_value
        .filter(|value| value.is_finite())
        .map(|_| list.len() - 1);
    let mut feasible = vec![false; list.len()];
    if let Some(constraints) = problem.constraints.as_deref_mut() {
        let known = constraints.rows_known();
        let missing: Vec<usize> = (0..list.len())
            .filter(|&index| {
                list[index]
                    .residuals
                    .as_ref()
                    .is_none_or(|stored| !known || !same_layout(stored, &constraints.tolerances))
            })
            .collect();
        if !missing.is_empty() {
            let dimension = problem.bounds.dimension();
            let mut points = Array2::zeros((missing.len(), dimension));
            for (row, &index) in missing.iter().enumerate() {
                points.row_mut(row).assign(&list[index].point);
            }
            // A denied batch is an error, as DesignOptPy raises EvaluationBudgetExceededError
            // here. Only the final qualification turns a denial into MaxEvaluations.
            let mut reservation = ledger.reserve(0, points.nrows()).map_err(budget_error)?;
            let records = constraints.evaluate_channel(points.view(), &mut reservation)?;
            for (&index, record) in missing.iter().zip(records) {
                list[index].residuals = Some(record);
            }
        }
        for (flag, candidate) in feasible.iter_mut().zip(&list) {
            let residuals = candidate
                .residuals
                .as_ref()
                .expect("every candidate holds residuals after the batch");
            *flag = residuals.feasible(&constraints.tolerances)?
                && in_domain(
                    candidate.point.view(),
                    &problem.bounds,
                    &problem.integer_variables,
                );
        }
    } else {
        for (flag, candidate) in feasible.iter_mut().zip(&list) {
            *flag = in_domain(
                candidate.point.view(),
                &problem.bounds,
                &problem.integer_variables,
            );
        }
    }
    // The earliest candidate wins a tie, as argmin does.
    let mut best: Option<usize> = None;
    for index in (0..list.len()).filter(|&index| feasible[index]) {
        if best.is_none_or(|current| list[index].objective < list[current].objective) {
            best = Some(index);
        }
    }
    let Some(best) = best else {
        return Ok((result, false));
    };
    let final_feasible = final_index.is_some_and(|index| feasible[index]);
    let final_objective = result.objective_value.unwrap_or(f64::NAN);
    if final_feasible && list[best].objective >= final_objective {
        return Ok((result, false));
    }
    let candidate = list.swap_remove(best);
    result.point = candidate.point;
    result.objective_value = Some(candidate.objective);
    result.final_constraints = candidate.residuals;
    result.status = OptimizationStatus::BestFeasibleSelected;
    result.success = false;
    result.feasible = None;
    result
        .message
        .push_str(" Selected the best retained feasible design.");
    Ok((result, true))
}

/// Qualify the returned design of a custom solver or a best-feasible replacement.
///
/// Rules: no query without an objective value (`feasible = None`); a design outside the bounds or
/// the integer lattice is infeasible without a query; without constraints the domain decides; under
/// a finite budget the recorded `final_constraints` decide; otherwise one counted constraint query
/// decides. `qualify_result` then sets the status: a converged infeasible design becomes
/// `Infeasible`, and a denied query gives `MaxEvaluations`. With `sticky`, the ledger's denial flag
/// also gives `MaxEvaluations`, so a custom solver that swallowed a denial cannot claim success.
pub(super) fn qualify_returned_design(
    problem: &mut PointProblem<'_, '_>,
    mut result: SolveResult,
    ledger: &EvaluationLedger,
    finite_budget: bool,
    sticky: bool,
) -> Result<SolveResult> {
    if result.objective_value.is_none() {
        result.feasible = None;
        result.success = false;
        if sticky && ledger.exhausted() {
            result.status = OptimizationStatus::MaxEvaluations;
        }
        return Ok(result);
    }
    let evidence = if !in_domain(
        result.point.view(),
        &problem.bounds,
        &problem.integer_variables,
    ) {
        QualificationEvidence::Known(false)
    } else if let Some(constraints) = problem.constraints.as_deref_mut() {
        let witness = result.final_constraints.as_ref().filter(|stored| {
            constraints.rows_known() && same_layout(stored, &constraints.tolerances)
        });
        match witness {
            Some(witness) if finite_budget => {
                QualificationEvidence::Known(witness.feasible(&constraints.tolerances)?)
            }
            _ => {
                let point = result.point.view().insert_axis(ndarray::Axis(0));
                match counted_residuals(constraints, point, ledger)? {
                    Some(records) => {
                        QualificationEvidence::Known(records[0].feasible(&constraints.tolerances)?)
                    }
                    None => QualificationEvidence::BudgetDenied,
                }
            }
        }
    } else {
        QualificationEvidence::Known(true)
    };
    let nominal = result.status;
    let qualified = qualify_result(
        nominal,
        result.success,
        evidence,
        sticky && ledger.exhausted(),
    );
    if qualified.status == OptimizationStatus::Infeasible
        && nominal != OptimizationStatus::Infeasible
    {
        result.solver_status = OptimizationStatus::Infeasible;
        result.message = "The final design violates constraints.".into();
    }
    if evidence == QualificationEvidence::BudgetDenied {
        result
            .message
            .push_str(" The evaluation budget denied the final feasibility check.");
    }
    result.status = qualified.status;
    result.success = qualified.success;
    result.feasible = qualified.feasible;
    Ok(result)
}

/// Return the verdict of one phase, and check its design when the phase has none.
///
/// A phase with `feasible` set keeps it. A phase without an objective value has no verdict. The
/// check is the domain test and one counted constraint query; a denied query gives `None`.
pub(super) fn phase_verdict(
    problem: &mut PointProblem<'_, '_>,
    result: &SolveResult,
    ledger: &EvaluationLedger,
) -> Result<Option<bool>> {
    if result.feasible.is_some() {
        return Ok(result.feasible);
    }
    if result.objective_value.is_none() {
        return Ok(None);
    }
    if !in_domain(
        result.point.view(),
        &problem.bounds,
        &problem.integer_variables,
    ) {
        return Ok(Some(false));
    }
    let Some(constraints) = problem.constraints.as_deref_mut() else {
        return Ok(Some(true));
    };
    let point = result.point.view().insert_axis(ndarray::Axis(0));
    Ok(match counted_residuals(constraints, point, ledger)? {
        Some(records) => Some(records[0].feasible(&constraints.tolerances)?),
        None => None,
    })
}

/// Decide whether a two-phase solve returns the refinement design.
///
/// The refinement is returned only when its verdict is true and the search verdict is not true or
/// the refinement objective is at most the search objective. A tie keeps the refinement. Native
/// solvers record no merit policy, so the cost comparison always applies. Neither phase qualified:
/// the search design is returned.
pub(super) fn refinement_is_returned(
    search: &SolveResult,
    search_verdict: Option<bool>,
    refinement: &SolveResult,
    refinement_verdict: Option<bool>,
) -> bool {
    if refinement_verdict != Some(true) {
        return false;
    }
    if search_verdict != Some(true) {
        return true;
    }
    match (refinement.objective_value, search.objective_value) {
        (Some(refined), Some(searched)) => refined <= searched,
        _ => false,
    }
}
