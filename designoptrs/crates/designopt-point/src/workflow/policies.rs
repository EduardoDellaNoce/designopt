//! Apply the workflow policies of `solve`: best-feasible selection, returned-design checks, the
//! phase selection of a two-phase solve, and the verified observations that its final check reads.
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

use std::cell::RefCell;

use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::dispatch::{PointProblem, SolveResult, SolverDetails, budget_error};
use crate::accounting::EvaluationLedger;
use crate::constrained::{
    ConstraintCallback, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use crate::results::{QualificationEvidence, qualify_result};
use crate::{Objective, OptimizationStatus, PointBounds};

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

/// Return the largest raw bound and integer excess of a design, in design units.
///
/// The bound excess of a coordinate is `max(lower - x, x - upper, 0)`; an infinite bound gives
/// zero. A declared integer coordinate adds `|x - round(x)|`. A design inside the domain gives
/// exactly zero, so the value agrees with `in_domain`.
pub(super) fn domain_excess(
    point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    integers: &[usize],
) -> f64 {
    let bound = point
        .iter()
        .zip(bounds.lower().iter().zip(bounds.upper()))
        .map(|(&x, (&lower, &upper))| (lower - x).max(x - upper).max(0.0))
        .fold(0.0, f64::max);
    integers
        .iter()
        .map(|&index| (point[index] - point[index].round()).abs())
        .fold(bound, f64::max)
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

/// Judge residuals with the source tolerances, or with one returned-design tolerance `t`.
///
/// Inputs: the residuals, the tolerance vectors of their source (which fix the widths), and
/// `tolerance`: `None` keeps the source tolerances; `Some(t)` judges every column with `c <= t`
/// and `|h| <= t` (`WorkflowOptions::return_constraint_tolerance`). Output: the verdict.
/// Errors: `Evaluation` for other widths or a NaN residual, as `ConstraintResiduals::feasible`.
pub(super) fn passes(
    residuals: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
    tolerance: Option<f64>,
) -> Result<bool> {
    match tolerance {
        None => residuals.feasible(tolerances),
        Some(value) => residuals.feasible(&ConstraintTolerances::uniform(
            tolerances.inequality.len(),
            tolerances.equality.len(),
            value,
        )?),
    }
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
/// produced it, the residual-reuse switch, the solve ledger, and the residual tolerance of the
/// candidates (`None` for the source tolerances, see `passes`). Output: the result (unchanged or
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
    tolerance: Option<f64>,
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
            *flag = passes(residuals, &constraints.tolerances, tolerance)?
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

/// Name the evidence that decides the residual verdict of a returned design without a new query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Witness {
    /// No evidence: one counted constraint query decides. This is the rule of an unlimited budget.
    Query,
    /// The residual record that the result keeps with its design (`final_constraints`) decides
    /// when it has the row widths of the constraint source; otherwise one counted query decides.
    Recorded,
    /// A verdict that the caller took from other evidence of the design, with the raw residual
    /// excess of that evidence when it is known: for example the agreeing verified observations of
    /// a two-phase solve (`Observations::verdict`).
    Known(bool, Option<f64>),
}

/// Qualify the returned design of a custom solver, a best-feasible replacement, or two phases.
///
/// Rules: no query without an objective value (`feasible = None`); a design outside the bounds or
/// the integer lattice is infeasible without a query; without constraints the domain decides;
/// otherwise `witness` decides when it holds evidence (a finite budget), and one counted
/// constraint query decides when it holds none. `qualify_result` then sets the status: a converged
/// infeasible design becomes `Infeasible`, and a denied query gives `MaxEvaluations`. With
/// `sticky`, the ledger's denial flag also gives `MaxEvaluations`, so a custom solver that
/// swallowed a denial cannot claim success.
///
/// `constraint_violation` gets the largest of the domain excess and the raw residual excess of
/// the evidence that decided the verdict, and `None` with an unavailable verdict. Outside the
/// domain the witness still adds its excess when the budget rule selects one, but no query runs,
/// so the value is then a lower bound, as in DesignOptPy.
///
/// `tolerance` judges the residuals of the recorded witness and of the query (`passes`); a
/// `Witness::Known` verdict was judged by the caller. The domain test stays exact.
pub(super) fn qualify_returned_design(
    problem: &mut PointProblem<'_, '_>,
    mut result: SolveResult,
    ledger: &EvaluationLedger,
    witness: Witness,
    sticky: bool,
    tolerance: Option<f64>,
) -> Result<SolveResult> {
    if result.objective_value.is_none() {
        result.feasible = None;
        result.constraint_violation = None;
        result.success = false;
        if sticky && ledger.exhausted() {
            result.status = OptimizationStatus::MaxEvaluations;
        }
        return Ok(result);
    }
    let point = result.point.view();
    let inside = in_domain(point, &problem.bounds, &problem.integer_variables);
    let domain = domain_excess(point, &problem.bounds, &problem.integer_variables);
    let (evidence, excess) = if let Some(constraints) = problem.constraints.as_deref_mut() {
        // The evidence that the budget rule selects, without a new query.
        let decided = match witness {
            Witness::Query => None,
            Witness::Recorded => match result.final_constraints.as_ref().filter(|stored| {
                constraints.rows_known() && same_layout(stored, &constraints.tolerances)
            }) {
                Some(stored) => Some((
                    passes(stored, &constraints.tolerances, tolerance)?,
                    Some(stored.violation()),
                )),
                None => None,
            },
            Witness::Known(verdict, excess) => Some((verdict, excess)),
        };
        match decided {
            Some((verdict, excess)) => (QualificationEvidence::Known(inside && verdict), excess),
            // Outside the domain no query runs: the design is infeasible already.
            None if !inside => (QualificationEvidence::Known(false), None),
            None => match query_point(constraints, point, ledger, tolerance)? {
                Some((verdict, excess)) => (QualificationEvidence::Known(verdict), Some(excess)),
                None => (QualificationEvidence::BudgetDenied, None),
            },
        }
    } else {
        (QualificationEvidence::Known(inside), None)
    };
    let violation = excess.map_or(domain, |value| domain.max(value));
    apply_verdict(
        &mut result,
        evidence,
        violation,
        sticky && ledger.exhausted(),
    );
    Ok(result)
}

/// Evaluate the residuals of one design in a counted query and judge them.
///
/// Output: the verdict (`passes` with `tolerance`) and the raw residual excess, or `None` when the
/// ledger denied the row; then no callback ran.
fn query_point(
    constraints: &mut NonlinearConstraints<'_>,
    point: ArrayView1<'_, f64>,
    ledger: &EvaluationLedger,
    tolerance: Option<f64>,
) -> Result<Option<(bool, f64)>> {
    let Some(records) = counted_residuals(constraints, point.insert_axis(Axis(0)), ledger)? else {
        return Ok(None);
    };
    Ok(Some((
        passes(&records[0], &constraints.tolerances, tolerance)?,
        records[0].violation(),
    )))
}

/// Set the verdict fields of a result from final evidence.
///
/// Inputs: the result, the evidence, the raw excess of that evidence (used only when the verdict
/// is available), and the sticky denial flag. `qualify_result` sets `status`, `success`, and
/// `feasible`: a converged infeasible design becomes `Infeasible` in `status` and
/// `solver_status`, with the message of DesignOptPy, and a denied check gives `MaxEvaluations`.
fn apply_verdict(
    result: &mut SolveResult,
    evidence: QualificationEvidence,
    violation: f64,
    exhausted: bool,
) {
    let nominal = result.status;
    let qualified = qualify_result(nominal, result.success, evidence, exhausted);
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
    result.constraint_violation = qualified.feasible.map(|_| violation);
}

/// Judge the verdict of a native phase once more with the returned-design tolerance `t`.
///
/// The verdict becomes `native feasible && the witness passes t`. The witness is the residual
/// record that the envelope keeps at `point` (`final_constraints`: the accepted observation of a
/// constrained, pattern-search, or Nelder-Mead run, or the candidate residuals of a population or
/// sampling run). A native `false` and a native `None` stay, so `t` only makes the check stricter
/// (`t` never exceeds a source tolerance). One counted query decides only when a constrained
/// problem has no witness of the design; a denied query gives `MaxEvaluations` and `None`. A
/// nominal `Converged` that fails becomes `Infeasible` in `status` and `solver_status`. Without
/// constraints nothing changes, because the domain tests stay exact. `constraint_violation`
/// keeps the native value after a witness, and takes the query evidence after a query.
pub(super) fn recheck_native(
    problem: &mut PointProblem<'_, '_>,
    mut result: SolveResult,
    ledger: &EvaluationLedger,
    tolerance: f64,
) -> Result<SolveResult> {
    if result.feasible != Some(true) {
        return Ok(result);
    }
    let Some(constraints) = problem.constraints.as_deref_mut() else {
        return Ok(result);
    };
    let witness = result
        .final_constraints
        .as_ref()
        .filter(|stored| constraints.rows_known() && same_layout(stored, &constraints.tolerances));
    let (evidence, violation) = match witness {
        Some(stored) => (
            QualificationEvidence::Known(passes(stored, &constraints.tolerances, Some(tolerance))?),
            result
                .constraint_violation
                .unwrap_or_else(|| stored.violation()),
        ),
        None => match query_point(constraints, result.point.view(), ledger, Some(tolerance))? {
            Some((verdict, excess)) => {
                let domain = domain_excess(
                    result.point.view(),
                    &problem.bounds,
                    &problem.integer_variables,
                );
                (QualificationEvidence::Known(verdict), domain.max(excess))
            }
            None => (QualificationEvidence::BudgetDenied, 0.0),
        },
    };
    apply_verdict(&mut result, evidence, violation, false);
    Ok(result)
}

/// Return the verdict of one phase, and check its design when the phase has none.
///
/// A phase with `feasible` set keeps it: a phase already judged its design with the
/// returned-design tolerance (`recheck_native`, or the check of a custom, replaced, or tightened
/// phase). A phase without an objective value has no verdict. The check is the domain test and one
/// counted constraint query judged with `tolerance` (`passes`); a denied query gives `None`.
pub(super) fn phase_verdict(
    problem: &mut PointProblem<'_, '_>,
    result: &SolveResult,
    ledger: &EvaluationLedger,
    tolerance: Option<f64>,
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
    Ok(
        query_point(constraints, result.point.view(), ledger, tolerance)?
            .map(|(verdict, _)| verdict),
    )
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

/// Keep the verified observations of a two-phase solve: designs whose objective and residuals two
/// matching callback calls observed.
///
/// Behavior: `ObservedObjective` and `ObservedConstraints` report each successful callback call.
/// After each call, when the design rows of the latest objective call equal the design rows of the
/// latest constraint call, every row and its residual record become one verified observation. The
/// match runs after every call, so a later constraint call at the same rows adds its records too. A
/// failed call changes nothing. An objective output without one value per row, or a residual output
/// without one record per row, gives no observation until the next call of that callback. A
/// disabled recorder keeps nothing; `solve` enables it only under a finite budget with constraints.
///
/// Theory: this is the evidence rule of the DesignOptPy accounting boundary for a result without
/// its own witness, and a two-phase result is such a result. The rule matches the returned design
/// by its coordinates only, so it cannot tell which observation the returned phase accepted. Equal
/// coordinates with different verdicts come only from a noisy or stateful model. Then no
/// observation can be chosen safely, and `verdict` gives `None`, so one counted query decides.
/// This set of matched observations is the verified evidence of the solve.
pub(super) struct Observations {
    /// Keep observations. False for an unlimited budget or a problem without constraints.
    enabled: bool,
    /// Design rows of the latest objective call, or `None` after an output of another length.
    objective_rows: Option<Array2<f64>>,
    /// Design rows and residual records of the latest constraint call, or `None` after an output
    /// with another record count.
    constraint_rows: Option<(Array2<f64>, Vec<ConstraintResiduals>)>,
    /// Verified observations, one design and its residual record per entry, in call order.
    verified: Vec<(Array1<f64>, ConstraintResiduals)>,
}

impl Observations {
    /// Start an empty recorder; `enabled == false` keeps nothing.
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            objective_rows: None,
            constraint_rows: None,
            verified: Vec::new(),
        }
    }

    /// Record one successful objective call: its design rows and the length of its output.
    fn objective_called(&mut self, points: ArrayView2<'_, f64>, values: usize) {
        if !self.enabled {
            return;
        }
        self.objective_rows = (values == points.nrows()).then(|| points.to_owned());
        self.capture();
    }

    /// Record one successful constraint call: its design rows and its residual records.
    fn constraints_called(&mut self, points: ArrayView2<'_, f64>, records: &[ConstraintResiduals]) {
        if !self.enabled {
            return;
        }
        self.constraint_rows =
            (records.len() == points.nrows()).then(|| (points.to_owned(), records.to_vec()));
        self.capture();
    }

    /// Keep every row of the latest calls as a verified observation when both calls saw equal rows.
    fn capture(&mut self) {
        let (Some(objective_rows), Some((constraint_rows, records))) =
            (&self.objective_rows, &self.constraint_rows)
        else {
            return;
        };
        if objective_rows != constraint_rows {
            return;
        }
        for (row, record) in constraint_rows.rows().into_iter().zip(records) {
            self.verified.push((row.to_owned(), record.clone()));
        }
    }

    /// Return the residual verdict of `point` when every verified observation of it agrees.
    ///
    /// Inputs: the returned design and the constraint source of the solve. Output:
    /// `Some((verdict, violation))` when at least one verified observation has the coordinates of
    /// `point` and all of them give the same verdict under the source tolerances; `violation` is
    /// the largest raw residual excess of these observations, as DesignOptPy takes the largest
    /// matching excess. `None` when there is no such observation, the verdicts disagree, or the
    /// source has no constraints. A record that the source would reject (other widths or a NaN) is
    /// no evidence. `tolerance` judges the records (`passes`: the source tolerances, or one
    /// returned-design tolerance). The domain test of the design stays with the caller.
    pub(super) fn verdict(
        &self,
        point: ArrayView1<'_, f64>,
        constraints: Option<&NonlinearConstraints<'_>>,
        tolerance: Option<f64>,
    ) -> Option<(bool, f64)> {
        let constraints = constraints.filter(|source| source.rows_known())?;
        let mut seen = [false; 2];
        let mut violation = 0.0_f64;
        for (design, record) in &self.verified {
            if design.view() == point
                && let Ok(feasible) = passes(record, &constraints.tolerances, tolerance)
            {
                seen[usize::from(feasible)] = true;
                violation = violation.max(record.violation());
            }
        }
        match seen {
            [false, true] => Some((true, violation)),
            [true, false] => Some((false, violation)),
            _ => None,
        }
    }
}

/// Report every successful call of an objective to an `Observations` recorder.
///
/// The wrapper forwards `accepts_row_batches`, values, and errors unchanged, so solvers make the
/// same calls as with the wrapped objective.
pub(super) struct ObservedObjective<'a> {
    /// Wrapped objective.
    objective: &'a mut dyn Objective,
    /// Recorder of the solve. No borrow is held during the callback.
    observations: &'a RefCell<Observations>,
}

impl<'a> ObservedObjective<'a> {
    /// Wrap `objective` and report its calls to `observations`.
    pub(super) fn new(
        objective: &'a mut dyn Objective,
        observations: &'a RefCell<Observations>,
    ) -> Self {
        Self {
            objective,
            observations,
        }
    }
}

impl Objective for ObservedObjective<'_> {
    /// Evaluate one design and report it as a one-row call after success.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        let value = self.objective.evaluate(point)?;
        self.observations
            .borrow_mut()
            .objective_called(point.insert_axis(Axis(0)), 1);
        Ok(value)
    }

    /// Forward the row-batch choice of the wrapped objective.
    fn accepts_row_batches(&self) -> bool {
        self.objective.accepts_row_batches()
    }

    /// Evaluate one batch and report its rows and output length after success.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let values = self.objective.evaluate_rows(points)?;
        self.observations
            .borrow_mut()
            .objective_called(points, values.len());
        Ok(values)
    }
}

/// Report every successful call of a residual callback to an `Observations` recorder.
///
/// The wrapper records the raw callback output; the constraint source that wraps it still
/// validates every record. It forwards `accepts_row_batches`, records, and errors unchanged.
pub(super) struct ObservedConstraints<'a> {
    /// Wrapped residual callback.
    constraints: &'a mut dyn ConstraintCallback,
    /// Recorder of the solve. No borrow is held during the callback.
    observations: &'a RefCell<Observations>,
}

impl<'a> ObservedConstraints<'a> {
    /// Wrap `constraints` and report its calls to `observations`.
    pub(super) fn new(
        constraints: &'a mut dyn ConstraintCallback,
        observations: &'a RefCell<Observations>,
    ) -> Self {
        Self {
            constraints,
            observations,
        }
    }
}

impl ConstraintCallback for ObservedConstraints<'_> {
    /// Evaluate one design and report it as a one-row call after success.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        let residuals = self.constraints.evaluate(point)?;
        self.observations
            .borrow_mut()
            .constraints_called(point.insert_axis(Axis(0)), std::slice::from_ref(&residuals));
        Ok(residuals)
    }

    /// Forward the row-batch choice of the wrapped callback.
    fn accepts_row_batches(&self) -> bool {
        self.constraints.accepts_row_batches()
    }

    /// Evaluate one batch and report its rows and records after success.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        let records = self.constraints.evaluate_rows(points)?;
        self.observations
            .borrow_mut()
            .constraints_called(points, &records);
        Ok(records)
    }
}
