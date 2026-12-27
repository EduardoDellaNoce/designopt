//! Apply the workflow policies of `solve`; the [`crate::workflow`] module docs explain them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::dispatch::{PointProblem, SolveResult, SolverDetails, budget_error};
use crate::accounting::EvaluationLedger;
use crate::constrained::{
    ConstraintCallback, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use crate::results::{QualificationEvidence, qualify_result};
use crate::{Objective, OptimizationStatus, PointBounds};

/// Return bounds moved inward by a constraint back-off, and the smallest back-off.
///
/// Each coordinate moves inward by its back-off `s`, with `d = backoff`:
///
/// | Coordinate | Tightened form | Back-off `s` |
/// | --- | --- | --- |
/// | two finite bounds `lb < ub` | `lb + s <= x <= ub - s` | `min(d, 1/2) * (ub - lb)`, relative to the width |
/// | one finite bound | `lb + d <= x` or `x <= ub - d` | `d`, absolute |
/// | fixed (`lb = ub`) or without a finite bound | unchanged | none |
///
/// The two-sided back-off is computed as `s = share * ub - share * lb` with `share = min(d, 1/2)`,
/// then `lb + s` and `ub - s`. This product form cannot overflow for finite bounds, while the width
/// `ub - lb` could. For `d >= 1/2`, or when rounding makes the moved bounds cross, both bounds
/// become the midpoint `lb / 2 + ub / 2`. The smallest back-off is `s_min = min(d, every
/// two-sided s)`; it is `d` without a two-sided coordinate. A zero back-off returns copies of the
/// bounds and `0.0`. A two-sided bound uses a back-off relative to the width, so a narrow
/// coordinate keeps a feasible interval.
/// [`WorkflowOptions::constraint_backoff`](crate::workflow::WorkflowOptions::constraint_backoff)
/// explains the margin that the back-off gives and its cost.
///
/// Inputs: lower and upper bounds with the rules of [`PointBounds::new`] (matching nonempty
/// vectors, no NaN, ordered, infinite only outward), and the finite nonnegative back-off `d`, in
/// design units for one-sided bounds and as a fraction of the width for two-sided bounds.
/// Output: the tightened lower and upper bounds (`lower <= upper`) and `s_min`, finite and
/// nonnegative.
///
/// # Errors
///
/// `InvalidInput` for a negative or nonfinite `d`, and the errors of [`PointBounds::new`].
pub fn backed_off_bounds(
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    backoff: f64,
) -> Result<(Array1<f64>, Array1<f64>, f64)> {
    if !backoff.is_finite() || backoff < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "constraint_backoff must be finite and nonnegative".into(),
        ));
    }
    PointBounds::new(lower.to_owned(), upper.to_owned())?;
    let mut tightened_lower = lower.to_owned();
    let mut tightened_upper = upper.to_owned();
    if backoff == 0.0 {
        return Ok((tightened_lower, tightened_upper, 0.0));
    }
    let share = backoff.min(0.5);
    let mut smallest = backoff;
    for index in 0..lower.len() {
        let (low, high) = (lower[index], upper[index]);
        match (low.is_finite(), high.is_finite()) {
            (true, true) if low < high => {
                let shift = share * high - share * low;
                let moved_lower = low + shift;
                let moved_upper = high - shift;
                if backoff >= 0.5 || moved_lower > moved_upper {
                    let midpoint = low / 2.0 + high / 2.0;
                    tightened_lower[index] = midpoint;
                    tightened_upper[index] = midpoint;
                } else {
                    tightened_lower[index] = moved_lower;
                    tightened_upper[index] = moved_upper;
                }
                smallest = smallest.min(shift);
            }
            (true, false) => tightened_lower[index] = low + backoff,
            (false, true) => tightened_upper[index] = high - backoff,
            _ => {}
        }
    }
    Ok((tightened_lower, tightened_upper, smallest))
}

/// Hold the tightened problem data of a phase with a constraint back-off.
pub(super) struct Tightening {
    /// Bounds of `backed_off_bounds`.
    pub(super) bounds: PointBounds,
    /// Inequality back-off `d`, positive and finite.
    pub(super) backoff: f64,
    /// Tolerance of every tightened residual: `backoff_tolerance`, or `s_min / 10`.
    pub(super) tolerance: f64,
}

impl Tightening {
    /// Tighten the bounds of a problem with the back-off `backoff` and the optional tolerance.
    ///
    /// Errors: the errors of `backed_off_bounds`.
    pub(super) fn new(
        bounds: &PointBounds,
        backoff: f64,
        backoff_tolerance: Option<f64>,
    ) -> Result<Self> {
        let (lower, upper, smallest) =
            backed_off_bounds(bounds.lower().view(), bounds.upper().view(), backoff)?;
        Ok(Self {
            bounds: PointBounds::new(lower, upper)?,
            backoff,
            tolerance: backoff_tolerance.unwrap_or(smallest / 10.0),
        })
    }
}

/// Shift the inequality residuals of a callback inward by a back-off: `c(x) + d`.
///
/// The equality residuals stay unchanged. An inactive `-inf` and a rejecting `+inf` stay as they
/// are, and NaN stays NaN, so the constraint source above still validates every record. The
/// wrapper forwards the row-batch choice. It wraps the callback that its phase received (the
/// logger, the observer, or the counted callback of an enclosing solve), so a nested back-off
/// adds to an outer one: `(c + d1) + d2 <= 0`.
pub(super) struct ShiftedConstraints<'a> {
    /// Wrapped residual callback.
    callback: &'a mut dyn ConstraintCallback,
    /// Back-off `d` of the inequalities.
    backoff: f64,
}

impl<'a> ShiftedConstraints<'a> {
    /// Wrap `callback` and shift its inequalities by `backoff`.
    pub(super) fn new(callback: &'a mut dyn ConstraintCallback, backoff: f64) -> Self {
        Self { callback, backoff }
    }

    /// Add the back-off to every inequality residual of one record.
    fn shifted(&self, mut residuals: ConstraintResiduals) -> ConstraintResiduals {
        let backoff = self.backoff;
        residuals.inequality.mapv_inplace(|value| value + backoff);
        residuals
    }
}

impl ConstraintCallback for ShiftedConstraints<'_> {
    /// Evaluate one design and shift its inequalities.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        let residuals = self.callback.evaluate(point)?;
        Ok(self.shifted(residuals))
    }

    /// Forward the row-batch choice of the wrapped callback.
    fn accepts_row_batches(&self) -> bool {
        self.callback.accepts_row_batches()
    }

    /// Evaluate one batch and shift the inequalities of every record.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        let records = self.callback.evaluate_rows(points)?;
        Ok(records
            .into_iter()
            .map(|record| self.shifted(record))
            .collect())
    }
}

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

/// Correct cancellation in the original affine rows before accepting a candidate.
/// The direct tree and workflow use the same conservative check at the applicable tolerance.
fn affine_witness(
    rows: &crate::programming::LinearConstraints,
    point: ArrayView1<'_, f64>,
    tolerances: &ConstraintTolerances,
    tolerance: Option<f64>,
) -> Result<ConstraintResiduals> {
    let uniform;
    let limits = if let Some(t) = tolerance {
        uniform = ConstraintTolerances::uniform(
            tolerances.inequality.len(),
            tolerances.equality.len(),
            t,
        )?;
        &uniform
    } else {
        tolerances
    };
    crate::nonlinear_branch_and_bound::checked_linear_witness(
        Some(rows),
        point,
        limits,
        rows.residuals_at(point)?,
    )
    .ok_or_else(|| DesignOptError::Evaluation("linear constraint residuals must be finite".into()))
}

/// Check starts or candidates. Only a callback needs a reservation.
/// A denied batch is an error because the selection needs every verdict.
pub(super) fn required_residuals(
    constraints: &mut NonlinearConstraints<'_>,
    points: ArrayView2<'_, f64>,
    ledger: &EvaluationLedger,
    tolerance: Option<f64>,
) -> Result<Vec<ConstraintResiduals>> {
    if let Some(rows) = constraints.linear_rows() {
        return points
            .rows()
            .into_iter()
            .map(|point| affine_witness(rows, point, &constraints.tolerances, tolerance))
            .collect();
    }
    let mut reservation = ledger.reserve(0, points.nrows()).map_err(budget_error)?;
    constraints.evaluate_channel(points, &mut reservation)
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
            SolverDetails::TruncatedNewton(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::SpectralProjectedGradient(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::PowellConjugateDirections(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Subplex(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Cobyla(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        item.constraints.as_ref(),
                    );
                }
            }
            SolverDetails::Uobyqa(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Newuoa(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Bobyqa(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Lincoa(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        item.constraints.as_ref(),
                    );
                }
            }
            SolverDetails::ImplicitFiltering(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::NonlinearBranchAndBound(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        Some(&item.constraints),
                    );
                }
            }
            SolverDetails::OuterApproximation(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        Some(&item.constraints),
                    );
                }
            }
            SolverDetails::SpatialBranchAndBound(record) => {
                for item in &record.history {
                    push(
                        &item.point,
                        Some(item.objective_value),
                        Some(&item.constraints),
                    );
                }
            }
            SolverDetails::DividingRectangles(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::SimplicialHomology(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::RadialBasis(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::TreeParzenEstimator(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::RandomForest(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::SimulatedAnnealing(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Stogo(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::BasinHopping(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::Multistart(record) => {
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
            SolverDetails::Bayesian(record) => {
                // The incumbent after each iteration. Its residuals enter the batch.
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            // The gradient records hold the merit of each design and no residuals, so the
            // selection evaluates their candidates in the batch.
            SolverDetails::Gradient(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::LimitedMemoryBfgs(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
                }
            }
            SolverDetails::TrustRegion(record) => {
                for item in &record.history {
                    push(&item.point, Some(item.objective_value), None);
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
/// in one batch. A replacement has status `BestFeasibleSelected`, `success == false`, the
/// objective and residuals of its candidate, and no verdict yet: the caller qualifies it.
///
/// Errors: callback errors, and an `Evaluation` error with the denial message when the budget
/// denies the batch. The denied rows run no callback. The denial is an error, not a budget-stop
/// result.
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
        let known = constraints.rows_known() && constraints.linear_rows().is_none();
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
            // A denied batch is an error. Only the final qualification turns a denial into
            // MaxEvaluations.
            let records = required_residuals(constraints, points.view(), ledger, tolerance)?;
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
    /// No evidence: one constraint query decides. This is the rule of an unlimited budget.
    Query,
    /// Check the original domain but retain the observations of the tightened phase.
    Tightened,
    /// The residual record that the result keeps with its design (`final_constraints`) decides
    /// when it has the row widths of the constraint source; otherwise one query decides.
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
/// otherwise `witness` decides when it holds evidence (a finite budget), and one
/// constraint query decides when it holds none. `qualify_result` then sets the status: a converged
/// infeasible design becomes `Infeasible`, and a denied query gives `MaxEvaluations`. With
/// `sticky`, the ledger's denial flag also gives `MaxEvaluations`, so a custom solver that
/// swallowed a denial cannot claim success.
///
/// `constraint_violation` gets the largest of the domain excess and the raw residual excess of
/// the evidence that decided the verdict, and `None` with an unavailable verdict. Outside the
/// domain the witness still adds its excess when the budget rule selects one, but no query runs,
/// so the value is then a lower bound.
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
        // A rounded callback observation can hide a violation after cancellation.
        let witness = if let Some(rows) = constraints.linear_rows()
            && witness != Witness::Tightened
        {
            result.final_constraints = Some(affine_witness(
                rows,
                point,
                &constraints.tolerances,
                tolerance,
            )?);
            Witness::Recorded
        } else {
            witness
        };
        let decided = match witness {
            Witness::Query | Witness::Tightened => None,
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

/// Qualify one design. Direct affine checks do not spend a callback row.
///
/// Output: the verdict (`passes` with `tolerance`) and the raw residual excess, or `None` when the
/// ledger denied the row; then no callback ran.
fn query_point(
    constraints: &mut NonlinearConstraints<'_>,
    point: ArrayView1<'_, f64>,
    ledger: &EvaluationLedger,
    tolerance: Option<f64>,
) -> Result<Option<(bool, f64)>> {
    if let Some(rows) = constraints.linear_rows() {
        let residuals = affine_witness(rows, point, &constraints.tolerances, tolerance)?;
        return Ok(Some((
            passes(&residuals, &constraints.tolerances, tolerance)?,
            residuals.violation(),
        )));
    }
    let Ok(mut reservation) = ledger.reserve(0, 1) else {
        return Ok(None);
    };
    let records = constraints.evaluate_channel(point.insert_axis(Axis(0)), &mut reservation)?;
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
/// `solver_status`, and a denied check gives `MaxEvaluations`.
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
/// (`t` never exceeds a source tolerance). One query decides only when a constrained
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
    if let Some(rows) = constraints.linear_rows() {
        let residuals = affine_witness(
            rows,
            result.point.view(),
            &constraints.tolerances,
            Some(tolerance),
        )?;
        result.constraint_violation = Some(residuals.violation());
        result.final_constraints = Some(residuals);
    }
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
/// constraint query judged with `tolerance` (`passes`); a denied query gives `None`.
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
/// Theory: this is the evidence rule of the accounting boundary for a result without its own
/// witness, and a two-phase result is such a result. The rule matches the returned design
/// by its coordinates only, so it cannot tell which observation the returned phase accepted. Equal
/// coordinates with different verdicts come only from a noisy or stateful model. Then no
/// observation can be chosen safely, and `verdict` gives `None`, so one query decides.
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
    /// the largest raw residual excess of these observations. `None` when there is no such
    /// observation, the verdicts disagree, or the source has no constraints. A record that the source would reject (other widths or a NaN) is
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

    fn allows_positive_infinity(&self) -> bool {
        self.objective.allows_positive_infinity()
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
