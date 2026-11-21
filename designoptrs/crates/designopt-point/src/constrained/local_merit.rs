//! Minimize a constraint merit with a local gradient method and qualify the returned design.
//!
//! Behavior: [`minimize_merit`] runs the core of steepest descent, conjugate gradient, quasi-Newton,
//! modified Newton, limited-memory BFGS, or trust region on the merit of an [`EvaluationOptions`]
//! policy instead of the raw objective. Every merit row costs one physical objective row and one
//! constraint row, admitted on one evaluation ledger in that channel order. After the core returns,
//! the module decides the physical feasibility of the returned design and reports the qualified
//! status, the physical counts, and the constraint violation.
//!
//! Theory: the merit adds penalty, barrier, multiplier, and weight terms to the objective, so a local
//! method can minimize it with its unconstrained algorithm. A merit minimum can still violate a
//! constraint, because a finite penalty only discourages a violation. The final qualification
//! therefore reads the residuals, never the merit. The merit of each row comes from `merit_record`,
//! the one merit formula of the crate that `ObjectiveEvaluator` also uses, so the merit agrees with
//! the evaluator bit for bit. The rows go through `ModelCalls`, the admission order of the
//! constrained methods: a whole objective batch first, then a whole constraint batch.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};

use super::{ModelCalls, NonlinearConstraints};
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::evaluation::{CountedObjective, validate_point};
use crate::merit::{EvaluationOptions, merit_record};
use crate::results::{ObservationWitness, QualificationEvidence, qualify_result};
use crate::{EvaluationCounts, Objective, OptimizationStatus, PointBounds};

/// Describe the returned design of a local core before final qualification.
pub(crate) struct CoreOutcome {
    /// Returned design, inside the box.
    pub(crate) point: Array1<f64>,
    /// True when the core evaluated a design (its initial evaluation was admitted).
    pub(crate) evaluated: bool,
    /// Nominal solver termination of the core.
    pub(crate) status: OptimizationStatus,
    /// Solver success of the core: verified stationarity inside the box.
    pub(crate) success: bool,
}

/// Hold the qualified result fields of a merit run.
pub(crate) struct MeritQualification {
    /// Public termination after final qualification.
    pub(crate) status: OptimizationStatus,
    /// Solver termination, `Infeasible` after a converged run at a violating design.
    pub(crate) solver_status: OptimizationStatus,
    /// True only for `Converged` at a design whose physical feasibility was verified.
    pub(crate) success: bool,
    /// Box and constraint verdict of the returned design, or `None` without evidence.
    pub(crate) feasible: Option<bool>,
    /// Largest raw excess of the evidence that decided `feasible`, or `None` without evidence.
    pub(crate) constraint_violation: Option<f64>,
    /// Physical objective and constraint rows and batches of the run, final query included.
    pub(crate) counts: EvaluationCounts,
    /// Replacement message for a changed status, or `None` to keep the core message.
    pub(crate) message: Option<&'static str>,
}

impl MeritQualification {
    /// Copy the physical row and batch counts into `counts` and keep its derivative counters.
    pub(crate) fn physical_counts(&self, counts: &mut EvaluationCounts) {
        counts.objective = self.counts.objective;
        counts.objective_batches = self.counts.objective_batches;
        counts.constraints = self.counts.constraints;
        counts.constraint_batches = self.counts.constraint_batches;
    }
}

/// Run a local core on the merit of `evaluation` and qualify the returned design.
///
/// Inputs: the raw scalar objective, the bounds, the constraint source, the total row cap of
/// objective plus constraint rows (`None` for no cap), the merit policy, the core (which receives a
/// transformed counting boundary without its own row limit), and a function that reads the
/// [`CoreOutcome`] of the core result. Output: the core result and its [`MeritQualification`].
///
/// Algorithm:
/// 1. Validate the policy and the tolerances before any model call. A source whose known residual
///    rows are empty is an input error, as for the constrained methods.
/// 2. Evaluate each merit batch through `ModelCalls::evaluate_batch` and `merit_record`. A physical
///    denial returns no merit, so the core stops with `MaxEvaluations` at its last accepted design.
///    Objective rows invoked before a late constraint denial stay counted.
/// 3. The boundary runs in the mode of `CountedObjective::with_infinite_trial_merits`: a `+inf`
///    trial merit stays `+inf` and marks a rejected trial, and a `+inf` probe merit is an
///    `Evaluation` error. It reports the physical ledger counts, so the iteration records of the
///    core show objective and constraint rows.
/// 4. Under a finite cap, keep one `ObservationWitness` (design, merit, verdict, violation) for each
///    evaluated merit row: starts, line-search trials, line endpoints, trust-region trials, and the
///    rows of derivative probe batches. A probe can lie at the returned design (a probe step that
///    reaches the next iterate), and its residuals are evidence of that design as well.
/// 5. Qualify the returned design. Without a design, the evidence is a budget denial. Without a cap,
///    one fresh constraint query decides, as in DesignOptPy. Under a cap, the witnesses at the returned
///    design, from all batches, decide without a row when they agree; conflicting or missing witnesses
///    lead to the fresh query, which the cap can deny. `qualify_result` then sets the statuses and
///    `success`.
///
/// Memory: under a finite cap the run keeps one witness (one design vector and three scalars) for
/// each admitted objective row, so at most `max_evaluations` design vectors until it returns. Without
/// a cap it keeps no witness.
///
/// Limits: the fresh-query rule differs from the conjunction rule of the constrained methods, which
/// also require the accepted witness to be feasible. For a deterministic constraint callback both
/// rules agree. Errors: `InvalidInput` from the policy or the tolerances, `Evaluation` from the
/// callbacks, the merit formula, or an infinite probe merit; and every error of the core.
#[allow(clippy::too_many_arguments)]
pub(crate) fn minimize_merit<R>(
    objective: &mut dyn Objective,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    max_evaluations: Option<usize>,
    evaluation: &EvaluationOptions,
    core: impl FnOnce(&mut CountedObjective<'_>) -> Result<R>,
    outcome: impl FnOnce(&R) -> CoreOutcome,
) -> Result<(R, MeritQualification)> {
    evaluation.validate()?;
    constraints.tolerances.validate()?;
    if constraints.rows_known()
        && constraints.tolerances.inequality.is_empty()
        && constraints.tolerances.equality.is_empty()
    {
        return Err(DesignOptError::InvalidInput(
            "constrained optimization requires at least one residual".into(),
        ));
    }
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: max_evaluations,
        }),
        counts: EvaluationCounts::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let keep_witnesses = max_evaluations.is_some();
    let mut witnesses: Vec<ObservationWitness> = Vec::new();
    let result = {
        let shared = calls.ledger.clone();
        let row_batches = calls.accepts_row_batches();
        let mut batch = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
            for point in points.rows() {
                validate_point(point, bounds)?;
            }
            let Some(values) = calls.evaluate_batch(points)? else {
                return Ok(None);
            };
            let mut merits = Array1::zeros(values.len());
            for (row, (value, residuals)) in values.iter().enumerate() {
                let point = points.row(row);
                let record = merit_record(
                    point,
                    ArrayView1::from(std::slice::from_ref(value)),
                    Some(residuals),
                    evaluation,
                    false,
                )?;
                merits[row] = record.objective;
                // `validate_point` has checked the box, so the residuals decide the verdict.
                // Every row is evidence, also a probe row: as in DesignOptPy, the final check
                // reads the observations of all batches at the returned design.
                if keep_witnesses {
                    witnesses.push(ObservationWitness::new(
                        point.to_owned(),
                        Some(record.objective),
                        residuals.feasible(&calls.constraints.tolerances)?,
                        Some(residuals.violation()),
                    )?);
                }
            }
            Ok(Some(merits))
        };
        let mut counted = CountedObjective::transformed(&mut batch, shared, None, row_batches)
            .with_infinite_trial_merits()
            .with_physical_counts();
        core(&mut counted)?
    };
    let summary = outcome(&result);
    let (evidence, constraint_violation) = if !summary.evaluated {
        (QualificationEvidence::BudgetDenied, None)
    } else {
        match keep_witnesses
            .then(|| witness_verdict(summary.point.view(), &witnesses))
            .flatten()
        {
            Some((verdict, violation)) => (QualificationEvidence::Known(verdict), violation),
            // `constraint_values` checks the box first, so the residuals decide the verdict.
            None => match calls.constraint_values(summary.point.view(), bounds)? {
                Some(residuals) => (
                    QualificationEvidence::Known(
                        residuals.feasible(&calls.constraints.tolerances)?,
                    ),
                    Some(residuals.violation()),
                ),
                None => (QualificationEvidence::BudgetDenied, None),
            },
        }
    };
    let qualified = qualify_result(
        summary.status,
        summary.success,
        evidence,
        calls.ledger.exhausted(),
    );
    let message = if qualified.status == OptimizationStatus::Infeasible {
        Some("The merit met its stopping test, but the returned design violates a constraint.")
    } else if qualified.status == OptimizationStatus::MaxEvaluations
        && summary.status != OptimizationStatus::MaxEvaluations
    {
        Some("The budget denied the constraint evidence of the returned design.")
    } else {
        None
    };
    Ok((
        result,
        MeritQualification {
            status: qualified.status,
            solver_status: qualified.solver_status,
            success: qualified.success,
            feasible: qualified.feasible,
            constraint_violation: qualified.feasible.and(constraint_violation),
            counts: calls.ledger.counts(),
            message,
        },
    ))
}

/// Return the agreed verdict of the witnesses at `point` and their largest violation.
///
/// Output: `None` when no witness matches or when matching witnesses disagree (a noisy or stateful
/// callback); then a fresh query decides. The violation is `None` when no matching witness
/// measured one.
fn witness_verdict(
    point: ArrayView1<'_, f64>,
    witnesses: &[ObservationWitness],
) -> Option<(bool, Option<f64>)> {
    let verdict = crate::observed_feasibility(point, witnesses)?;
    let violation = witnesses
        .iter()
        .filter(|witness| witness.point.view() == point)
        .filter_map(|witness| witness.constraint_violation)
        .reduce(f64::max);
    Some((verdict, violation))
}
