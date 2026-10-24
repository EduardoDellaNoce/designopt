//! Share scalar callback accounting and public-boundary validation between point methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};

use crate::accounting::{EvaluationBudget, EvaluationLedger, EvaluationReservation};
use crate::{EvaluationCounts, PointBounds};

/// Evaluate one scalar objective at one finite design vector.
///
/// Implementations can hold mutable state. Each call evaluates one design.
/// Return an error for callback failure. The selected method defines its accepted scalar domain.
/// Smooth local methods require finite values. Other methods explicitly document rejection and invalid-observation signals.
pub trait Objective {
    /// Evaluate `point`, with one finite coordinate per design dimension, and return its scalar.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64>;
}

impl<F> Objective for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<f64>,
{
    /// Invoke the mutable scalar closure at the supplied design vector.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        self(point)
    }
}

/// Evaluate finite transformed scalars for design rows through their physical callback coordinator.
/// Return one scalar per row, or `None` when the shared ledger denied a physical channel batch.
/// The closure owns physical admission and invocation order. This boundary never reserves physical rows.
pub(crate) type TransformedBatch<'a> =
    dyn FnMut(ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>> + 'a;

/// Select the accounting boundary without changing the physical user objective interface.
enum ScalarSource<'a> {
    /// The adapter admits and records each physical scalar objective invocation.
    Physical(&'a mut dyn Objective),
    /// The batch closure records physical work. This variant counts only its own merit invocations.
    Transformed {
        evaluate: &'a mut TransformedBatch<'a>,
        rows: usize,
        batches: usize,
    },
}

/// Count physical objective rows or inner merit-boundary rows in their separate result scopes.
/// Local derivative counters remain owned by the solver. A merit invocation never adds physical work itself.
pub(crate) struct CountedObjective<'a> {
    source: ScalarSource<'a>,
    /// Physical shared total, or the transformed solver's own merit-row limit. Use remaining for admission planning.
    pub(crate) limit: Option<usize>,
    pub(crate) counts: EvaluationCounts,
    ledger: EvaluationLedger,
}

impl<'a> CountedObjective<'a> {
    /// Start a scalar callback boundary with one shared total objective and constraint row limit.
    pub(crate) fn new(objective: &'a mut dyn Objective, limit: Option<usize>) -> Self {
        Self::with_ledger(
            objective,
            EvaluationLedger::new(EvaluationBudget { total: limit }),
        )
    }

    /// Join existing solver-call accounting, including sibling constraint callbacks and nested probes.
    pub(crate) fn with_ledger(objective: &'a mut dyn Objective, ledger: EvaluationLedger) -> Self {
        Self {
            source: ScalarSource::Physical(objective),
            limit: ledger.budget().total,
            counts: ledger.counts(),
            ledger,
        }
    }

    /// Join shared physical accounting with an independently limited transformed merit boundary.
    ///
    /// The callback accepts design rows and returns matching finite scalars or a physical budget denial.
    /// It owns objective-batch admission followed by constraint-batch admission through the model coordinator.
    /// `own_merit_limit` limits rows sent to this closure; it never marks the shared ledger denied.
    /// The inner result counts merit rows and batches. The outer result reads physical ledger counts.
    pub(crate) fn transformed(
        evaluate: &'a mut TransformedBatch<'a>,
        shared_ledger: EvaluationLedger,
        own_merit_limit: Option<usize>,
    ) -> Self {
        Self {
            source: ScalarSource::Transformed {
                evaluate,
                rows: 0,
                batches: 0,
            },
            limit: own_merit_limit,
            counts: EvaluationCounts::default(),
            ledger: shared_ledger,
        }
    }

    /// Borrow shared physical accounting, including the sticky physical-denial flag.
    /// Transformed closures own physical admission. Their local solvers must use evaluate_batch for complete sweeps.
    pub(crate) fn ledger(&self) -> &EvaluationLedger {
        &self.ledger
    }

    /// Return physical remaining rows, or only the transformed boundary's remaining own merit allowance.
    /// `None` means unlimited in the selected scope. Never divide physical capacity into assumed endpoint pairs.
    pub(crate) fn remaining(&self) -> Option<usize> {
        match &self.source {
            ScalarSource::Physical(_) => self.ledger.remaining(),
            ScalarSource::Transformed { rows, .. } => {
                self.limit.map(|limit| limit.saturating_sub(*rows))
            }
        }
    }

    /// Synchronize the selected boundary's rows and batches without changing local algorithm counters.
    /// Gradient, Hessian, subproblem, and optional analytic attempt counts remain unchanged.
    /// Physical sources report shared work. Transformed sources report their own rows/batches and zero constraint work.
    pub(crate) fn refresh_counts(&mut self) -> EvaluationCounts {
        match &self.source {
            ScalarSource::Physical(_) => {
                let shared = self.ledger.counts();
                self.counts.objective = shared.objective;
                self.counts.constraints = shared.constraints;
                self.counts.objective_batches = shared.objective_batches;
                self.counts.constraint_batches = shared.constraint_batches;
            }
            ScalarSource::Transformed { rows, batches, .. } => {
                self.counts.objective = *rows;
                self.counts.objective_batches = *batches;
                self.counts.constraints = 0;
                self.counts.constraint_batches = 0;
            }
        }
        self.counts
    }

    /// Evaluate one finite scalar. A transformed source invokes its batch closure with exactly one design row.
    /// Return `None` for own-limit or physical-channel denial. Started callbacks stay counted when they fail.
    pub(crate) fn evaluate(&mut self, point: &Array1<f64>) -> Result<Option<f64>> {
        if matches!(&self.source, ScalarSource::Transformed { .. }) {
            return self
                .evaluate_batch(point.view().insert_axis(Axis(0)))
                .map(|values| values.map(|values| values[0]));
        }
        let Ok(mut reservation) = self.ledger.reserve(1, 0) else {
            self.refresh_counts();
            return Ok(None);
        };
        self.evaluate_reserved(point, &mut reservation).map(Some)
    }

    /// Evaluate one scalar using an existing complete-operation reservation without reserving twice.
    /// Consume one admitted objective row directly before invocation. Preserve failed callback work.
    /// A transformed source rejects this path before consuming rows because its closure owns physical admission.
    pub(crate) fn evaluate_reserved(
        &mut self,
        point: &Array1<f64>,
        reservation: &mut EvaluationReservation,
    ) -> Result<f64> {
        if matches!(&self.source, ScalarSource::Transformed { .. }) {
            return Err(DesignOptError::InvalidInput(
                "transformed objectives own physical admission and cannot consume a physical reservation".into(),
            ));
        }
        if !reservation.belongs_to(&self.ledger) {
            return Err(DesignOptError::InvalidInput(
                "objective reservation must belong to the enclosing evaluation ledger".into(),
            ));
        }
        reservation.begin_objective(1)?;
        self.refresh_counts();
        let evaluated = match &mut self.source {
            ScalarSource::Physical(objective) => objective.evaluate(point.view()),
            ScalarSource::Transformed { .. } => {
                unreachable!("transformed sources were rejected before admission")
            }
        };
        self.refresh_counts();
        let value = evaluated?;
        if !value.is_finite() {
            return Err(DesignOptError::Evaluation(
                "objective must return a finite scalar".into(),
            ));
        }
        Ok(value)
    }

    /// Evaluate a complete design matrix in the selected callback scope and return matching finite scalar rows.
    ///
    /// Physical sources admit all objective rows before invoking the native scalar callback once per row.
    /// Transformed sources check only their own merit limit, then call the batch closure once without physical reservation.
    /// The closure admits physical objective rows before physical constraint rows; late denial keeps invoked work charged.
    /// Count transformed rows/batches when the closure starts, including errors or returned physical denial.
    /// Own-limit denial invokes nothing and leaves shared accounting untouched. Empty transformed batches still invoke the closure.
    pub(crate) fn evaluate_batch(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<Array1<f64>>> {
        if let ScalarSource::Transformed {
            evaluate,
            rows,
            batches,
        } = &mut self.source
        {
            let row_count = points.nrows();
            if self
                .limit
                .is_some_and(|limit| row_count > limit.saturating_sub(*rows))
            {
                self.refresh_counts();
                return Ok(None);
            }
            let next_rows = rows.checked_add(row_count).ok_or_else(|| {
                DesignOptError::Numerical("transformed objective row count overflowed".into())
            })?;
            let next_batches = batches.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("transformed objective batch count overflowed".into())
            })?;
            *rows = next_rows;
            *batches = next_batches;
            let evaluated = evaluate(points);
            self.refresh_counts();
            let Some(values) = evaluated? else {
                return Ok(None);
            };
            if values.len() != row_count || values.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "transformed objective must return one finite scalar per design row".into(),
                ));
            }
            return Ok(Some(values));
        }
        let Ok(mut reservation) = self.ledger.reserve(points.nrows(), 0) else {
            self.refresh_counts();
            return Ok(None);
        };
        let mut values = Array1::zeros(points.nrows());
        for (index, point) in points.rows().into_iter().enumerate() {
            values[index] = self.evaluate_reserved(&point.to_owned(), &mut reservation)?;
        }
        Ok(Some(values))
    }
}

/// Expose finite dimension-matching scalar probes and remember hard-budget exhaustion.
/// The flag prevents a callback from certifying convergence after swallowing a budget error.
pub(crate) struct CountedScalar<'a, 'b> {
    calls: &'a mut CountedObjective<'b>,
    dimension: usize,
    exhausted: bool,
}

impl<'a, 'b> CountedScalar<'a, 'b> {
    /// Borrow the solver's objective ledger for probes with the supplied positive design dimension.
    pub(crate) fn new(calls: &'a mut CountedObjective<'b>, dimension: usize) -> Self {
        Self {
            calls,
            dimension,
            exhausted: false,
        }
    }

    /// Report whether any attempted scalar probe crossed the hard cap; rejected calls are not invoked.
    pub(crate) fn exhausted(&self) -> bool {
        self.exhausted || self.calls.ledger.exhausted()
    }
}

impl Objective for CountedScalar<'_, '_> {
    /// Return one finite scalar or an explicit input, model, or shared-budget error.
    /// Custom callbacks own their probe domain; this adapter checks finite matching coordinates.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        if point.len() != self.dimension || point.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "scalar callback probes require matching finite coordinates".into(),
            ));
        }
        match self.calls.evaluate(&point.to_owned())? {
            Some(value) => Ok(value),
            None => {
                self.exhausted = true;
                Err(DesignOptError::Evaluation(
                    "scalar callback probe exceeded the shared callback-row budget".into(),
                ))
            }
        }
    }
}

/// Validate one finite vector against the point domain, including any outward infinite bounds.
pub(crate) fn validate_point(point: ArrayView1<'_, f64>, bounds: &PointBounds) -> Result<()> {
    if point.len() != bounds.dimension() {
        return Err(DesignOptError::InvalidInput(
            "initial_point dimension must match the box".into(),
        ));
    }
    if !box_feasible(point, bounds) {
        return Err(DesignOptError::InvalidInput(
            "initial_point must be finite and inside the box".into(),
        ));
    }
    Ok(())
}

/// Check matching finite coordinates against inclusive bounds. Wrong dimensions return false.
pub(crate) fn box_feasible(point: ArrayView1<'_, f64>, bounds: &PointBounds) -> bool {
    bounds.contains(point)
}

/// Measure the gradient infinity norm after zeroing components blocked by active bounds.
///
/// At a lower bound, a positive derivative has no feasible descent in that coordinate.
/// At an upper bound, a negative derivative has no feasible descent in that coordinate.
/// Every other component keeps its full derivative, even just inside a narrow interval.
/// This is the projection onto feasible tangent directions and retains gradient units.
/// Direct sign and bound comparisons avoid subtracting a rounded gradient step at large designs.
/// Inputs must match the bounds and have finite coordinates and derivatives. Return NaN otherwise.
pub(crate) fn projected_gradient_norm(
    point: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: &PointBounds,
) -> f64 {
    if !bounds.contains(point.view())
        || gradient.len() != point.len()
        || gradient.iter().any(|value| !value.is_finite())
    {
        return f64::NAN;
    }
    point
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if (x <= bounds.lower()[i] && gradient[i] > 0.0)
                || (x >= bounds.upper()[i] && gradient[i] < 0.0)
            {
                0.0
            } else {
                gradient[i].abs()
            }
        })
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
#[path = "../tests/unit/shared_evaluation_behavior.rs"]
mod tests;
