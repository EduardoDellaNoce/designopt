//! Share scalar callback accounting and public-boundary validation between point methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1};

use crate::EvaluationCounts;

/// Evaluate one scalar objective at one finite design vector.
///
/// Implementations can hold mutable state. Each call evaluates one design.
/// Return an error for callback failure. The selected method defines its accepted scalar domain.
/// Smooth local methods require finite values. Other methods explicitly document rejection and invalid-observation signals.
pub trait Objective {
    /// Evaluate `point`, with one coordinate per box dimension, and return its scalar.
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

/// Count objective calls before invocation and return None before crossing the hard limit.
pub(crate) struct CountedObjective<'a> {
    pub(crate) objective: &'a mut dyn Objective,
    pub(crate) limit: Option<usize>,
    pub(crate) counts: EvaluationCounts,
}

impl CountedObjective<'_> {
    /// Evaluate one finite point. Return None when the call budget has no remaining slot.
    pub(crate) fn evaluate(&mut self, point: &Array1<f64>) -> Result<Option<f64>> {
        if self
            .limit
            .is_some_and(|limit| self.counts.objective >= limit)
        {
            return Ok(None);
        }
        self.counts.objective += 1;
        let value = self.objective.evaluate(point.view())?;
        if !value.is_finite() {
            return Err(DesignOptError::Evaluation(
                "objective must return a finite scalar".into(),
            ));
        }
        Ok(Some(value))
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
        self.exhausted
    }
}

impl Objective for CountedScalar<'_, '_> {
    /// Return one finite scalar or an explicit input, model, or objective-budget error.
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
                    "scalar callback probe exceeded the enclosing objective budget".into(),
                ))
            }
        }
    }
}

/// Validate one finite vector against the nonempty core box, without modifying caller data.
pub(crate) fn validate_point(point: ArrayView1<'_, f64>, bounds: &DesignBox) -> Result<()> {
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

/// Check finite coordinates against inclusive box bounds after dimension validation.
pub(crate) fn box_feasible(point: ArrayView1<'_, f64>, bounds: &DesignBox) -> bool {
    point
        .iter()
        .enumerate()
        .all(|(i, &x)| x.is_finite() && x >= bounds.lower()[i] && x <= bounds.upper()[i])
}

/// Measure the projected-gradient infinity norm without subtracting a rounded gradient step.
///
/// For a positive derivative, feasible descent is limited by the distance to the lower bound.
/// For a negative derivative, it is limited by the distance to the upper bound.
/// This equals `max(abs(x - clip(x - g)))` in exact arithmetic.
/// Taking the minimum before subtracting coordinates preserves small gradients at large designs.
pub(crate) fn projected_gradient_norm(
    point: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: &DesignBox,
) -> f64 {
    point
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if gradient[i] > 0.0 {
                gradient[i].min(x - bounds.lower()[i])
            } else {
                (-gradient[i]).min(bounds.upper()[i] - x)
            }
        })
        .fold(0.0_f64, f64::max)
}
