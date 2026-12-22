//! Powell's derivative-free conjugate-direction method on a finite box.
//!
//! Powell (1964, doi:10.1093/comjnl/7.2.155) minimizes along each direction in a basis.
//! For a positive definite quadratic with Hessian H, directions p and q are conjugate
//! if pᵀHq vanishes. Moving along q then preserves a line minimum along p.
//! The displacement between two line minima along p is itself conjugate to p.
//! This motivates trying the net displacement of a cycle as a new direction.
//!
//! The initial directions are the free coordinate axes scaled by their box widths.
//! Powell's test compares the largest single decrease with a quadratic prediction
//! along the displacement. The fit needs an equally spaced sample beyond the endpoint.
//! If that sample lies outside the box, the basis stays unchanged. Otherwise a passing
//! test proposes replacing the direction of largest decrease. A numerical rank check
//! in box units guards against dependent directions after inexact line minimization.
//! The new direction goes last after a further search along it.
//!
//! [Brent's method](crate::line_search::brent_search) assumes a unimodal line.
//! Noise, multiple minima and active bounds can invalidate the quadratic model.
//! Only the box restricts the steps. Nonlinear constraints affect the merit through
//! the evaluation policy. A small cycle change measures progress without proving stationarity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, Axis};

use crate::constrained::{ConstraintResiduals, NonlinearConstraints};
use crate::evaluation::{objective_channel, validate_point};
use crate::line_search::{BrentOptions, BrentSearchResult, brent_observations};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, Objective,
    ObjectiveEvaluation, ObservationWitness, OptimizationStatus, PointBounds,
    QualificationEvidence, qualify_result,
};

/// Controls for [`powell_conjugate_directions`].
#[derive(Clone, Debug)]
pub struct PowellConjugateDirectionsOptions {
    /// Maximum cycles. Zero evaluates only the start. Default `500`.
    pub max_iterations: usize,
    /// Positive combined objective and nonlinear constraint row cap. Default `10_000`.
    pub max_evaluations: usize,
    /// Positive finite absolute tolerance on the merit change over a complete cycle. Default `1e-10`.
    pub objective_tolerance: f64,
    /// Step and trace controls. A unit step spans a full width on the most active coordinate.
    /// Default [`BrentOptions::default`].
    pub line_search: BrentOptions,
    /// Positive spacing of retained cycles. The first and latest are also selected. Default `1`.
    pub history_stride: usize,
    /// Positive cap on the newest selected cycles. Default `None` keeps all selected cycles.
    pub history_limit: Option<usize>,
    /// Merit controls. [`EvaluationOptions::default`] gives constraint terms zero weight.
    pub evaluation: EvaluationOptions,
}

impl Default for PowellConjugateDirectionsOptions {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            max_evaluations: 10_000,
            objective_tolerance: 1e-10,
            line_search: BrentOptions::default(),
            history_stride: 1,
            history_limit: None,
            evaluation: EvaluationOptions::default(),
        }
    }
}

impl PowellConjugateDirectionsOptions {
    /// Validate the solver, line search and merit controls.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for any field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if self.max_evaluations == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_evaluations must be positive".into(),
            ));
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_stride and history_limit must be positive".into(),
            ));
        }
        if !self.objective_tolerance.is_finite() || self.objective_tolerance <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "objective_tolerance must be finite and positive".into(),
            ));
        }
        self.line_search.validate()?;
        self.evaluation.validate()
    }
}

/// One complete cycle of line minimizations.
#[derive(Clone, Debug, serde::Serialize)]
pub struct PowellConjugateDirectionsIteration {
    /// One-based cycle number.
    pub iteration: usize,
    /// Design at the end of the cycle.
    pub point: Array1<f64>,
    /// Merit at that design.
    pub objective_value: f64,
    /// Accepted observation that supplied the merit and residuals.
    pub evaluation: ObjectiveEvaluation,
    /// Design before the first line search.
    pub starting_point: Array1<f64>,
    /// Merit before the first line search.
    pub starting_objective_value: f64,
    /// Starting basis in physical coordinates. One row per free coordinate.
    pub directions: Array2<f64>,
    /// One search per basis direction and a final displacement search on replacement.
    pub line_searches: Vec<BrentSearchResult>,
    /// Merit one displacement beyond the sweep, or `None` without a probe.
    pub extrapolated_objective: Option<f64>,
    /// Zero-based row removed from the basis, or `None` without replacement.
    pub replaced_direction: Option<usize>,
    /// Cumulative work through this cycle.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve started.
    pub elapsed_seconds: f64,
}

/// Observe each completed cycle and return true to stop before the convergence test.
pub type PowellConjugateDirectionsProgressCallback<'a> =
    dyn FnMut(&PowellConjugateDirectionsIteration) -> bool + 'a;

/// Last accepted design and the evidence for stopping Powell's method.
///
/// `Converged` requires a full cycle with absolute merit change below tolerance.
/// An unfinished Brent search at its iteration limit gives `MaxIterations`.
/// A completed cycle without a finite merit gives `NoFiniteCandidate`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct PowellConjugateDirectionsResult {
    /// Last accepted point, or the start without an observation.
    pub point: Array1<f64>,
    /// Merit at the accepted point. Unavailable if the initial observation was denied.
    pub objective_value: Option<f64>,
    /// Original starting design.
    pub initial_point: Array1<f64>,
    /// Initial merit, if observed.
    pub initial_objective_value: Option<f64>,
    /// Residuals from the accepted observation, without a final callback.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Qualified termination reason.
    pub status: OptimizationStatus,
    /// Solver decision under [`qualify_result`].
    pub solver_status: OptimizationStatus,
    /// True only after convergence with verified feasibility.
    pub success: bool,
    /// Feasibility at the accepted point, if observed.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess, zero without constraints and unavailable without an observation.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stopping decision.
    pub message: String,
    /// Number of complete cycles before history thinning.
    pub n_iterations: usize,
    /// Actual work. `subproblems` counts returned searches, including those at their iteration limit.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds including callbacks.
    pub elapsed_seconds: f64,
    /// Selected cycle records.
    pub history: Vec<PowellConjugateDirectionsIteration>,
}

/// Minimize a scalar merit on a finite box with Powell's conjugate-direction method.
///
/// Supply a finite starting point inside the bounds and finite representable box widths.
/// Optional nonlinear constraints qualify the accepted observation. The progress callback
/// receives each complete cycle, including those omitted from history.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds or start. Evaluation errors pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::powell_conjugate_directions::powell_conjugate_directions;
/// use ndarray::{ArrayView1, array};
/// let bounds = PointBounds::new(array![-4., -4.], array![4., 4.])?;
/// let mut f = |x: ArrayView1<'_, f64>| Ok((x[0] + x[1]).powi(2) + (x[1] - 1.).powi(2));
/// let result = powell_conjugate_directions(&mut f, array![0., 0.].view(), &bounds,
///     None, &Default::default(), None)?;
/// assert!(result.success);
/// assert!((result.point[0] + 1.).abs() < 1e-6 && (result.point[1] - 1.).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn powell_conjugate_directions(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &PowellConjugateDirectionsOptions,
    progress: Option<&mut PowellConjugateDirectionsProgressCallback<'_>>,
) -> Result<PowellConjugateDirectionsResult> {
    powell_conjugate_directions_with_budget(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        progress,
        None,
    )
}

/// Apply a remaining workflow cap after validating the public options.
pub(crate) fn powell_conjugate_directions_with_budget(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    mut constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &PowellConjugateDirectionsOptions,
    mut progress: Option<&mut PowellConjugateDirectionsProgressCallback<'_>>,
    remaining: Option<usize>,
) -> Result<PowellConjugateDirectionsResult> {
    let clock = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
    let widths = bounds.lengths();
    if widths.iter().any(|width| !width.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "powell_conjugate_directions requires finite bounds and widths".into(),
        ));
    }
    let free: Vec<_> = (0..widths.len()).filter(|&i| widths[i] > 0.0).collect();
    let mut basis = Array2::zeros((free.len(), widths.len()));
    for (row, &i) in free.iter().enumerate() {
        basis[[row, i]] = widths[i];
    }

    let cap = remaining.unwrap_or(usize::MAX).min(options.max_evaluations);
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(cap) });
    let mut observe =
        |point: ArrayView1<'_, f64>, records: bool| -> Result<Option<ObjectiveEvaluation>> {
            // Admit each channel separately. A denied constraint leaves its objective row charged.
            let Ok(mut reservation) = ledger.reserve(1, 0) else {
                return Ok(None);
            };
            let row = point.insert_axis(Axis(0));
            let base = objective_channel(objective, row, &mut reservation)?;
            let residuals = if let Some(source) = constraints.as_deref_mut() {
                source.checked_objective(base[0])?;
                let Ok(mut reservation) = ledger.reserve(0, 1) else {
                    return Ok(None);
                };
                source.evaluate_channel(row, &mut reservation)?.pop()
            } else {
                if !base[0].is_finite() {
                    return Err(DesignOptError::Evaluation(
                        "objective must return a finite scalar".into(),
                    ));
                }
                None
            };
            merit_record(
                point,
                base.view(),
                residuals.as_ref(),
                &options.evaluation,
                records,
            )
            .map(Some)
        };
    let mut history = VecDeque::new();
    let mut observation = observe(initial_point, true)?;
    let initial_objective_value = observation.as_ref().map(|record| record.objective);
    let (mut n_iterations, mut subproblems) = (0, 0);
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Reached max_iterations.";
    if let Some(current) = &mut observation {
        'cycles: for iteration in 1..=options.max_iterations {
            let starting_point = current.point.clone();
            let starting_objective_value = current.objective;
            let mut searches = Vec::with_capacity(free.len() + 1);
            let mut largest = 0.0;
            let mut index = 0;
            for (row, direction) in basis.rows().into_iter().enumerate() {
                let before = current.objective;
                if !minimize_line(
                    current,
                    direction,
                    bounds,
                    &options.line_search,
                    |point| observe(point, true),
                    &mut searches,
                    &mut subproblems,
                )? {
                    message = "Brent's search reached its iteration limit.";
                    break 'cycles;
                }
                let decrease = before - current.objective;
                if decrease > largest {
                    (largest, index) = (decrease, row);
                }
            }

            let displacement = &current.point - &starting_point;
            let mut beyond = None;
            if largest > 0.0 && largest.is_finite() && displacement.iter().any(|&v| v != 0.0) {
                // Clipping would spoil the equal spacing of the three samples in Powell's test.
                let probe = &current.point + &displacement;
                if bounds.contains(probe.view()) && probe != current.point {
                    let Some(record) = observe(probe.view(), false)? else {
                        break;
                    };
                    beyond = Some(record.objective);
                }
            }
            let mut replaced_direction = None;
            let directions = if let Some(value) = beyond
                && powell_test(starting_objective_value, current.objective, value, largest)
                && let Some(proposed) = replacement(&basis, index, &displacement, &widths, &free)
            {
                if !minimize_line(
                    current,
                    proposed.row(free.len() - 1),
                    bounds,
                    &options.line_search,
                    |point| observe(point, true),
                    &mut searches,
                    &mut subproblems,
                )? {
                    message = "Brent's search reached its iteration limit.";
                    break;
                }
                replaced_direction = Some(index);
                std::mem::replace(&mut basis, proposed)
            } else {
                basis.clone()
            };

            n_iterations = iteration;
            let record = PowellConjugateDirectionsIteration {
                iteration,
                point: current.point.clone(),
                objective_value: current.objective,
                evaluation: current.clone(),
                starting_point,
                starting_objective_value,
                directions,
                line_searches: searches,
                extrapolated_objective: beyond,
                replaced_direction,
                counts: EvaluationCounts {
                    subproblems,
                    ..ledger.counts()
                },
                elapsed_seconds: clock.elapsed().as_secs_f64(),
            };
            retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |r| r.iteration,
            );
            if progress
                .as_mut()
                .is_some_and(|callback| callback(history.back().expect("latest cycle")))
            {
                status = OptimizationStatus::Stopped;
                message = "Stopped by callback.";
                break;
            }
            if !current.objective.is_finite() {
                status = OptimizationStatus::NoFiniteCandidate;
                message = "No direction produced a finite merit.";
                break;
            }
            if starting_objective_value - current.objective < options.objective_tolerance {
                status = OptimizationStatus::Converged;
                message = "The merit change over a full cycle is below tolerance.";
                break;
            }
        }
    }

    if ledger.exhausted() {
        status = OptimizationStatus::MaxEvaluations;
        message = "The row budget denied an evaluation.";
    }
    let (witness, final_constraints) = if let Some(record) = observation {
        let feasible = match (&constraints, &record.constraints) {
            (Some(source), Some(residuals)) => residuals.feasible(&source.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "The accepted observation lost its constraint values.".into(),
                ));
            }
        };
        let violation = record
            .constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation);
        let witness = ObservationWitness::new(
            record.point,
            Some(record.objective),
            feasible,
            Some(violation),
        )?;
        (Some(witness), record.constraints)
    } else {
        (None, None)
    };
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |w| {
            QualificationEvidence::Known(w.feasible)
        });
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        ledger.exhausted(),
    );
    if qualified.status == OptimizationStatus::Infeasible {
        message =
            "The cycle met its merit tolerance but the accepted design violates a constraint.";
    }
    Ok(PowellConjugateDirectionsResult {
        objective_value: witness.as_ref().and_then(|w| w.objective_value),
        constraint_violation: witness.as_ref().and_then(|w| w.constraint_violation),
        point: witness.map_or_else(|| initial_point.to_owned(), |w| w.point),
        initial_point: initial_point.to_owned(),
        initial_objective_value,
        final_constraints,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message: message.into(),
        n_iterations,
        counts: EvaluationCounts {
            subproblems,
            ..ledger.counts()
        },
        elapsed_seconds: clock.elapsed().as_secs_f64(),
        history: history.into(),
    })
}

/// Commit a confirmed improvement even when the interval needs further refinement.
/// A denied search returns no selection and does not count as a returned subproblem.
fn minimize_line(
    current: &mut ObjectiveEvaluation,
    direction: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &BrentOptions,
    observe: impl FnMut(ArrayView1<'_, f64>) -> Result<Option<ObjectiveEvaluation>>,
    searches: &mut Vec<BrentSearchResult>,
    subproblems: &mut usize,
) -> Result<bool> {
    let Some(search) = brent_observations(
        observe,
        current.point.view(),
        direction,
        1.0,
        -1.0,
        Some(bounds),
        options,
        Some(current.objective),
    )?
    else {
        return Ok(false);
    };
    *subproblems += 1;
    if let Some(accepted) = &search.accepted_evaluation {
        *current = accepted.clone();
    }
    let finished = search.interval_converged;
    searches.push(search);
    Ok(finished)
}

/// Scale all terms by the same factor before the cubic inequality.
fn powell_test(start: f64, end: f64, beyond: f64, largest: f64) -> bool {
    if beyond >= start || ![start, end, beyond, largest].iter().all(|v| v.is_finite()) {
        return false;
    }
    let scale = start.abs().max(end.abs()).max(beyond.abs()).max(largest);
    let decrease = start / scale - end / scale;
    let extrapolated = start / scale - beyond / scale;
    let largest = largest / scale;
    let curvature = 2.0 * decrease - extrapolated;
    2.0 * curvature * (decrease - largest).powi(2) < largest * extrapolated.powi(2)
}

/// Move the old last direction into the vacated row. Test the basis after physical rounding.
fn replacement(
    basis: &Array2<f64>,
    index: usize,
    displacement: &Array1<f64>,
    widths: &Array1<f64>,
    free: &[usize],
) -> Option<Array2<f64>> {
    let length = free
        .iter()
        .map(|&i| (displacement[i] / widths[i]).abs())
        .fold(0.0, f64::max);
    if length == 0.0 {
        return None;
    }
    let n = free.len();
    let mut proposed = basis.clone();
    proposed.row_mut(index).assign(&basis.row(n - 1));
    for &i in free {
        proposed[[n - 1, i]] = (displacement[i] / widths[i]) / length * widths[i];
    }
    let normalized = DMatrix::from_fn(n, n, |row, j| proposed[[row, free[j]]] / widths[free[j]]);
    let singular = normalized.svd(false, false).singular_values;
    let tolerance = singular.max() * n as f64 * f64::EPSILON;
    singular
        .iter()
        .all(|&s| s.is_finite() && s > tolerance)
        .then_some(proposed)
}
