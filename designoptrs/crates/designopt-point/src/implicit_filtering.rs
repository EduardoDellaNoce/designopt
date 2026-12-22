//! Implicit filtering for a bounded objective with noise around a smooth trend.
//!
//! A stencil probes the center in both directions along each free coordinate.
//! Central differences over a wide stencil reduce the effect of small, rapid oscillations.
//! Smaller scales reveal finer features but can amplify noise. The method assumes that
//! individual observations can be compared.
//!
//! The scale is a fraction of each bound width. Clipping shortens a probe near a bound.
//! The difference quotient uses the actual separation, with the center as one end at a bound.
//! The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update estimates inverse curvature from successive
//! gradients at the same scale. Backtracking halves the step and projects each trial into the
//! box. The first trial that improves on the center competes with the best stencil point.
//!
//! A stencil fails when none of its samples improves on the center. A failure halves the
//! scale. Only failure at the minimum scale supports convergence. This test proves neither
//! stationarity nor optimality. Constraints beyond bounds affect comparisons through the
//! merit policy only. The accepted observation supplies the final feasibility evidence.
//!
//! See Gilmore and Kelley (1995), doi:10.1137/0805015, and Kelley, *Implicit Filtering*, chapter 4.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::constrained::{ConstraintResiduals, NonfiniteModelPolicy, NonlinearConstraints};
use crate::differentiation::bfgs_inverse_update;
use crate::evaluation::objective_channel;
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, Objective,
    ObjectiveEvaluation, ObservationWitness, OptimizationStatus, PointBounds,
    QualificationEvidence, qualify_result,
};

/// Controls for [`implicit_filtering`].
#[derive(Clone, Debug)]
pub struct ImplicitFilteringOptions {
    /// First step fraction in `(0, 1]`. Default `0.125`.
    pub initial_scale: f64,
    /// Last step fraction in `(0, initial_scale]`. Default `1e-6`.
    /// Tradeoff: a larger value saves evaluations but can miss nearby improvements.
    pub minimum_scale: f64,
    /// Maximum step halvings after a full step. Default `10`.
    /// Tradeoff: fewer halvings can select a stencil point over a better short step.
    pub max_backtracks: usize,
    /// Maximum number of stencils. Zero evaluates only the start. Default `500`.
    pub max_iterations: usize,
    /// Positive combined objective and constraint row cap, including the start. Default `10_000`.
    pub max_evaluations: usize,
    /// Merit terms. The default compares raw objective values.
    pub evaluation: EvaluationOptions,
    /// Keep iteration records independently of the progress callback. Default `true`.
    pub retain_history: bool,
    /// Positive record spacing. The first and latest iterations also qualify. Default `1`.
    pub history_stride: usize,
    /// Positive cap on the latest selected records. Default `None` keeps all selected records.
    pub history_limit: Option<usize>,
    /// Keep stencil points and merits. Default `false`.
    /// Tradeoff: storage per retained iteration grows quadratically with dimension.
    pub retain_stencil: bool,
}

impl Default for ImplicitFilteringOptions {
    /// Return the defaults stated on the fields.
    fn default() -> Self {
        Self {
            initial_scale: 0.125,
            minimum_scale: 1e-6,
            max_backtracks: 10,
            max_iterations: 500,
            max_evaluations: 10_000,
            evaluation: EvaluationOptions::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_stencil: false,
        }
    }
}

impl ImplicitFilteringOptions {
    /// Check the scale order, row cap, history settings and merit policy before evaluation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if !(self.initial_scale > 0.0 && self.initial_scale <= 1.0) {
            return Err(DesignOptError::InvalidInput(
                "initial_scale must lie in (0, 1].".into(),
            ));
        }
        if !(self.minimum_scale > 0.0 && self.minimum_scale <= self.initial_scale) {
            return Err(DesignOptError::InvalidInput(
                "minimum_scale must lie in (0, initial_scale].".into(),
            ));
        }
        if self.max_evaluations == 0 || self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "max_evaluations, history_stride and a supplied history_limit must be positive."
                    .into(),
            ));
        }
        self.evaluation.validate()
    }
}

/// One completed stencil and the resulting center.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ImplicitFilteringIteration {
    /// One-based iteration number before history thinning.
    pub iteration: usize,
    /// Physical center before the stencil.
    pub starting_point: Array1<f64>,
    /// Physical center after the iteration.
    pub point: Array1<f64>,
    /// Merit of `point`.
    pub objective_value: f64,
    /// Step fraction before any halving.
    pub scale: f64,
    /// Difference gradient at `starting_point` in bound-width units, zero on fixed axes.
    pub gradient: Array1<f64>,
    /// True when the inverse BFGS update ran and passed its curvature and arithmetic checks.
    pub update_applied: bool,
    /// Number of evaluated step lengths.
    pub line_search_evaluations: usize,
    /// Accepted quasi-Newton multiplier. Zero indicates a stencil move or no move.
    pub step_size: f64,
    /// True when no stencil point improved the starting merit.
    pub stencil_failure: bool,
    /// Physical probes in callback order, one per row, when `retain_stencil` is true.
    pub stencil_points: Option<Array2<f64>>,
    /// Merits in probe order when `retain_stencil` is true.
    pub stencil_objectives: Option<Array1<f64>>,
    /// Cumulative work, including completed stencil gradients.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Observe each completed stencil before stop tests. Return true to request a stop.
pub type ImplicitFilteringProgressCallback<'a> =
    dyn FnMut(&ImplicitFilteringIteration) -> bool + 'a;

/// Last accepted center and its evidence.
///
/// `Converged` requires a complete unsuccessful stencil at the minimum scale.
/// A fixed box has an empty stencil. Losing a feasible probe to rounding gives
/// `NoRepresentableProgress`. A nonfinite center merit or gradient gives `NumericalError`.
/// A denied line search keeps the best stencil point without completing the iteration.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ImplicitFilteringResult {
    /// Physical center, or the projected start if its evaluation was denied.
    pub point: Array1<f64>,
    /// Accepted merit. None without a complete initial observation.
    pub objective_value: Option<f64>,
    /// Projected starting design.
    pub initial_point: Array1<f64>,
    /// Initial merit. None without a complete initial observation.
    pub initial_objective_value: Option<f64>,
    /// Residuals from the accepted observation. None without constraints or an observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Final qualified termination reason.
    pub status: OptimizationStatus,
    /// Termination before workflow selection.
    pub solver_status: OptimizationStatus,
    /// True only for convergence at a feasible center.
    pub success: bool,
    /// Feasibility of the accepted center. None without a complete observation.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess. None when feasibility is unavailable.
    pub constraint_violation: Option<f64>,
    /// Explanation of the termination.
    pub message: String,
    /// Number of completed stencils before history thinning.
    pub n_iterations: usize,
    /// Callback work including all probes, trials and completed gradients.
    pub counts: EvaluationCounts,
    /// Total wall-clock seconds.
    pub elapsed_seconds: f64,
    /// Selected iterations in chronological order.
    pub history: Vec<ImplicitFilteringIteration>,
}

/// Minimize a scalar merit over a continuous finite box by implicit filtering.
///
/// The solver clips the finite `initial_point` to `bounds`. Each objective call supplies
/// one value per design. A row-batch callback receives each whole stencil in one call.
/// Optional `constraints` supply the residuals for the merit and final feasibility check.
/// The result keeps the accepted observation, counts and selected history.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid options, a nonfinite bound or width, or an invalid start.
/// Callback and merit policy errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::implicit_filtering::{ImplicitFilteringOptions, implicit_filtering};
/// use ndarray::{ArrayView1, array};
///
/// let mut ripple = |x: ArrayView1<'_, f64>| {
///     Ok((x[0] - 0.3).powi(2) + 1e-6 * (500.0 * x[0]).sin())
/// };
/// let bounds = PointBounds::new(array![0.0], array![1.0])?;
/// let result = implicit_filtering(&mut ripple, array![0.9].view(), &bounds,
///     None, &ImplicitFilteringOptions::default(), None)?;
/// assert!(result.success && (result.point[0] - 0.3).abs() < 0.002);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn implicit_filtering(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &ImplicitFilteringOptions,
    progress: Option<&mut ImplicitFilteringProgressCallback<'_>>,
) -> Result<ImplicitFilteringResult> {
    implicit_filtering_with_budget(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        progress,
        None,
    )
}

/// Apply the remaining workflow budget only after validating the public options.
pub(crate) fn implicit_filtering_with_budget(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    mut constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &ImplicitFilteringOptions,
    mut progress: Option<&mut ImplicitFilteringProgressCallback<'_>>,
    remaining: Option<usize>,
) -> Result<ImplicitFilteringResult> {
    let start = Instant::now();
    options.validate()?;
    let widths = bounds.lengths();
    if widths.iter().any(|w| !w.is_finite()) || initial_point.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "implicit_filtering requires finite bounds, widths and initial_point.".into(),
        ));
    }
    let initial = bounds.clip(initial_point)?;
    let free: Vec<_> = (0..initial.len()).filter(|&i| widths[i] > 0.0).collect();
    let mut scale = if free.is_empty() {
        options.minimum_scale
    } else {
        options.initial_scale
    };
    let ledger = EvaluationLedger::new(EvaluationBudget {
        total: Some(options.max_evaluations.min(remaining.unwrap_or(usize::MAX))),
    });
    let mut evaluate = |points: ArrayView2<'_, f64>| {
        observations(
            objective,
            points,
            constraints.as_deref_mut(),
            &options.evaluation,
            &ledger,
        )
    };
    let mut current =
        evaluate(initial.view().insert_axis(Axis(0)))?.and_then(|mut rows| rows.pop());
    let initial_objective_value = current.as_ref().map(|row| row.objective);
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut gradients = 0;
    let mut model: Option<InverseModel> = None;
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Maximum iterations reached.";

    'iterations: for iteration in 1..=options.max_iterations {
        let Some(center) = current.as_mut() else {
            break;
        };
        let starting_point = center.point.clone();
        let starting_value = center.objective;
        let Some(stencil) = Stencil::new(&starting_point, bounds, &widths, &free, scale) else {
            status = OptimizationStatus::NoRepresentableProgress;
            message = "A stencil step rounded back to its center.";
            break;
        };
        let Some(mut rows) = evaluate(stencil.points.view())? else {
            break;
        };
        let values = Array1::from_iter(rows.iter().map(|r| r.objective));
        let gradient = stencil.gradient(center, &values, &free, &widths);
        gradients += usize::from(!rows.is_empty());
        if !starting_value.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
            status = OptimizationStatus::NumericalError;
            message = "The center merit or stencil gradient is nonfinite.";
            break;
        }

        let best = (0..rows.len())
            .filter(|&i| values[i] < starting_value)
            .min_by(|&i, &j| values[i].partial_cmp(&values[j]).unwrap());
        let mut update_applied = false;
        let mut line_search_evaluations = 0;
        let mut step_size = 0.0;
        if let Some(best) = best {
            // A denied trial must not erase the improving stencil observation.
            *center = rows.swap_remove(best);
            let g = gradient.select(Axis(0), &free);
            let inverse = if let Some(previous) = model.take() {
                let step = Array1::from_iter(
                    free.iter()
                        .map(|&i| (starting_point[i] - previous.point[i]) / widths[i]),
                );
                let change = &g - &previous.gradient;
                if change.iter().all(|v| v.is_finite()) {
                    let (next, applied) =
                        bfgs_inverse_update(&previous.inverse, step.view(), change.view(), 1e-12)?;
                    update_applied = applied;
                    next
                } else {
                    previous.inverse
                }
            } else {
                Array2::eye(free.len())
            };
            let direction = -inverse.dot(&g);
            model = Some(InverseModel {
                inverse,
                point: starting_point.clone(),
                gradient: g,
            });

            // An overflowing direction leaves the finite stencil move in place.
            let mut multiplier = if direction.iter().all(|d| d.is_finite()) {
                1.0
            } else {
                0.0
            };
            let mut last_trial = None;
            for _ in 0..=options.max_backtracks {
                if multiplier == 0.0 {
                    break;
                }
                let mut trial = starting_point.clone();
                for (j, &i) in free.iter().enumerate() {
                    trial[i] = (starting_point[i] + multiplier * direction[j] * widths[i])
                        .clamp(bounds.lower()[i], bounds.upper()[i]);
                }
                if trial == starting_point {
                    break;
                }
                // Several step lengths can project onto the same face.
                if last_trial.as_ref() != Some(&trial) {
                    let Some(mut tested) = evaluate(trial.view().insert_axis(Axis(0)))? else {
                        break 'iterations;
                    };
                    line_search_evaluations += 1;
                    let observed = tested.pop().expect("one trial row");
                    if observed.objective < starting_value {
                        if observed.objective < center.objective {
                            *center = observed;
                            step_size = multiplier;
                        }
                        break;
                    }
                    last_trial = Some(trial);
                }
                multiplier *= 0.5;
            }
        }

        n_iterations = iteration;
        if options.retain_history || progress.is_some() {
            let record = ImplicitFilteringIteration {
                iteration,
                starting_point,
                point: center.point.clone(),
                objective_value: center.objective,
                scale,
                gradient,
                update_applied,
                line_search_evaluations,
                step_size,
                stencil_failure: best.is_none(),
                stencil_points: options.retain_stencil.then_some(stencil.points),
                stencil_objectives: options.retain_stencil.then_some(values),
                counts: EvaluationCounts {
                    gradient: gradients,
                    ..ledger.counts()
                },
                elapsed_seconds: start.elapsed().as_secs_f64(),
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
                status = OptimizationStatus::Stopped;
                message = "Stopped by callback.";
                break;
            }
        }
        if best.is_none() {
            if scale == options.minimum_scale {
                status = OptimizationStatus::Converged;
                message = "No stencil point improved the merit at the minimum scale.";
                break;
            }
            scale = (0.5 * scale).max(options.minimum_scale);
            // Two different scales cannot supply one consistent secant pair.
            model = None;
        }
    }

    if ledger.exhausted() {
        status = OptimizationStatus::MaxEvaluations;
        message = "The evaluation budget denied a callback batch.";
    }
    let (witness, final_constraints) = if let Some(row) = current {
        let feasible = match (&row.constraints, &constraints) {
            (Some(residuals), Some(source)) => residuals.feasible(&source.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "Missing accepted constraint witness.".into(),
                ));
            }
        };
        let violation = row
            .constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation);
        let feasible = feasible && bounds.contains(row.point.view());
        let witness =
            ObservationWitness::new(row.point, Some(row.objective), feasible, Some(violation))?;
        (Some(witness), row.constraints)
    } else {
        (None, None)
    };
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |row| {
            QualificationEvidence::Known(row.feasible)
        });
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        ledger.exhausted(),
    );
    if qualified.status == OptimizationStatus::Infeasible {
        message = "The final design violates constraints.";
    }
    Ok(ImplicitFilteringResult {
        objective_value: witness.as_ref().and_then(|row| row.objective_value),
        constraint_violation: witness.as_ref().and_then(|row| row.constraint_violation),
        point: witness.map_or_else(|| initial.clone(), |row| row.point),
        initial_point: initial,
        initial_objective_value,
        final_constraints,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message: message.into(),
        n_iterations,
        counts: EvaluationCounts {
            gradient: gradients,
            ..ledger.counts()
        },
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}

/// Previous center, gradient on free coordinates and inverse Hessian at this scale.
struct InverseModel {
    point: Array1<f64>,
    gradient: Array1<f64>,
    inverse: Array2<f64>,
}

/// Probe points and row indices for each side. A missing side uses the center at a bound.
struct Stencil {
    points: Array2<f64>,
    left: Vec<Option<usize>>,
    right: Vec<Option<usize>>,
}

impl Stencil {
    /// Build decreasing probes first, then increasing probes. None means a lost direction.
    fn new(
        center: &Array1<f64>,
        bounds: &PointBounds,
        widths: &Array1<f64>,
        free: &[usize],
        scale: f64,
    ) -> Option<Self> {
        let mut left = vec![None; center.len()];
        let mut right = left.clone();
        let mut probes = Vec::new();
        for (side, sign, limits) in [
            (&mut left, -1.0, bounds.lower()),
            (&mut right, 1.0, bounds.upper()),
        ] {
            for &i in free {
                if center[i] == limits[i] {
                    continue;
                }
                let x = (center[i] + sign * scale * widths[i])
                    .clamp(bounds.lower()[i], bounds.upper()[i]);
                if x == center[i] {
                    return None;
                }
                side[i] = Some(probes.len());
                probes.push((i, x));
            }
        }
        let mut points = Array2::zeros((probes.len(), center.len()));
        for (mut row, (axis, x)) in points.rows_mut().into_iter().zip(probes) {
            row.assign(center);
            row[axis] = x;
        }
        Some(Self {
            points,
            left,
            right,
        })
    }

    /// Use the actual normalized separation so clipping and one-sided probes have the right units.
    fn gradient(
        &self,
        center: &ObjectiveEvaluation,
        values: &Array1<f64>,
        free: &[usize],
        widths: &Array1<f64>,
    ) -> Array1<f64> {
        let mut gradient = Array1::zeros(center.point.len());
        for &i in free {
            let end = |index: Option<usize>| {
                index.map_or((center.point[i], center.objective), |row| {
                    (self.points[(row, i)], values[row])
                })
            };
            let (left, f_left) = end(self.left[i]);
            let (right, f_right) = end(self.right[i]);
            gradient[i] = (f_right - f_left) / ((right - left) / widths[i]);
        }
        gradient
    }
}

/// Admit the objective batch before the residual batch. A late denial keeps objective work charged.
fn observations(
    objective: &mut dyn Objective,
    points: ArrayView2<'_, f64>,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    evaluation: &EvaluationOptions,
    ledger: &EvaluationLedger,
) -> Result<Option<Vec<ObjectiveEvaluation>>> {
    if points.nrows() == 0 {
        return Ok(Some(Vec::new()));
    }
    let Ok(mut reservation) = ledger.reserve(points.nrows(), 0) else {
        return Ok(None);
    };
    let values = objective_channel(objective, points, &mut reservation)?;
    let reject = constraints
        .as_ref()
        .is_some_and(|c| c.nonfinite_policy == NonfiniteModelPolicy::Reject);
    if values
        .iter()
        .any(|&v| !(v.is_finite() || reject && v == f64::INFINITY))
    {
        return Err(DesignOptError::Evaluation(
            "objective returned non-finite values".into(),
        ));
    }
    let residuals = if let Some(source) = constraints {
        let Ok(mut reservation) = ledger.reserve(0, points.nrows()) else {
            return Ok(None);
        };
        Some(source.evaluate_channel(points, &mut reservation)?)
    } else {
        None
    };
    let mut rows = Vec::with_capacity(points.nrows());
    for (i, value) in values.iter().enumerate() {
        rows.push(merit_record(
            points.row(i),
            ArrayView1::from(std::slice::from_ref(value)),
            residuals.as_ref().map(|records| &records[i]),
            evaluation,
            false,
        )?);
    }
    Ok(Some(rows))
}
