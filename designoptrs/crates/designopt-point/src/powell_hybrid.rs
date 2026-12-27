//! Powell's hybrid method for square systems of smooth nonlinear equations.
//!
//! The dogleg path follows steepest descent for the squared norm of the
//! linearized residual. At the minimum along this ray it turns toward the
//! Newton step, or a minimum-norm least-squares step for a singular Jacobian.
//! The path ends there or at the trust radius, whichever comes first.
//! Each variable uses the largest column norm seen at a Jacobian refresh.
//! A zero column starts at unit scale. This shortens steps in sensitive variables.
//!
//! A bound that blocks descent fixes that variable for the step. The solver
//! clips the trial to the box and compares actual and predicted reductions
//! for the clipped displacement. Poor agreement shrinks the radius.
//! Even rejected trials give a residual difference. Broyden's rank-one update
//! matches that difference and preserves the model in perpendicular directions
//! in scaled coordinates. Repeated slow progress triggers a fresh Jacobian,
//! as in the MINPACK hybrid methods (Moré, Garbow and Hillstrom, 1980).
//!
//! A small model gradient can occur near a singular root while some
//! residuals remain large. Only a fresh Jacobian can establish
//! [stationarity](crate::equations). A flat updated model requests a refresh.
//! Clipping or dependent equations can cause a stall. A system without a
//! root need not have a stationary point.
//!
//! ```
//! use designopt_point::{EquationProblem, powell_hybrid::powell_hybrid};
//! use ndarray::{ArrayView1, array};
//!
//! let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2) - 2.0]);
//! let mut problem = EquationProblem::new(
//!     &mut residual, array![1.0], None, None, Default::default(),
//! )?;
//! let result = powell_hybrid(&mut problem, &Default::default(), None)?;
//! assert!(result.success && (result.point[0] - 2.0_f64.sqrt()).abs() < 1e-8);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2};

use crate::differentiation::projected_gradient;
use crate::equations::{
    EquationEvaluator, EquationOptions, EquationProblem, EquationResult, residual_norm,
};
use crate::least_squares::{gauss_newton_step, next_radius, small_step};
use crate::results::retain_record;
use crate::{EvaluationCounts, OptimizationStatus};

/// Scaled trust-region and Jacobian controls for [`powell_hybrid`].
#[derive(Clone, Debug)]
pub struct PowellHybridOptions {
    /// Tolerances, work limits and diagnostics. Defaults to [`EquationOptions`].
    pub common: EquationOptions,
    /// Positive finite initial Euclidean radius in scaled coordinates. Default 1.
    pub initial_radius: f64,
    /// Finite upper limit on the radius, at least `initial_radius`. Default 1e8.
    pub maximum_radius: f64,
    /// Accept a reduction ratio above this value in (0, 0.25). Default 1e-4.
    /// Roots always qualify. Identical residuals with a predicted decrease within
    /// roundoff also qualify if the checked projected gradient norm decreases.
    pub acceptance_threshold: f64,
    /// Refresh after this many consecutive slow trials. Positive. Default 2.
    /// A slow trial reduces the squared residual norm by less than 0.1% or
    /// gives a ratio below 0.25. Tradeoff: a longer interval saves Jacobian
    /// evaluations but can prolong poor steps.
    pub restart_after: usize,
}

impl Default for PowellHybridOptions {
    fn default() -> Self {
        Self {
            common: EquationOptions::default(),
            initial_radius: 1.0,
            maximum_radius: 1e8,
            acceptance_threshold: 1e-4,
            restart_after: 2,
        }
    }
}

impl PowellHybridOptions {
    /// Check all options before evaluating the system.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        if !self.initial_radius.is_finite() || self.initial_radius <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "initial_radius must be finite and positive.".into(),
            ));
        }
        if !self.maximum_radius.is_finite() || self.maximum_radius < self.initial_radius {
            return Err(DesignOptError::InvalidInput(
                "maximum_radius must be finite and at least initial_radius.".into(),
            ));
        }
        if !(0.0 < self.acceptance_threshold && self.acceptance_threshold < 0.25) {
            return Err(DesignOptError::InvalidInput(
                "acceptance_threshold must lie strictly between zero and 0.25.".into(),
            ));
        }
        if self.restart_after == 0 {
            return Err(DesignOptError::InvalidInput(
                "restart_after must be positive.".into(),
            ));
        }
        Ok(())
    }
}

/// One dogleg trial and the design retained after the acceptance test.
#[derive(Clone, Debug, serde::Serialize)]
pub struct PowellHybridIteration {
    /// One-based trial number.
    pub iteration: usize,
    /// Retained design.
    pub point: Array1<f64>,
    /// Residual infinity norm at the retained design.
    pub objective_value: f64,
    /// Design before the trial.
    pub starting_point: Array1<f64>,
    /// Residuals at the starting design.
    pub residuals: Array1<f64>,
    /// Starting model matrix, absent when derivative retention is off.
    pub jacobian: Option<Array2<f64>>,
    /// True for a fresh Jacobian. False for a Broyden update.
    pub jacobian_refreshed: bool,
    /// Positive diagonal factors that multiply the displacement.
    pub scale: Array1<f64>,
    /// Scaled Euclidean radius before the trial.
    pub trust_radius: f64,
    /// Scaled Euclidean radius after the trial.
    pub next_trust_radius: f64,
    /// Evaluated design, including rejected trials.
    pub trial_point: Array1<f64>,
    /// Observed residuals at the trial design.
    pub trial_residuals: Array1<f64>,
    /// Actual reduction divided by predicted reduction, absent without a predicted decrease.
    pub agreement_ratio: Option<f64>,
    /// Checked projected gradient norm at a tied trial, absent without a tie check.
    pub trial_gradient_norm: Option<f64>,
    /// True if the trial became the retained design.
    pub step_accepted: bool,
    /// Cumulative work through this trial.
    pub counts: EvaluationCounts,
    /// Seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Return true to stop after observing a completed trial.
pub type PowellHybridProgressCallback<'a> = dyn FnMut(&PowellHybridIteration) -> bool + 'a;

fn norm(x: &Array1<f64>) -> f64 {
    x.iter().fold(0.0_f64, |n, &xi| n.hypot(xi))
}

/// Trace the dogleg in scaled free coordinates without forming normal equations.
pub(crate) fn dogleg(
    model: &Array2<f64>,
    residuals: &Array1<f64>,
    radius: f64,
) -> Option<Array1<f64>> {
    if model.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let (newton, _) = gauss_newton_step(model, residuals, (0..model.ncols()).collect())?;
    let newton_length = norm(&newton);
    if !newton_length.is_finite() {
        return None;
    }
    if newton_length <= radius {
        return Some(newton);
    }

    // Along the unit descent direction d, the model minimum has length ||g|| / ||J d||².
    let gradient = model.t().dot(residuals);
    let slope = norm(&gradient);
    if slope == 0.0 || !slope.is_finite() {
        return None;
    }
    let direction = gradient / -slope;
    let speed = norm(&model.dot(&direction));
    let length = (slope / speed) / speed;
    if !speed.is_finite() || !length.is_finite() {
        return None;
    }
    if length >= radius {
        return Some(direction * radius);
    }

    // Intersect the second leg with the unit sphere. Rationalizing the positive
    // quadratic root avoids cancellation when the turn is close to the sphere.
    let turn = direction * length;
    let mut leg = newton - &turn;
    let distance = norm(&leg);
    if distance == 0.0 || !distance.is_finite() {
        return None;
    }
    leg /= distance;
    let projection = (&turn / radius).dot(&leg).max(0.0);
    let gap = ((radius - length) / radius) * (1.0 + length / radius);
    let fraction = gap / ((projection * projection + gap).sqrt() + projection);
    Some(turn + leg * (radius * fraction))
}

/// Find a root with scaled dogleg steps and Broyden updates.
///
/// The [`EquationProblem`] supplies the initial design, bounds and residual callbacks.
/// The [`EquationResult`] counts each dogleg attempt as one subproblem, including
/// a trial denied by the budget. The optional `progress` callback observes each
/// completed trial before the stopping tests.
///
/// # Errors
///
/// Returns an error for invalid options or callback outputs. Propagates
/// callback and numerical differentiation errors.
pub fn powell_hybrid(
    problem: &mut EquationProblem<'_>,
    options: &PowellHybridOptions,
    mut progress: Option<&mut PowellHybridProgressCallback<'_>>,
) -> Result<EquationResult<PowellHybridIteration>> {
    options.validate()?;
    let started = Instant::now();
    let common = &options.common;
    let bounds = problem.design_bounds().clone();
    let mut point = problem.initial_design().clone();
    let mut evaluator = EquationEvaluator::new(problem, common);
    let mut history = VecDeque::new();
    let Some(mut residuals) = evaluator.residual(&point)? else {
        return Ok(evaluator.result(
            point,
            None,
            None,
            OptimizationStatus::MaxEvaluations,
            "The budget denied the initial residual.",
            0,
            history,
            started,
            0,
        ));
    };
    let initial_value = residual_norm(&residuals);
    let mut value = initial_value;
    let mut radius = options.initial_radius;
    let mut scale = Array1::<f64>::zeros(point.len());
    let mut completed = 0;
    let mut subproblems = 0;
    let mut slow = 0;
    let mut stagnant = false;
    let mut updated_model = None;
    let mut checked_trial = None;
    let limit = (
        OptimizationStatus::MaxIterations,
        "Maximum iterations reached.",
    );
    let denied = (
        OptimizationStatus::MaxEvaluations,
        "The evaluation budget denied a residual.",
    );
    let failed = (
        OptimizationStatus::NumericalError,
        "The scaled dogleg solve failed.",
    );

    let (status, message) = loop {
        if value <= common.residual_tolerance {
            break (
                OptimizationStatus::Converged,
                "Every residual is within tolerance.",
            );
        }
        if completed >= common.max_iterations && !stagnant && checked_trial.is_none() {
            break limit;
        }

        // Only a freshly checked Jacobian can establish residual stationarity.
        let (mut jacobian, checked_norm) = if let Some(model) = updated_model.take() {
            (model, None)
        } else {
            let (matrix, norm) = if let Some(check) = checked_trial.take() {
                check
            } else {
                let Some((matrix, norm)) = evaluator.jacobian(&point, &residuals, false)? else {
                    break denied;
                };
                let Some(norm) = norm else {
                    break (
                        OptimizationStatus::NumericalError,
                        "The projected residual gradient is unavailable.",
                    );
                };
                (matrix, norm)
            };
            if norm <= common.gradient_tolerance {
                break (
                    OptimizationStatus::ResidualStationary,
                    "The projected residual gradient is small at a non-root.",
                );
            }
            if completed >= common.max_iterations {
                break limit;
            }
            if stagnant {
                break (
                    OptimizationStatus::Stalled,
                    "The small step left a nonstationary design.",
                );
            }
            for (factor, column) in scale.iter_mut().zip(matrix.columns()) {
                let length = column.iter().fold(0.0_f64, |n, &x| n.hypot(x));
                *factor = factor.max(length);
                if *factor == 0.0 {
                    *factor = 1.0;
                }
            }
            if scale.iter().any(|d| !d.is_finite()) {
                break (
                    OptimizationStatus::NumericalError,
                    "A Jacobian column norm overflowed.",
                );
            }
            slow = 0;
            (matrix, Some(norm))
        };

        // A flat or unusable Broyden model requests a refresh before another solve.
        let gradient = jacobian.t().dot(&residuals);
        let (projected, blocked) = projected_gradient(&point, &gradient, &bounds);
        if gradient.iter().any(|g| !g.is_finite()) || projected.iter().all(|&g| g == 0.0) {
            if checked_norm.is_none() {
                continue;
            }
            break (
                OptimizationStatus::NumericalError,
                "The model gradient cannot resolve the checked descent direction.",
            );
        }

        let free: Vec<usize> = (0..point.len())
            .filter(|&j| !blocked[j] && bounds.lower()[j] < bounds.upper()[j])
            .collect();
        subproblems += 1;
        let model = Array2::from_shape_fn((point.len(), free.len()), |(i, k)| {
            jacobian[(i, free[k])] / scale[free[k]]
        });
        let Some(step) = dogleg(&model, &residuals, radius) else {
            break failed;
        };
        let mut trial = point.clone();
        for (&j, &s) in free.iter().zip(&step) {
            trial[j] += s / scale[j];
        }
        if trial.iter().any(|x| !x.is_finite()) {
            break failed;
        }
        let trial = bounds.clip(trial.view())?;
        let displacement = &trial - &point;
        let scaled = &scale * &displacement;
        let length = norm(&scaled);
        let change = jacobian.dot(&displacement);
        if !length.is_finite() || change.iter().any(|x| !x.is_finite()) {
            break failed;
        }
        if length == 0.0 {
            if checked_norm.is_none() {
                continue;
            }
            break (
                OptimizationStatus::Stalled,
                "The dogleg step cannot change the nonstationary design.",
            );
        }

        let Some(observed) = evaluator.residual(&trial)? else {
            break denied;
        };
        let trial_value = residual_norm(&observed);

        // A common scale avoids squaring large residuals. The difference
        // of squares retains small changes in the Euclidean norm.
        let unit = value.max(trial_value).max(residual_norm(&change));
        let base = &residuals / unit;
        let target = &observed / unit;
        let delta = &change / unit;
        let predicted = -delta.dot(&(&base * 2.0 + &delta));
        let actual = (&base - &target).dot(&(&base + &target));
        let ratio = (predicted > 0.0).then(|| actual / predicted);
        let agreement = ratio.unwrap_or(0.0);
        if !agreement.is_finite() {
            break (
                OptimizationStatus::NumericalError,
                "The reduction ratio overflowed.",
            );
        }
        let mut accepted =
            trial_value <= common.residual_tolerance || agreement > options.acceptance_threshold;
        let mut next = next_radius(radius, options.maximum_radius, length, agreement);

        // Rounding can hide a decrease. Compare checked gradients at both
        // observations and reuse the trial check if it wins.
        let squared = base.dot(&base);
        let tied =
            predicted > 0.0 && predicted <= 4.0 * f64::EPSILON * squared && observed == residuals;
        let mut trial_gradient_norm = None;
        if tied && let Some(norm) = checked_norm {
            let Some((matrix, trial_norm)) = evaluator.jacobian(&trial, &observed, false)? else {
                break denied;
            };
            let Some(trial_norm) = trial_norm else {
                break (
                    OptimizationStatus::NumericalError,
                    "The trial residual gradient is unavailable.",
                );
            };
            trial_gradient_norm = Some(trial_norm);
            if trial_norm < norm {
                accepted = true;
                checked_trial = Some((matrix, trial_norm));
                next = radius;
            }
        }

        completed += 1;
        let record = PowellHybridIteration {
            iteration: completed,
            point: if accepted {
                trial.clone()
            } else {
                point.clone()
            },
            objective_value: if accepted { trial_value } else { value },
            starting_point: point.clone(),
            residuals: residuals.clone(),
            jacobian: common.retain_derivatives.then(|| jacobian.clone()),
            jacobian_refreshed: checked_norm.is_some(),
            scale: scale.clone(),
            trust_radius: radius,
            next_trust_radius: next,
            trial_point: trial.clone(),
            trial_residuals: observed.clone(),
            agreement_ratio: ratio,
            trial_gradient_norm,
            step_accepted: accepted,
            counts: EvaluationCounts {
                subproblems,
                ..evaluator.counts()
            },
            elapsed_seconds: started.elapsed().as_secs_f64(),
        };
        retain_record(
            &mut history,
            record,
            common.history_stride,
            common.history_limit,
            |r| r.iteration,
        );
        let record = history
            .back()
            .expect("positive history limit retains the latest trial");
        stagnant = small_step(&displacement, &point, common.step_tolerance) || next == 0.0;
        if accepted {
            point = trial;
            residuals = observed;
            value = trial_value;
        }
        if progress.as_mut().is_some_and(|callback| callback(record)) {
            break (OptimizationStatus::Stopped, "Stopped by callback.");
        }

        radius = next;
        slow = if agreement < 0.25 || actual < 0.001 * squared {
            slow + 1
        } else {
            0
        };
        if tied
            || stagnant
            || slow >= options.restart_after
            || completed >= common.max_iterations
            || value <= common.residual_tolerance
        {
            continue;
        }

        // The scaled secant correction is (dF - J p) (D p)ᵀ / ||D p||².
        // Multiply on the right by D to recover the unscaled Jacobian.
        let correction = (&record.trial_residuals - &record.residuals - change) / length;
        let weights = (scaled / length) * &scale;
        for ((i, j), entry) in jacobian.indexed_iter_mut() {
            *entry += correction[i] * weights[j];
        }
        if jacobian.iter().all(|x| x.is_finite()) {
            updated_model = Some(jacobian);
        }
    };
    Ok(evaluator.result(
        point,
        Some(residuals),
        Some(initial_value),
        status,
        message,
        completed,
        history,
        started,
        subproblems,
    ))
}
