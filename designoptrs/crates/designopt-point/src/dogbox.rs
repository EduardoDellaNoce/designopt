//! Rectangular trust-region dogleg steps for nonlinear least squares.
//!
//! Dogbox limits each coordinate change by the trust radius. The intersection
//! of this box with the design bounds is another box. Each linearization fixes
//! coordinates with equal bounds and those where a bound blocks descent.
//! A coordinate can become free again when its gradient changes sign.
//!
//! For differentiable residuals the model minimizes `||r + J p||²`. The residuals
//! and Jacobian include the row weights from [least squares](crate::least_squares).
//! The Gauss-Newton step minimizes the model on the free columns of J.
//! If that step leaves the box, dogbox follows the negative gradient to its
//! ray minimum (the Cauchy point) or the first face. The second leg moves
//! toward the Gauss-Newton point until it meets a face. Even a truncated first
//! leg can leave room to turn. The convex model decreases toward its minimizer.
//! This is the rectangular path of Voglis and Lagaris (2004, section 3).
//!
//! Agreement between the model and actual cost reductions controls acceptance
//! and the next radius. A rejection reuses the linearization. A small projected
//! cost gradient establishes only first-order stationarity. Dependent columns
//! can slow progress. Short steps near a corner can stall before stationarity.
//!
//! ```
//! use designopt_point::{PointBounds, dogbox::{dogbox, DogboxOptions}};
//! use ndarray::{ArrayView1, array};
//!
//! let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 3.0, x[1] + 0.5]);
//! let bounds = PointBounds::new(array![0., -1.], array![1., 1.])?;
//! let result = dogbox(&mut residual, array![0., 0.].view(), Some(&bounds),
//!                     &DogboxOptions::default(), None, None)?;
//! assert!(result.success);
//! assert_eq!(result.point[0], 1.0);
//! assert!((result.point[1] + 0.5).abs() < 1e-7);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{Result, StencilDerivativeResult};
use ndarray::{Array1, Array2, ArrayView1, Axis};

use crate::differentiation::{projected_gradient, validate_domain};
use crate::least_squares::{
    Evaluator, Jacobian, LeastSquaresOptions, LeastSquaresResult, Residual, gauss_newton_step,
    next_radius, small_step, validate_radius,
};
use crate::results::retain_record;
use crate::{EvaluationCounts, OptimizationStatus, PointBounds};

/// Configure the rectangular trust region and its agreement test.
#[derive(Clone, Debug)]
pub struct DogboxOptions {
    /// Residual, loss, derivative, budget and history controls.
    /// Uses [LeastSquaresOptions] defaults except for one probe per batch.
    /// The minimum-norm solve requires `rank_tolerance = None`.
    pub common: LeastSquaresOptions,
    /// Initial bound on each coordinate change. Positive and finite. Default 1.
    pub initial_radius: f64,
    /// Largest radius, finite and at least `initial_radius`. Default 100.
    pub maximum_radius: f64,
    /// Accept a trial above this reduction ratio in (0, 0.25). Default 0.1.
    /// Below 0.25, shrink the radius to a quarter of the step's infinity norm.
    /// Above 0.75, double it up to `maximum_radius` if the step used at least 95% of it.
    pub acceptance_threshold: f64,
}

impl Default for DogboxOptions {
    fn default() -> Self {
        Self {
            common: LeastSquaresOptions {
                evaluation_batch_size: Some(1),
                ..Default::default()
            },
            initial_radius: 1.0,
            maximum_radius: 100.0,
            acceptance_threshold: 0.1,
        }
    }
}

impl DogboxOptions {
    /// Validate the least-squares options and trust-region controls.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        validate_radius(
            &self.common,
            self.initial_radius,
            self.maximum_radius,
            self.acceptance_threshold,
        )
    }
}

/// One dogleg trial and the design retained after the agreement test.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DogboxIteration {
    /// One-based trial number, including rejections.
    pub iteration: usize,
    /// Design where the residual model was built.
    pub starting_point: Array1<f64>,
    /// Retained design, equal to the start after rejection.
    pub point: Array1<f64>,
    /// Cost of the retained design.
    pub objective_value: f64,
    /// Raw residuals at the starting design.
    pub residuals: Array1<f64>,
    /// Raw Jacobian, one row per residual, with `retain_derivatives`.
    pub jacobian: Option<Array2<f64>>,
    /// Optional finite-difference diagnostics. Absent for analytic or reused Jacobians.
    pub jacobian_record: Option<StencilDerivativeResult>,
    /// Cost gradient at the starting design with `retain_derivatives`.
    pub gradient: Option<Array1<f64>>,
    /// Infinity norm of the projected cost gradient at the starting design.
    pub gradient_norm: f64,
    /// Coordinates used in this trial's residual model, in design order.
    pub free_variables: Array1<bool>,
    /// Numerical rank of the free weighted Jacobian columns.
    pub jacobian_rank: usize,
    /// Evaluated displacement with `retain_derivatives`.
    pub search_direction: Option<Array1<f64>>,
    /// One on acceptance and zero on rejection.
    pub step_size: f64,
    /// Evaluated design, including rejected trials.
    pub trial_point: Array1<f64>,
    /// Cost of the trial design.
    pub trial_objective: f64,
    /// Radius used to construct the trial.
    pub trust_radius: f64,
    /// Radius after the agreement test.
    pub next_trust_radius: f64,
    /// Decrease in the weighted model at the evaluated displacement.
    pub predicted_reduction: f64,
    /// Decrease in the selected cost at the trial.
    pub actual_reduction: f64,
    /// Actual divided by predicted reduction, or negative infinity without a predicted decrease.
    pub agreement_ratio: f64,
    /// True if the trial became the retained design.
    pub step_accepted: bool,
    /// Work through this trial.
    pub counts: EvaluationCounts,
    /// Seconds since the solver began.
    pub elapsed_seconds: f64,
}

/// Return true to stop after observing a completed trial, even with history disabled.
pub type DogboxProgressCallback<'a> = dyn FnMut(&DogboxIteration) -> bool + 'a;

/// Follow a ray to the first face, placing every tied coordinate exactly on its face.
fn follow_ray(
    start: &Array1<f64>,
    direction: &Array1<f64>,
    limit: f64,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Option<Array1<f64>> {
    let face = |i: usize| {
        if direction[i] < 0.0 {
            lower[i]
        } else {
            upper[i]
        }
    };
    let distance = Array1::from_shape_fn(start.len(), |i| {
        if direction[i] == 0.0 {
            f64::INFINITY
        } else {
            (face(i) - start[i]) / direction[i]
        }
    });
    let length = distance.iter().copied().fold(limit, f64::min);
    if !length.is_finite() {
        return None;
    }
    let mut step = start + &(direction * length);
    for (i, x) in step.iter_mut().enumerate() {
        if !x.is_finite() {
            return None;
        }
        *x = if distance[i] == length {
            face(i)
        } else {
            x.clamp(lower[i], upper[i])
        };
    }
    Some(step)
}

/// Trace the rectangular dogleg in the free coordinates of the step.
fn dogleg(
    jacobian: &Array2<f64>,
    gradient: &Array1<f64>,
    newton: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Option<Array1<f64>> {
    let slope = gradient.dot(newton);
    if !slope.is_finite() {
        return None;
    }
    if slope < 0.0
        && newton
            .iter()
            .enumerate()
            .all(|(i, &x)| lower[i] <= x && x <= upper[i])
    {
        return Some(newton.clone());
    }

    // The minimum along d is at -(g · d) / ||J d||². Normalize to avoid squaring g.
    let norm = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    let direction = gradient / -norm;
    let decrease = -gradient.dot(&direction);
    let speed = jacobian
        .dot(&direction)
        .iter()
        .fold(0.0_f64, |n, &x| n.hypot(x));
    if !decrease.is_finite() || !speed.is_finite() {
        return None;
    }
    let length = if speed > 0.0 {
        (decrease / speed) / speed
    } else {
        f64::INFINITY
    };
    let cauchy = follow_ray(
        &Array1::zeros(gradient.len()),
        &direction,
        length,
        lower,
        upper,
    )?;
    if slope >= 0.0 {
        // Rank truncation can discard the only descent direction.
        return Some(cauchy);
    }
    follow_ray(&cauchy, &(newton - &cauchy), 1.0, lower, upper)
}

/// Minimize a residual cost with rectangular trust-region dogleg steps.
///
/// `residual` maps each design vector to a fixed-length residual vector.
/// `initial_point` must lie within the optional closed `bounds`. Without a
/// `jacobian`, the solver uses bounded differences. Each dogleg attempt counts
/// as one subproblem, including a trial denied by the budget. The optional
/// `progress` callback observes completed attempts before any stop test.
///
/// # Errors
///
/// Returns an error for invalid inputs or callback outputs, a nonfinite cost,
/// a zero robust weight, or a callback or differentiation error.
pub fn dogbox(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    options: &DogboxOptions,
    mut jacobian: Option<&mut dyn Jacobian>,
    mut progress: Option<&mut DogboxProgressCallback<'_>>,
) -> Result<LeastSquaresResult<DogboxIteration>> {
    options.validate()?;
    let started = Instant::now();
    let bounds = bounds.map_or_else(
        || PointBounds::unbounded(initial_point.len()),
        |domain| Ok(domain.clone()),
    )?;
    validate_domain(initial_point, Some(&bounds))?;
    let common = &options.common;
    let diagnostics = common.retain_history || progress.is_some();
    let mut evaluator = Evaluator::new(residual, common.max_evaluations);
    let mut result = LeastSquaresResult::new(initial_point.to_owned());
    let mut history = VecDeque::new();
    let Some((mut residuals, mut value)) = evaluator.observe(&result.point, common)? else {
        return Ok(result.finish(
            OptimizationStatus::MaxEvaluations,
            "The budget denied the initial residual.",
            evaluator.counts,
            started,
            history,
        ));
    };
    result.initial_objective_value = Some(value);
    let mut radius = options.initial_radius;
    let mut tolerance = None;
    let mut stagnant = false;
    let limit = (
        OptimizationStatus::MaxIterations,
        "Maximum iterations reached.",
    );
    let (status, message) = 'design: loop {
        if result.n_iterations == common.max_iterations && !stagnant {
            break limit;
        }
        let Some(mut model) = evaluator.linearize(
            &result.point,
            &residuals,
            &bounds,
            &mut jacobian,
            common,
            diagnostics,
        )?
        else {
            break (
                OptimizationStatus::MaxEvaluations,
                "The budget interrupted the Jacobian.",
            );
        };
        let mut jacobian_record = model.jacobian_record.take();
        let (weighted_residuals, weighted_jacobian) = model.weighted(&residuals);
        let gradient = weighted_jacobian.t().dot(weighted_residuals);
        if gradient.iter().any(|g| !g.is_finite()) {
            break (
                OptimizationStatus::NumericalError,
                "The residual gradient is not finite.",
            );
        }
        let (projected, blocked) = projected_gradient(&result.point, &gradient, &bounds);
        let norm = projected.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        result.gradient_norm = Some(norm);
        let threshold = *tolerance.get_or_insert(common.gradient_tolerance * norm.max(1.0));
        if !threshold.is_finite() {
            break (
                OptimizationStatus::NumericalError,
                "The projected gradient threshold overflowed.",
            );
        }
        if norm <= threshold {
            break (
                OptimizationStatus::Converged,
                "Projected residual gradient is within tolerance.",
            );
        }
        if stagnant || radius == 0.0 {
            break (
                OptimizationStatus::Stalled,
                "The small step left a nonstationary design.",
            );
        }

        // A rejection keeps the free columns and their minimum-norm solution.
        let free: Vec<_> = (0..gradient.len())
            .filter(|&i| !blocked[i] && bounds.lower()[i] < bounds.upper()[i])
            .collect();
        let free_jacobian = weighted_jacobian.select(Axis(1), &free);
        let free_gradient = gradient.select(Axis(0), &free);
        evaluator.counts.subproblems += 1;
        let Some((newton, rank)) =
            gauss_newton_step(weighted_jacobian, weighted_residuals, free.clone())
        else {
            break (
                OptimizationStatus::NumericalError,
                "The free Gauss-Newton solve failed.",
            );
        };
        result.jacobian_rank = Some(rank);
        let lower = Array1::from_iter(free.iter().map(|&i| bounds.lower()[i] - result.point[i]));
        let upper = Array1::from_iter(free.iter().map(|&i| bounds.upper()[i] - result.point[i]));

        loop {
            // Intersect the coordinate limits with the trust box in step coordinates.
            let Some(step) = dogleg(
                &free_jacobian,
                &free_gradient,
                &newton,
                &lower.mapv(|l| l.max(-radius)),
                &upper.mapv(|u| u.min(radius)),
            ) else {
                break 'design (
                    OptimizationStatus::NumericalError,
                    "The dogleg model solve failed.",
                );
            };
            let mut trial = result.point.clone();
            for (j, &i) in free.iter().enumerate() {
                let x = result.point[i] + step[j];
                if !x.is_finite() {
                    break 'design (
                        OptimizationStatus::NumericalError,
                        "The dogleg trial overflowed.",
                    );
                }
                // Addition can lose digits when a coordinate reaches a bound.
                trial[i] = if step[j] == lower[j] {
                    bounds.lower()[i]
                } else if step[j] == upper[j] {
                    bounds.upper()[i]
                } else {
                    x.clamp(bounds.lower()[i], bounds.upper()[i])
                };
            }
            let displacement = &trial - &result.point;
            let change = free_jacobian.dot(&displacement.select(Axis(0), &free));
            let predicted = -gradient.dot(&displacement) - 0.5 * change.dot(&change);
            if !predicted.is_finite() {
                break 'design (
                    OptimizationStatus::NumericalError,
                    "The predicted reduction is not finite.",
                );
            }
            let length = displacement.iter().fold(0.0_f64, |m, p| m.max(p.abs()));
            if length == 0.0 {
                break 'design (
                    OptimizationStatus::Stalled,
                    "The dogleg step cannot change the nonstationary design.",
                );
            }
            let Some((trial_residuals, trial_value)) = evaluator.observe(&trial, common)? else {
                break 'design (
                    OptimizationStatus::MaxEvaluations,
                    "The budget denied the trial residual.",
                );
            };
            let actual = value - trial_value;
            let ratio = if predicted > 0.0 {
                actual / predicted
            } else {
                f64::NEG_INFINITY
            };
            if predicted > 0.0 && !ratio.is_finite() {
                break 'design (
                    OptimizationStatus::NumericalError,
                    "The reduction ratio overflowed.",
                );
            }
            let accepted = ratio > options.acceptance_threshold;
            let next = next_radius(radius, options.maximum_radius, length, ratio);
            result.n_iterations += 1;
            stagnant = small_step(&displacement, &result.point, common.step_tolerance);
            let mut stopped = false;
            if diagnostics {
                let mut free_variables = Array1::from_elem(gradient.len(), false);
                for &i in &free {
                    free_variables[i] = true;
                }
                let record = DogboxIteration {
                    iteration: result.n_iterations,
                    starting_point: result.point.clone(),
                    point: if accepted {
                        trial.clone()
                    } else {
                        result.point.clone()
                    },
                    objective_value: if accepted { trial_value } else { value },
                    residuals: residuals.clone(),
                    jacobian: common.retain_derivatives.then(|| model.jacobian.clone()),
                    jacobian_record: jacobian_record.take(),
                    gradient: common.retain_derivatives.then(|| gradient.clone()),
                    gradient_norm: norm,
                    free_variables,
                    jacobian_rank: rank,
                    search_direction: common.retain_derivatives.then_some(displacement),
                    step_size: if accepted { 1.0 } else { 0.0 },
                    trial_point: trial.clone(),
                    trial_objective: trial_value,
                    trust_radius: radius,
                    next_trust_radius: next,
                    predicted_reduction: predicted,
                    actual_reduction: actual,
                    agreement_ratio: ratio,
                    step_accepted: accepted,
                    counts: evaluator.counts,
                    elapsed_seconds: started.elapsed().as_secs_f64(),
                };
                stopped = progress.as_mut().is_some_and(|callback| callback(&record));
                if common.retain_history {
                    retain_record(
                        &mut history,
                        record,
                        common.history_stride,
                        common.history_limit,
                        |r| r.iteration,
                    );
                }
            }
            radius = next;
            if accepted || stopped {
                if accepted {
                    result.point = trial;
                    result.gradient_norm = None;
                    result.jacobian_rank = None;
                    residuals = trial_residuals;
                    value = trial_value;
                }
                if stopped {
                    break 'design (OptimizationStatus::Stopped, "Stopped by callback.");
                }
                continue 'design;
            }
            if stagnant || radius == 0.0 {
                break 'design (
                    OptimizationStatus::Stalled,
                    "The trust box stagnated at a nonstationary design.",
                );
            }
            if result.n_iterations == common.max_iterations {
                break 'design limit;
            }
            evaluator.counts.subproblems += 1;
        }
    };
    result.store(residuals, value, common.loss_scale);
    Ok(result.finish(status, message, evaluator.counts, started, history))
}
