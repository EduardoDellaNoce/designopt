//! Bound optimization by quadratic approximation (BOBYQA).
//!
//! BOBYQA interpolates objective values near the best observed design.
//! The first model has the smallest possible Hessian Frobenius norm.
//! Later models minimize the change in the Hessian to preserve curvature
//! that the current samples cannot determine.
//!
//! Powell's box trust-region step (TRSBOX) uses conjugate gradients to reduce
//! the model within a ball of radius delta. When a coordinate reaches a bound,
//! the search restarts with that coordinate fixed. On the sphere, the step can
//! rotate in the remaining coordinates to improve the model value. Agreement
//! between predicted and observed reduction controls delta.
//!
//! The resolution rho limits how far delta can shrink. Before reducing rho,
//! the alternative move (ALTMOV) replaces distant samples. It compares steps
//! along interpolation lines with projected gradient steps for the sample's
//! Lagrange polynomial. A large absolute value of this polynomial helps keep
//! the new interpolation conditions independent. If the set loses rank or
//! an update is unreliable, RESCUE builds a new set around the best design.
//! It restores old samples when the replacement denominator is safe, then
//! evaluates only the missing rows.
//!
//! The method assumes a smooth deterministic objective and comparable scales
//! on free coordinates. It omits fixed coordinates from the model. Near a bound,
//! one-sided samples can keep the starting design in the set. The final resolution
//! measures local exploration. It cannot certify stationarity or global optimality.
//!
//! See M. J. D. Powell (2009), *The BOBYQA algorithm for bound constrained
//! optimization without derivatives*, Cambridge report 2009/NA06, sections 2-6.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::f64::consts::FRAC_PI_4;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Axis};

use crate::evaluation::validate_point;
use crate::interpolation::InterpolationResult;
use crate::interpolation_models::{InterpolationSet, Polynomial};
use crate::quadratic_interpolation::{
    initial_points, next_radius, next_trust_radius, observe, point_count, replacement_index,
};
use crate::results::retain_record;
use crate::workflow::PointProblem;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObservationWitness,
    OptimizationStatus, QualificationEvidence, qualify_result,
};

/// Controls for [`bobyqa`].
#[derive(Clone, Debug)]
pub struct BobyqaOptions {
    /// Positive finite sample spacing and initial trust radius in design units. Default `1.0`.
    pub initial_radius: f64,
    /// Positive target resolution at most `initial_radius`. Default `1e-6`.
    pub final_radius: f64,
    /// Sample count from n + 2 to (n + 1)(n + 2)/2 for n free coordinates.
    /// The default `None` selects 2n + 1 to fit the initial diagonal curvature.
    /// Tradeoff: fewer points save evaluations but can miss curvature.
    pub n_interpolation_points: Option<usize>,
    /// Step limit including radius reductions. Zero evaluates only the start. Default `1000`.
    pub max_iterations: usize,
    /// Positive objective row limit including initialization. Default `10_000`.
    pub max_evaluations: usize,
    /// Keep iteration records independently of the progress callback. Default `true`.
    pub retain_history: bool,
    /// Positive record spacing. The first and latest iterations also qualify. Default `1`.
    pub history_stride: usize,
    /// Positive cap on the latest selected records. Default `None` keeps all.
    pub history_limit: Option<usize>,
    /// Include interpolation samples and model derivatives in each record. Default `false`.
    pub retain_model: bool,
    /// Scalar evaluation policy. Default [`EvaluationOptions::default`].
    pub evaluation: EvaluationOptions,
}

impl Default for BobyqaOptions {
    fn default() -> Self {
        Self {
            initial_radius: 1.0,
            final_radius: 1e-6,
            n_interpolation_points: None,
            max_iterations: 1000,
            max_evaluations: 10_000,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_model: false,
            evaluation: EvaluationOptions::default(),
        }
    }
}

impl BobyqaOptions {
    /// Check the controls. The solver checks dimension-dependent sample counts.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if !self.initial_radius.is_finite() || self.initial_radius <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "initial_radius must be finite and positive.".into(),
            ));
        }
        if !(0.0 < self.final_radius && self.final_radius <= self.initial_radius) {
            return Err(DesignOptError::InvalidInput(
                "final_radius must be positive and at most initial_radius.".into(),
            ));
        }
        if self.n_interpolation_points.is_some_and(|count| count < 3) {
            return Err(DesignOptError::InvalidInput(
                "n_interpolation_points must be at least three.".into(),
            ));
        }
        if self.max_evaluations == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_evaluations must be positive.".into(),
            ));
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_stride and a supplied history_limit must be positive.".into(),
            ));
        }
        self.evaluation.validate()
    }
}

/// Check the problem domain before a workflow chooses the starting design.
pub(crate) fn validate_problem(
    problem: &PointProblem<'_, '_>,
    options: &BobyqaOptions,
) -> Result<()> {
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "bobyqa requires continuous variables.".into(),
        ));
    }
    if problem.constraints.is_some() {
        return Err(DesignOptError::InvalidInput(
            "bobyqa does not accept constraints.".into(),
        ));
    }
    let mut free = 0;
    for (&lower, &upper) in problem.bounds.lower().iter().zip(problem.bounds.upper()) {
        let width = upper - lower;
        if !width.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "bobyqa requires finite bounds and finite widths.".into(),
            ));
        }
        if width > 0.0 {
            if width < 2.0 * options.initial_radius {
                return Err(DesignOptError::InvalidInput(
                    "Every free width must be at least twice initial_radius.".into(),
                ));
            }
            free += 1;
        }
    }
    point_count(free, options.n_interpolation_points)?;
    Ok(())
}

/// One BOBYQA decision and the best observation after that decision.
///
/// Models describe the set before the step or the rebuilt set after RESCUE.
/// Fixed coordinates have zero model derivatives.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BobyqaIteration {
    /// One-based iteration before history thinning.
    pub iteration: usize,
    /// Best design after the decision.
    pub point: Array1<f64>,
    /// Merit of `point`.
    pub objective_value: f64,
    /// Resolution rho before the step.
    pub radius: f64,
    /// Trust radius delta before the step.
    pub trust_radius: f64,
    /// `"trust-region"`, `"geometry"`, `"rescue"`, `"reduce-radius"` or `"converged"`.
    pub step_kind: &'static str,
    /// Trial design, or None for a rebuild or a step without a trial.
    pub trial_point: Option<Array1<f64>>,
    /// Merit at the trial design, or None without a trial.
    pub trial_objective_value: Option<f64>,
    /// Actual decrease divided by predicted decrease for a trust-region step only.
    pub reduction_ratio: Option<f64>,
    /// Zero-based row removed from the sample set, or None without replacement.
    pub replaced_index: Option<usize>,
    /// Powell's update denominator for that row, or None without replacement.
    pub denominator: Option<f64>,
    /// New objective rows in RESCUE, zero on other steps.
    pub rescue_evaluations: usize,
    /// Best design in the recorded set.
    pub model_center: Array1<f64>,
    /// Sample designs, one per row, when `retain_model` is true.
    pub interpolation_points: Option<Array2<f64>>,
    /// Sample merits when `retain_model` is true.
    pub interpolation_values: Option<Array1<f64>>,
    /// Model gradient at the center when `retain_model` is true.
    pub model_gradient: Option<Array1<f64>>,
    /// Model Hessian when `retain_model` is true.
    pub model_hessian: Option<Array2<f64>>,
    /// Cumulative work through this decision.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Observe each completed decision. Return true to stop before the convergence test.
pub type BobyqaProgressCallback<'a> = dyn FnMut(&BobyqaIteration) -> bool + 'a;

/// Best observation and selected BOBYQA decisions.
pub type BobyqaResult = InterpolationResult<BobyqaIteration>;

fn norm(x: &Array1<f64>) -> f64 {
    x.iter().copied().fold(0.0, f64::hypot)
}

/// Keep bound contacts exact even when adding a displacement loses low bits.
pub(crate) fn bounded_point(
    center: &Array1<f64>,
    step: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Array1<f64> {
    Array1::from_shape_fn(center.len(), |i| {
        if step[i] <= lower[i] - center[i] {
            lower[i]
        } else if step[i] >= upper[i] - center[i] {
            upper[i]
        } else {
            (center[i] + step[i]).clamp(lower[i], upper[i])
        }
    })
}

/// Remove the coordinates held at active bounds.
fn projected(mut vector: Array1<f64>, active: &[bool]) -> Array1<f64> {
    for (x, &fixed) in vector.iter_mut().zip(active) {
        if fixed {
            *x = 0.0;
        }
    }
    vector
}

/// Rotate the free part of a unit step along feasible arcs of descent.
fn boundary_arc(
    step: &mut Array1<f64>,
    active: &mut [bool],
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) {
    for _ in 0..2 * step.len() {
        let radial = projected(step.clone(), active);
        let radius = norm(&radial);
        if radius == 0.0 || active.iter().filter(|&&b| !b).count() < 2 {
            break;
        }
        let residual = gradient + hessian.dot(&*step);
        let unit = &radial / radius;
        let free = projected(residual.clone(), active);
        let mut tangent = unit.dot(&free) * unit - free;
        let length = norm(&tangent);
        let reduction = -0.5 * step.dot(&(gradient + &residual));
        if length * radius <= 0.01 * reduction || length == 0.0 {
            break;
        }
        tangent *= radius / length;

        // The first contact with a bound limits the arc. Writing t = tan(angle/2)
        // makes each contact equation quadratic. Reflect negative motion so that
        // only an upper bound is needed for each component.
        let mut angle = FRAC_PI_4;
        let mut contact = None;
        for i in 0..step.len() {
            if tangent[i] == 0.0 {
                continue;
            }
            let (limit, start) = if tangent[i] > 0.0 {
                (upper[i], radial[i])
            } else {
                (-lower[i], -radial[i])
            };
            let disc = tangent[i].powi(2) - (limit - start) * (limit + start);
            if disc > 0.0 {
                let root = (limit - start) / (tangent[i].abs() + disc.sqrt());
                let arc = 2.0 * root.max(0.0).atan();
                if arc < angle {
                    angle = arc;
                    contact = Some(i);
                }
            }
        }
        if angle == 0.0
            && let Some(i) = contact
        {
            active[i] = true;
            continue;
        }

        // Sample the arc and interpolate around its best interior angle.
        let movement = |theta: f64| (theta.cos() - 1.0) * &radial + theta.sin() * &tangent;
        let change = |theta: f64| {
            let d = movement(theta);
            d.dot(&(&residual + 0.5 * hessian.dot(&d)))
        };
        let mut changes = [0.0; 18];
        let last = changes.len() - 1;
        let spacing = angle / last as f64;
        let mut best = 0;
        for j in 1..=last {
            changes[j] = change(j as f64 * spacing);
            if changes[j] < changes[best] {
                best = j;
            }
        }
        if best == 0 {
            break;
        }
        let mut theta = best as f64 * spacing;
        if best < last {
            let left = changes[best - 1] - changes[best];
            let right = changes[best + 1] - changes[best];
            if left + right > 0.0 {
                let refined = theta + 0.5 * spacing * (left - right) / (left + right);
                if change(refined) < changes[best] {
                    theta = refined;
                }
            }
        }
        *step += &movement(theta);
        for i in 0..step.len() {
            step[i] = step[i].clamp(lower[i], upper[i]);
        }
        if best == last
            && let Some(i) = contact
        {
            active[i] = true;
            step[i] = if tangent[i] > 0.0 { upper[i] } else { lower[i] };
        } else if -changes[best] <= 0.01 * reduction {
            break;
        }
    }
}

/// Minimize the model approximately by active-set truncated conjugate gradients.
fn trsbox(
    model: &Polynomial,
    delta: f64,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Option<Array1<f64>> {
    let n = lower.len();
    let mut step = Array1::<f64>::zeros(n);
    if model.gradient.iter().all(|&x| x == 0.0) {
        return Some(step);
    }
    // A unit ball and a common model scale keep the dot products in range.
    let down = (lower - &model.origin).mapv(|v| v.max(-delta));
    let up = (upper - &model.origin).mapv(|v| v.min(delta));
    let low = &down / delta;
    let high = &up / delta;
    let mut hessian = delta * &model.hessian;
    let scale = model
        .gradient
        .iter()
        .chain(&hessian)
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    if !scale.is_finite() {
        return None;
    }
    let gradient = &model.gradient / scale;
    hessian /= scale;
    let mut active: Vec<bool> = (0..n)
        .map(|i| low[i] == 0.0 && gradient[i] >= 0.0 || high[i] == 0.0 && gradient[i] <= 0.0)
        .collect();
    let mut residual = projected(gradient.clone(), &active);
    let mut direction = -&residual;
    let mut reduction = 0.0;

    // A newly active bound restarts the search in a space of smaller dimension.
    let mut remaining = active.iter().filter(|&&b| !b).count();
    while remaining > 0 {
        let old_norm = norm(&residual);
        let direction_norm = norm(&direction);
        if old_norm <= 0.01 * reduction || direction_norm == 0.0 {
            break;
        }
        let unit = &direction / direction_norm;
        let slope = residual.dot(&unit);
        if !slope.is_finite() {
            return None;
        }
        if slope >= 0.0 {
            break;
        }
        let along = step.dot(&unit);
        let room = (1.0 - step.dot(&step)).max(0.0);
        let sphere = (along * along + room).sqrt() - along;
        let mut distance = f64::INFINITY;
        let mut index = 0;
        for i in 0..n {
            if unit[i] != 0.0 {
                let limit = if unit[i] > 0.0 { high[i] } else { low[i] };
                let candidate = (limit - step[i]) / unit[i];
                if candidate < distance {
                    distance = candidate;
                    index = i;
                }
            }
        }
        let curvature = unit.dot(&hessian.dot(&unit));
        let mut length = sphere.min(distance);
        if curvature * length > -slope {
            length = -slope / curvature;
        }
        step.scaled_add(length, &unit);
        for i in 0..n {
            step[i] = step[i].clamp(low[i], high[i]);
        }
        let gain = -length * (slope + 0.5 * length * curvature);
        reduction += gain;
        if length == sphere {
            boundary_arc(&mut step, &mut active, &gradient, &hessian, &low, &high);
            break;
        }
        if length == distance {
            step[index] = if unit[index] > 0.0 {
                high[index]
            } else {
                low[index]
            };
            active[index] = true;
            remaining = active.iter().filter(|&&b| !b).count();
            residual = projected(&gradient + hessian.dot(&step), &active);
            direction = -&residual;
        } else {
            if gain <= 0.01 * reduction {
                break;
            }
            remaining -= 1;
            residual = projected(&gradient + hessian.dot(&step), &active);
            direction = -&residual + (norm(&residual) / old_norm).powi(2) * direction;
        }
    }
    for i in 0..n {
        step[i] = if step[i] <= low[i] {
            down[i]
        } else if step[i] >= high[i] {
            up[i]
        } else {
            delta * step[i]
        };
    }
    step.iter().all(|x| x.is_finite()).then_some(step)
}

/// Minimize a linear model on the bounded unit ball, then include curvature.
fn cauchy(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Array1<f64> {
    let n = gradient.len();
    let mut step = Array1::<f64>::zeros(n);
    let mut free = gradient.clone();
    loop {
        let length = norm(&free);
        if length == 0.0 {
            break;
        }
        let radius = (1.0 - step.dot(&step)).max(0.0).sqrt();
        let mut blocked = false;
        // Freeze components that hit bounds and redistribute the remaining length.
        for i in 0..n {
            if free[i] != 0.0 {
                let proposed = -radius * (free[i] / length);
                step[i] = proposed.clamp(lower[i], upper[i]);
                if step[i] != proposed {
                    blocked = true;
                    free[i] = 0.0;
                }
            }
        }
        if !blocked {
            break;
        }
        for i in 0..n {
            if free[i] != 0.0 {
                step[i] = 0.0;
            }
        }
    }
    let curvature = step.dot(&hessian.dot(&step));
    let decrease = -step.dot(gradient);
    if curvature > decrease {
        step *= decrease / curvature;
    }
    step
}

/// Compare the best interpolation line with the two constrained Cauchy steps.
pub(crate) fn altmov(
    models: &InterpolationSet,
    index: usize,
    radius: f64,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Option<(Array1<f64>, f64)> {
    let cardinal = models.lagrange(index)?;
    let center = models.origin();
    let mut low = lower - center;
    let mut high = upper - center;
    let mut best_score = -1.0;
    let mut step = Array1::zeros(center.len());
    let hessian_norm = cardinal.hessian.iter().copied().fold(0.0, f64::hypot);
    for (row, sample) in models.points().rows().into_iter().enumerate() {
        let direction = &sample - center;
        let distance = norm(&direction);
        if distance == 0.0 {
            continue;
        }
        let mut left = -radius / distance;
        let mut right = radius / distance;
        for i in 0..direction.len() {
            if direction[i] != 0.0 {
                let a = low[i] / direction[i];
                let b = high[i] / direction[i];
                left = left.max(a.min(b));
                right = right.min(a.max(b));
            }
        }
        // The cardinal is zero at the center. Its value at unit argument
        // determines the quadratic coefficient from the slope.
        let slope = cardinal.gradient.dot(&direction);
        let quadratic = if row == index { 1.0 } else { 0.0 } - slope;
        let magnitude = |a: f64| (a * (slope + a * quadratic)).abs();
        let mut alpha = if magnitude(left) >= magnitude(right) {
            left
        } else {
            right
        };
        if quadratic != 0.0 {
            let stationary = -0.5 * slope / quadratic;
            if left < stationary && stationary < right && magnitude(stationary) > magnitude(alpha) {
                alpha = stationary;
            }
        }
        let squared = magnitude(alpha).powi(2);
        // Powell (3.11) ranks the lines without a denominator solve for each one.
        let bound = 0.5 * hessian_norm * (alpha * distance) * ((1.0 - alpha) * distance);
        let score = squared * (squared + bound * bound);
        if !score.is_finite() {
            return None;
        }
        if score > best_score {
            best_score = score;
            step = alpha * direction;
        }
    }
    let mut point = bounded_point(center, &step, lower, upper);
    let mut denominator = models.denominators(&point)?[index];
    low.mapv_inplace(|v| v.max(-radius) / radius);
    high.mapv_inplace(|v| v.min(radius) / radius);
    let mut best_squared = denominator;
    for sign in [-1.0, 1.0] {
        let direction = cauchy(
            &(sign * &cardinal.gradient),
            &(sign * radius * &cardinal.hessian),
            &low,
            &high,
        );
        let candidate = bounded_point(center, &(radius * direction), lower, upper);
        let squared = cardinal.value(&candidate)?.powi(2);
        if squared > best_squared {
            point = candidate;
            best_squared = squared;
            denominator = models.denominators(&point)?[index];
        }
    }
    Some((point, denominator))
}

/// Choose distinct feasible axis steps even when the center is near a bound.
fn box_samples(
    center: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
    count: usize,
    rescue: bool,
) -> Option<Array2<f64>> {
    let mut first = Array1::zeros(center.len());
    let mut second = Array1::zeros(center.len());
    for i in 0..center.len() {
        let left = lower[i] - center[i];
        let right = upper[i] - center[i];
        first[i] = if right >= radius { radius } else { -radius };
        second[i] = (-first[i]).clamp(left, right);
        if second[i].abs() < 0.5 * radius {
            // Avoid short steps near a bound. RESCUE keeps both steps inside the ball.
            second[i] = if rescue {
                0.5 * first[i]
            } else {
                (2.0 * first[i]).clamp(left, right)
            };
        }
    }
    let mut points = initial_points(center, &first, &second, count)?;
    for ((_, i), x) in points.indexed_iter_mut() {
        *x = x.clamp(lower[i], upper[i]);
    }
    Some(points)
}

/// Rebuild around the best sample and reinsert safe old rows, nearest first.
/// NaN marks provisional samples for which the solver must obtain a value.
fn rescue(
    points: &Array2<f64>,
    values: &Array1<f64>,
    best_index: usize,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
) -> std::result::Result<(InterpolationSet, Array1<f64>), OptimizationStatus> {
    use OptimizationStatus::{NoRepresentableProgress, NumericalError};
    let center = points.row(best_index).to_owned();
    let count = points.nrows();
    let provisional =
        box_samples(&center, lower, upper, radius, count, true).ok_or(NumericalError)?;
    for row in 1..count {
        if (0..row).any(|j| provisional.row(j) == provisional.row(row)) {
            return Err(NoRepresentableProgress);
        }
    }
    let mut models = InterpolationSet::new(&provisional, &center).ok_or(NumericalError)?;
    let mut restored = Array1::from_elem(count, f64::NAN);
    restored[0] = values[best_index];
    let distances = points
        .rows()
        .into_iter()
        .map(|p| norm(&(&p - &center)))
        .collect::<Vec<_>>();
    let mut pending = (0..count).collect::<Vec<_>>();
    pending.sort_by(|&i, &j| distances[i].total_cmp(&distances[j]));
    while !pending.is_empty() {
        let mut deferred = Vec::new();
        for &row in &pending {
            let point = points.row(row).to_owned();
            if let Some(index) = models.points().rows().into_iter().position(|p| p == point) {
                restored[index] = values[row];
                continue;
            }
            // Only unevaluated rows can leave. Test the best denominator
            // against the squared cardinals of all noncentral rows (5.7).
            let denominators = models.denominators(&point).ok_or(NumericalError)?;
            let mut index = 0;
            let mut largest = 0.0;
            for i in 1..count {
                if restored[i].is_nan() && denominators[i] > largest {
                    index = i;
                    largest = denominators[i];
                }
            }
            let scale = models
                .lagrange_values(&point)
                .ok_or(NumericalError)?
                .iter()
                .skip(1)
                .map(|x| x * x)
                .fold(0.0, f64::max);
            if largest > f64::EPSILON.max(0.01 * scale)
                && let Some(next) = models.replace(index, &point, None)
            {
                models = next;
                restored[index] = values[row];
            } else {
                deferred.push(row);
            }
        }
        if deferred.len() == pending.len() {
            break;
        }
        pending = deferred;
    }
    Ok((models, restored))
}

/// Minimize a smooth objective in a finite box with quadratic interpolation.
///
/// Supply one starting design, continuous coordinates and only finite box bounds.
/// Every free width must be finite and at least twice `initial_radius`.
/// A fixed box converges after its only evaluation. Otherwise,
/// `Converged` requires a short or unsuccessful step
/// with all samples within twice the final resolution. A distinct final
/// short step gets one last evaluation. This does not prove stationarity.
/// `counts.subproblems` counts trust-region and geometry searches.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, constraints or start.
/// Callback and evaluation errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, bobyqa::bobyqa, workflow::PointProblem};
/// use ndarray::{ArrayView1, array};
///
/// let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2));
/// let mut problem = PointProblem::new(&mut cost, PointBounds::new(array![-2.,-2.],array![1.5,2.])?, array![0., 0.].view());
/// let result = bobyqa(&mut problem, &Default::default(), None)?;
/// assert!(result.success && (result.point[0] - 1.5).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn bobyqa(
    problem: &mut PointProblem<'_, '_>,
    options: &BobyqaOptions,
    mut progress: Option<&mut BobyqaProgressCallback<'_>>,
) -> Result<BobyqaResult> {
    use OptimizationStatus::{
        Converged, MaxEvaluations, MaxIterations, NoRepresentableProgress, NumericalError, Stopped,
    };

    let start = Instant::now();
    validate_problem(problem, options)?;
    if problem.initial_design.nrows() != 1 {
        return Err(DesignOptError::InvalidInput(
            "bobyqa requires exactly one initial design.".into(),
        ));
    }
    let initial = problem.initial_design.row(0).to_owned();
    validate_point(initial.view(), &problem.bounds)?;
    let free: Vec<usize> = (0..initial.len())
        .filter(|&i| problem.bounds.lower()[i] < problem.bounds.upper()[i])
        .collect();
    let n = free.len();
    let lower = problem.bounds.lower().select(Axis(0), &free);
    let upper = problem.bounds.upper().select(Axis(0), &free);
    let expand = |point: &Array1<f64>| {
        let mut design = initial.clone();
        for (i, &axis) in free.iter().enumerate() {
            design[axis] = point[i];
        }
        design
    };
    let count = point_count(n, options.n_interpolation_points)?;
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut subproblems = 0;
    let mut rho = options.initial_radius;
    let mut delta = rho;
    let mut best = observe(problem, &initial, &options.evaluation, &ledger)?;
    let initial_objective_value = best.as_ref().map(|row| row.objective);
    let denied = (
        MaxEvaluations,
        "The evaluation budget denied an objective row.",
    );
    let stopped = (MaxIterations, "Reached max_iterations.");

    let (status, message) = 'solve: {
        let Some(best) = best.as_mut() else {
            break 'solve denied;
        };
        if !best.objective.is_finite() {
            break 'solve (NumericalError, "The initial merit is nonfinite.");
        }
        if n == 0 {
            break 'solve (Converged, "All coordinates are fixed.");
        }
        if options.max_iterations == 0 {
            break 'solve stopped;
        }
        let center = initial.select(Axis(0), &free);
        let Some(mut points) = box_samples(&center, &lower, &upper, rho, count, false) else {
            break 'solve (NumericalError, "An initial sample overflowed.");
        };
        let mut values = Array1::zeros(count);
        values[0] = best.objective;
        let mut best_index = 0;
        for row in 1..count {
            if row == 2 * n + 1 {
                // For mixed terms use the better sample on each axis.
                let mut mixed = row;
                'pairs: for i in 0..n {
                    for j in i + 1..n {
                        if mixed == count {
                            break 'pairs;
                        }
                        for axis in [i, j] {
                            let better = if values[1 + n + axis] < values[1 + axis] {
                                1 + n + axis
                            } else {
                                1 + axis
                            };
                            points[[mixed, axis]] = points[[better, axis]];
                        }
                        mixed += 1;
                    }
                }
            }
            let point = points.row(row).to_owned();
            if point == center {
                break 'solve (
                    NoRepresentableProgress,
                    "The initial radius cannot move a coordinate.",
                );
            }
            let Some(sample) = observe(problem, &expand(&point), &options.evaluation, &ledger)?
            else {
                break 'solve denied;
            };
            values[row] = sample.objective;
            if !values[row].is_finite() {
                break 'solve (NumericalError, "A sample merit is nonfinite.");
            }
            if sample.objective < best.objective {
                *best = sample;
                best_index = row;
            }
        }

        let mut models: Option<InterpolationSet> = None;
        let mut previous_hessian = None;
        let mut failed_at_resolution = false;
        let mut just_rescued = false;
        for iteration in 1..=options.max_iterations {
            let (old_rho, old_delta) = (rho, delta);
            let mut pivot = None;
            let mut trial = None;
            let mut length = 0.0;
            let mut rescue_evaluations = 0;
            let mut step_kind = "rescue";

            // A dependent set cannot supply a model for TRSBOX.
            if models.is_none() {
                models = InterpolationSet::new(&points, &points.row(best_index).to_owned());
            }
            let mut fitted = None;
            if let Some(set) = &models {
                let Some(model) = set.fit(&values, previous_hessian.as_ref()) else {
                    break 'solve (NumericalError, "The quadratic fit failed.");
                };
                let center = set.origin();
                let mut farthest = 0;
                let mut far = 0.0;
                for (i, sample) in points.rows().into_iter().enumerate() {
                    let distance = norm(&(&sample - center));
                    if !distance.is_finite() {
                        break 'solve (NumericalError, "A sample distance overflowed.");
                    }
                    if distance > far {
                        farthest = i;
                        far = distance;
                    }
                }
                let mut short_trial = None;
                if !failed_at_resolution {
                    subproblems += 1;
                    let Some(step) = trsbox(&model, delta, &lower, &upper) else {
                        break 'solve (NumericalError, "The trust-region calculation failed.");
                    };
                    let candidate = bounded_point(center, &step, &lower, &upper);
                    length = delta.min(norm(&step));
                    if length >= 0.5 * rho {
                        if candidate == center {
                            break 'solve (
                                NoRepresentableProgress,
                                "The trust step rounded to the center.",
                            );
                        }
                        pivot = replacement_index(set, &candidate, delta, best_index);
                        if pivot.is_some() {
                            step_kind = "trust-region";
                            trial = Some(candidate);
                        }
                    } else {
                        delta = rho.max(0.1 * delta);
                        if candidate != center {
                            short_trial = Some(candidate);
                        }
                    }
                }

                // Short or unsuccessful steps only justify a smaller
                // resolution when the interpolation set is already local.
                if length < 0.5 * rho {
                    if far > 2.0 * rho {
                        let radius = rho.max((0.5 * delta).min(0.1 * far));
                        subproblems += 1;
                        let Some((candidate, denominator)) =
                            altmov(set, farthest, radius, &lower, &upper)
                        else {
                            break 'solve (NumericalError, "The geometry step failed.");
                        };
                        if candidate == center {
                            break 'solve (
                                NoRepresentableProgress,
                                "The geometry step rounded to the center.",
                            );
                        }
                        let duplicate = points.rows().into_iter().any(|point| point == candidate);
                        if !duplicate && denominator > f64::EPSILON {
                            step_kind = "geometry";
                            trial = Some(candidate);
                            pivot = Some((farthest, denominator));
                        }
                    } else if rho > options.final_radius {
                        step_kind = "reduce-radius";
                        (rho, delta) = next_radius(rho, options.final_radius);
                    } else {
                        step_kind = "converged";
                        trial = short_trial;
                    }
                }
                fitted = Some(model);
            }
            failed_at_resolution = false;
            if step_kind == "rescue" {
                if just_rescued {
                    break 'solve (
                        NumericalError,
                        "RESCUE could not restore a reliable update.",
                    );
                }
                let (rebuilt, mut restored) = match rescue(
                    &points,
                    &values,
                    best_index,
                    &lower,
                    &upper,
                    delta.min(options.initial_radius),
                ) {
                    Ok(rebuilt) => rebuilt,
                    Err(NoRepresentableProgress) => {
                        break 'solve (
                            NoRepresentableProgress,
                            "The RESCUE points coincide at this resolution.",
                        );
                    }
                    Err(_) => {
                        break 'solve (
                            NumericalError,
                            "The interpolation set could not be rebuilt.",
                        );
                    }
                };
                best_index = 0;
                for (i, value) in restored.iter_mut().enumerate() {
                    if value.is_nan() {
                        let point = expand(&rebuilt.points().row(i).to_owned());
                        let Some(sample) = observe(problem, &point, &options.evaluation, &ledger)?
                        else {
                            break 'solve denied;
                        };
                        rescue_evaluations += 1;
                        *value = sample.objective;
                        if !value.is_finite() {
                            break 'solve (NumericalError, "A RESCUE merit is nonfinite.");
                        }
                        if sample.objective < best.objective {
                            *best = sample;
                            best_index = i;
                        }
                    }
                }
                points = rebuilt.points().clone();
                values = restored;
                let Some(recentered) = rebuilt.shifted(&points.row(best_index).to_owned()) else {
                    break 'solve (NumericalError, "The rebuilt basis could not be recentered.");
                };
                let prior = fitted
                    .as_ref()
                    .map(|q| &q.hessian)
                    .or(previous_hessian.as_ref());
                fitted = recentered.fit(&values, prior);
                models = Some(recentered);
            }
            just_rescued = step_kind == "rescue";
            let Some(model) = fitted else {
                break 'solve (
                    NumericalError,
                    "The rebuilt model could not interpolate the observations.",
                );
            };

            let mut trial_value = None;
            let mut reduction_ratio = None;
            if let Some(point) = &trial {
                let Some(observation) =
                    observe(problem, &expand(point), &options.evaluation, &ledger)?
                else {
                    break 'solve denied;
                };
                let value = observation.objective;
                if !value.is_finite() {
                    break 'solve (
                        NumericalError,
                        "Quadratic interpolation needs a finite trial merit.",
                    );
                }
                trial_value = Some(value);
                let previous = best.objective;
                if value < previous {
                    *best = observation;
                    if let Some((index, _)) = pivot {
                        best_index = index;
                    }
                }
                if step_kind == "trust-region" {
                    let Some(change) = model.change(&(point - &model.origin)).filter(|&v| v < 0.0)
                    else {
                        break 'solve (NumericalError, "The trust step predicts no decrease.");
                    };
                    let ratio = (value - previous) / change;
                    if !ratio.is_finite() {
                        break 'solve (NumericalError, "The reduction ratio is not finite.");
                    }
                    reduction_ratio = Some(ratio);
                    let Some(next) = next_trust_radius(rho, delta, length, ratio) else {
                        break 'solve (NumericalError, "The trust radius overflowed.");
                    };
                    delta = next;
                    failed_at_resolution = ratio <= 0.0 && length <= rho;
                }
            }

            n_iterations = iteration;
            if options.retain_history || progress.is_some() {
                // Fixed coordinates carry their original value and zero model derivatives.
                let interpolation_points = options.retain_model.then(|| {
                    let mut samples =
                        Array2::from_shape_fn((count, initial.len()), |(_, j)| initial[j]);
                    for (j, &axis) in free.iter().enumerate() {
                        samples.column_mut(axis).assign(&points.column(j));
                    }
                    samples
                });
                let model_gradient = options.retain_model.then(|| {
                    let mut gradient = Array1::zeros(initial.len());
                    for (j, &axis) in free.iter().enumerate() {
                        gradient[axis] = model.gradient[j];
                    }
                    gradient
                });
                let model_hessian = options.retain_model.then(|| {
                    let mut hessian = Array2::zeros((initial.len(), initial.len()));
                    for (i, &row) in free.iter().enumerate() {
                        for (j, &col) in free.iter().enumerate() {
                            hessian[[row, col]] = model.hessian[[i, j]];
                        }
                    }
                    hessian
                });
                let record = BobyqaIteration {
                    iteration,
                    point: best.point.clone(),
                    objective_value: best.objective,
                    radius: old_rho,
                    trust_radius: old_delta,
                    step_kind,
                    trial_point: trial.as_ref().map(expand),
                    trial_objective_value: trial_value,
                    reduction_ratio,
                    replaced_index: pivot.map(|(index, _)| index),
                    denominator: pivot.map(|(_, denominator)| denominator),
                    rescue_evaluations,
                    model_center: expand(&model.origin),
                    interpolation_points,
                    interpolation_values: options.retain_model.then(|| values.clone()),
                    model_gradient,
                    model_hessian,
                    counts: EvaluationCounts {
                        subproblems,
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
                    break 'solve (Stopped, "Stopped by callback.");
                }
            }
            if step_kind == "converged" {
                break 'solve (Converged, "The local model reached the final resolution.");
            }
            if let (Some((index, _)), Some(point), Some(value)) = (pivot, trial, trial_value) {
                points.row_mut(index).assign(&point);
                let center = points.row(best_index).to_owned();
                // If the update fails, rebuild from the observations next time.
                models = models
                    .as_ref()
                    .and_then(|set| set.replace(index, &point, Some(&center)));
                values[index] = value;
            }
            previous_hessian = Some(model.hessian);
        }
        stopped
    };

    let witness = best
        .map(|row| {
            let feasible = problem.bounds.contains(row.point.view());
            ObservationWitness::new(row.point, Some(row.objective), feasible, Some(0.0))
        })
        .transpose()?;
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |row| {
            QualificationEvidence::Known(row.feasible)
        });
    let qualified = qualify_result(status, status == Converged, evidence, ledger.exhausted());
    Ok(BobyqaResult {
        objective_value: witness.as_ref().and_then(|row| row.objective_value),
        constraint_violation: witness.as_ref().and_then(|row| row.constraint_violation),
        point: witness.map_or_else(|| initial.clone(), |row| row.point),
        initial_point: initial,
        initial_objective_value,
        final_constraints: None,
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
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}
