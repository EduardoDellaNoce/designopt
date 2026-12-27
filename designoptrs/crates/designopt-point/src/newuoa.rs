//! Powell's NEWUOA method for unconstrained optimization without derivatives.
//!
//! A full quadratic needs one sample per coefficient. With fewer samples,
//! several Hessians can interpolate the same observations. NEWUOA takes the
//! smallest change in Hessian Frobenius norm. This preserves curvature that
//! the current samples cannot determine. The first fit starts from zero.
//!
//! The trust-region subproblem asks for a small model value within distance
//! delta of the best sample. Powell's approximate solver (TRSAPP) truncates
//! conjugate gradients at the sphere. It can then improve the step along a
//! circle on the sphere. Agreement between observed and predicted decreases
//! controls delta.
//!
//! The resolution rho sets a lower limit on delta. A short or unsuccessful
//! step can mean that distant samples bias the model. A geometry step moves
//! such a sample closer. It maximizes the magnitude of the sample's Lagrange
//! polynomial, which is one at that sample and zero at all others. Its square
//! bounds Powell's update denominator from below. A small denominator warns
//! of dependent interpolation conditions and also prompts a geometry step.
//! With local samples, the method can reduce rho and refine the model.
//!
//! The method assumes a smooth deterministic objective and comparable scales
//! on all coordinates. It accepts no bounds or constraints. The final resolution
//! measures the scale explored near the best sample. It cannot certify
//! stationarity or exclude a better minimum elsewhere.
//!
//! See M. J. D. Powell (2006), *The NEWUOA software for unconstrained
//! optimization without derivatives*.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2};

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

/// Controls for [`newuoa`].
#[derive(Clone, Debug)]
pub struct NewuoaOptions {
    /// Positive finite sample spacing and initial trust radius in design units. Default `1.0`.
    pub initial_radius: f64,
    /// Positive target resolution at most `initial_radius`. Default `1e-6`.
    pub final_radius: f64,
    /// Sample count from n + 2 to (n + 1)(n + 2)/2 for n coordinates.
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

impl Default for NewuoaOptions {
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

impl NewuoaOptions {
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
    options: &NewuoaOptions,
) -> Result<()> {
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "newuoa requires continuous variables.".into(),
        ));
    }
    if problem.constraints.is_some() {
        return Err(DesignOptError::InvalidInput(
            "newuoa does not accept constraints.".into(),
        ));
    }
    if problem
        .bounds
        .lower()
        .iter()
        .chain(problem.bounds.upper())
        .any(|x| x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "newuoa requires unbounded coordinates and rejects finite bounds.".into(),
        ));
    }
    point_count(problem.bounds.dimension(), options.n_interpolation_points)?;
    Ok(())
}

/// One NEWUOA decision and the best observation after that decision.
#[derive(Clone, Debug, serde::Serialize)]
pub struct NewuoaIteration {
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
    /// `"trust-region"`, `"geometry"`, `"reduce-radius"` or `"converged"`.
    pub step_kind: &'static str,
    /// Evaluated design, or None without a new observation.
    pub trial_point: Option<Array1<f64>>,
    /// Merit at the trial design, or None without a trial.
    pub trial_objective_value: Option<f64>,
    /// Actual decrease divided by predicted decrease for a trust-region step only.
    pub reduction_ratio: Option<f64>,
    /// Zero-based row removed from the sample set, or None without replacement.
    pub replaced_index: Option<usize>,
    /// Powell's update denominator for that row, or None without replacement.
    pub denominator: Option<f64>,
    /// Best design before the step.
    pub model_center: Array1<f64>,
    /// Sample designs before the step, one per row, when `retain_model` is true.
    pub interpolation_points: Option<Array2<f64>>,
    /// Sample merits before the step when `retain_model` is true.
    pub interpolation_values: Option<Array1<f64>>,
    /// Model gradient at the center when `retain_model` is true.
    pub model_gradient: Option<Array1<f64>>,
    /// Model Hessian before the step when `retain_model` is true.
    pub model_hessian: Option<Array2<f64>>,
    /// Cumulative work through this decision.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Observe each completed decision. Return true to stop before the convergence test.
pub type NewuoaProgressCallback<'a> = dyn FnMut(&NewuoaIteration) -> bool + 'a;

/// Best observation and selected NEWUOA decisions.
pub type NewuoaResult = InterpolationResult<NewuoaIteration>;

fn norm(x: &Array1<f64>) -> f64 {
    x.iter().copied().fold(0.0, f64::hypot)
}

/// Truncate conjugate gradients and refine a boundary step along great circles.
fn trsapp(model: &Polynomial, delta: f64) -> Option<Array1<f64>> {
    // Solve on the unit ball with a common scale for all model terms.
    let mut step = Array1::zeros(model.gradient.len());
    if model.gradient.iter().all(|&x| x == 0.0) {
        return Some(step);
    }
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
    let initial_norm = norm(&gradient);
    let mut residual = gradient.clone();
    let mut direction = -&residual;
    let mut reduction = 0.0;
    let mut iterations = 0..step.len();
    for _ in iterations.by_ref() {
        let unit = &direction / norm(&direction);
        let slope = residual.dot(&unit);
        if !slope.is_finite() {
            return None;
        }
        if slope >= 0.0 {
            return Some(delta * step);
        }
        // The positive root of ||step + t * unit|| = 1 limits the line search.
        let along: f64 = step.dot(&unit);
        let remaining = (1.0_f64 - step.dot(&step)).max(0.0);
        let boundary = (along * along + remaining).sqrt() - along;
        let curvature = unit.dot(&hessian.dot(&unit));
        if curvature * boundary <= -slope {
            step.scaled_add(boundary, &unit);
            break;
        }
        let length = -slope / curvature;
        step.scaled_add(length, &unit);
        let gain = -0.5 * length * slope;
        reduction += gain;
        let updated = &gradient + hessian.dot(&step);
        let updated_norm = norm(&updated);
        if gain <= 0.01 * reduction || updated_norm <= 0.01 * initial_norm {
            return Some(delta * step);
        }
        direction = -&updated + (updated_norm / norm(&residual)).powi(2) * direction;
        residual = updated;
    }

    // Sample the circle in the plane of the step and the tangential gradient.
    // Refine the best angle by parabolic interpolation.
    for _ in iterations {
        let product = hessian.dot(&step);
        residual = &gradient + &product;
        let mut tangent = step.dot(&residual) * &step - &residual;
        let length = norm(&tangent);
        if length <= 0.01 * norm(&residual) {
            break;
        }
        tangent /= length;
        let spacing = TAU / 50.0;
        let linear = gradient.dot(&step);
        let cross = gradient.dot(&tangent);
        let radial = step.dot(&product);
        let mixed = tangent.dot(&product);
        let transverse = tangent.dot(&hessian.dot(&tangent));
        let mut changes = [0.0; 50];
        let mut best = 0;
        for i in 0..changes.len() {
            let (sine, cosine) = (spacing * i as f64).sin_cos();
            changes[i] = cosine * linear
                + sine * cross
                + 0.5 * cosine.powi(2) * radial
                + cosine * sine * mixed
                + 0.5 * sine.powi(2) * transverse;
            if changes[i] < changes[best] {
                best = i;
            }
        }
        let left = changes[(best + changes.len() - 1) % changes.len()] - changes[best];
        let right = changes[(best + 1) % changes.len()] - changes[best];
        if left + right == 0.0 {
            break;
        }
        let angle = spacing * (best as f64 + 0.5 * (left - right) / (left + right));
        let candidate = angle.cos() * &step + angle.sin() * &tangent;
        let change = candidate.dot(&(&gradient + 0.5 * hessian.dot(&candidate)));
        if change >= changes[0] {
            break;
        }
        step = candidate;
        if changes[0] - change <= -0.01 * change {
            break;
        }
    }
    Some(delta * step)
}

/// Minimize a smooth unconstrained objective with quadratic interpolation.
///
/// Supply one finite start in unbounded continuous coordinates. Each call
/// evaluates one design. `Converged` requires a short or unsuccessful step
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
/// use designopt_point::{PointBounds, newuoa::newuoa, workflow::PointProblem};
/// use ndarray::{ArrayView1, array};
///
/// let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2));
/// let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(2)?, array![0., 0.].view());
/// let result = newuoa(&mut problem, &Default::default(), None)?;
/// assert!(result.success && (result.point[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn newuoa(
    problem: &mut PointProblem<'_, '_>,
    options: &NewuoaOptions,
    mut progress: Option<&mut NewuoaProgressCallback<'_>>,
) -> Result<NewuoaResult> {
    use OptimizationStatus::{
        Converged, MaxEvaluations, MaxIterations, NoRepresentableProgress, NumericalError, Stopped,
    };

    let start = Instant::now();
    validate_problem(problem, options)?;
    if problem.initial_design.nrows() != 1 {
        return Err(DesignOptError::InvalidInput(
            "newuoa requires exactly one initial design.".into(),
        ));
    }
    let initial = problem.initial_design.row(0).to_owned();
    validate_point(initial.view(), &problem.bounds)?;
    let n = initial.len();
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
        if options.max_iterations == 0 {
            break 'solve stopped;
        }
        let mut first = Array1::from_elem(n, rho);
        let Some(mut points) = initial_points(&initial, &first, &-&first, count) else {
            break 'solve (NumericalError, "An initial sample overflowed.");
        };
        let mut values = Array1::zeros(count);
        values[0] = best.objective;
        let mut best_index = 0;

        // Keep each admitted observation if the budget interrupts initialization.
        for row in 1..count {
            if row == 2 * n + 1 {
                // Use the better sign on each coordinate for the mixed terms.
                for i in 0..n {
                    if values[1 + n + i] < values[1 + i] {
                        first[i] = -first[i];
                    }
                }
                let Some(mixed) = initial_points(&initial, &first, &-&first, count) else {
                    break 'solve (NumericalError, "An initial sample overflowed.");
                };
                for i in row..count {
                    points.row_mut(i).assign(&mixed.row(i));
                }
            }
            let point = points.row(row).to_owned();
            if point == initial {
                break 'solve (
                    NoRepresentableProgress,
                    "The initial radius cannot move a coordinate.",
                );
            }
            let Some(sample) = observe(problem, &point, &options.evaluation, &ledger)? else {
                break 'solve denied;
            };
            values[row] = sample.objective;
            if sample.objective < best.objective {
                *best = sample;
                best_index = row;
            }
        }
        let Some(mut models) = InterpolationSet::new(&points, &best.point) else {
            break 'solve (NumericalError, "The initial interpolation set lost rank.");
        };
        let mut previous_hessian = None;
        let mut failed_at_resolution = false;

        for iteration in 1..=options.max_iterations {
            // Interpolate with the least Frobenius-norm change in curvature.
            let Some(model) = models.fit(&values, previous_hessian.as_ref()) else {
                break 'solve (NumericalError, "The quadratic fit failed.");
            };
            let (old_rho, old_delta) = (rho, delta);
            let mut farthest = 0;
            let mut far = 0.0;
            for (i, sample) in models.points().rows().into_iter().enumerate() {
                let distance = norm(&(&sample - &best.point));
                if !distance.is_finite() {
                    break 'solve (NumericalError, "A sample distance overflowed.");
                }
                if distance > far {
                    farthest = i;
                    far = distance;
                }
            }

            // After a failed step at the resolution limit, check the geometry
            // before trying a finer scale.
            let mut length = 0.0;
            let mut pivot = None;
            let mut trial = None;
            let mut short_trial = None;
            if !failed_at_resolution {
                let Some(step) = trsapp(&model, delta) else {
                    break 'solve (NumericalError, "The trust-region calculation failed.");
                };
                subproblems += 1;
                let candidate = &best.point + &step;
                if !candidate.iter().all(|x| x.is_finite()) {
                    break 'solve (NumericalError, "The trust step overflowed.");
                }
                length = delta.min(norm(&step));
                if length < 0.5 * rho {
                    delta = rho.max(0.1 * delta);
                    if candidate != best.point {
                        short_trial = Some(candidate);
                    }
                } else {
                    if candidate == best.point {
                        break 'solve (
                            NoRepresentableProgress,
                            "The trust step rounded to the center.",
                        );
                    }
                    pivot = replacement_index(&models, &candidate, delta, best_index);
                    trial = Some(candidate);
                }
            }

            let step_kind = if pivot.is_some() {
                "trust-region"
            } else if trial.is_some() || far > 2.0 * rho {
                // A weak denominator or a distant sample calls for a geometry step.
                let radius = rho.max((0.5 * delta).min(0.1 * far));
                let Some(candidate) = models.geometry_point(farthest, radius) else {
                    break 'solve (NumericalError, "The geometry step failed.");
                };
                subproblems += 1;
                if models
                    .points()
                    .rows()
                    .into_iter()
                    .any(|point| point == candidate)
                {
                    break 'solve (
                        NoRepresentableProgress,
                        "The geometry step duplicated a sample.",
                    );
                }
                let Some(denominators) = models.denominators(&candidate) else {
                    break 'solve (NumericalError, "The geometry denominator overflowed.");
                };
                if denominators[farthest] <= f64::EPSILON {
                    break 'solve (NumericalError, "The geometry step has a small denominator.");
                }
                pivot = Some((farthest, denominators[farthest]));
                trial = Some(candidate);
                "geometry"
            } else if rho > options.final_radius {
                (rho, delta) = next_radius(rho, options.final_radius);
                "reduce-radius"
            } else {
                trial = short_trial;
                "converged"
            };

            failed_at_resolution = false;
            let mut trial_value = None;
            let mut reduction_ratio = None;
            if let Some(point) = &trial {
                let Some(observation) = observe(problem, point, &options.evaluation, &ledger)?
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
                let record = NewuoaIteration {
                    iteration,
                    point: best.point.clone(),
                    objective_value: best.objective,
                    radius: old_rho,
                    trust_radius: old_delta,
                    step_kind,
                    trial_point: trial.clone(),
                    trial_objective_value: trial_value,
                    reduction_ratio,
                    replaced_index: pivot.map(|(index, _)| index),
                    denominator: pivot.map(|(_, denominator)| denominator),
                    model_center: model.origin,
                    interpolation_points: options.retain_model.then(|| models.points().clone()),
                    interpolation_values: options.retain_model.then(|| values.clone()),
                    model_gradient: options.retain_model.then_some(model.gradient),
                    model_hessian: options.retain_model.then(|| model.hessian.clone()),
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
                let Some(next) = models.replace(index, &point, Some(&best.point)) else {
                    break 'solve (NumericalError, "The updated interpolation set lost rank.");
                };
                models = next;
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
    Ok(NewuoaResult {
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
