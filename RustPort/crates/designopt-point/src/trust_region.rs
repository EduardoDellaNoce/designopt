//! Minimize bounded scalars through truncated-conjugate-gradient quadratic model trials.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1};

use crate::differentiation::{
    Hessian, calculate_gradient, calculate_hessian, maximum_step, project_direction, stable_norm,
};
use crate::evaluation::{CountedObjective, box_feasible, projected_gradient_norm, validate_point};
use crate::{EvaluationCounts, Gradient, Objective, OptimizationStatus};

/// Configure finite box-local trust-region models, derivative work, and optional diagnostics.
#[derive(Clone, Debug)]
pub struct TrustRegionOptions {
    /// Maximum attempted model trials. Zero evaluates only the starting scalar.
    pub max_iterations: usize,
    /// Optional hard objective-call cap, including all derivative probes.
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative stable projected-gradient tolerance.
    pub gradient_tolerance: f64,
    /// Positive finite relative numerical gradient step.
    pub gradient_step: f64,
    /// Positive finite relative numerical Hessian step.
    pub hessian_step: f64,
    /// Positive initial Euclidean step radius.
    pub initial_radius: f64,
    /// Positive maximum radius, at least the initial radius.
    pub maximum_radius: f64,
    /// Positive stopping radius, at most the initial radius.
    pub minimum_radius: f64,
    /// Accept actual/predicted reduction above this finite threshold in `(0,0.25)`.
    pub acceptance_threshold: f64,
    /// Finite relative conjugate-gradient residual target in `(0,1)`.
    pub cg_tolerance: f64,
    /// Retain optional model/trial history independently of progress callbacks.
    pub retain_history: bool,
    /// Include owned gradients and Hessians in observed trial records.
    pub retain_derivatives: bool,
    /// Positive history spacing; first and latest records are also selected.
    pub history_stride: usize,
    /// Positive optional cap on the most recent selected records.
    pub history_limit: Option<usize>,
}

impl Default for TrustRegionOptions {
    /// Return Python trust-region defaults with unlimited objective calls and retained diagnostics.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            gradient_tolerance: 1e-6,
            gradient_step: f64::EPSILON.sqrt(),
            hessian_step: f64::EPSILON.cbrt(),
            initial_radius: 1.0,
            maximum_radius: 100.0,
            minimum_radius: 1e-12,
            acceptance_threshold: 0.1,
            cg_tolerance: 0.1,
            retain_history: true,
            retain_derivatives: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl TrustRegionOptions {
    /// Validate ordered finite radii, derivative steps, residual controls, and history settings.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("gradient_step", self.gradient_step),
            ("hessian_step", self.hessian_step),
            ("initial_radius", self.initial_radius),
            ("maximum_radius", self.maximum_radius),
            ("minimum_radius", self.minimum_radius),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if self.minimum_radius > self.initial_radius
            || self.initial_radius > self.maximum_radius
            || !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance < 0.0
            || !self.acceptance_threshold.is_finite()
            || self.acceptance_threshold <= 0.0
            || self.acceptance_threshold >= 0.25
            || !self.cg_tolerance.is_finite()
            || self.cg_tolerance <= 0.0
            || self.cg_tolerance >= 1.0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput("trust-region controls require minimum <= initial <= maximum radius, nonnegative gradient tolerance, acceptance in (0,0.25), residual fraction in (0,1), and positive retention settings".into()));
        }
        Ok(())
    }
}

/// Explain why a truncated conjugate-gradient model solve stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CgStopReason {
    /// The model residual meets its relative target.
    ResidualTolerance,
    /// Nonpositive resolved directional curvature sent the step to the trust boundary.
    NegativeCurvature,
    /// The next positive-curvature step would leave the trust ball.
    TrustBoundary,
    /// The number of free coordinates limited the recurrence.
    DimensionLimit,
}

impl CgStopReason {
    /// Return the stable lowercase truncated-model stopping name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ResidualTolerance => "residual_tolerance",
            Self::NegativeCurvature => "negative_curvature",
            Self::TrustBoundary => "trust_boundary",
            Self::DimensionLimit => "dimension_limit",
        }
    }
}

/// Store one model proposal separately from the retained design after acceptance or rejection.
#[derive(Clone, Debug)]
pub struct TrustRegionIteration {
    /// One-based attempted model trial.
    pub iteration: usize,
    /// Design at which the gradient and Hessian were formed.
    pub starting_point: Array1<f64>,
    /// Retained endpoint after the trial.
    pub point: Array1<f64>,
    /// Scalar at the retained endpoint.
    pub objective_value: f64,
    /// Starting gradient when derivative diagnostics are enabled.
    pub gradient: Option<Array1<f64>>,
    /// Starting symmetric Hessian when derivative diagnostics are enabled.
    pub hessian: Option<Array2<f64>>,
    /// Proposed bounded design, whether accepted or rejected.
    pub trial_point: Array1<f64>,
    /// Trial scalar, unavailable when the budget prevented its call.
    pub trial_objective_value: Option<f64>,
    /// Actual rounded bounded displacement used by the quadratic prediction.
    pub search_direction: Array1<f64>,
    /// Radius used to construct this proposal.
    pub trust_radius: f64,
    /// Radius selected after its model-agreement test.
    pub next_trust_radius: f64,
    /// Predicted scalar reduction of the actual rounded displacement.
    pub predicted_reduction: f64,
    /// Observed reduction, unavailable when the trial was not evaluated.
    pub actual_reduction: Option<f64>,
    /// Actual/predicted reduction, absent for an unavailable trial or nonpositive prediction.
    pub reduction_ratio: Option<f64>,
    /// True only when model agreement passed the configured threshold.
    pub step_accepted: bool,
    /// Iterations performed by the truncated conjugate-gradient model solve.
    pub cg_iterations: usize,
    /// Mathematical model-solve stopping condition.
    pub cg_stop_reason: CgStopReason,
    /// True when bounded negative-gradient motion had better predicted reduction.
    pub used_cauchy_step: bool,
    /// Stationarity norm at the retained design, absent after an incomplete accepted gradient.
    pub projected_gradient_norm: Option<f64>,
    /// Cumulative invoked objective, derivative, and model-solve work.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe every attempted model trial and return true for a non-successful requested stop.
pub type TrustRegionProgressCallback<'a> = dyn FnMut(&TrustRegionIteration) -> bool + 'a;

/// Return a bounded local endpoint with stable first-order and model-agreement evidence.
#[derive(Clone, Debug)]
pub struct TrustRegionResult {
    /// Finite retained design inside the box.
    pub point: Array1<f64>,
    /// Scalar at the retained design, absent only after a zero-budget initial stop.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, absent when no initial call was made.
    pub initial_objective_value: Option<f64>,
    /// Ordinary numerical termination, independent of history retention.
    pub status: OptimizationStatus,
    /// True only after stable projected stationarity and box feasibility were verified.
    pub success: bool,
    /// Inclusive box feasibility of the retained design. General constraints are not checked.
    pub feasible: bool,
    /// Human-readable termination evidence.
    pub message: String,
    /// Attempted model trials, including an unevaluated budget-interrupted proposal.
    pub n_iterations: usize,
    /// Invoked objective calls, attempted derivatives, and truncated model solves.
    pub counts: EvaluationCounts,
    /// Stationarity norm at the final retained design, when its gradient is available.
    pub projected_gradient_norm: Option<f64>,
    /// Radius after the last model-agreement test.
    pub final_radius: f64,
    /// Total wall-clock seconds, including user callbacks.
    pub elapsed_seconds: f64,
    /// Optional selected trial/model records.
    pub history: Vec<TrustRegionIteration>,
}

/// Minimize one bounded finite scalar with truncated-Newton trust-region trials.
///
/// Supply a mutable objective, one finite bounded design, validated options, and optional mutable
/// analytic gradient/Hessian callbacks. Numerical derivatives keep every probe inside the box.
/// An optional progress callback observes attempted proposals independently of retained history.
/// Return the retained endpoint, first-order evidence, actual work counts, radii, and optional history.
/// Invalid inputs and callback failures return `Err`; budgets and internal numerical limits return statuses.
///
/// Truncated conjugate gradient approximately minimizes a quadratic model inside a Euclidean ball.
/// Nonpositive curvature or ball-boundary arrival truncates that recurrence.
/// Compare the bounded model step with the Cauchy step, which follows projected negative-gradient motion.
/// Accept a trial only when actual reduction agrees sufficiently with positive predicted reduction.
/// Rejected trials retain the point and reuse its gradient and Hessian at a smaller radius.
/// Stable projected-gradient stationarity certifies local first-order evidence, not a global minimum.
/// Dense Hessians cost quadratic storage; numerical Hessians also require quadratic model probes.
#[allow(clippy::too_many_arguments)]
pub fn trust_region(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &TrustRegionOptions,
    mut gradient_callback: Option<&mut dyn Gradient>,
    mut hessian_callback: Option<&mut dyn Hessian>,
    mut progress: Option<&mut TrustRegionProgressCallback<'_>>,
) -> Result<TrustRegionResult> {
    let start = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
    let mut current = initial_point.to_owned();
    let mut calls = CountedObjective {
        objective,
        limit: options.max_evaluations,
        counts: EvaluationCounts::default(),
    };
    let initial_value = calls.evaluate(&current)?;
    let mut value = initial_value;
    let mut gradient: Option<Array1<f64>> = None;
    let mut hessian: Option<Array2<f64>> = None;
    let mut radius = options.initial_radius;
    let mut norm = None;
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let mut status = if value.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let mut message = "Maximum model trials reached without a stationarity certificate.";
    let diagnostics = options.retain_history || progress.is_some();

    for iteration in 1..=options.max_iterations {
        let Some(current_value) = value else { break };
        if gradient.is_none() {
            gradient = calculate_gradient(
                &mut calls,
                &current,
                current_value,
                bounds,
                options.gradient_step,
                &mut gradient_callback,
            )?;
        }
        let Some(g) = gradient.as_ref() else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        norm = Some(projected_gradient_norm(&current, g, bounds));
        if norm.is_some_and(|measure| measure <= options.gradient_tolerance) {
            status = OptimizationStatus::Converged;
            message = "Stable projected gradient is within gradient_tolerance.";
            break;
        }
        if hessian.is_none() {
            hessian = calculate_hessian(
                &mut calls,
                &current,
                current_value,
                bounds,
                options.hessian_step,
                &mut hessian_callback,
            )?;
        }
        let Some(h) = hessian.as_ref() else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        let mut projected_negative = -g;
        project_direction(&mut projected_negative, &current, bounds);
        if projected_negative.iter().all(|&d| d == 0.0) {
            status = OptimizationStatus::NoFeasibleStep;
            message = "Only rounding-scale bound motion remains before stable stationarity.";
            break;
        }
        let free = free_coordinates(&current, g, bounds);
        calls.counts.subproblems += 1;
        let Some(cg) = truncated_cg(g, h, &free, radius, options.cg_tolerance) else {
            status = OptimizationStatus::NumericalError;
            message = "Conjugate-gradient model arithmetic left its supported finite range.";
            break;
        };
        let fraction = maximum_step(&current, &cg.step, bounds).min(1.0);
        let mut displacement = &cg.step * fraction;
        let cauchy_norm = stable_norm(&projected_negative);
        let mut cauchy_length =
            (radius / cauchy_norm).min(maximum_step(&current, &projected_negative, bounds));
        let cauchy_curvature = projected_negative.dot(&h.dot(&projected_negative));
        if cauchy_curvature > 0.0 {
            cauchy_length =
                cauchy_length.min(projected_negative.dot(&projected_negative) / cauchy_curvature);
        }
        let cauchy = &projected_negative * cauchy_length;
        let cg_reduction = model_reduction(g, h, &displacement);
        let cauchy_reduction = model_reduction(g, h, &cauchy);
        if !cg_reduction.is_finite() || !cauchy_reduction.is_finite() {
            status = OptimizationStatus::NumericalError;
            message = "Quadratic model reduction is not finite.";
            break;
        }
        let used_cauchy = cauchy_reduction > cg_reduction;
        if used_cauchy {
            displacement = cauchy;
        }
        let trial =
            Array1::from_iter((0..current.len()).map(|i| {
                (current[i] + displacement[i]).clamp(bounds.lower()[i], bounds.upper()[i])
            }));
        displacement = &trial - &current;
        let predicted = model_reduction(g, h, &displacement);
        let no_motion = trial == current;
        let trial_value = if no_motion {
            Some(current_value)
        } else {
            calls.evaluate(&trial)?
        };
        let mut budget = trial_value.is_none();
        let actual = trial_value.map(|scalar| current_value - scalar);
        let raw_ratio = actual.and_then(|reduction| {
            if predicted > 0.0 && predicted.is_finite() && reduction.is_finite() {
                Some(reduction / predicted)
            } else {
                None
            }
        });
        let ratio_overflow = raw_ratio.is_some_and(|agreement| !agreement.is_finite());
        let ratio = raw_ratio.filter(|agreement| agreement.is_finite());
        let accepted = ratio.is_some_and(|agreement| {
            agreement.is_finite() && agreement > options.acceptance_threshold
        }) && trial_value.is_some_and(|scalar| scalar < current_value);
        let mut next_radius = radius;
        if !budget && !ratio_overflow {
            if ratio.is_none_or(|agreement| agreement < 0.25) {
                next_radius = radius * 0.25;
            } else if ratio.is_some_and(|agreement| agreement > 0.75)
                && stable_norm(&displacement) >= 0.9 * radius
            {
                next_radius = (2.0 * radius).min(options.maximum_radius);
            }
        }
        let next_point = if accepted {
            trial.clone()
        } else {
            current.clone()
        };
        let next_value = if accepted {
            trial_value.expect("accepted trial is evaluated")
        } else {
            current_value
        };
        let mut next_gradient = None;
        if accepted {
            next_gradient = calculate_gradient(
                &mut calls,
                &next_point,
                next_value,
                bounds,
                options.gradient_step,
                &mut gradient_callback,
            )?;
            norm = next_gradient
                .as_ref()
                .map(|new_gradient| projected_gradient_norm(&next_point, new_gradient, bounds));
            if next_gradient.is_none() {
                budget = true;
            }
        }
        n_iterations = iteration;
        let record = TrustRegionIteration {
            iteration,
            starting_point: current.clone(),
            point: next_point.clone(),
            objective_value: next_value,
            gradient: (diagnostics && options.retain_derivatives).then(|| g.clone()),
            hessian: (diagnostics && options.retain_derivatives).then(|| h.clone()),
            trial_point: trial,
            trial_objective_value: trial_value,
            search_direction: displacement,
            trust_radius: radius,
            next_trust_radius: next_radius,
            predicted_reduction: predicted,
            actual_reduction: actual,
            reduction_ratio: ratio,
            step_accepted: accepted,
            cg_iterations: cg.iterations,
            cg_stop_reason: cg.reason,
            used_cauchy_step: used_cauchy,
            projected_gradient_norm: norm,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        let requested_stop = progress.as_mut().is_some_and(|callback| callback(&record));
        if options.retain_history {
            retain_record(&mut history, record, options);
        }
        current = next_point;
        value = Some(next_value);
        radius = next_radius;
        if accepted {
            gradient = next_gradient;
            hessian = None;
        }
        if budget {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if requested_stop {
            status = OptimizationStatus::Stopped;
            message = "Stopped by progress callback without a convergence certificate.";
            break;
        }
        if ratio_overflow
            || !predicted.is_finite()
            || actual.is_some_and(|reduction| !reduction.is_finite())
        {
            status = OptimizationStatus::NumericalError;
            message = "Actual reduction, predicted reduction, or their agreement ratio left the finite supported range.";
            break;
        }
        if accepted && norm.is_some_and(|measure| measure <= options.gradient_tolerance) {
            status = OptimizationStatus::Converged;
            message = "Stable projected gradient is within gradient_tolerance.";
            break;
        }
        if no_motion {
            status = OptimizationStatus::NoRepresentableProgress;
            message =
                "The nonstationary quadratic proposal cannot change stored bounded coordinates.";
            break;
        }
        if radius < options.minimum_radius {
            status = OptimizationStatus::NoFeasibleStep;
            message = "Trust radius fell below minimum_radius before stationarity.";
            break;
        }
    }
    if status == OptimizationStatus::MaxEvaluations {
        message = "Objective-call budget exhausted without exceeding its hard cap.";
    }
    let feasible = box_feasible(current.view(), bounds);
    Ok(TrustRegionResult {
        point: current,
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial_value,
        status,
        success: status == OptimizationStatus::Converged && feasible,
        feasible,
        message: message.into(),
        n_iterations,
        counts: calls.counts,
        projected_gradient_norm: norm,
        final_radius: radius,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history,
    })
}

/// Identify coordinates permitted by active-bound first-order conditions, including fixed coordinates.
fn free_coordinates(point: &Array1<f64>, gradient: &Array1<f64>, bounds: &DesignBox) -> Vec<bool> {
    (0..point.len())
        .map(|i| {
            let at_lower = point[i]
                <= bounds.lower()[i]
                    + 8.0 * f64::EPSILON * point[i].abs().max(bounds.lower()[i].abs());
            let at_upper = point[i]
                >= bounds.upper()[i]
                    - 8.0 * f64::EPSILON * point[i].abs().max(bounds.upper()[i].abs());
            !(bounds.lower()[i] == bounds.upper()[i]
                || at_lower && gradient[i] > 0.0
                || at_upper && gradient[i] < 0.0)
        })
        .collect()
}

/// Store a truncated conjugate-gradient displacement and its mathematical stopping evidence.
struct CgSolution {
    step: Array1<f64>,
    iterations: usize,
    reason: CgStopReason,
}

/// Approximately minimize a finite symmetric quadratic inside a trust ball on free coordinates.
fn truncated_cg(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    free: &[bool],
    radius: f64,
    tolerance: f64,
) -> Option<CgSolution> {
    let mut residual = gradient.clone();
    for i in 0..free.len() {
        if !free[i] {
            residual[i] = 0.0;
        }
    }
    let mut squared = residual.dot(&residual);
    if !squared.is_finite() || squared <= 0.0 {
        return None;
    }
    let target = tolerance * squared.sqrt();
    let mut direction = -&residual;
    let mut step = Array1::zeros(gradient.len());
    let mut reason = CgStopReason::DimensionLimit;
    let mut iterations = 0;
    for iteration in 1..=free.iter().filter(|&&active| active).count() {
        iterations = iteration;
        let mut product = hessian.dot(&direction);
        for i in 0..free.len() {
            if !free[i] {
                product[i] = 0.0;
            }
        }
        let curvature = direction.dot(&product);
        let boundary = boundary_length(&step, &direction, radius)?;
        if !curvature.is_finite() {
            return None;
        }
        if curvature <= 0.0 {
            step += &(&direction * boundary);
            reason = CgStopReason::NegativeCurvature;
            break;
        }
        let length = squared / curvature;
        if length >= boundary {
            step += &(&direction * boundary);
            reason = CgStopReason::TrustBoundary;
            break;
        }
        step += &(&direction * length);
        residual += &(&product * length);
        let next_squared = residual.dot(&residual);
        if !next_squared.is_finite() {
            return None;
        }
        if next_squared.sqrt() <= target {
            reason = CgStopReason::ResidualTolerance;
            break;
        }
        direction = -&residual + &(&direction * (next_squared / squared));
        squared = next_squared;
    }
    if step.iter().any(|x| !x.is_finite()) {
        None
    } else {
        Some(CgSolution {
            step,
            iterations,
            reason,
        })
    }
}

/// Find the positive ray length reaching the trust sphere using radius-scaled geometry.
fn boundary_length(step: &Array1<f64>, direction: &Array1<f64>, radius: f64) -> Option<f64> {
    let norm = stable_norm(direction);
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let unit = direction / norm;
    let scaled = step / radius;
    let cross = scaled.dot(&unit);
    let gap = (1.0 - scaled.dot(&scaled)).max(0.0);
    let root = (cross * cross + gap).sqrt();
    let distance = if cross > 0.0 {
        gap / (root + cross)
    } else {
        root - cross
    };
    let length = (radius / norm) * distance;
    if length.is_finite() && length >= 0.0 {
        Some(length)
    } else {
        None
    }
}

/// Return predicted scalar decrease of a finite displacement in its quadratic Taylor model.
fn model_reduction(gradient: &Array1<f64>, hessian: &Array2<f64>, step: &Array1<f64>) -> f64 {
    -gradient.dot(step) - 0.5 * step.dot(&hessian.dot(step))
}

/// Keep first, stride-aligned, and latest model records, then apply the recent-record cap.
fn retain_record(
    history: &mut Vec<TrustRegionIteration>,
    record: TrustRegionIteration,
    options: &TrustRegionOptions,
) {
    if history
        .last()
        .is_some_and(|last| last.iteration != 1 && last.iteration % options.history_stride != 0)
    {
        history.pop();
    }
    history.push(record);
    if let Some(limit) = options.history_limit
        && history.len() > limit
    {
        history.drain(..history.len() - limit);
    }
}
