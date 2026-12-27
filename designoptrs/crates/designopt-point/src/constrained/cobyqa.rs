//! Constrained optimization by quadratic approximations (COBYQA).
//!
//! COBYQA uses trust-region sequential quadratic programming without derivative
//! callbacks. A common set of samples determines a quadratic model of the
//! objective and of each constraint. If the observations leave curvature
//! undetermined, the fit minimizes the change in the Hessian's Frobenius norm.
//!
//! The Byrd-Omojokun split separates feasibility and descent. A normal dogleg
//! reduces the Euclidean norm of the linearized equality residuals and positive
//! inequality residuals. The tangential step then minimizes a quadratic with
//! Lagrangian curvature. It preserves the linearized equalities and limits
//! inequality violations to the levels reached by the normal step. An active
//! set handles blocking inequalities and bounds. A second-order correction
//! can bring the tangent endpoint closer to a curved constraint.
//!
//! The merit adds a penalty times the residual norm to the objective. The
//! penalty can increase to favor feasibility. Agreement between predicted
//! and observed merit reductions controls the trust radius. Before lowering
//! its minimum value, the resolution, geometry steps replace distant samples
//! to keep the models local. All evaluations respect bounds. Fixed coordinates
//! stay out of the models.
//!
//! The method assumes smooth deterministic functions on the box and comparable
//! coordinate scales. Noise or a nearly singular interpolation set can spoil
//! the models. The final resolution measures local progress. It does not prove
//! stationarity or global optimality.
//!
//! See Ragonneau (2022), *Model-Based Derivative-Free Optimization Methods
//! and Software*, and Ragonneau and Zhang (2024), COBYQA.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::VecDeque, time::Instant};

use super::byrd_omojokun::{merit_prediction, normal_step, tangential_step};
use super::{
    ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptimizationResult,
    ConstrainedProgressCallback, ModelCalls, ModelPoint, NonlinearConstraints, finish, positive,
    validate_problem_with_empty,
};
use crate::bobyqa::{altmov, bounded_point};
use crate::differentiation::stable_norm;
use crate::interpolation_models::{InterpolationSet, Polynomial};
use crate::least_squares::gauss_newton_step;
use crate::merit::merit_record;
use crate::quadratic_interpolation::{
    initial_points, next_radius, next_trust_radius, point_count, replacement_index,
};
use crate::{
    EvaluationBudget, EvaluationLedger, EvaluationOptions, Objective, OptimizationStatus,
    PointBounds,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Array3, ArrayView1, Axis, array};

/// Controls for [`cobyqa`].
#[derive(Clone, Debug)]
pub struct CobyqaOptions {
    /// Positive finite initial trust radius and sample spacing in design units. Default 1.
    pub initial_radius: f64,
    /// Positive final resolution, at most `initial_radius`. Default 1e-6.
    /// Tradeoff: a larger radius saves evaluations but can miss nearby improvements.
    pub final_radius: f64,
    /// Sample count from n + 2 to (n + 1)(n + 2)/2 for n free coordinates.
    /// The default None selects 2n + 1, enough to fit diagonal curvature.
    /// A fixed box requires None. Fewer points save evaluations but can miss curvature.
    pub n_interpolation_points: Option<usize>,
    /// Step limit after initialization. Zero evaluates only the start. Default 1000.
    pub max_iterations: usize,
    /// Positive combined objective and constraint row cap. Default 10000.
    pub max_evaluations: usize,
    /// Optional terms in the objective before the adaptive penalty. Default raw objective.
    pub evaluation: EvaluationOptions,
    /// Keep records independently of the progress callback. Default true.
    pub retain_history: bool,
    /// Positive record spacing. The first and newest records also qualify. Default 1.
    pub history_stride: usize,
    /// Positive cap on recent records. The default None sets no limit.
    pub history_limit: Option<usize>,
    /// Keep samples and model derivatives for each recorded step. Default false.
    pub retain_model: bool,
}

impl Default for CobyqaOptions {
    fn default() -> Self {
        Self {
            initial_radius: 1.,
            final_radius: 1e-6,
            n_interpolation_points: None,
            max_iterations: 1000,
            max_evaluations: 10_000,
            evaluation: EvaluationOptions::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_model: false,
        }
    }
}

impl CobyqaOptions {
    /// Check the radii, sample count, row cap, history settings and evaluation policy.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls. The solver checks dimension-dependent limits.
    pub fn validate(&self) -> Result<()> {
        positive("initial_radius", self.initial_radius)?;
        if !(self.final_radius > 0. && self.final_radius <= self.initial_radius) {
            return Err(DesignOptError::InvalidInput(
                "final_radius must be in (0, initial_radius].".into(),
            ));
        }
        if self.n_interpolation_points.is_some_and(|count| count < 3) {
            return Err(DesignOptError::InvalidInput(
                "n_interpolation_points must be at least three.".into(),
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

/// One COBYQA decision in [`ConstrainedIteration`].
///
/// Model rows start with the objective, then equalities, then inequalities.
/// The models have m rows and n free coordinates.
/// A uniformly inactive inequality has zero gradient and Hessian.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CobyqaDiagnostics {
    /// Resolution before the step.
    pub radius: f64,
    /// Trust radius before the step.
    pub trust_radius: f64,
    /// "trust-region", "geometry", "recenter", "reduce-radius" or "converged".
    pub step_kind: &'static str,
    /// Weight on the Euclidean residual norm.
    pub penalty: f64,
    /// Normal step in free coordinates. None when checking sample geometry directly.
    pub normal_step: Option<Array1<f64>>,
    /// Tangent before correction in free coordinates. None without a split step.
    pub tangential_step: Option<Array1<f64>>,
    /// Evaluated design with fixed coordinates. None without a trial.
    pub trial_point: Option<Array1<f64>>,
    /// Predicted merit reduction. None without an evaluated trust-region step.
    pub predicted_reduction: Option<f64>,
    /// Ratio of actual to predicted reduction. None without an evaluated trust-region step.
    pub reduction_ratio: Option<f64>,
    /// True if the trial became the center.
    pub accepted: bool,
    /// Design before the step, including fixed coordinates.
    pub model_center: Array1<f64>,
    /// Pre-step sample designs, one per row with fixed coordinates. None unless retained.
    pub interpolation_points: Option<Array2<f64>>,
    /// Model gradients at the center, shape (m, n). None unless retained.
    pub model_gradients: Option<Array2<f64>>,
    /// Model Hessians at the center, shape (m, n, n). None unless retained.
    pub model_hessians: Option<Array3<f64>>,
}

/// Keep the original constraint witness together with the modeled values.
#[derive(Clone)]
struct Sample {
    value: ModelPoint,
    residuals: Array1<f64>,
    violation: f64,
}

impl Sample {
    /// An inactive inequality can use zero model derivatives only while all samples agree.
    fn same_inactive_rows(&self, other: &Self) -> bool {
        self.value
            .residuals
            .inequality
            .iter()
            .zip(&other.value.residuals.inequality)
            .all(|(&a, &b)| (a == f64::NEG_INFINITY) == (b == f64::NEG_INFINITY))
    }

    fn rank(&self, penalty: f64) -> Option<(f64, f64)> {
        let merit = self.value.objective + penalty * self.violation;
        merit.is_finite().then_some((merit, self.violation))
    }
}

/// The merit charges only the positive part of each inequality.
fn violation(residuals: &Array1<f64>, equalities: usize) -> f64 {
    residuals
        .iter()
        .enumerate()
        .filter(|&(i, &v)| i < equalities || v > 0.)
        .fold(0.0, |length, (_, &v)| length.hypot(v))
}

fn observe(
    calls: &mut ModelCalls<'_, '_>,
    point: &Array1<f64>,
    evaluation: &EvaluationOptions,
) -> Result<Option<Sample>> {
    let Some(mut value) = calls.evaluate(point)?.complete() else {
        return Ok(None);
    };
    value.objective = merit_record(
        point.view(),
        array![value.objective].view(),
        Some(&value.residuals),
        evaluation,
        false,
    )?
    .objective;
    let rows = &value.residuals;
    // Fit zero data for inactive rows. Keep the original residual for
    // the witness and the active set, where zero would mean a binding row.
    let residuals = Array1::from_iter(
        rows.equality.iter().copied().chain(
            rows.inequality
                .iter()
                .map(|&g| if g == f64::NEG_INFINITY { 0. } else { g }),
        ),
    );
    let violation = violation(&residuals, rows.equality.len());
    Ok(Some(Sample {
        value,
        residuals,
        violation,
    }))
}

/// Choose two distinct axis displacements, both on one side near a bound.
fn box_samples(
    start: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
    count: usize,
) -> Option<Array2<f64>> {
    let mut first = Array1::zeros(start.len());
    let mut second = Array1::zeros(start.len());
    for i in 0..start.len() {
        let down = start[i] - lower[i];
        let up = upper[i] - start[i];
        let sign = if up >= down { 1. } else { -1. };
        let (near, far) = (down.min(up), down.max(up));
        if near < 0.5 * radius.min(far) {
            first[i] = sign * radius.min(0.5 * far);
            second[i] = 2. * first[i];
        } else {
            first[i] = sign * radius.min(far);
            second[i] = -sign * radius.min(near);
        }
    }
    let mut points = initial_points(start, &first, &second, count)?;
    for ((_, i), x) in points.indexed_iter_mut() {
        *x = x.clamp(lower[i], upper[i]);
    }
    Some(points)
}

/// Return the minimum-norm minimizer of ||matrix * x + residual||.
fn least_squares(matrix: &Array2<f64>, residual: &Array1<f64>) -> Option<Array1<f64>> {
    if matrix.is_empty() {
        return Some(Array1::zeros(matrix.ncols()));
    }
    gauss_newton_step(matrix, residual, (0..matrix.ncols()).collect()).map(|(step, _)| step)
}

/// Follow the feasibility dogleg and restart on blocking bounds.
fn normal(
    residuals: &Array1<f64>,
    jacobian: &Array2<f64>,
    equalities: usize,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
) -> Option<Array1<f64>> {
    let n = lower.len();
    let mut best = Array1::zeros(n);
    let mut remaining = violation(residuals, equalities);
    if remaining == 0. {
        return Some(best);
    }
    let mut active: Vec<_> = residuals
        .iter()
        .enumerate()
        .map(|(i, &r)| i < equalities || r > 0.)
        .collect();
    let mut clipped = false;
    // Include newly violated inequalities in the next least-squares problem.
    for _ in 0..=active.len() - equalities {
        let selected: Vec<_> = (0..active.len()).filter(|&i| active[i]).collect();
        let rows = jacobian.select(Axis(0), &selected);
        let offsets = residuals.select(Axis(0), &selected);
        let mut step = Array1::<f64>::zeros(n);
        let mut free: Vec<_> = (0..n).collect();
        while !free.is_empty() {
            // Only fixed components are nonzero before each restart.
            let room = radius
                * (1. - (stable_norm(&step) / radius / 0.8).powi(2))
                    .max(0.)
                    .sqrt();
            if room == 0. {
                break;
            }
            let dogleg = normal_step(
                &(&offsets + rows.dot(&step)),
                &rows.select(Axis(1), &free),
                room,
            )
            .ok()?;
            let mut blocked = false;
            for (&j, &value) in free.iter().zip(&dogleg) {
                step[j] = value.clamp(lower[j], upper[j]);
                blocked |= step[j] != value;
            }
            if !blocked {
                break;
            }
            clipped = true;
            let mut next = Vec::new();
            for (&j, &value) in free.iter().zip(&dogleg) {
                if step[j] == value {
                    next.push(j);
                    step[j] = 0.;
                }
            }
            free = next;
        }
        let linear = residuals + jacobian.dot(&step);
        if !linear.iter().all(|v| v.is_finite()) {
            return None;
        }
        let error = violation(&linear, equalities);
        if error < remaining {
            best = step;
            remaining = error;
        }
        let mut added = false;
        for (used, &value) in active.iter_mut().zip(&linear) {
            if !*used && value > 0. {
                *used = true;
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    if !clipped || remaining == 0. {
        return Some(best);
    }
    // Clipping a dogleg can freeze the wrong coordinates. Compare it
    // with the projected Cauchy step, using all rows for an upper bound
    // on curvature if another inequality becomes positive along the ray.
    let mut excess = residuals.clone();
    for x in excess.iter_mut().skip(equalities) {
        *x = x.max(0.);
    }
    let mut descent = -jacobian.t().dot(&excess);
    for (i, d) in descent.iter_mut().enumerate() {
        if lower[i] == 0. && *d < 0. || upper[i] == 0. && *d > 0. {
            *d = 0.;
        }
    }
    let slope = stable_norm(&descent);
    if slope > 0. {
        let direction = descent / slope;
        let speed = stable_norm(&jacobian.dot(&direction));
        let mut length = (0.8 * radius).min((slope / speed) / speed);
        for (i, &d) in direction.iter().enumerate() {
            if d != 0. {
                length = length.min(if d > 0. { upper[i] / d } else { lower[i] / d });
            }
        }
        let cauchy =
            Array1::from_shape_fn(n, |i| (length * direction[i]).clamp(lower[i], upper[i]));
        if violation(&(residuals + jacobian.dot(&cauchy)), equalities) < remaining {
            return Some(cauchy);
        }
    }
    Some(best)
}

/// Linearized constraints with bound rows after the modeled constraints.
struct Linearization {
    rows: Array2<f64>,
    offsets: Array1<f64>,
    equalities: usize,
}

impl Linearization {
    fn new(
        jacobian: &Array2<f64>,
        center: &Sample,
        lower: &Array1<f64>,
        upper: &Array1<f64>,
    ) -> Self {
        let (m, n) = jacobian.dim();
        let mut rows = Array2::zeros((m + 2 * n, n));
        for (i, row) in jacobian.rows().into_iter().enumerate() {
            rows.row_mut(i).assign(&row);
        }
        for i in 0..n {
            rows[(m + i, i)] = -1.;
            rows[(m + n + i, i)] = 1.;
        }
        let original = &center.value.residuals;
        let offsets = Array1::from_iter(
            original
                .equality
                .iter()
                .chain(&original.inequality)
                .chain(lower)
                .copied()
                .chain(upper.iter().map(|&u| -u)),
        );
        Self {
            rows,
            offsets,
            equalities: center.value.residuals.equality.len(),
        }
    }

    /// Estimate multipliers on active rows, dropping negative inequality prices.
    fn lagrangian(&self, fits: &[Polynomial]) -> Option<Array2<f64>> {
        let mut active: Vec<_> = (0..self.offsets.len())
            .filter(|&i| i < self.equalities || self.offsets[i] >= -f64::EPSILON.sqrt())
            .collect();
        let mut hessian = fits[0].hessian.clone();
        while !active.is_empty() {
            let face = self.rows.select(Axis(0), &active);
            let prices = least_squares(&face.t().to_owned(), &fits[0].gradient)?;
            if let Some(i) = (self.equalities..prices.len())
                .filter(|&i| prices[i] < 0.)
                .min_by(|&a, &b| prices[a].total_cmp(&prices[b]))
            {
                active.remove(i);
                continue;
            }
            for (&i, &weight) in active.iter().zip(&prices) {
                if i + 1 < fits.len() {
                    hessian.scaled_add(weight, &fits[i + 1].hessian);
                }
            }
            break;
        }
        hessian.iter().all(|x| x.is_finite()).then_some(hessian)
    }

    /// Minimize the Lagrangian model on successive faces of the linearized constraints.
    fn tangent(
        &self,
        gradient: &Array1<f64>,
        hessian: &Array2<f64>,
        normal: &Array1<f64>,
        lower: &Array1<f64>,
        upper: &Array1<f64>,
        radius: f64,
    ) -> Option<Array1<f64>> {
        let mut limits = self.rows.dot(normal);
        for i in self.equalities..limits.len() {
            limits[i] = limits[i].max(-self.offsets[i]);
        }
        let mut active: Vec<_> = (0..self.equalities).collect();
        let mut step = normal.clone();
        let tolerance = 64. * f64::EPSILON * normal.len() as f64;
        let scales = Array1::from_iter(
            self.rows
                .rows()
                .into_iter()
                .map(|row| row.iter().copied().fold(0., f64::hypot)),
        );
        if !scales.iter().all(|x| x.is_finite()) {
            return None;
        }
        for _ in 0..=2 * self.rows.nrows() {
            // The nearest point on this face is orthogonal to its tangent
            // space, leaving the correct squared radius for the tangent.
            let face = self.rows.select(Axis(0), &active);
            let base = least_squares(&face, &(-face.dot(&step)))?;
            let target = &base + tangential_step(gradient, hessian, &face, &base, radius).ok()?;
            let direction = &target - &step;
            let change = direction.dot(&(gradient + 0.5 * hessian.dot(&(&step + &target))));
            if !change.is_finite() {
                return None;
            }
            if change < 0. {
                let rates = self.rows.dot(&direction);
                let slack = &limits - self.rows.dot(&step);
                let mut fraction = 1.;
                let mut blocker = None;
                for i in self.equalities..rates.len() {
                    let room = slack[i].max(0.);
                    if rates[i] > room + tolerance * scales[i] * radius
                        && !active.contains(&i)
                        && room / rates[i] < fraction
                    {
                        fraction = room / rates[i];
                        blocker = Some(i);
                    }
                }
                if let Some(i) = blocker {
                    step.scaled_add(fraction, &direction);
                    active.push(i);
                    continue;
                }
                step = target;
            }
            // A negative multiplier permits descent away from this face.
            if active.len() == self.equalities || stable_norm(&step) >= (1. - tolerance) * radius {
                break;
            }
            let residual = gradient + hessian.dot(&step);
            let prices =
                least_squares(&face.t().to_owned(), &residual)? * scales.select(Axis(0), &active);
            let release =
                (self.equalities..active.len()).min_by(|&a, &b| prices[a].total_cmp(&prices[b]))?;
            if prices[release] >= -tolerance * stable_norm(&residual) {
                break;
            }
            active.remove(release);
        }
        for (i, x) in step.iter_mut().enumerate() {
            *x = x.clamp(lower[i], upper[i]);
        }
        Some(step - normal)
    }
}

struct SplitStep {
    normal: Array1<f64>,
    tangent: Array1<f64>,
    step: Array1<f64>,
    penalty: f64,
    predicted: f64,
}

/// Predict the merit reduction and correct curvature missed by linearization.
fn split_step(
    center: &Sample,
    fits: &[Polynomial],
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
    penalty: f64,
) -> Option<SplitStep> {
    let residuals = &center.residuals;
    let jacobian = Array2::from_shape_fn((residuals.len(), lower.len()), |(i, j)| {
        fits[i + 1].gradient[j]
    });
    let linearization = Linearization::new(&jacobian, center, lower, upper);
    let equalities = linearization.equalities;
    let gradient = &fits[0].gradient;
    let hessian = linearization.lagrangian(fits)?;
    let normal_step = normal(residuals, &jacobian, equalities, lower, upper, radius)?;
    let tangent = linearization.tangent(gradient, &hessian, &normal_step, lower, upper, radius)?;
    let mut step = &normal_step + &tangent;
    let linear = residuals + jacobian.dot(&step);
    if !linear.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut gain = center.violation - violation(&linear, equalities);
    if gain.abs() <= 64. * f64::EPSILON * center.violation {
        gain = 0.;
    }
    let change = step.dot(&(gradient + 0.5 * hessian.dot(&step)));
    let (penalty, predicted) = merit_prediction(change, gain, penalty);
    if !predicted.is_finite() || !penalty.is_finite() {
        return None;
    }

    // A tangent to a curved equality can leave the surface by order ||step||².
    if !residuals.is_empty() && stable_norm(&tangent) > stable_norm(&normal_step) {
        let mut quadratic = linear.clone();
        for (q, model) in quadratic.iter_mut().zip(&fits[1..]) {
            *q += 0.5 * step.dot(&model.hessian.dot(&step));
            if !q.is_finite() {
                return None;
            }
        }
        if violation(&quadratic, equalities) > violation(&linear, equalities) {
            let correction = normal(
                &quadratic,
                &jacobian,
                equalities,
                &(lower - &step),
                &(upper - &step),
                0.5 * stable_norm(&step),
            )?;
            step += &correction;
            let length = stable_norm(&step);
            if length > radius {
                step *= radius / length;
            }
        }
    }
    Some(SplitStep {
        normal: normal_step,
        tangent,
        step,
        penalty,
        predicted,
    })
}

/// Refit each model with the smallest possible change to its previous curvature.
fn fit_models(
    models: &InterpolationSet,
    samples: &[Sample],
    previous: &[Polynomial],
) -> Option<Vec<Polynomial>> {
    (0..=samples[0].residuals.len())
        .map(|i| {
            let column = Array1::from_iter(samples.iter().map(|sample| {
                if i == 0 {
                    sample.value.objective
                } else {
                    sample.residuals[i - 1]
                }
            }));
            models.fit(&column, previous.get(i).map(|p| &p.hessian))
        })
        .collect()
}

/// Minimize a smooth constrained objective by quadratic interpolation.
///
/// The starting point must be finite and inside the box. Bounds may be
/// infinite or fixed. Use [`NonlinearConstraints::bound_only`] for a box
/// without residuals. The progress callback sees every completed iteration
/// and can stop the run before the resolution test.
/// With [`super::NonfiniteModelPolicy::Reject`], a negative-infinite inequality
/// stays inactive. A row that switches between finite and negative-infinite
/// values cannot support interpolation and gives `NumericalError`.
///
/// The returned objective excludes the adaptive penalty. Convergence needs
/// a feasible design and a short or failed step at the final resolution,
/// with all samples within twice that resolution. A fixed box needs only
/// its single observation. Each split step and geometry search counts as
/// one subproblem. Model derivatives need no derivative callbacks.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls or a start outside the box.
/// Propagates callback errors and rejects outputs that violate their contracts.
pub fn cobyqa(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &CobyqaOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    cobyqa_with_budget(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        None,
        progress,
    )
}

/// A workflow can spend its entire budget before this phase starts.
/// Keep that limit separate from the positive standalone evaluation cap.
pub(crate) fn cobyqa_with_budget(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &CobyqaOptions,
    remaining: Option<usize>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    let free: Vec<_> = (0..bounds.dimension())
        .filter(|&j| bounds.lower()[j] < bounds.upper()[j])
        .collect();
    let count = point_count(free.len(), options.n_interpolation_points)?;
    let lower = bounds.lower().select(Axis(0), &free);
    let upper = bounds.upper().select(Axis(0), &free);
    let expand = |point: ArrayView1<'_, f64>| {
        let mut full = initial_point.to_owned();
        for (&j, &x) in free.iter().zip(point) {
            full[j] = x;
        }
        full
    };
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: Some(remaining.map_or(options.max_evaluations, |left| {
                left.min(options.max_evaluations)
            })),
        }),
        counts: Default::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut rho = options.initial_radius;
    let mut delta = rho;
    let mut penalty = 1.;
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut samples = Vec::with_capacity(count);
    let mut center = 0;
    let mut initial_value = None;
    let status = 'search: {
        let Some(initial) = observe(&mut calls, &initial_point.to_owned(), &options.evaluation)?
        else {
            break 'search OptimizationStatus::MaxEvaluations;
        };
        initial_value = Some(initial.value.objective);
        samples.push(initial);
        if samples[0].rank(penalty).is_none() {
            break 'search OptimizationStatus::NumericalError;
        }
        if free.is_empty() {
            break 'search OptimizationStatus::Converged;
        }
        if options.max_iterations == 0 {
            break 'search OptimizationStatus::MaxIterations;
        }
        let Some(points) = box_samples(
            &initial_point.select(Axis(0), &free),
            &lower,
            &upper,
            rho,
            count,
        ) else {
            break 'search OptimizationStatus::NumericalError;
        };
        for i in 1..count {
            if (0..i).any(|j| points.row(i) == points.row(j)) {
                break 'search OptimizationStatus::NoRepresentableProgress;
            }
        }
        for row in points.rows().into_iter().skip(1) {
            let Some(sample) = observe(&mut calls, &expand(row), &options.evaluation)? else {
                break 'search OptimizationStatus::MaxEvaluations;
            };
            if !sample.same_inactive_rows(&samples[center]) {
                break 'search OptimizationStatus::NumericalError;
            }
            let Some(rank) = sample.rank(penalty) else {
                break 'search OptimizationStatus::NumericalError;
            };
            if Some(rank) < samples[center].rank(penalty) {
                center = samples.len();
            }
            samples.push(sample);
        }
        let Some(mut models) =
            InterpolationSet::new(&points, &samples[center].value.point.select(Axis(0), &free))
        else {
            break 'search OptimizationStatus::NumericalError;
        };
        let mut fits = Vec::new();
        let mut failed = false;
        for iteration in 1..=options.max_iterations {
            let (old_rho, old_delta) = (rho, delta);
            let origin = models.origin().clone();
            let starting_point = samples[center].value.point.clone();
            let Some(current) = fit_models(&models, &samples, &fits) else {
                break 'search OptimizationStatus::NumericalError;
            };
            fits = current;
            let retained = options.retain_model.then(|| {
                Array2::from_shape_fn((count, initial_point.len()), |(i, j)| {
                    samples[i].value.point[j]
                })
            });
            let mut kind = "reduce-radius";
            let mut index = None;
            let mut trial = None;
            let mut predicted = None;
            let mut ratio = None;
            let mut accepted = false;
            let mut normal = None;
            let mut tangent = None;
            let mut short_trial = None;
            let mut length = 0.;

            // Large differences in sample spacing can destroy rank even
            // when the new point has a useful replacement denominator.
            let (mut far, mut farthest) = (0., 0);
            for (i, row) in models.points().rows().into_iter().enumerate() {
                let distance = stable_norm(&(&row - &origin));
                if !distance.is_finite() {
                    break 'search OptimizationStatus::NumericalError;
                }
                if distance > far {
                    far = distance;
                    farthest = i;
                }
            }
            if !failed && far <= 10. * delta {
                calls.counts.subproblems += 1;
                let Some(split) = split_step(
                    &samples[center],
                    &fits,
                    &(&lower - &origin),
                    &(&upper - &origin),
                    delta,
                    penalty,
                ) else {
                    break 'search OptimizationStatus::NumericalError;
                };
                normal = Some(split.normal);
                tangent = Some(split.tangent);
                penalty = split.penalty;
                length = stable_norm(&split.step);
                if !length.is_finite() {
                    break 'search OptimizationStatus::NumericalError;
                }
                // A zero constraint gradient can hide a feasible sample.
                let current = &samples[center];
                if length == 0.
                    && !current
                        .value
                        .residuals
                        .feasible(&calls.constraints.tolerances)?
                {
                    let nearest = samples
                        .iter()
                        .min_by(|a, b| {
                            a.violation
                                .total_cmp(&b.violation)
                                .then_with(|| a.value.objective.total_cmp(&b.value.objective))
                        })
                        .expect("initial sample");
                    if nearest.violation < 0.5 * current.violation {
                        (penalty, _) = merit_prediction(
                            nearest.value.objective - current.value.objective,
                            current.violation - nearest.violation,
                            penalty,
                        );
                    }
                }
                // A higher penalty can favor another sample. Preserve the first tie.
                let mut best = 0;
                for (i, sample) in samples.iter().enumerate() {
                    let Some(rank) = sample.rank(penalty) else {
                        break 'search OptimizationStatus::NumericalError;
                    };
                    if Some(rank) < samples[best].rank(penalty) {
                        best = i;
                    }
                }
                if best != center {
                    center = best;
                    let Some(shifted) =
                        models.shifted(&samples[center].value.point.select(Axis(0), &free))
                    else {
                        break 'search OptimizationStatus::NumericalError;
                    };
                    models = shifted;
                    kind = "recenter";
                } else if split.predicted > 0. && length >= 0.5 * rho {
                    let candidate = bounded_point(&origin, &split.step, &lower, &upper);
                    if candidate == origin {
                        break 'search OptimizationStatus::NoRepresentableProgress;
                    }
                    if let Some((pivot, _)) = replacement_index(&models, &candidate, delta, center)
                    {
                        trial = Some(candidate);
                        index = Some(pivot);
                        predicted = Some(split.predicted);
                        kind = "trust-region";
                    } else if far <= 2. * rho {
                        break 'search OptimizationStatus::NumericalError;
                    }
                } else {
                    delta = rho.max(0.1 * delta);
                    if split.predicted > 0. {
                        short_trial = Some((
                            bounded_point(&origin, &split.step, &lower, &upper),
                            split.predicted,
                        ));
                    }
                }
            }

            // Localize the samples before lowering the resolution.
            if kind == "reduce-radius" {
                if far > 2. * rho {
                    calls.counts.subproblems += 1;
                    let radius = rho.max((0.5 * delta).min(0.1 * far));
                    let Some((point, denominator)) =
                        altmov(&models, farthest, radius, &lower, &upper)
                    else {
                        break 'search OptimizationStatus::NumericalError;
                    };
                    if point == origin {
                        break 'search OptimizationStatus::NoRepresentableProgress;
                    }
                    if denominator <= f64::EPSILON || !denominator.is_finite() {
                        break 'search OptimizationStatus::NumericalError;
                    }
                    trial = Some(point);
                    index = Some(farthest);
                    kind = "geometry";
                } else if rho > options.final_radius {
                    (rho, delta) = next_radius(rho, options.final_radius);
                } else {
                    kind = "converged";
                    if let Some((candidate, prediction)) = short_trial
                        && candidate != origin
                    {
                        trial = Some(candidate);
                        predicted = Some(prediction);
                    }
                }
            }
            failed = false;
            if let Some(point) = &trial {
                if !point.iter().all(|v| v.is_finite()) {
                    break 'search OptimizationStatus::NumericalError;
                }
                let Some(sample) = observe(&mut calls, &expand(point.view()), &options.evaluation)?
                else {
                    break 'search OptimizationStatus::MaxEvaluations;
                };
                // A final short trial has no subsequent fit to detect a changed row.
                if !sample.same_inactive_rows(&samples[center]) {
                    break 'search OptimizationStatus::NumericalError;
                }
                let (Some(before), Some(after)) =
                    (samples[center].rank(penalty), sample.rank(penalty))
                else {
                    break 'search OptimizationStatus::NumericalError;
                };
                accepted = after < before;
                if let Some(i) = index {
                    samples[i] = sample;
                    if accepted {
                        center = i;
                    }
                } else if accepted {
                    center = samples.len();
                    samples.push(sample);
                }
                if let Some(prediction) = predicted {
                    let agreement = (before.0 - after.0) / prediction;
                    if !agreement.is_finite() {
                        break 'search OptimizationStatus::NumericalError;
                    }
                    ratio = Some(agreement);
                    let Some(updated) = next_trust_radius(rho, delta, length, agreement) else {
                        break 'search OptimizationStatus::NumericalError;
                    };
                    delta = updated;
                    failed = agreement <= 0. && length <= 1.5 * rho;
                }
                if let Some(i) = index {
                    let next_origin = samples[center].value.point.select(Axis(0), &free);
                    let Some(updated) = models.replace(i, point, Some(&next_origin)) else {
                        break 'search OptimizationStatus::NumericalError;
                    };
                    models = updated;
                }
            }

            completed = iteration;
            if options.retain_history || progress.is_some() {
                let n = free.len();
                let diagnostics = CobyqaDiagnostics {
                    radius: old_rho,
                    trust_radius: old_delta,
                    step_kind: kind,
                    penalty,
                    normal_step: normal,
                    tangential_step: tangent,
                    trial_point: trial.map(|point| expand(point.view())),
                    predicted_reduction: predicted,
                    reduction_ratio: ratio,
                    accepted,
                    model_center: starting_point,
                    interpolation_points: retained,
                    model_gradients: options.retain_model.then(|| {
                        Array2::from_shape_fn((fits.len(), n), |(i, j)| fits[i].gradient[j])
                    }),
                    model_hessians: options.retain_model.then(|| {
                        Array3::from_shape_fn((fits.len(), n, n), |(i, j, k)| {
                            fits[i].hessian[(j, k)]
                        })
                    }),
                };
                let kept = &samples[center].value;
                let record = ConstrainedIteration {
                    diagnostics: Some(Box::new(ConstrainedDiagnostics::Cobyqa(diagnostics))),
                    iteration,
                    point: kept.point.clone(),
                    objective_value: kept.objective,
                    constraints: kept.residuals.clone(),
                    constraint_violation: kept.residuals.violation(),
                    linearization: None,
                    feasible_directions: None,
                    gradient_projection: None,
                    program_result: None,
                    gradient_record: None,
                    constraint_jacobian_record: None,
                    stationarity: None,
                    stationarity_threshold: None,
                    complementarity: None,
                    inequality_multipliers: Array1::zeros(0),
                    equality_multipliers: Array1::zeros(0),
                    penalty_parameter: penalty,
                    duality_gap: None,
                    slp: None,
                    sqp: None,
                    augmented_lagrangian: None,
                    inner_result: None,
                    approximation_result: None,
                    moving_asymptotes: None,
                    hessian_record: None,
                    counts: calls.counts,
                    elapsed_seconds: start.elapsed().as_secs_f64(),
                };
                let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
                if options.retain_history {
                    crate::results::retain_record(
                        &mut history,
                        record,
                        options.history_stride,
                        options.history_limit,
                        |r| r.iteration,
                    );
                }
                if stopped {
                    break 'search OptimizationStatus::Stopped;
                }
            }
            if kind == "converged" {
                break 'search OptimizationStatus::Converged;
            }
        }
        OptimizationStatus::MaxIterations
    };

    let last = samples.get(center).map(|sample| &sample.value);
    let point = last.map_or_else(|| initial_point.to_owned(), |value| value.point.clone());
    let mut result = finish(
        &mut calls,
        point,
        last,
        bounds,
        status,
        None,
        None,
        Array1::zeros(0),
        Array1::zeros(0),
        completed,
        history,
        start,
    )?;
    result.initial_objective_value = initial_value;
    if result.success {
        result.message = if free.is_empty() {
            "All coordinates are fixed."
        } else {
            "The local models reached the final resolution. This does not prove stationarity."
        }
        .into();
    }
    Ok(result)
}
