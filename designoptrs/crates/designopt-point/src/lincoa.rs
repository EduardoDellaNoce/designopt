//! Linearly constrained optimization by quadratic approximation (LINCOA).
//!
//! Powell's method models a smooth deterministic objective from function values.
//! Each new quadratic interpolates the samples with the smallest change in the
//! Hessian's Frobenius norm. This preserves curvature information when there
//! are fewer samples than coefficients. The first fit starts from zero curvature.
//!
//! A trust step seeks a lower model value in a ball about the best feasible
//! sample. Conjugate gradients search the null space of the active constraints.
//! A new blocking constraint truncates the step and joins the active set.
//! A negative multiplier can release a constraint to allow further descent.
//! Conjugate gradients restart after each change. The trust sphere also
//! truncates the search, including along directions of negative curvature.
//!
//! Agreement between predicted and observed decreases controls the trust
//! radius delta. The resolution rho sets a lower limit on delta. When progress
//! slows, distant samples can distort the local model. A geometry step replaces
//! a sample where its Lagrange polynomial has large magnitude. This polynomial
//! equals one at the sample and zero at all others. A large magnitude helps
//! preserve independent interpolation conditions. Once the samples are local,
//! the method can reduce rho and refine the model.
//!
//! Initialization and geometry steps can cross linear constraints to learn
//! curvature normal to an active face. These samples can become the center
//! only if they meet the linear constraints without a tolerance allowance.
//! This keeps off-face samples from biasing the center as rho shrinks.
//! Trust steps allow the specified tolerance for roundoff. All evaluations
//! respect the box. The method works best with comparable coordinate scales.
//! The last resolution measures the scale of the local search. It cannot
//! certify stationarity.
//!
//! See M. J. D. Powell (2015), *On fast trust region methods for quadratic
//! models with linear constraints*.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, Axis};

use crate::constrained::{ConstraintResiduals, NonlinearConstraints};
use crate::evaluation::validate_point;
use crate::interpolation::InterpolationResult;
use crate::interpolation_models::{InterpolationSet, Polynomial};
use crate::quadratic_interpolation::{
    initial_points, next_radius, next_trust_radius, observe, point_count, replacement_index,
};
use crate::results::retain_record;
use crate::workflow::PointProblem;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObjectiveEvaluation,
    ObservationWitness, OptimizationStatus, QualificationEvidence, qualify_result,
};

/// Controls for [`lincoa`].
#[derive(Clone, Debug)]
pub struct LincoaOptions {
    /// Positive finite sample spacing and initial trust radius in design units. Default `1.0`.
    pub initial_radius: f64,
    /// Positive target resolution at most `initial_radius`. Default `1e-6`.
    /// Tradeoff: a larger radius saves evaluations but can miss nearby improvements.
    pub final_radius: f64,
    /// Sample count from n + 2 to (n + 1)(n + 2)/2 for n free coordinates.
    /// A fixed box requires `None` because it needs no model.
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

impl Default for LincoaOptions {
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

impl LincoaOptions {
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
    options: &LincoaOptions,
) -> Result<()> {
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "lincoa requires continuous variables.".into(),
        ));
    }
    if let Some(source) = problem.constraints.as_deref() {
        let linear = source.linear_rows().ok_or_else(|| {
            DesignOptError::InvalidInput("lincoa requires explicit linear constraints.".into())
        })?;
        linear.validate(problem.bounds.dimension())?;
    }
    let n = problem
        .bounds
        .lengths()
        .iter()
        .filter(|&&w| w > 0.0)
        .count();
    point_count(n, options.n_interpolation_points)?;
    Ok(())
}

/// One LINCOA decision and the best feasible observation after that decision.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LincoaIteration {
    /// One-based iteration before history thinning.
    pub iteration: usize,
    /// Best design after the decision.
    pub point: Array1<f64>,
    /// Merit of `point`.
    pub objective_value: f64,
    /// Accepted residuals of `point` when linear constraints are present.
    pub constraints: Option<ConstraintResiduals>,
    /// Number of rows added or released in the trust search, including bounds.
    pub active_set_changes: usize,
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
    /// Free coordinates of the best design before the step.
    pub model_center: Array1<f64>,
    /// Free coordinates of each sample before the step, when `retain_model` is true.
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
pub type LincoaProgressCallback<'a> = dyn FnMut(&LincoaIteration) -> bool + 'a;

/// Best feasible observation and selected LINCOA decisions.
pub type LincoaResult = InterpolationResult<LincoaIteration>;

fn norm(x: &Array1<f64>) -> f64 {
    x.iter().copied().fold(0.0, f64::hypot)
}

/// Free coordinates and the normal vectors for bounds and linear constraints.
struct Domain {
    free: Vec<usize>,
    lower: Array1<f64>,
    upper: Array1<f64>,
    normals: DMatrix<f64>,
}

impl Domain {
    fn new(problem: &PointProblem<'_, '_>) -> Self {
        let bounds = &problem.bounds;
        let free: Vec<_> = (0..bounds.dimension())
            .filter(|&i| bounds.lower()[i] < bounds.upper()[i])
            .collect();
        let lower = bounds.lower().select(Axis(0), &free);
        let upper = bounds.upper().select(Axis(0), &free);
        let n = free.len();
        let linear = problem
            .constraints
            .as_deref()
            .and_then(NonlinearConstraints::linear_rows);
        let rows = linear.map_or(0, |l| {
            l.inequality_matrix.nrows() + 2 * l.equality_matrix.nrows()
        });
        let mut normals = DMatrix::zeros(2 * n + rows, n);
        for (i, &axis) in free.iter().enumerate() {
            normals[(i, i)] = -1.0;
            normals[(i + n, i)] = 1.0;
            if let Some(linear) = linear {
                for (j, &a) in linear.inequality_matrix.column(axis).iter().enumerate() {
                    normals[(2 * n + j, i)] = a;
                }
                // A zero-slack pair blocks motion across an equality in either direction.
                let first = 2 * n + linear.inequality_matrix.nrows();
                for (j, &a) in linear.equality_matrix.column(axis).iter().enumerate() {
                    normals[(first + j, i)] = a;
                    normals[(first + j + linear.equality_matrix.nrows(), i)] = -a;
                }
            }
        }
        Self {
            free,
            lower,
            upper,
            normals,
        }
    }

    fn reduce(&self, point: &Array1<f64>) -> Array1<f64> {
        point.select(Axis(0), &self.free)
    }

    fn expand(&self, point: &Array1<f64>, fixed: &Array1<f64>) -> Array1<f64> {
        let mut design = fixed.clone();
        for (i, &axis) in self.free.iter().enumerate() {
            design[axis] = point[i];
        }
        design
    }

    /// Use one-sided axis pairs if the start lies close to a bound.
    fn box_samples(&self, start: &Array1<f64>, radius: f64, count: usize) -> Option<Array2<f64>> {
        let mut first = Array1::zeros(start.len());
        let mut second = Array1::zeros(start.len());
        for i in 0..start.len() {
            let down = start[i] - self.lower[i];
            let up = self.upper[i] - start[i];
            let sign = if up >= down { 1.0 } else { -1.0 };
            let (near, far) = (up.min(down), up.max(down));
            if near < 0.5 * radius.min(far) {
                first[i] = sign * radius.min(far / 2.0);
                second[i] = 2.0 * first[i];
            } else {
                first[i] = sign * radius.min(far);
                second[i] = -sign * radius.min(near);
            }
        }
        let mut samples = initial_points(start, &first, &second, count)?;
        for ((_, i), x) in samples.indexed_iter_mut() {
            *x = x.clamp(self.lower[i], self.upper[i]);
        }
        Some(samples)
    }

    /// Compare clipped cardinal extrema with points on the old sample's ray.
    fn geometry_trial(
        &self,
        models: &InterpolationSet,
        index: usize,
        radius: f64,
    ) -> Option<Array1<f64>> {
        let center = models.origin();
        let extremum = models.geometry_point(index, radius)?;
        if extremum
            .iter()
            .enumerate()
            .all(|(i, &x)| self.lower[i] <= x && x <= self.upper[i])
        {
            return Some(extremum);
        }
        // Clipping the extremum can erase the step. The cardinal along the ray
        // to the old sample is a nonzero quadratic with at most one other root.
        let mut offset = &models.points().row(index) - center;
        offset *= (radius / norm(&offset)).min(1.0);
        let directions = [&extremum - center, center - &extremum, offset];
        let polynomial = models.lagrange(index)?;
        let mut best = None;
        let mut largest = -1.0;
        for scale in [1.0, 0.5] {
            for direction in &directions {
                let mut candidate = center + &(scale * direction);
                for (i, x) in candidate.iter_mut().enumerate() {
                    if !x.is_finite() {
                        return None;
                    }
                    *x = x.clamp(self.lower[i], self.upper[i]);
                }
                let magnitude = polynomial.value(&candidate)?.abs();
                if magnitude > largest {
                    best = Some(candidate);
                    largest = magnitude;
                }
            }
        }
        best
    }

    /// Check the rounded trust trial before spending a row of the budget.
    fn trust_trial(
        &self,
        model: &Polynomial,
        delta: f64,
        rho: f64,
        center: &ObjectiveEvaluation,
        source: Option<&NonlinearConstraints<'_>>,
    ) -> Result<Option<(Array1<f64>, usize)>> {
        let n = self.free.len();
        let mut slack = DVector::zeros(self.normals.nrows());
        for i in 0..n {
            slack[i] = model.origin[i] - self.lower[i];
            slack[i + n] = self.upper[i] - model.origin[i];
        }
        if let Some(constraints) = &center.constraints {
            for (j, &c) in constraints.inequality.iter().enumerate() {
                slack[2 * n + j] = -c;
            }
        }
        let (step, changes) = trust_step(model, delta, &self.normals, &slack).ok_or_else(|| {
            DesignOptError::Numerical("The trust-region active set failed.".into())
        })?;
        let mut trial = center.point.clone();
        for (i, &axis) in self.free.iter().enumerate() {
            let value = model.origin[i] + step[i];
            if !value.is_finite() {
                return Err(DesignOptError::Numerical(
                    "The trust step overflowed.".into(),
                ));
            }
            trial[axis] = value.clamp(self.lower[i], self.upper[i]);
        }

        // A zero tolerance can reject even a one-bit rounding error. Correct
        // the worst row along a coordinate with a large coefficient, then
        // check all rows again before spending an objective evaluation.
        if let Some(source) = source
            && let Some(linear) = source.linear_rows()
        {
            for attempt in 0..=2 * n {
                let residuals = linear.residuals_at(trial.view())?;
                if residuals.feasible(&source.tolerances)? {
                    break;
                }
                if attempt == 2 * n {
                    return Ok(None);
                }
                let (mut worst, mut error) = (0, 0.0);
                for (j, r) in residuals
                    .inequality
                    .iter()
                    .copied()
                    .chain(residuals.equality.iter().copied())
                    .chain(residuals.equality.iter().map(|x| -x))
                    .enumerate()
                {
                    if r > error {
                        (worst, error) = (j, r);
                    }
                }
                let row = self.normals.row(2 * n + worst);
                let mut columns: Vec<_> = (0..n).filter(|&i| row[i] != 0.0).collect();
                if columns.is_empty() {
                    return Ok(None);
                }
                columns.sort_by(|&i, &j| row[j].abs().total_cmp(&row[i].abs()));
                let i = columns[attempt % columns.len()];
                let value = trial[self.free[i]];
                let mut corrected = value - error / row[i];
                if value == corrected {
                    corrected = if row[i] > 0.0 {
                        value.next_down()
                    } else {
                        value.next_up()
                    };
                }
                if !corrected.is_finite() {
                    return Ok(None);
                }
                trial[self.free[i]] = corrected.clamp(self.lower[i], self.upper[i]);
            }
        }
        if norm(&(self.reduce(&trial) - &model.origin - &step)) > f64::EPSILON.sqrt() * rho {
            return Ok(None);
        }
        Ok(Some((trial, changes)))
    }
}

/// Minimize the model approximately under normals * step <= slack.
fn trust_step(
    model: &Polynomial,
    delta: f64,
    normals: &DMatrix<f64>,
    slack: &DVector<f64>,
) -> Option<(Array1<f64>, usize)> {
    let n = model.gradient.len();
    if model.gradient.iter().all(|&x| x == 0.0) {
        return Some((Array1::zeros(n), 0));
    }
    // A common scale protects the conjugate gradient recurrence. Work in
    // units of delta so a sphere of radius one limits each line search.
    let mut hessian = DMatrix::from_fn(n, n, |i, j| delta * model.hessian[[i, j]]);
    let scale = model
        .gradient
        .iter()
        .chain(hessian.iter())
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    if !scale.is_finite() {
        return None;
    }
    let gradient = DVector::from_iterator(n, model.gradient.iter().map(|g| g / scale));
    hessian /= scale;
    let mut nearby = Vec::new();
    for (row, &distance) in normals.row_iter().zip(slack.iter()) {
        let length = row.iter().copied().fold(0.0, f64::hypot);
        if !length.is_finite() || !(delta * length).is_finite() {
            return None;
        }
        if length > 0.0 && distance < delta * length {
            nearby.push((row.transpose() / length, distance.max(0.0) / length / delta));
        }
    }
    let mut step = DVector::<f64>::zeros(n);
    let mut active: Vec<usize> = Vec::new();
    let tolerance = 64.0 * f64::EPSILON * n as f64;
    let size = |v: &DVector<f64>| v.iter().copied().fold(0.0, f64::hypot);
    let unscale = |v: &DVector<f64>, changes| {
        let displacement = Array1::from_iter(v.iter().map(|x| delta * x));
        displacement
            .iter()
            .all(|x| x.is_finite())
            .then_some((displacement, changes))
    };

    for changes in 0..10 * (n + nearby.len()) {
        // The trailing rows of Q transpose span the null space of the active rows.
        let rank = active.len();
        let columns = DMatrix::from_fn(n, rank, |i, j| nearby[active[j]].0[i]);
        let factor = columns.qr();
        let mut transpose = DMatrix::identity(n, n);
        factor.q_tr_mul(&mut transpose);
        let tangent = transpose.rows(rank, n - rank);
        let mut residual = &gradient + &hessian * &step;
        let mut projected = tangent * &residual;
        let mut direction = -&projected;
        let mut blocker = None;
        for _ in 0..n - rank {
            let projected_norm = size(&projected);
            if projected_norm <= tolerance * size(&residual) {
                break;
            }
            let unit = tangent.transpose() * (&direction / size(&direction));
            let slope = residual.dot(&unit);
            if !slope.is_finite() {
                return None;
            }
            if slope >= 0.0 {
                break;
            }

            // Intersect the ray with the sphere. Stop earlier if the model
            // turns uphill or an inactive constraint blocks the ray.
            let along = step.dot(&unit);
            let remaining = (1.0 - step.dot(&step)).max(0.0);
            let boundary = (along * along + remaining).sqrt() - along;
            let curvature = unit.dot(&(&hessian * &unit));
            let mut length = if curvature * boundary <= -slope {
                boundary
            } else {
                -slope / curvature
            };
            for (i, (normal, distance)) in nearby.iter().enumerate() {
                if active.contains(&i) {
                    continue;
                }
                let rate = normal.dot(&unit);
                let left = (distance - normal.dot(&step)).max(0.0);
                if rate > tolerance && length * rate > left {
                    length = left / rate;
                    blocker = Some(i);
                }
            }
            step += length * unit;
            if blocker.is_some() {
                break;
            }
            if length == boundary {
                return unscale(&step, changes);
            }
            residual = &gradient + &hessian * &step;
            projected = tangent * &residual;
            let beta = (size(&projected) / projected_norm).powi(2);
            direction = -&projected + beta * direction;
        }

        if let Some(i) = blocker {
            active.push(i);
            continue;
        }
        if active.is_empty() {
            return unscale(&step, changes);
        }
        // A negative multiplier means that leaving this face permits descent.
        let rhs = -(transpose.rows(0, rank) * &residual);
        let multipliers = factor.r().solve_upper_triangular(&rhs)?;
        if !multipliers.iter().all(|x| x.is_finite()) {
            return None;
        }
        let release = (0..rank).min_by(|&i, &j| multipliers[i].total_cmp(&multipliers[j]))?;
        if multipliers[release] >= -tolerance * size(&residual) {
            return unscale(&step, changes);
        }
        active.remove(release);
    }
    None
}

/// Minimize a linearly constrained objective with quadratic interpolation.
///
/// Supply one continuous start feasible within the constraint tolerances.
/// Bounds may be infinite or fixed. For linear equalities or inequalities,
/// use [`NonlinearConstraints::from_linear`]. The objective and merit must
/// be finite throughout the box. Initialization and geometry steps can
/// evaluate designs outside the linear constraints.
///
/// `Converged` requires a short or unsuccessful step with all samples
/// within twice the final resolution. A distinct final short step gets one
/// last evaluation. A fixed box starts at the final radius. Convergence
/// does not prove stationarity. `NoRepresentableProgress` can mean that
/// rounding prevents a feasible step. An unreliable model gives
/// `NumericalError`. `counts.subproblems` counts trust and geometry searches.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, constraints or start.
/// Callback and evaluation errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, lincoa::lincoa, workflow::PointProblem};
/// use designopt_point::{constrained::NonlinearConstraints, programming::LinearConstraints};
/// use ndarray::{ArrayView1, array};
///
/// let mut rows = LinearConstraints::empty(2);
/// rows.inequality_matrix = array![[1., 1.]];
/// rows.inequality_rhs = array![1.];
/// let mut limits = NonlinearConstraints::from_linear(&mut rows, 1e-6)?;
/// let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.).powi(2) + (x[1] - 1.).powi(2));
/// let bounds = PointBounds::new(array![0., 0.], array![2., 2.])?;
/// let mut problem = PointProblem::new(&mut cost, bounds, array![0., 0.].view());
/// problem.constraints = Some(&mut limits);
/// let result = lincoa(&mut problem, &Default::default(), None)?;
/// assert!(result.success && result.point.iter().all(|&x| (x - 0.5).abs() < 2e-6));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn lincoa(
    problem: &mut PointProblem<'_, '_>,
    options: &LincoaOptions,
    mut progress: Option<&mut LincoaProgressCallback<'_>>,
) -> Result<LincoaResult> {
    use OptimizationStatus::{
        Converged, MaxEvaluations, MaxIterations, NoRepresentableProgress, NumericalError, Stopped,
    };

    let start = Instant::now();
    validate_problem(problem, options)?;
    if problem.initial_design.nrows() != 1 {
        return Err(DesignOptError::InvalidInput(
            "lincoa requires exactly one initial design.".into(),
        ));
    }
    let initial = problem.initial_design.row(0).to_owned();
    validate_point(initial.view(), &problem.bounds)?;
    if let Some(source) = problem.constraints.as_deref()
        && let Some(linear) = source.linear_rows()
        && !linear
            .residuals_at(initial.view())?
            .feasible(&source.tolerances)?
    {
        return Err(DesignOptError::InvalidInput(
            "lincoa requires a feasible initial design.".into(),
        ));
    }
    let domain = Domain::new(problem);
    let n = domain.free.len();
    let count = point_count(n, options.n_interpolation_points)?;
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut subproblems = 0;
    let mut rho = if n == 0 {
        options.final_radius
    } else {
        options.initial_radius
    };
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
        if options.max_iterations == 0 {
            break 'solve stopped;
        }
        let mut values = Array1::zeros(count);
        values[0] = best.objective;
        let mut best_index = 0;
        let mut models = None;

        // Only a feasible initialization sample may replace the starting design.
        if n > 0 {
            let Some(points) = domain.box_samples(&domain.reduce(&initial), rho, count) else {
                break 'solve (NumericalError, "An initial sample overflowed.");
            };
            for row in 1..count {
                if (0..row).any(|i| points.row(i) == points.row(row)) {
                    break 'solve (
                        NoRepresentableProgress,
                        "The initial radius cannot separate the samples.",
                    );
                }
                let point = domain.expand(&points.row(row).to_owned(), &initial);
                let Some(sample) = observe(problem, &point, &options.evaluation, &ledger)? else {
                    break 'solve denied;
                };
                values[row] = sample.objective;
                if !sample.objective.is_finite() {
                    break 'solve (NumericalError, "An interpolation merit is nonfinite.");
                }
                if sample.objective < best.objective
                    && sample
                        .constraints
                        .as_ref()
                        .is_none_or(|r| r.violation() == 0.0)
                {
                    *best = sample;
                    best_index = row;
                }
            }
            models = InterpolationSet::new(&points, &domain.reduce(&best.point));
            if models.is_none() {
                break 'solve (NumericalError, "The initial interpolation set lost rank.");
            }
        }
        let mut previous_hessian = None;
        let mut failed_at_resolution = false;

        for iteration in 1..=options.max_iterations {
            let (old_rho, old_delta) = (rho, delta);
            let mut active_set_changes = 0;
            let mut length = 0.0;
            let mut pivot = None;
            let mut trial = None;
            let mut short_trial = None;
            let center = domain.reduce(&best.point);
            let mut step_kind = "converged";
            let mut model = None;
            if let Some(set) = &models {
                // Interpolate with the least Frobenius-norm change in curvature.
                let Some(fit) = set.fit(&values, previous_hessian.as_ref()) else {
                    break 'solve (NumericalError, "The quadratic fit failed.");
                };
                let mut farthest = 0;
                let mut far = 0.0;
                for (i, sample) in set.points().rows().into_iter().enumerate() {
                    let distance = norm(&(&sample - &center));
                    if !distance.is_finite() {
                        break 'solve (NumericalError, "A sample distance overflowed.");
                    }
                    if distance > far {
                        farthest = i;
                        far = distance;
                    }
                }

                // After a failed step at the resolution limit, check geometry
                // before trying a finer scale.
                if !failed_at_resolution {
                    subproblems += 1;
                    let (candidate, changes) = match domain.trust_trial(
                        &fit,
                        delta,
                        rho,
                        best,
                        problem.constraints.as_deref(),
                    ) {
                        Ok(Some(pair)) => pair,
                        Ok(None) => {
                            break 'solve (
                                NoRepresentableProgress,
                                "Rounding prevented a feasible trust step.",
                            );
                        }
                        Err(DesignOptError::Numerical(_)) => {
                            break 'solve (NumericalError, "The trust-region calculation failed.");
                        }
                        Err(error) => return Err(error),
                    };
                    active_set_changes = changes;
                    let reduced = domain.reduce(&candidate);
                    length = delta.min(norm(&(&reduced - &center)));
                    if length < 0.5 * rho {
                        delta = rho.max(0.1 * delta);
                        if candidate != best.point {
                            short_trial = Some(candidate);
                        }
                    } else {
                        pivot = replacement_index(set, &reduced, delta, best_index);
                        trial = Some(candidate);
                    }
                }

                step_kind = if pivot.is_some() {
                    "trust-region"
                } else if trial.is_some() || far > 2.0 * rho {
                    // A geometry trial may cross a linear constraint.
                    let radius = rho.max((0.5 * delta).min(0.1 * far));
                    subproblems += 1;
                    let Some(candidate) = domain.geometry_trial(set, farthest, radius) else {
                        break 'solve (NumericalError, "The geometry step failed.");
                    };
                    if set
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
                    let Some(denominators) = set.denominators(&candidate) else {
                        break 'solve (NumericalError, "The geometry denominator overflowed.");
                    };
                    if denominators[farthest] <= f64::EPSILON {
                        break 'solve (
                            NumericalError,
                            "The geometry step has a small denominator.",
                        );
                    }
                    pivot = Some((farthest, denominators[farthest]));
                    trial = Some(domain.expand(&candidate, &initial));
                    "geometry"
                } else if rho > options.final_radius {
                    (rho, delta) = next_radius(rho, options.final_radius);
                    "reduce-radius"
                } else {
                    trial = short_trial;
                    "converged"
                };
                model = Some(fit);
            }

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
                let acceptable = step_kind != "geometry"
                    || observation
                        .constraints
                        .as_ref()
                        .is_none_or(|r| r.violation() == 0.0);
                if acceptable && value < previous {
                    *best = observation;
                    if let Some((index, _)) = pivot {
                        best_index = index;
                    }
                }
                if step_kind == "trust-region" {
                    let Some(change) = model
                        .as_ref()
                        .and_then(|fit| fit.change(&(domain.reduce(point) - &center)))
                        .filter(|&v| v < 0.0)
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
                let retained = model.as_ref().filter(|_| options.retain_model);
                let record = LincoaIteration {
                    iteration,
                    point: best.point.clone(),
                    objective_value: best.objective,
                    constraints: best.constraints.clone(),
                    active_set_changes,
                    radius: old_rho,
                    trust_radius: old_delta,
                    step_kind,
                    trial_point: trial.clone(),
                    trial_objective_value: trial_value,
                    reduction_ratio,
                    replaced_index: pivot.map(|(index, _)| index),
                    denominator: pivot.map(|(_, denominator)| denominator),
                    model_center: center,
                    interpolation_points: models
                        .as_ref()
                        .filter(|_| options.retain_model)
                        .map(|set| set.points().clone()),
                    interpolation_values: retained.map(|_| values.clone()),
                    model_gradient: retained.map(|fit| fit.gradient.clone()),
                    model_hessian: retained.map(|fit| fit.hessian.clone()),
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
            if let (Some(set), Some((index, _)), Some(point), Some(value)) =
                (&models, pivot, trial, trial_value)
            {
                let Some(next) = set.replace(
                    index,
                    &domain.reduce(&point),
                    Some(&domain.reduce(&best.point)),
                ) else {
                    break 'solve (NumericalError, "The updated interpolation set lost rank.");
                };
                models = Some(next);
                values[index] = value;
            }
            previous_hessian = model.map(|fit| fit.hessian);
        }
        stopped
    };

    let (witness, final_constraints) = if let Some(row) = best {
        let feasible = match (&row.constraints, &problem.constraints) {
            (Some(residuals), Some(source)) => residuals.feasible(&source.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "Missing accepted constraint witness.".into(),
                ));
            }
        };
        let feasible = feasible && problem.bounds.contains(row.point.view());
        let violation = row
            .constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation);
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
    let qualified = qualify_result(status, status == Converged, evidence, ledger.exhausted());
    Ok(LincoaResult {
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
            subproblems,
            ..ledger.counts()
        },
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}
