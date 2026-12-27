//! Constrained optimization by linear approximations (COBYLA).
//!
//! Powell's method fits an affine model to the objective and each constraint.
//! In n free coordinates, the n + 1 vertices of a simplex determine each model.
//! Nearby values must give meaningful slope estimates. Noise and nearly
//! dependent simplex edges can spoil those estimates.
//!
//! Powell writes constraints as c >= 0. Here c <= 0, so positive residuals
//! measure violation. An equality h = 0 supplies h <= 0 and -h <= 0.
//! Within a Euclidean ball around the best vertex, first minimize the largest
//! positive predicted residual. Then minimize the predicted objective without
//! increasing that violation. Both stages enforce bounds. Fixed coordinates
//! stay out of the models.
//!
//! The merit f + sigma * violation compares observations. Here f includes
//! any terms in the evaluation policy. Increasing sigma lets a predicted
//! improvement in feasibility outweigh a rise in f. A successful trial moves
//! the center. A rejected trial can still improve the simplex. After poor
//! progress, long edges or small altitudes call for a geometry step. Moving
//! a vertex along a normal to the opposite face restores its altitude.
//! Only a sufficiently regular simplex supports a reduction in radius.
//!
//! The final radius measures the resolution of this local search.
//! It does not prove stationarity. Feasibility uses the stored observation
//! and the problem's constraint tolerances.
//!
//! See Powell (1994), doi:10.1007/978-94-015-8330-5_4, and Powell (1998),
//! *Direct search algorithms for optimization calculations*.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, Axis};

use crate::constrained::{ConstraintResiduals, NonfiniteModelPolicy};
use crate::evaluation::objective_channel;
use crate::interpolation::InterpolationResult;
use crate::interpolation_models::InterpolationSet;
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::workflow::PointProblem;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObservationWitness,
    OptimizationStatus, QualificationEvidence, qualify_result,
};

/// Controls for [`cobyla`].
#[derive(Clone, Debug)]
pub struct CobylaOptions {
    /// Positive finite initial trust radius in design units. Default `1.0`.
    pub initial_radius: f64,
    /// Last radius in `(0, initial_radius]`. Default `1e-6`.
    /// Tradeoff: a larger radius saves evaluations but can miss nearby improvements.
    pub final_radius: f64,
    /// Maximum trust and geometry iterations. Zero evaluates only the start. Default `1000`.
    pub max_iterations: usize,
    /// Positive combined objective and constraint row cap. Default `10_000`.
    pub max_evaluations: usize,
    /// Optional terms in f. The default uses the raw objective.
    pub evaluation: EvaluationOptions,
    /// Keep iteration records independently of the progress callback. Default `true`.
    pub retain_history: bool,
    /// Positive record spacing. The first and latest iterations also qualify. Default `1`.
    pub history_stride: usize,
    /// Positive cap on the latest selected records. Default `None` keeps all selected records.
    pub history_limit: Option<usize>,
    /// Keep vertex coordinates. Default `false`.
    /// Tradeoff: storage per retained iteration grows quadratically with dimension.
    pub retain_simplex: bool,
}

impl Default for CobylaOptions {
    fn default() -> Self {
        Self {
            initial_radius: 1.0,
            final_radius: 1e-6,
            max_iterations: 1000,
            max_evaluations: 10_000,
            evaluation: EvaluationOptions::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_simplex: false,
        }
    }
}

impl CobylaOptions {
    /// Check the radii, row cap, history settings and evaluation policy.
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
        if !(self.final_radius > 0.0 && self.final_radius <= self.initial_radius) {
            return Err(DesignOptError::InvalidInput(
                "final_radius must be in (0, initial_radius].".into(),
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

pub(crate) fn validate_problem(
    problem: &PointProblem<'_, '_>,
    options: &CobylaOptions,
) -> Result<()> {
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "cobyla requires continuous variables.".into(),
        ));
    }
    Ok(())
}

/// One completed trust or geometry step and the resulting center.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CobylaIteration {
    /// One-based iteration number before history thinning.
    pub iteration: usize,
    /// Physical center after the step.
    pub point: Array1<f64>,
    /// Objective of `point` under the evaluation policy, excluding the adaptive penalty.
    pub objective_value: f64,
    /// Observed residuals at the center. None without a constraint source.
    pub constraints: Option<ConstraintResiduals>,
    /// Trust radius before any reduction.
    pub radius: f64,
    /// Weight sigma on the largest positive residual in the merit comparison.
    pub penalty: f64,
    /// `"trust"` seeks a lower merit. `"geometry"` repairs the simplex.
    pub step_type: &'static str,
    /// True if the trial became the center.
    pub accepted: bool,
    /// Physical vertex rows after the step, shape `(n_free + 1, n_variables)`.
    /// None unless `retain_simplex` is true.
    pub simplex: Option<Array2<f64>>,
    /// Cumulative work, counting each two-stage trust solve as one subproblem.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Return true to request a stop after a completed iteration, before the radius test.
pub type CobylaProgressCallback<'a> = dyn FnMut(&CobylaIteration) -> bool + 'a;

/// Best simplex vertex under the current penalty and its observed constraints.
///
/// `Converged` requires a feasible center at the final radius. A fixed box starts
/// at that radius. Losing a step to rounding gives `NoRepresentableProgress`.
/// A nonfinite merit or unreliable linear model gives `NumericalError`.
pub type CobylaResult = InterpolationResult<CobylaIteration>;

/// Affine function of the step expressed in units of the trust radius.
#[derive(Clone)]
struct Plane {
    slope: DVector<f64>,
    offset: f64,
}

impl Plane {
    fn value(&self, step: &DVector<f64>) -> f64 {
        self.offset + self.slope.dot(step)
    }
}

/// Minimize the maximum of the first `count` planes on the unit ball.
/// Other planes must stay nonpositive. Start from a feasible step.
fn minimize_maximum(
    planes: &[Plane],
    count: usize,
    mut step: DVector<f64>,
) -> Option<DVector<f64>> {
    let n = step.len();
    let mut base = 0;
    for i in 1..count {
        if planes[i].value(&step) > planes[base].value(&step) {
            base = i;
        }
    }
    let mut active = vec![base];
    let tolerance = 64.0 * f64::EPSILON * n as f64;
    for _ in 0..10 * (planes.len() + n) {
        // Active maximum rows have equal values. Subtraction eliminates
        // that common level and leaves affine equations in the step.
        let base = &planes[active[0]];
        let gradient = &base.slope;
        let mut normals = planes.to_vec();
        for row in &mut normals[..count] {
            row.slope -= gradient;
            row.offset -= base.offset;
            if !row.offset.is_finite() {
                return None;
            }
        }

        // Intersect the unit ball with the active planes. The smaller
        // ball's center is the projection onto the span of their normals.
        let rank = active.len() - 1;
        if rank > n {
            return None;
        }
        let mut lengths = DVector::zeros(rank);
        let mut columns = DMatrix::zeros(n, rank);
        for (j, &index) in active[1..].iter().enumerate() {
            let slope = &normals[index].slope;
            lengths[j] = slope.iter().copied().fold(0.0, f64::hypot);
            if lengths[j] == 0.0 || !lengths[j].is_finite() {
                return None;
            }
            columns.set_column(j, &(slope / lengths[j]));
        }
        let mut transpose = DMatrix::identity(n, n);
        let factor = columns.qr();
        factor.q_tr_mul(&mut transpose);
        let normal = transpose.rows(0, rank);
        let tangent = transpose.rows(rank, n - rank);
        let center = normal.transpose() * (normal * &step);
        let radius = (1.0 - center.dot(&center)).max(0.0).sqrt();
        let reduced = tangent * gradient;
        let slope = reduced.iter().copied().fold(0.0, f64::hypot);
        let gradient_norm = gradient.iter().copied().fold(0.0, f64::hypot);
        if !slope.is_finite() || !gradient_norm.is_finite() {
            return None;
        }
        let (target, multiplier) = if slope > tolerance * gradient_norm {
            (
                center - radius * (tangent.transpose() * (reduced / slope)),
                slope / radius.max(tolerance),
            )
        } else {
            (step.clone(), 0.0)
        };

        // Stop at the first new plane that would exclude the target.
        let direction = &target - &step;
        let mut first = None;
        let mut fraction = 1.0;
        for (i, row) in normals.iter().enumerate() {
            if active.contains(&i) {
                continue;
            }
            let change = row.slope.dot(&direction);
            let slack = -row.value(&step);
            let scale = row.slope.iter().copied().fold(0.0, f64::hypot) + row.offset.abs();
            if !change.is_finite() || !slack.is_finite() || !scale.is_finite() {
                return None;
            }
            if change > 0.0 && change - slack > tolerance * scale {
                let ratio = slack.max(0.0) / change;
                if ratio < fraction {
                    fraction = ratio;
                    first = Some(i);
                }
            }
        }
        if let Some(blocker) = first {
            step += fraction * direction;
            // Keep a maximum row first even if a release removes the base.
            if blocker < count {
                active.insert(1, blocker);
            } else {
                active.push(blocker);
            }
            continue;
        }

        // A negative multiplier releases a plane. The weights on the
        // maximum rows sum to one, including the eliminated base row.
        step = target;
        if rank == 0 {
            return Some(step);
        }
        let rhs = -normal * (gradient + multiplier * &step);
        let prices = factor
            .r()
            .solve_upper_triangular(&rhs)?
            .component_div(&lengths);
        let mut weights = vec![1.0];
        for (&index, &price) in active[1..].iter().zip(prices.iter()) {
            weights.push(price);
            if index < count {
                weights[0] -= price;
            }
        }
        if !weights.iter().all(|v| v.is_finite()) {
            return None;
        }
        let release = (0..weights.len()).min_by(|&i, &j| weights[i].total_cmp(&weights[j]))?;
        let scale = weights.iter().map(|x| x.abs()).fold(0.0, f64::max);
        if weights[release] >= -tolerance * scale {
            return Some(step);
        }
        active.remove(release);
    }
    None
}

/// Solve both stages in units of the trust radius, keeping bounds hard.
fn trust_step(
    gradient: &Array1<f64>,
    jacobian: &Array2<f64>,
    residuals: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
) -> Option<Array1<f64>> {
    let n = gradient.len();
    let mut planes: Vec<_> = jacobian
        .rows()
        .into_iter()
        .zip(residuals)
        .filter(|&(_, &offset)| offset != f64::NEG_INFINITY)
        .map(|(row, &offset)| Plane {
            slope: DVector::from_iterator(n, row.iter().map(|&x| x * radius)),
            offset,
        })
        .collect();
    // Stage one includes the constant zero among the residuals.
    let mut step = DVector::zeros(n);
    planes.push(Plane {
        slope: step.clone(),
        offset: 0.0,
    });
    let count = planes.len();
    for (limits, sign) in [(lower, -1.0), (upper, 1.0)] {
        for (i, &limit) in limits.iter().enumerate() {
            if sign * limit < radius {
                let mut slope = DVector::zeros(n);
                slope[i] = sign;
                planes.push(Plane {
                    slope,
                    offset: -sign * limit / radius,
                });
            }
        }
    }
    if planes
        .iter()
        .any(|row| row.slope.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    if residuals.iter().any(|&v| v > 0.0) {
        step = minimize_maximum(&planes, count, step)?;
        let violation = planes[..count]
            .iter()
            .map(|row| row.value(&step))
            .fold(0.0, f64::max);
        // Lock in the first stage's violation as an upper bound on
        // every original residual. The hard bounds remain unchanged.
        for row in &mut planes[..count - 1] {
            row.offset -= violation;
            if !row.offset.is_finite() {
                return None;
            }
        }
    }

    // Stage two replaces the constant zero with the single objective row.
    let scale = gradient.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if scale > 0.0 {
        planes[..count].rotate_right(1);
        planes[0].slope = DVector::from_iterator(n, gradient.iter().map(|x| x / scale));
        step = minimize_maximum(&planes, 1, step)?;
    }
    Some(Array1::from_shape_fn(n, |i| {
        (radius * step[i]).clamp(lower[i], upper[i])
    }))
}

/// One complete observation, with equalities expanded for interpolation.
struct Vertex {
    point: Array1<f64>,
    value: f64,
    constraints: Option<ConstraintResiduals>,
    residuals: Array1<f64>,
    violation: f64,
}

impl Vertex {
    /// Break ties in merit by the smaller violation.
    fn rank(&self, penalty: f64) -> Option<(f64, f64)> {
        let merit = self.value + penalty * self.violation;
        merit.is_finite().then_some((merit, self.violation))
    }
}

/// Admit the objective first. A denied constraint callback still charges its objective.
fn observe(
    problem: &mut PointProblem<'_, '_>,
    point: Array1<f64>,
    options: &EvaluationOptions,
    ledger: &EvaluationLedger,
) -> Result<Option<Vertex>> {
    let Ok(mut reservation) = ledger.reserve(1, 0) else {
        return Ok(None);
    };
    let points = point.view().insert_axis(Axis(0));
    let values = objective_channel(problem.objective, points, &mut reservation)?;
    let reject = problem.objective.allows_positive_infinity()
        || problem
            .constraints
            .as_ref()
            .is_some_and(|c| c.nonfinite_policy == NonfiniteModelPolicy::Reject);
    if !(values[0].is_finite() || reject && values[0] == f64::INFINITY) {
        return Err(DesignOptError::Evaluation(
            "objective returned non-finite values".into(),
        ));
    }
    let constraints = if let Some(source) = problem.constraints.as_deref_mut() {
        let Ok(mut reservation) = ledger.reserve(0, 1) else {
            return Ok(None);
        };
        source.evaluate_channel(points, &mut reservation)?.pop()
    } else {
        None
    };
    let value = merit_record(
        point.view(),
        values.view(),
        constraints.as_ref(),
        options,
        false,
    )?
    .objective;
    let violation = constraints
        .as_ref()
        .map_or(0.0, ConstraintResiduals::violation);
    let residuals = constraints.as_ref().map_or_else(
        || Array1::zeros(0),
        |rows| {
            Array1::from_iter(
                rows.inequality
                    .iter()
                    .chain(&rows.equality)
                    .copied()
                    .chain(rows.equality.iter().map(|h| -h)),
            )
        },
    );
    Ok(Some(Vertex {
        point,
        value,
        constraints,
        residuals,
        violation,
    }))
}

/// Find the best vertex under the updated penalty. Preserve the first exact tie.
fn best_vertex(vertices: &[Vertex], penalty: f64) -> Option<usize> {
    let mut best = 0;
    for (i, vertex) in vertices.iter().enumerate().skip(1) {
        if vertex.rank(penalty)? < vertices[best].rank(penalty)? {
            best = i;
        }
    }
    Some(best)
}

/// Fit the affine models and predict merit reduction at the new penalty.
fn trust_trial(
    models: &InterpolationSet,
    vertices: &[Vertex],
    center: &Vertex,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
    mut penalty: f64,
) -> Option<(Array1<f64>, f64, f64)> {
    let values = Array1::from_iter(vertices.iter().map(|v| v.value));
    let gradient = models.fit(&values, None)?.gradient;
    let mut jacobian = Array2::zeros((center.residuals.len(), gradient.len()));
    for (j, mut row) in jacobian.rows_mut().into_iter().enumerate() {
        let column = Array1::from_iter(vertices.iter().map(|v| v.residuals[j]));
        // A uniformly inactive inequality under the rejection policy
        // has no slope. Mixed finite and infinite values cannot be fit.
        if !column.iter().all(|&value| value == f64::NEG_INFINITY) {
            row.assign(&models.fit(&column, None)?.gradient);
        }
    }
    let step = trust_step(
        &gradient,
        &jacobian,
        &center.residuals,
        lower,
        upper,
        radius,
    )?;
    let change = gradient.dot(&step);
    let residuals = &center.residuals + jacobian.dot(&step);
    if residuals
        .iter()
        .zip(&center.residuals)
        .any(|(new, old)| old.is_finite() && !new.is_finite())
    {
        return None;
    }
    let gain = center.violation - residuals.iter().copied().fold(0.0, f64::max);
    // Give a decrease in violation at least twice the weight of an opposing
    // cost increase. Ignore one-bit decreases caused by nearly tied rows.
    if gain > 64.0 * f64::EPSILON * center.violation && change > 0.5 * penalty * gain {
        penalty = 2.0 * change / gain;
    }
    let predicted = penalty * gain - change;
    predicted.is_finite().then_some((step, penalty, predicted))
}

enum Geometry {
    Acceptable,
    Repair(usize, Array1<f64>),
}

/// Repair a long edge or a small altitude, accounting for narrow intervals.
fn geometry_step(
    models: &InterpolationSet,
    best: usize,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    radius: f64,
) -> Option<Geometry> {
    // The Lagrange gradient points along a normal to the opposite face.
    // Its norm is the reciprocal altitude in the scaled coordinates.
    let scale = Array1::from_shape_fn(lower.len(), |i| radius.min((-lower[i]).max(upper[i])));
    let mut longest = (0, 0.0);
    let mut flattest = (0, 0.0);
    for (i, point) in models.points().rows().into_iter().enumerate() {
        if i == best {
            continue;
        }
        let length = (&point - models.origin())
            .iter()
            .copied()
            .fold(0.0, f64::hypot);
        let normal = models.lagrange(i)?.gradient * &scale;
        let inverse_height = normal.iter().copied().fold(0.0, f64::hypot);
        if !length.is_finite() || !inverse_height.is_finite() || inverse_height == 0.0 {
            return None;
        }
        if length > longest.1 {
            longest = (i, length);
        }
        if inverse_height > flattest.1 {
            flattest = (i, inverse_height);
        }
    }
    let index = if longest.1 / radius > 2.1 {
        longest.0
    } else if flattest.1 > 4.0 {
        flattest.0
    } else {
        return Some(Geometry::Acceptable);
    };
    // Keep the sign with greater altitude after clipping at the box faces.
    let mut normal = models.lagrange(index)?.gradient * &scale;
    normal /= normal.iter().copied().fold(0.0, f64::hypot);
    let clipped = |sign: f64| {
        Array1::from_shape_fn(scale.len(), |i| {
            (sign * 0.75 * scale[i] * normal[i]).clamp(lower[i], upper[i])
        })
    };
    let forward = clipped(1.0);
    let backward = clipped(-1.0);
    let preference = (&forward + &backward).dot(&(&normal / &scale));
    if !preference.is_finite() {
        return None;
    }
    Some(Geometry::Repair(
        index,
        if preference < 0.0 { backward } else { forward },
    ))
}

/// Minimize a constrained objective without derivatives.
///
/// Supply one finite continuous start. COBYLA clips it to the bounds.
/// A constraint source can return linear and nonlinear residuals together.
/// Each equality becomes two inequalities. A progress callback receives
/// every completed iteration before the radius test. The result retains
/// the accepted observation, its constraint witness and the selected history.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, integer coordinates or an
/// invalid start. Callback and evaluation policy errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, workflow::PointProblem};
/// use designopt_point::cobyla::{cobyla, CobylaOptions};
/// use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
/// use ndarray::{array, ArrayView1};
///
/// let mut cost = |x: ArrayView1<'_, f64>| Ok(x[1]);
/// let mut limit = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
/// let mut rows = NonlinearConstraints::with_optional_tolerances(&mut limit, None, None)?;
/// let bounds = PointBounds::new(array![0.0, 0.0], array![10.0, 10.0])?;
/// let mut problem = PointProblem::new(&mut cost, bounds, array![5.0, 5.0].view());
/// problem.constraints = Some(&mut rows);
/// let options = CobylaOptions { initial_radius: 5.0, max_iterations: 1, ..Default::default() };
/// let result = cobyla(&mut problem, &options, None)?;
/// assert_eq!(result.feasible, Some(true));
/// assert!((result.point[1] - 1.0).abs() < 1e-12);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn cobyla(
    problem: &mut PointProblem<'_, '_>,
    options: &CobylaOptions,
    mut progress: Option<&mut CobylaProgressCallback<'_>>,
) -> Result<CobylaResult> {
    let start = Instant::now();
    validate_problem(problem, options)?;
    if problem.initial_design.dim() != (1, problem.bounds.dimension())
        || !problem.initial_design.iter().all(|x| x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "cobyla requires exactly one finite initial design matching the bounds.".into(),
        ));
    }
    let initial = problem.bounds.clip(problem.initial_design.row(0))?;
    let free: Vec<_> = (0..initial.len())
        .filter(|&i| problem.bounds.lower()[i] < problem.bounds.upper()[i])
        .collect();
    let lower = problem.bounds.lower().select(Axis(0), &free);
    let upper = problem.bounds.upper().select(Axis(0), &free);
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let mut radius = if free.is_empty() {
        options.final_radius
    } else {
        options.initial_radius
    };
    let mut penalty = 1.0;
    let mut vertices = Vec::new();
    let mut best = 0;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut subproblems = 0;
    let mut initial_objective_value = None;
    let denied = (
        OptimizationStatus::MaxEvaluations,
        "The evaluation budget denied a callback batch.",
    );
    let numerical = (
        OptimizationStatus::NumericalError,
        "The merit or interpolation model is unreliable.",
    );

    let (status, mut message) = 'solve: {
        let Some(first) = observe(problem, initial.clone(), &options.evaluation, &ledger)? else {
            break 'solve denied;
        };
        initial_objective_value = Some(first.value);
        vertices.push(first);
        if vertices[best].rank(penalty).is_none() {
            break 'solve numerical;
        }

        // Take the longer available coordinate step near each bound.
        let mut models = None;
        if options.max_iterations > 0 && !free.is_empty() {
            for (j, &axis) in free.iter().enumerate() {
                let x = initial[axis];
                let left = (x - radius).max(lower[j]);
                let right = (x + radius).min(upper[j]);
                let end = if x - left > right - x { left } else { right };
                if end == x {
                    break 'solve (
                        OptimizationStatus::NoRepresentableProgress,
                        "An initial simplex edge rounded to zero.",
                    );
                }
                if !end.is_finite() {
                    break 'solve numerical;
                }
                let mut point = initial.clone();
                point[axis] = end;
                let Some(vertex) = observe(problem, point, &options.evaluation, &ledger)? else {
                    break 'solve denied;
                };
                let (Some(rank), Some(current)) =
                    (vertex.rank(penalty), vertices[best].rank(penalty))
                else {
                    break 'solve numerical;
                };
                if rank < current {
                    best = vertices.len();
                }
                vertices.push(vertex);
            }
            let points = Array2::from_shape_fn((vertices.len(), free.len()), |(i, j)| {
                vertices[i].point[free[j]]
            });
            models = InterpolationSet::new(&points, &points.row(best).to_owned());
            if models.is_none() {
                break 'solve numerical;
            }
        }

        let mut geometry = Geometry::Acceptable;
        for iteration in 1..=options.max_iterations {
            let mut stalled = true;
            let mut accepted = false;
            let mut step_type = "trust";
            if let Some(model) = &mut models {
                let (step, predicted, repair) =
                    match std::mem::replace(&mut geometry, Geometry::Acceptable) {
                        Geometry::Repair(index, step) => {
                            step_type = "geometry";
                            (step, 0.0, Some(index))
                        }
                        Geometry::Acceptable => {
                            subproblems += 1;
                            let Some((step, updated, predicted)) = trust_trial(
                                model,
                                &vertices,
                                &vertices[best],
                                &(&lower - model.origin()),
                                &(&upper - model.origin()),
                                radius,
                                penalty,
                            ) else {
                                break 'solve numerical;
                            };
                            penalty = updated;
                            (step, predicted, None)
                        }
                    };
                let mut point = vertices[best].point.clone();
                for (j, &axis) in free.iter().enumerate() {
                    point[axis] = (model.origin()[j] + step[j]).clamp(lower[j], upper[j]);
                }
                if !point.iter().all(|x| x.is_finite()) {
                    break 'solve numerical;
                }

                // Recenter before judging progress if the new penalty
                // changes the preferred vertex.
                let Some(new_best) = best_vertex(&vertices, penalty) else {
                    break 'solve numerical;
                };
                let moved = point != vertices[best].point;
                if new_best != best {
                    best = new_best;
                    let Some(shifted) = model.shifted(&vertices[best].point.select(Axis(0), &free))
                    else {
                        break 'solve numerical;
                    };
                    *model = shifted;
                    stalled = false;
                } else if !moved
                    && (repair.is_some()
                        || step.iter().copied().fold(0.0, f64::hypot) >= 0.5 * radius)
                {
                    break 'solve (
                        OptimizationStatus::NoRepresentableProgress,
                        "The simplex step rounded back to its center.",
                    );
                } else if moved && (repair.is_some() || predicted > 0.0) {
                    let Some(trial) = observe(problem, point, &options.evaluation, &ledger)? else {
                        break 'solve denied;
                    };
                    let (Some(previous), Some(candidate)) =
                        (vertices[best].rank(penalty), trial.rank(penalty))
                    else {
                        break 'solve numerical;
                    };
                    accepted = candidate < previous;
                    let trial_free = trial.point.select(Axis(0), &free);
                    let replacement = if repair.is_some() {
                        stalled = false;
                        repair
                    } else {
                        let reduction = previous.0 - candidate.0;
                        if !reduction.is_finite() {
                            break 'solve numerical;
                        }
                        stalled = reduction < 0.1 * predicted;
                        // The absolute cardinal is the volume ratio after
                        // replacement. Protect the center on rejection.
                        let Some(mut weights) = model.lagrange_values(&trial_free) else {
                            break 'solve numerical;
                        };
                        if !accepted {
                            weights[best] = 0.0;
                        }
                        let mut index = 0;
                        for i in 1..weights.len() {
                            if weights[i].abs() > weights[index].abs() {
                                index = i;
                            }
                        }
                        (accepted || weights[index].abs() > 1.1).then_some(index)
                    };
                    if let Some(index) = replacement {
                        if accepted {
                            best = index;
                        }
                        vertices[index] = trial;
                        let origin = vertices[best].point.select(Axis(0), &free);
                        let Some(updated) = model.replace(index, &trial_free, Some(&origin)) else {
                            break 'solve numerical;
                        };
                        *model = updated;
                    }
                }

                // A poor step can indicate a distorted simplex. Repair
                // the geometry before reducing the radius.
                if stalled {
                    let Some(next) = geometry_step(
                        model,
                        best,
                        &(&lower - model.origin()),
                        &(&upper - model.origin()),
                        radius,
                    ) else {
                        break 'solve numerical;
                    };
                    geometry = next;
                }
            }

            n_iterations = iteration;
            if options.retain_history || progress.is_some() {
                let center = &vertices[best];
                let record = CobylaIteration {
                    iteration,
                    point: center.point.clone(),
                    objective_value: center.value,
                    constraints: center.constraints.clone(),
                    radius,
                    penalty,
                    step_type,
                    accepted,
                    simplex: options.retain_simplex.then(|| {
                        Array2::from_shape_fn((vertices.len(), initial.len()), |(i, j)| {
                            vertices[i].point[j]
                        })
                    }),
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
                    break 'solve (OptimizationStatus::Stopped, "Stopped by callback.");
                }
            }
            if stalled && matches!(geometry, Geometry::Acceptable) {
                if radius == options.final_radius {
                    break 'solve (
                        OptimizationStatus::Converged,
                        "The trust region reached its final radius.",
                    );
                }
                radius = (0.5 * radius).max(options.final_radius);
            }
        }
        (
            OptimizationStatus::MaxIterations,
            "Maximum iterations reached.",
        )
    };

    let (witness, final_constraints) = if vertices.is_empty() {
        (None, None)
    } else {
        let row = vertices.swap_remove(best);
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
        let witness =
            ObservationWitness::new(row.point, Some(row.value), feasible, Some(row.violation))?;
        (Some(witness), row.constraints)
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
    Ok(CobylaResult {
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
