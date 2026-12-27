//! Rosen gradient projection for smooth objectives with constraints and bounds.
//!
//! The working set contains the equality rows and the active inequality and
//! bound normals. Eliminate the active bound coordinates. Let A stack the
//! remaining normals. A column-pivoted QR factorization of the transpose of
//! A gives an orthonormal basis Q of the independent normals. The direction
//! `d = -g + Q (Qᵀ g)` projects the negative gradient onto their tangent plane.
//! The triangular factor gives multipliers without forming a matrix inverse.
//!
//! A vanishing projection only rules out descent along this face. A negative
//! multiplier can expose descent after release of that inequality or bound.
//! A released row can block a later release. The method restores such contacts.
//! If exchanges repeat, a bounded least-squares fit of the negative gradient
//! selects a supporting face. Equality multipliers remain free throughout.
//!
//! The line search stops at the nearest blocking linearized constraint.
//! A tangent step can leave a curved surface. Minimum-norm Newton corrections
//! restore equalities, active rows and violated inequalities. Backtracking
//! requires sufficient objective decrease at the restored trial. The same
//! corrections can restore an infeasible start without an objective test.
//!
//! The Karush-Kuhn-Tucker (KKT) tests cover feasibility, stationarity,
//! multiplier signs and complementarity. A separate linear program checks
//! for feasible descent. Both tests rely on the local derivatives. Neither
//! proves a minimum. Poorly scaled or singular constraints can prevent
//! restoration or make the active set ambiguous.
//!
//! J. B. Rosen, The Gradient Projection Method for Nonlinear Programming,
//! Part I (1960), doi:10.1137/0108053 and Part II (1961), doi:10.1137/0109044.
//!
//! ```
//! use designopt_point::{PointBounds, constrained::{ConstraintResiduals,
//!     ConstraintTolerances, NonlinearConstraints}};
//! use designopt_point::gradient_projection::{gradient_projection, GradientProjectionOptions};
//! use ndarray::{array, ArrayView1};
//!
//! let mut f = |x: ArrayView1<'_, f64>| Ok(-x[0]);
//! let mut rows = |x: ArrayView1<'_, f64>|
//!     ConstraintResiduals::new(array![x.sum() - 0.5], array![]);
//! let mut constraints = NonlinearConstraints::new(
//!     &mut rows, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
//! let result = gradient_projection(&mut f, array![0., 0.].view(),
//!     &PointBounds::new(array![0., 0.], array![1., 1.])?, &mut constraints,
//!     &GradientProjectionOptions::default(), None)?;
//! assert!(result.success && (result.point[0] - 0.5).abs() < 1e-8);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ConstrainedCallbacks, ConstrainedIteration, ConstrainedOptimizationResult, ConstrainedOptions,
    ConstrainedProgressCallback, ConstraintJacobians, ConstraintResiduals, FinalCheck, ModelCalls,
    ModelDerivatives, ModelPoint, NonlinearConstraints, StationarityOptions,
    constraint_derivative_at, derivative_counts, finish, keeps_records, known_derivatives,
    linearization_record, nonnegative, objective_derivative, objective_gradient_at, positive,
    qualify_stop, validate_problem_with_empty, validate_sweep_offsets,
};
use crate::differentiation::{
    CoordinateControl, DerivativeControls, validate_evaluation_batch_size,
};
use crate::linear_least_squares::{LinearLeastSquaresOptions, bounded_least_squares};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, Objective, OptimizationStatus,
    PointBounds,
};
use crate::{EvaluationOptions, ObjectiveEvaluation};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector, SVD};
use ndarray::{Array1, Array2, ArrayView1};
use std::{
    collections::{HashSet, VecDeque},
    time::Instant,
};

/// Work limits, derivatives and verification for [`gradient_projection`].
#[derive(Clone, Debug)]
pub struct GradientProjectionOptions {
    /// Work limits, numerical steps and history controls. Default [`ConstrainedOptions`]
    /// with 200 accepted steps, including initial restoration.
    pub common: ConstrainedOptions,
    /// Positive absolute tolerance for projection, stationarity and complementarity.
    /// Default `1e-6`. Feasibility uses each constraint's own tolerance.
    pub tolerance: f64,
    /// Nonnegative residual distance for active inequalities. Default `1e-10`.
    /// Bounds use exact contact.
    pub active_tolerance: f64,
    /// Positive first trial length, default 1. Later searches try twice the previous
    /// accepted length, at least this initial value.
    pub initial_step: f64,
    /// Maximum number of trial length halvings per step, default 40.
    pub max_backtracks: usize,
    /// Newton correction limit per trial or infeasible start, default 12.
    /// Tradeoff: a smaller limit can reject useful steps on curved boundaries.
    pub max_restorations: usize,
    /// Required independent stationarity check. Default [`StationarityOptions::default`].
    pub stationarity: StationarityOptions,
    /// Positive typical coordinate magnitude for relative steps, default 1.
    pub typical_x: CoordinateControl,
    /// Scale steps by `max(abs(x), typical_x)` (default true), or use absolute steps.
    pub use_relative_step_size: bool,
    /// Positive row cap per derivative batch, default one. None admits a whole sweep.
    pub evaluation_batch_size: Option<usize>,
    /// Distinct integer gradient stencil offsets, at least two with the central scheme.
    /// None (default) uses the nominal stencil. The final check uses central differences.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// Jacobian stencil offsets with the same rules as `gradient_relative_points`.
    /// Default None.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the accepted objective decomposition in each record. Default true.
    pub retain_evaluations: bool,
    /// Keep each projection's linearization in its step record. Default true.
    pub retain_derivatives: bool,
}

impl Default for GradientProjectionOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 200,
                ..Default::default()
            },
            tolerance: 1e-6,
            active_tolerance: 1e-10,
            initial_step: 1.,
            max_backtracks: 40,
            max_restorations: 12,
            stationarity: StationarityOptions::default(),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: Some(1),
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_evaluations: true,
            retain_derivatives: true,
        }
    }
}

impl GradientProjectionOptions {
    /// Check the numerical domains and compatibility of the stencil controls.
    ///
    /// # Errors
    ///
    /// Returns [`designopt_core::DesignOptError::InvalidInput`] for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        if !self.tolerance.is_finite() || self.tolerance <= 0. {
            return Err(DesignOptError::InvalidInput(
                "tolerance must be finite and positive.".into(),
            ));
        }
        nonnegative("active_tolerance", self.active_tolerance)?;
        positive("initial_step", self.initial_step)?;
        self.stationarity.validate()?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )
    }
}

/// Karush-Kuhn-Tucker residuals and multipliers at the returned design.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradientProjectionKkt {
    /// Largest raw constraint or bound violation before tolerances.
    pub primal_residual: f64,
    /// Infinity norm of the Lagrangian gradient, including bound terms.
    pub stationarity_residual: f64,
    /// Largest negative part of an inequality or bound multiplier.
    pub dual_residual: f64,
    /// Largest absolute multiplier times slack for inequalities and bounds.
    pub complementarity_residual: f64,
    /// One unrestricted multiplier per equality.
    pub equality_multipliers: Array1<f64>,
    /// One multiplier per inequality in callback order.
    pub inequality_multipliers: Array1<f64>,
    /// Multipliers for `lower - x`, one per coordinate.
    pub lower_multipliers: Array1<f64>,
    /// Multipliers for `x - upper`, one per coordinate.
    pub upper_multipliers: Array1<f64>,
}

/// One accepted step, including corrections for nonlinear constraints.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradientProjectionDiagnostics {
    /// Objective decomposition of the accepted design when retained.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Total design change after restoration.
    pub step: Array1<f64>,
    /// Projected negative gradient before corrections. None for initial restoration.
    pub direction: Option<Array1<f64>>,
    /// Accepted multiple of the direction before restoration. Zero for initial restoration.
    pub step_length: f64,
    /// Number of independent normals, including active bounds.
    pub active_rank: usize,
    /// Number of rows released for negative multipliers.
    pub released: usize,
    /// Number of Newton corrections for the accepted design.
    pub restorations: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Face {
    active: Vec<bool>,
    lower: Vec<bool>,
    upper: Vec<bool>,
}

struct Projection {
    direction: Array1<f64>,
    face: Face,
    rank: usize,
    released: usize,
    kkt: GradientProjectionKkt,
}

fn indices(mask: &[bool]) -> Vec<usize> {
    (0..mask.len()).filter(|&i| mask[i]).collect()
}

/// Stack all equality rows followed by the selected inequalities.
fn normals(equality: &Array2<f64>, inequality: &Array2<f64>, selected: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn(
        (equality.nrows() + selected.len(), equality.ncols()),
        |(i, j)| {
            if i < equality.nrows() {
                equality[(i, j)]
            } else {
                inequality[(selected[i - equality.nrows()], j)]
            }
        },
    )
}

/// Fit the negative gradient on the full contact set when face exchanges repeat.
fn supporting_rows(model: &ModelDerivatives, contact: &Face, tolerance: f64) -> Option<Face> {
    let mut face = contact.clone();
    let active = indices(&contact.active);
    let lower = indices(&contact.lower);
    let upper = indices(&contact.upper);
    let rows = normals(&model.equality, &model.inequality, &active);
    let m = rows.nrows() + lower.len() + upper.len();
    let mut columns = Array2::zeros((model.objective.len(), m));
    let mut minimum = Array1::zeros(m);
    for (i, row) in rows.rows().into_iter().enumerate() {
        let scale = row.iter().map(|x| x.abs()).fold(0., f64::max);
        if scale > 0. {
            columns.column_mut(i).assign(&(&row / scale));
        }
        if i < model.equality.nrows() {
            minimum[i] = f64::NEG_INFINITY;
        }
    }
    for (i, &j) in lower.iter().chain(&upper).enumerate() {
        columns[(j, rows.nrows() + i)] = if i < lower.len() { -1. } else { 1. };
    }
    let options = LinearLeastSquaresOptions {
        tolerance: tolerance.min(1e-10),
        history_limit: Some(0),
        ..Default::default()
    };
    let fit = bounded_least_squares(
        columns.view(),
        (-&model.objective).view(),
        minimum.view(),
        Array1::from_elem(m, f64::INFINITY).view(),
        &options,
        None,
    )
    .ok()?;
    if !fit.success {
        return None;
    }
    for (i, &row) in active.iter().enumerate() {
        face.active[row] = fit.point[model.equality.nrows() + i] > 0.;
    }
    for (i, &j) in lower.iter().enumerate() {
        face.lower[j] = contact.upper[j] || fit.point[rows.nrows() + i] > 0.;
    }
    for (i, &j) in upper.iter().enumerate() {
        face.upper[j] = contact.lower[j] || fit.point[rows.nrows() + lower.len() + i] > 0.;
    }
    Some(face)
}

/// Compute the tangent projection and solve for multipliers only on independent rows.
fn tangent(
    gradient: &Array1<f64>,
    normals: &Array2<f64>,
    free: &[usize],
) -> Option<(Array1<f64>, Array1<f64>, usize)> {
    let mut direction = Array1::zeros(gradient.len());
    let mut multipliers = Array1::zeros(normals.nrows());
    for &j in free {
        direction[j] = -gradient[j];
    }
    if free.is_empty() || normals.nrows() == 0 {
        return Some((direction, multipliers, 0));
    }
    // Normalize before testing rank so that the units do not select a basis.
    let mut columns = DMatrix::from_fn(free.len(), normals.nrows(), |i, j| normals[(j, free[i])]);
    let scales = columns
        .column_iter()
        .map(|col| col.amax())
        .collect::<Vec<_>>();
    for (mut column, &scale) in columns.column_iter_mut().zip(&scales) {
        if scale > 0. {
            column /= scale;
        }
    }
    let qr = columns.col_piv_qr();
    let r = qr.r();
    let diagonal = r.columns(0, r.nrows()).diagonal();
    let cutoff = f64::EPSILON * free.len().max(normals.nrows()) as f64 * diagonal.amax();
    let rank = diagonal.iter().take_while(|d| d.abs() > cutoff).count();
    if rank > 0 {
        let q = qr.q();
        let basis = q.columns(0, rank);
        let reduced = DVector::from_iterator(free.len(), free.iter().map(|&j| gradient[j]));
        let coordinates = basis.transpose() * reduced;
        let normal_part = basis * &coordinates;
        for (i, &j) in free.iter().enumerate() {
            direction[j] = if rank == free.len() {
                0.
            } else {
                normal_part[i] - gradient[j]
            };
        }
        let independent = r
            .view((0, 0), (rank, rank))
            .solve_upper_triangular(&(-coordinates))?;
        let mut weights = DVector::zeros(normals.nrows());
        weights.rows_mut(0, rank).copy_from(&independent);
        qr.p().inv_permute_rows(&mut weights);
        for i in 0..weights.len() {
            if scales[i] > 0. {
                multipliers[i] = weights[i] / scales[i];
            }
        }
    }
    direction
        .iter()
        .chain(&multipliers)
        .all(|x| x.is_finite())
        .then_some((direction, multipliers, rank))
}

/// Release one negative multiplier at a time. Reconsider a released row if it blocks another release.
fn project(
    value: &ModelPoint,
    model: &ModelDerivatives,
    bounds: &PointBounds,
    options: &GradientProjectionOptions,
    counts: &mut EvaluationCounts,
) -> Option<Projection> {
    let x = &value.point;
    let c = &value.residuals.inequality;
    let contacts = Face {
        active: c.iter().map(|&v| v >= -options.active_tolerance).collect(),
        lower: (0..x.len()).map(|i| x[i] == bounds.lower()[i]).collect(),
        upper: (0..x.len()).map(|i| x[i] == bounds.upper()[i]).collect(),
    };
    let mut face = contacts.clone();
    let mut exchanges = HashSet::new();
    let mut fitted = false;
    let mut released = 0;
    loop {
        let active = indices(&face.active);
        let free: Vec<_> = (0..x.len())
            .filter(|&j| !face.lower[j] && !face.upper[j])
            .collect();
        let rows = normals(&model.equality, &model.inequality, &active);
        let (direction, lambda, rank) = tangent(&model.objective, &rows, &free)?;
        let mut lagrangian = &model.objective + &rows.t().dot(&lambda);
        if lagrangian.iter().any(|g| !g.is_finite()) {
            return None;
        }
        let mut low = Array1::zeros(x.len());
        let mut high = Array1::zeros(x.len());
        for j in 0..x.len() {
            // At coincident bounds either sign can be balanced by a nonnegative pair.
            if face.lower[j] && face.upper[j] {
                low[j] = lagrangian[j].max(0.);
                high[j] = (-lagrangian[j]).max(0.);
            } else if face.lower[j] {
                low[j] = lagrangian[j];
            } else if face.upper[j] {
                high[j] = -lagrangian[j];
            }
            lagrangian[j] += high[j] - low[j];
        }
        let ne = model.equality.nrows();
        let mut inequality = Array1::zeros(c.len());
        for (i, &row) in active.iter().enumerate() {
            inequality[row] = lambda[ne + i];
        }
        let (worst, &smallest) = inequality
            .iter()
            .chain(&low)
            .chain(&high)
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))?;
        let moving = direction.iter().any(|d| d.abs() > options.tolerance);
        if moving && released > 0 {
            let rates = model.inequality.dot(&direction);
            if rates.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let mut next = face.clone();
            for i in 0..c.len() {
                next.active[i] |= c[i] >= 0. && rates[i] > 0.;
            }
            for j in 0..x.len() {
                next.lower[j] |= contacts.lower[j] && direction[j] < 0.;
                next.upper[j] |= contacts.upper[j] && direction[j] > 0.;
            }
            if next != face {
                if exchanges.insert(face) {
                    face = next;
                } else if !fitted {
                    counts.subproblems += 1;
                    face = supporting_rows(model, &contacts, options.tolerance)?;
                    fitted = true;
                    exchanges.clear();
                } else {
                    return None;
                }
                continue;
            }
        }
        if !moving && smallest < 0. {
            if worst < c.len() {
                face.active[worst] = false;
            } else if worst < c.len() + x.len() {
                face.lower[worst - c.len()] = false;
            } else {
                face.upper[worst - c.len() - x.len()] = false;
            }
            released += 1;
            continue;
        }
        // Every nonzero bound multiplier is at exact contact. Its slack product is zero.
        let complementarity_residual = active
            .iter()
            .map(|&i| (inequality[i] * c[i]).abs())
            .fold(0., f64::max);
        if !complementarity_residual.is_finite() {
            return None;
        }
        let kkt = GradientProjectionKkt {
            primal_residual: value.residuals.violation(),
            stationarity_residual: lagrangian.iter().map(|x| x.abs()).fold(0., f64::max),
            dual_residual: (-smallest).max(0.),
            complementarity_residual,
            equality_multipliers: Array1::from_iter(lambda.iter().take(ne).copied()),
            inequality_multipliers: inequality,
            lower_multipliers: low,
            upper_multipliers: high,
        };
        return Some(Projection {
            direction,
            face,
            rank: rank + x.len() - free.len(),
            released,
            kkt,
        });
    }
}

/// Minimum-norm Newton correction on coordinates that can still move.
fn correction(
    x: &Array1<f64>,
    bounds: &PointBounds,
    normals: &Array2<f64>,
    errors: &DVector<f64>,
    fixed: &[bool],
) -> Option<Array1<f64>> {
    let mut free: Vec<_> = (0..x.len()).filter(|&j| !fixed[j]).collect();
    while !free.is_empty() {
        let matrix = DMatrix::from_fn(errors.len(), free.len(), |i, k| normals[(i, free[k])]);
        let svd = SVD::try_new_unordered(matrix, true, true, f64::EPSILON, 1000)?;
        let cutoff =
            f64::EPSILON * errors.len().max(free.len()) as f64 * svd.singular_values.amax();
        if !cutoff.is_finite() {
            return None;
        }
        let delta = svd.solve(&(-errors), cutoff).ok()?;
        if delta.iter().any(|d| !d.is_finite()) {
            return None;
        }
        let mut trial = x.clone();
        // Clipping alone can approach the surface arbitrarily slowly. Redistribute
        // a blocked correction to the remaining coordinates instead.
        let mut movable = Vec::with_capacity(free.len());
        for (&j, &d) in free.iter().zip(delta.iter()) {
            if x[j] == bounds.lower()[j] && d < 0. || x[j] == bounds.upper()[j] && d > 0. {
                continue;
            }
            trial[j] += d;
            movable.push(j);
        }
        if movable.len() == free.len() {
            return trial.iter().all(|v| v.is_finite()).then_some(trial);
        }
        free = movable;
    }
    None
}

struct Trial {
    point: Array1<f64>,
    residuals: ConstraintResiduals,
}

/// Restore the selected surface before spending an objective row on this trial.
#[allow(
    clippy::too_many_arguments,
    reason = "Separate the residual-only trial, active rows, and derivative controls."
)]
fn restore(
    calls: &mut ModelCalls<'_, '_>,
    mut trial: Trial,
    active: &[bool],
    fixed: &[bool],
    bounds: &PointBounds,
    options: &GradientProjectionOptions,
    controls: &DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<(ModelPoint, usize)>> {
    let target = options.active_tolerance.min(options.tolerance * 1e-4);
    for count in 0..=options.max_restorations {
        let Trial { point, residuals } = trial;
        if residuals.rejected() {
            return Ok(None);
        }
        let repair: Vec<_> = (0..active.len())
            .filter(|&i| active[i] || residuals.inequality[i] > 0.)
            .collect();
        let errors = DVector::from_iterator(
            residuals.equality.len() + repair.len(),
            residuals
                .equality
                .iter()
                .copied()
                .chain(repair.iter().map(|&i| residuals.inequality[i])),
        );
        if residuals.feasible(&calls.constraints.tolerances)?
            && errors.iter().all(|h| h.abs() <= target)
        {
            let Some(objective) = calls.objective_value(point.view(), bounds)? else {
                return Ok(None);
            };
            return Ok(Some((
                ModelPoint {
                    point,
                    objective,
                    residuals,
                },
                count,
            )));
        }
        if count == options.max_restorations || fixed.iter().all(|&b| b) {
            return Ok(None);
        }
        let Some((jacobian, _)) = constraint_derivative_at(
            calls,
            &point,
            &residuals,
            bounds,
            controls,
            options.common.difference_scheme,
            callbacks,
        )?
        else {
            return Ok(None);
        };
        let normals = normals(&jacobian.equality, &jacobian.inequality, &repair);
        let Some(raw) = correction(&point, bounds, &normals, &errors, fixed) else {
            return Ok(None);
        };
        let next = bounds.clip(raw.view())?;
        if next == point {
            return Ok(None);
        }
        let Some(residuals) = calls.constraint_values(next.view(), bounds)? else {
            return Ok(None);
        };
        trial = Trial {
            point: next,
            residuals,
        };
    }
    Ok(None)
}

enum Search {
    Accepted(ModelPoint, f64, usize),
    Stopped(OptimizationStatus),
}

/// Shorten the tangent step at the nearest blocker, then test Armijo decrease after restoration.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the current linearization and the callbacks for new trials separate."
)]
fn line_search(
    calls: &mut ModelCalls<'_, '_>,
    current: &ModelPoint,
    model: &ModelDerivatives,
    projection: &Projection,
    mut length: f64,
    bounds: &PointBounds,
    options: &GradientProjectionOptions,
    controls: &DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Search> {
    let direction = &projection.direction;
    let rates = model.inequality.dot(direction);
    let slope = model.objective.dot(direction);
    if !slope.is_finite() || rates.iter().any(|v| !v.is_finite()) {
        return Ok(Search::Stopped(OptimizationStatus::NumericalError));
    }
    for (i, &rate) in rates.iter().enumerate() {
        if !projection.face.active[i] && rate > 0. {
            length = length.min(-current.residuals.inequality[i] / rate);
        }
    }
    let mut fixed = vec![false; direction.len()];
    let mut hits = Array1::from_elem(direction.len(), f64::INFINITY);
    let mut face = bounds.lower().clone();
    for (j, &d) in direction.iter().enumerate() {
        fixed[j] = projection.face.lower[j] || projection.face.upper[j];
        if d > 0. {
            face[j] = bounds.upper()[j];
        }
        if d != 0. {
            hits[j] = (face[j] - current.point[j]) / d;
            length = length.min(hits[j]);
        }
    }
    for _ in 0..=options.max_backtracks {
        if length <= 0. || slope >= 0. {
            break;
        }
        let mut point = &current.point + &(length * direction);
        // A rounded product can stop one float short of the blocking face.
        for j in 0..point.len() {
            if (hits[j] - length).abs() <= 16. * f64::EPSILON * length {
                point[j] = face[j];
            }
        }
        if point.iter().all(|x| x.is_finite()) {
            point = bounds.clip(point.view())?;
            if point == current.point {
                break;
            }
            let Some(residuals) = calls.constraint_values(point.view(), bounds)? else {
                return Ok(Search::Stopped(OptimizationStatus::MaxEvaluations));
            };
            let restored = restore(
                calls,
                Trial { point, residuals },
                &projection.face.active,
                &fixed,
                bounds,
                options,
                controls,
                callbacks,
            )?;
            if calls.budget_exhausted {
                return Ok(Search::Stopped(OptimizationStatus::MaxEvaluations));
            }
            if let Some((trial, count)) = restored
                && trial.objective < current.objective
                && trial.objective <= current.objective + 0.1 * length * slope
            {
                return Ok(Search::Accepted(trial, length, count));
            }
        }
        length *= 0.5;
    }
    Ok(Search::Stopped(OptimizationStatus::NoFeasibleStep))
}

/// Minimize a smooth objective with Rosen gradient projection.
///
/// Supply one finite start in `bounds`. Each constraint callback returns `c <= 0`
/// and `h = 0` residuals in stable row order. Linear rows use the same counted
/// callback. [`NonlinearConstraints::bound_only`] supports a box alone.
/// [`gradient_projection_with_callbacks`] accepts exact derivatives.
///
/// The result retains the last accepted design. Its `kkt` field holds the native
/// check when a projection completed there. Success also requires independent
/// linear-program evidence. The progress callback sees every accepted step
/// before the next derivative evaluation, even with history disabled.
///
/// # Errors
///
/// Invalid controls, an invalid initial design or a failed callback return an error.
pub fn gradient_projection(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &GradientProjectionOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    gradient_projection_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [`gradient_projection`] with optional analytic gradient and Jacobian callbacks.
///
/// The gradient has one finite entry per variable. Each Jacobian has one row
/// per corresponding residual and one column per variable. Missing providers
/// use finite differences inside the box.
///
/// # Errors
///
/// The errors of [`gradient_projection`] apply. Invalid derivative shapes or values
/// also return an error.
pub fn gradient_projection_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &GradientProjectionOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    options.typical_x.expand(bounds.dimension(), "typical_x")?;
    let common = &options.common;
    let check = FinalCheck::new(
        common,
        Some(&options.stationarity),
        options.use_relative_step_size,
        &options.typical_x,
        options.evaluation_batch_size,
    );
    let g_step = CoordinateControl::Scalar(common.gradient_step);
    let j_step = CoordinateControl::Scalar(common.jacobian_step);
    let g_controls =
        check
            .derivatives
            .sweep(&g_step, options.gradient_relative_points.as_ref(), false);
    let j_controls =
        check
            .derivatives
            .sweep(&j_step, options.jacobian_relative_points.as_ref(), false);
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: common.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let endpoint = calls.evaluate(&initial_point.to_owned())?;
    let initial_objective = endpoint.objective();
    let initial = endpoint.complete();
    let mut current = initial.clone();
    let mut iteration = 0;
    let mut history = VecDeque::new();
    let mut initial_gradient = None;
    let mut last_derivatives = None;
    let mut kkt = None;
    let mut next_length = options.initial_step;
    let mut status = loop {
        let Some(value) = &current else {
            break OptimizationStatus::MaxEvaluations;
        };
        if !value.objective.is_finite() {
            break OptimizationStatus::NoFiniteCandidate;
        }
        if value.residuals.rejected() {
            break OptimizationStatus::NoFeasibleStep;
        }
        let (next, mut diagnostics, linearization) =
            if !value.residuals.feasible(&calls.constraints.tolerances)? {
                if iteration == common.max_iterations {
                    break OptimizationStatus::MaxIterations;
                }
                // Restore an infeasible start separately. No objective decrease is needed here.
                let fixed: Vec<_> = (0..bounds.dimension())
                    .map(|j| bounds.lower()[j] == bounds.upper()[j])
                    .collect();
                let trial = Trial {
                    point: value.point.clone(),
                    residuals: value.residuals.clone(),
                };
                let Some((next, restorations)) = restore(
                    &mut calls,
                    trial,
                    &vec![false; value.residuals.inequality.len()],
                    &fixed,
                    bounds,
                    options,
                    &j_controls,
                    callbacks,
                )?
                else {
                    break if calls.budget_exhausted {
                        OptimizationStatus::MaxEvaluations
                    } else {
                        OptimizationStatus::NoFeasibleStep
                    };
                };
                let diagnostics = GradientProjectionDiagnostics {
                    evaluation: None,
                    step: &next.point - &value.point,
                    direction: None,
                    step_length: 0.,
                    active_rank: 0,
                    released: 0,
                    restorations,
                };
                (next, diagnostics, None)
            } else {
                // The analytic gradient keeps fixed components for bound multipliers.
                // Count it even if the subsequent constraint sweep exhausts the budget.
                let gradient = if callbacks.gradient.is_some() {
                    objective_gradient_at(
                        &mut calls,
                        value,
                        bounds,
                        &g_step,
                        &options.typical_x,
                        options.use_relative_step_size,
                        options.evaluation_batch_size,
                        callbacks,
                    )?
                } else {
                    objective_derivative(
                        &mut calls,
                        value,
                        bounds,
                        &g_controls,
                        common.difference_scheme,
                        callbacks,
                    )?
                    .map(|g| {
                        calls.counts.gradient += 1;
                        g.value
                    })
                };
                let Some(gradient) = gradient else {
                    break unavailable(&calls);
                };
                if iteration == 0 {
                    initial_gradient = Some(gradient.clone());
                }
                let jacobian = if calls.constraints.bound_only {
                    ConstraintJacobians {
                        inequality: Array2::zeros((0, bounds.dimension())),
                        equality: Array2::zeros((0, bounds.dimension())),
                    }
                } else {
                    let Some((jacobian, _)) = constraint_derivative_at(
                        &mut calls,
                        &value.point,
                        &value.residuals,
                        bounds,
                        &j_controls,
                        common.difference_scheme,
                        callbacks,
                    )?
                    else {
                        break unavailable(&calls);
                    };
                    jacobian
                };
                let model = ModelDerivatives {
                    objective: gradient,
                    inequality: jacobian.inequality,
                    equality: jacobian.equality,
                    objective_record: None,
                    constraint_record: None,
                };
                let Some(projection) = project(value, &model, bounds, options, &mut calls.counts)
                else {
                    break OptimizationStatus::NumericalError;
                };
                kkt = Some(projection.kkt.clone());
                if projection
                    .direction
                    .iter()
                    .all(|d| d.abs() <= options.tolerance)
                {
                    last_derivatives = Some((value.point.clone(), model));
                    let check = &projection.kkt;
                    break if check.stationarity_residual <= options.tolerance
                        && check.dual_residual == 0.
                        && check.complementarity_residual <= options.tolerance
                    {
                        OptimizationStatus::Converged
                    } else {
                        OptimizationStatus::Stalled
                    };
                }
                if iteration == common.max_iterations {
                    break OptimizationStatus::MaxIterations;
                }
                let (next, length, restorations) = match line_search(
                    &mut calls,
                    value,
                    &model,
                    &projection,
                    next_length,
                    bounds,
                    options,
                    &j_controls,
                    callbacks,
                )? {
                    Search::Accepted(trial, length, count) => (trial, length, count),
                    Search::Stopped(reason) => break reason,
                };
                next_length = (2. * length).clamp(options.initial_step, f64::MAX);
                let diagnostics = GradientProjectionDiagnostics {
                    evaluation: None,
                    step: &next.point - &value.point,
                    direction: Some(projection.direction),
                    step_length: length,
                    active_rank: projection.rank,
                    released: projection.released,
                    restorations,
                };
                let keep =
                    options.retain_derivatives && (keeps_records(common) || progress.is_some());
                (
                    next,
                    diagnostics,
                    keep.then(|| linearization_record(&value.point, &model)),
                )
            };

        // A callback or budget stop at a new design must not carry the old multipliers.
        kkt = None;
        iteration += 1;
        if !keeps_records(common) && progress.is_none() {
            current = Some(next);
            continue;
        }
        if options.retain_evaluations {
            diagnostics.evaluation = Some(merit_record(
                next.point.view(),
                ndarray::array![next.objective].view(),
                None,
                &EvaluationOptions::default(),
                true,
            )?);
        }
        let record = ConstrainedIteration {
            diagnostics: None,
            iteration,
            point: next.point.clone(),
            objective_value: next.objective,
            constraints: next.residuals.clone(),
            constraint_violation: next.residuals.violation(),
            gradient_projection: Some(diagnostics),
            linearization,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            stationarity: None,
            stationarity_threshold: None,
            complementarity: None,
            inequality_multipliers: Array1::zeros(0),
            equality_multipliers: Array1::zeros(0),
            penalty_parameter: 0.,
            duality_gap: None,
            slp: None,
            sqp: None,
            augmented_lagrangian: None,
            feasible_directions: None,
            inner_result: None,
            program_result: None,
            approximation_result: None,
            moving_asymptotes: None,
            gradient_record: None,
            constraint_jacobian_record: None,
            hessian_record: None,
        };
        current = Some(next);
        let stopped = progress.as_mut().is_some_and(|p| p(&record));
        if keeps_records(common) {
            retain_record(
                &mut history,
                record,
                common.history_stride,
                common.history_limit,
                |r| r.iteration,
            );
        }
        if stopped {
            break OptimizationStatus::Stopped;
        }
    };

    // Initial restoration has no gradient. Recover the actual start scale for the
    // independent check, even if an unscaled check would already pass.
    if status == OptimizationStatus::Converged
        && initial_gradient.is_none()
        && bounds.lower() != bounds.upper()
        && let Some(base) = &initial
    {
        initial_gradient = objective_gradient_at(
            &mut calls,
            base,
            bounds,
            &g_step,
            &options.typical_x,
            options.use_relative_step_size,
            options.evaluation_batch_size,
            callbacks,
        )?;
        if initial_gradient.is_none() {
            status = unavailable(&calls);
        }
    }
    let evidence = qualify_stop(
        &mut calls,
        initial.as_ref(),
        current.as_ref(),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        None,
        known_derivatives(
            common.difference_scheme,
            options.gradient_relative_points.as_ref(),
            options.jacobian_relative_points.as_ref(),
            last_derivatives.as_ref(),
        ),
    )?;
    let point = current
        .as_ref()
        .map_or_else(|| initial_point.to_owned(), |v| v.point.clone());
    let mut result = finish(
        &mut calls,
        point,
        current.as_ref(),
        bounds,
        status,
        evidence.as_ref().and_then(|e| e.measure),
        kkt.as_ref().map(|k| k.complementarity_residual),
        kkt.as_ref()
            .filter(|k| k.dual_residual == 0.)
            .map_or_else(|| Array1::zeros(0), |k| k.inequality_multipliers.clone()),
        kkt.as_ref()
            .map_or_else(|| Array1::zeros(0), |k| k.equality_multipliers.clone()),
        iteration,
        history,
        start,
    )?;
    result.initial_objective_value = initial_objective;
    result.objective_value = result.objective_value.or(initial_objective);
    result.stationarity_threshold = evidence.as_ref().map(|e| e.threshold);
    result.stationarity_evidence = evidence;
    result.kkt = kkt;
    if status == OptimizationStatus::NoFiniteCandidate {
        result.message = "The objective at the current design is not finite.".into();
    }
    Ok(result)
}

fn unavailable(calls: &ModelCalls<'_, '_>) -> OptimizationStatus {
    if calls.budget_exhausted {
        OptimizationStatus::MaxEvaluations
    } else {
        OptimizationStatus::NumericalError
    }
}
