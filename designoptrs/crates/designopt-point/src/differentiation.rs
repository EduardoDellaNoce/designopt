//! Approximate bounded derivatives and share stable projected-gradient numerical operations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::cmp::Ordering;

use crate::PointBounds;
use crate::evaluation::{CountedObjective, CountedScalar};
use crate::{Gradient, Objective};

/// Evaluate a finite symmetric Hessian of the complete objective scalar at one bounded design.
pub trait Hessian {
    /// Return a finite symmetric matrix with one row and column per input coordinate.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array2<f64>>;

    /// Return a Hessian with optional probes of the actual solver scalar under its objective budget.
    /// The default preserves existing point-only analytic callbacks.
    fn evaluate_with_objective(
        &mut self,
        _objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>> {
        self.evaluate(point)
    }
}

/// Adapt a mutable `(scalar, point) -> Hessian` callback to native Newton and trust methods.
/// Return a finite symmetric matrix with one row and column per coordinate.
/// Callback probes use the solver's objective budget; the callback owns their domain and stencil.
/// Direct point-only `evaluate` cannot supply that scalar and returns `InvalidInput`.
pub struct ObjectiveHessian<F> {
    callback: F,
}

impl<F> ObjectiveHessian<F> {
    /// Own a stateful callback receiving the actual solver scalar and finite design vector.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> Hessian for ObjectiveHessian<F>
where
    F: FnMut(&mut dyn Objective, ArrayView1<'_, f64>) -> Result<Array2<f64>>,
{
    /// Reject missing scalar context instead of supplying a fabricated model.
    fn evaluate(&mut self, _point: ArrayView1<'_, f64>) -> Result<Array2<f64>> {
        Err(DesignOptError::InvalidInput(
            "ObjectiveHessian requires evaluate_with_objective or a solver Hessian context".into(),
        ))
    }

    /// Invoke the callback with the actual counted scalar and return its symmetric Hessian.
    fn evaluate_with_objective(
        &mut self,
        objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>> {
        (self.callback)(objective, point)
    }
}

impl<F> Hessian for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array2<f64>>,
{
    /// Invoke the stateful analytic-Hessian closure at the supplied finite design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array2<f64>> {
        self(point)
    }
}

/// Relative step balancing truncation and rounding in a three-point first derivative.
///
/// The value is the cube root of the double-precision machine epsilon, `f64::EPSILON.cbrt()`.
/// The literal is the correctly rounded cube root, the value that the Python package also uses. The compiler
/// cannot evaluate `cbrt` in a constant, so a test checks the literal against `cbrt`.
pub const DEFAULT_GRADIENT_STEP: f64 = 6.055454452393339e-6;
/// Relative step balancing truncation and rounding in a three-point second derivative.
pub const DEFAULT_HESSIAN_STEP: f64 = 1e-4;

/// Specify one numerical control for all coordinates, or a distinct control per coordinate.
#[derive(Clone, Debug, PartialEq)]
pub enum CoordinateControl {
    /// Repeat this positive finite scalar over all design coordinates.
    Scalar(f64),
    /// Use one positive finite value per design coordinate.
    PerCoordinate(Array1<f64>),
}
impl From<f64> for CoordinateControl {
    /// Store a scalar. Numerical boundaries validate it before model work.
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}
impl CoordinateControl {
    /// Expand a positive finite scalar/vector to exactly `size` coordinates.
    ///
    /// Return an owned vector, or InvalidInput for an empty dimension or invalid entries/width.
    pub fn expand(&self, size: usize, name: &str) -> Result<Array1<f64>> {
        let values = match self {
            Self::Scalar(value) => Array1::from_elem(size, *value),
            Self::PerCoordinate(values) if values.len() == size => values.clone(),
            Self::PerCoordinate(_) => {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must have one value per design variable"
                )));
            }
        };
        if size == 0
            || values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must contain positive finite values"
            )));
        }
        Ok(values)
    }
    /// Validate values before a design is known. Numerical boundaries also check vector width.
    pub fn validate(&self, name: &str) -> Result<()> {
        let size = match self {
            Self::Scalar(_) => 1,
            Self::PerCoordinate(values) => values.len(),
        };
        self.expand(size, name).map(|_| ())
    }
}

/// Validate a finite nonempty design and optional interval domain before numerical work.
pub(crate) fn validate_domain(
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
) -> Result<()> {
    if point.is_empty() || point.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "point must be a nonempty finite vector".into(),
        ));
    }
    if let Some(bounds) = bounds
        && (point.len() != bounds.dimension()
            || point
                .iter()
                .enumerate()
                .any(|(i, &x)| x < bounds.lower()[i] || x > bounds.upper()[i]))
    {
        return Err(DesignOptError::InvalidInput(
            "point must lie inside matching bounds".into(),
        ));
    }
    Ok(())
}

/// Keep represented probes, nominal dimensionless weights, and their physical coordinate step.
#[derive(Clone, Copy, Debug)]
struct Stencil {
    probes: [f64; 3],
    first: [f64; 3],
    second: [f64; 3],
    step: f64,
}

/// Prepare every bounded stencil before any objective evaluation.
///
/// Coordinate i uses h = relative_step[i] * max(abs(x[i]), typical_x[i]).
/// Use central probes inside the interval and the side with more room near a face.
/// Upper-side ties select forward probes. Fixed coordinates use zero weights.
/// Nominal weights require represented offsets within relative 1e-6 of nominal offsets.
fn prepare_stencils(
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
) -> Result<Vec<Stencil>> {
    validate_domain(point, bounds)?;
    let steps = relative_step.expand(point.len(), "relative_step")?;
    let typical = typical_x.expand(point.len(), "typical_x")?;
    (0..point.len()).map(|i| {
        let x = point[i];
        let lower = bounds.map_or(f64::NEG_INFINITY, |b| b.lower()[i]) - x;
        let upper = bounds.map_or(f64::INFINITY, |b| b.upper()[i]) - x;
        if lower == upper {
            return Ok(Stencil { probes: [x;3], first:[0.0;3], second:[0.0;3], step:0.0 });
        }
        let mut h = steps[i] * x.abs().max(typical[i]);
        let (nominal, first):([f64;3],[f64;3]) = if lower <= -h && upper >= h {
            ([-1.0,0.0,1.0],[-0.5,0.0,0.5])
        } else if upper >= -lower {
            h = h.min(upper / 2.0);
            ([0.0,1.0,2.0],[-1.5,2.0,-0.5])
        } else {
            h = h.min(-lower / 2.0);
            ([-2.0,-1.0,0.0],[0.5,-2.0,1.5])
        };
        let probes = nominal.map(|o| x + o*h);
        if !h.is_finite() || h <= 0.0 || probes.iter().any(|p| !p.is_finite())
            || probes[0] == probes[1] || probes[1] == probes[2] || probes[0] == probes[2] {
            return Err(DesignOptError::Numerical(format!(
                "relative_step={} cannot place three distinct finite probes for design variable {i}", steps[i])));
        }
        let spacing = if nominal.iter().any(|o| o.abs() == 2.0) {
            2.0_f64.next_up()-2.0
        } else { 1.0_f64.next_up()-1.0 };
        for j in 0..3 {
            let represented = (probes[j]-x)/h;
            let tolerance = (1e-6*nominal[j].abs()).max(32.0*spacing);
            if !represented.is_finite() || (represented-nominal[j]).abs() > tolerance {
                return Err(DesignOptError::Numerical(format!(
                    "relative_step={} distorts a nominal probe for design variable {i}; choose a larger representable step", steps[i])));
            }
        }
        Ok(Stencil { probes, first, second:[1.0,-2.0,1.0], step:h })
    }).collect()
}

/// Approximate a scalar gradient with bounded nominal three-point differences.
///
/// Inputs are a finite nonempty point, optional bounds, positive scalar/vector controls, and an optional known scalar.
/// Return one finite derivative per coordinate. Fixed coordinates return zero.
/// Preflight all probes before objective work. Reuse the center, sum differences, then divide by h.
/// The formula is exact for quadratics. Smoothness controls truncation error; callback noise limits useful small steps.
pub fn finite_difference_gradient(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<Array1<f64>> {
    let stencils = prepare_stencils(point, bounds, relative_step, typical_x)?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    gradient_sweep(&mut calls, &point, value, bounds, &stencils)?.ok_or_else(|| {
        DesignOptError::Numerical("unexpected unlimited derivative budget stop".into())
    })
}

/// Approximate a symmetric scalar Hessian, reusing known center and axial values.
///
/// Inputs follow finite_difference_gradient. Return a finite square matrix with zero fixed-coordinate rows/columns.
/// Sum weighted differences before dividing twice by h. Mixed entries divide by the smaller step first.
/// This avoids forming h squared, so narrow representable intervals remain usable.
pub fn finite_difference_hessian(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<Array2<f64>> {
    let stencils = prepare_stencils(point, bounds, relative_step, typical_x)?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    second_order_sweep(&mut calls, &point, value, bounds, &stencils)?
        .map(|(_, hessian)| hessian)
        .ok_or_else(|| {
            DesignOptError::Numerical("unexpected unlimited derivative budget stop".into())
        })
}

/// Return a gradient and symmetric Hessian from one common second-order probe sweep.
///
/// Inputs follow finite_difference_gradient. The returned gradient uses the supplied second-order step.
/// No additional objective call is needed beyond the Hessian sweep. Both outputs must remain finite.
pub fn finite_difference_gradient_and_hessian(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let stencils = prepare_stencils(point, bounds, relative_step, typical_x)?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    let (gradient, hessian) = second_order_sweep(&mut calls, &point, value, bounds, &stencils)?
        .ok_or_else(|| {
            DesignOptError::Numerical("unexpected unlimited derivative budget stop".into())
        })?;
    if let Some(i) = gradient.iter().position(|g| !g.is_finite()) {
        return Err(DesignOptError::Numerical(format!(
            "finite-difference gradient entry {i} is not finite"
        )));
    }
    Ok((gradient, hessian))
}

/// Use a supplied finite center value, or evaluate it once through the counted objective.
fn center_value(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    known: Option<f64>,
) -> Result<f64> {
    match known {
        Some(value) if value.is_finite() => Ok(value),
        Some(_) => Err(DesignOptError::InvalidInput(
            "value_at_point must be finite".into(),
        )),
        None => calls.evaluate(point)?.ok_or_else(|| {
            DesignOptError::Numerical("unexpected unlimited center budget stop".into())
        }),
    }
}

/// Zero components whose negative-gradient motion is blocked at an exact bound.
///
/// Return the projected vector and a Boolean blocked-coordinate mask.
/// This first-order stationarity test is independent of the width of the box.
pub(crate) fn projected_gradient(
    point: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: &PointBounds,
) -> (Array1<f64>, Vec<bool>) {
    let blocked = (0..point.len())
        .map(|i| {
            (point[i] <= bounds.lower()[i] && gradient[i] > 0.0)
                || (point[i] >= bounds.upper()[i] && gradient[i] < 0.0)
        })
        .collect::<Vec<_>>();
    let projected =
        Array1::from_iter((0..point.len()).map(|i| if blocked[i] { 0.0 } else { gradient[i] }));
    (projected, blocked)
}

/// Return the infinity norm of the feasible first-order gradient.
///
/// Inputs are matching finite point/gradient vectors and inclusive bounds. Return a nonnegative norm.
/// Only an exactly active bound blocks a component. A narrow interior interval does not imply stationarity.
pub fn projected_gradient_norm(
    point: ArrayView1<'_, f64>,
    gradient: ArrayView1<'_, f64>,
    bounds: &PointBounds,
) -> Result<f64> {
    validate_domain(point, Some(bounds))?;
    if gradient.len() != point.len() || gradient.iter().any(|g| !g.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "gradient must match the finite point dimension".into(),
        ));
    }
    let (projected, _) = projected_gradient(&point.to_owned(), &gradient.to_owned(), bounds);
    Ok(projected
        .iter()
        .fold(0.0_f64, |norm, value| norm.max(value.abs())))
}

/// Update a finite symmetric inverse Hessian when a secant pair has usable positive curvature.
///
/// Supply a square matrix and equally sized finite displacement `step` and gradient change.
/// Return an owned matrix and whether the update passed the relative curvature and arithmetic guards.
/// Invalid dimensions or controls return `InvalidInput`. A rejected update returns an unchanged copy.
/// BFGS means Broyden-Fletcher-Goldfarb-Shanno. Its inverse secant condition is `H_new*y = step`.
/// Positive secant curvature preserves positive definiteness in exact arithmetic.
pub fn bfgs_inverse_update(
    inverse: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    change: ArrayView1<'_, f64>,
    curvature_tolerance: f64,
) -> Result<(Array2<f64>, bool)> {
    let n = step.len();
    if n == 0
        || change.len() != n
        || inverse.dim() != (n, n)
        || inverse
            .iter()
            .chain(step.iter())
            .chain(change.iter())
            .any(|x| !x.is_finite())
        || !curvature_tolerance.is_finite()
        || curvature_tolerance < 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "BFGS update requires matching finite dimensions and a finite nonnegative curvature_tolerance"
                .into(),
        ));
    }
    let curvature = step.dot(&change);
    for i in 0..n {
        for j in i + 1..n {
            if (inverse[(i, j)] - inverse[(j, i)]).abs()
                > 1e-12 + 1e-8 * inverse[(i, j)].abs().max(inverse[(j, i)].abs())
            {
                return Err(DesignOptError::InvalidInput(
                    "BFGS inverse matrix must be symmetric".into(),
                ));
            }
        }
    }
    let scale = stable_norm(&step.to_owned()) * stable_norm(&change.to_owned());
    if !curvature.is_finite()
        || !scale.is_finite()
        || curvature <= curvature_tolerance * scale
        || curvature <= f64::MIN_POSITIVE
    {
        return Ok((inverse.clone(), false));
    }
    let product = inverse.dot(&change);
    let yhy = change.dot(&product);
    let u = step.to_owned() / curvature;
    if !yhy.is_finite() || u.iter().any(|x| !x.is_finite()) {
        return Ok((inverse.clone(), false));
    }
    let mut updated = inverse.clone();
    for i in 0..n {
        for j in 0..n {
            updated[(i, j)] = inverse[(i, j)] - u[i] * product[j] - product[i] * u[j]
                + (curvature + yhy) * u[i] * u[j];
        }
    }
    if updated.iter().any(|x| !x.is_finite()) {
        return Ok((inverse.clone(), false));
    }
    for i in 0..n {
        for j in i + 1..n {
            let symmetric = 0.5 * updated[(i, j)] + 0.5 * updated[(j, i)];
            updated[(i, j)] = symmetric;
            updated[(j, i)] = symmetric;
        }
    }
    Ok((updated, true))
}

/// Explain a Powell-damped direct Broyden-Fletcher-Goldfarb-Shanno (BFGS) update.
#[derive(Clone, Copy, Debug)]
pub struct BfgsUpdateRecord {
    /// True when the step is zero or the model curvature is not positive.
    pub skipped: bool,
    /// Mixing factor theta for y and B*s. One means no damping.
    pub damping: f64,
    /// Secant curvature s^T*y.
    pub curvature: f64,
    /// Model curvature s^T*B*s.
    pub model_curvature: f64,
}

/// Update a symmetric Hessian using Powell damping when secant curvature is weak or negative.
///
/// Supply a finite square matrix and matching finite step/gradient-change vectors.
/// Return an owned matrix and diagnostic record. Zero steps or nonpositive model curvature are skipped.
/// If s^T*y < 0.2*s^T*B*s, mix y with B*s so the new curvature is 0.2*s^T*B*s.
/// Positive model curvature preserves positive definiteness in exact arithmetic.
/// Nonfinite update arithmetic returns Numerical instead of claiming an ordinary skipped update.
pub fn damped_bfgs_hessian_update(
    hessian: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    change: ArrayView1<'_, f64>,
) -> Result<(Array2<f64>, BfgsUpdateRecord)> {
    let n = step.len();
    if n == 0
        || change.len() != n
        || hessian.dim() != (n, n)
        || hessian
            .iter()
            .chain(step.iter())
            .chain(change.iter())
            .any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "damped BFGS needs matching finite nonempty dimensions".into(),
        ));
    }
    let symmetry_scale = hessian
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    for i in 0..n {
        for j in i + 1..n {
            if (hessian[(i, j)] - hessian[(j, i)]).abs() > 1e-8 * symmetry_scale {
                return Err(DesignOptError::InvalidInput(
                    "damped BFGS Hessian must be symmetric".into(),
                ));
            }
        }
    }
    let product = hessian.dot(&step);
    let model_curvature = step.dot(&product);
    let curvature = step.dot(&change);
    let mut record = BfgsUpdateRecord {
        skipped: true,
        damping: 1.0,
        curvature,
        model_curvature,
    };
    if step.iter().all(|s| *s == 0.0)
        || model_curvature.partial_cmp(&0.0) != Some(Ordering::Greater)
    {
        return Ok((hessian.clone(), record));
    }
    if curvature < 0.2 * model_curvature {
        record.damping = 0.8 * model_curvature / (model_curvature - curvature);
    }
    let damped = &change * record.damping + &product * (1.0 - record.damping);
    let damped_curvature = step.dot(&damped);
    // Normalize rank-one vectors before outer products to avoid avoidable raw-square overflow.
    let removal = product.mapv(|v| v / model_curvature.sqrt());
    let addition = damped.mapv(|v| v / damped_curvature.sqrt());
    let mut updated = hessian.clone();
    for i in 0..n {
        for j in 0..n {
            updated[(i, j)] = hessian[(i, j)] - removal[i] * removal[j] + addition[i] * addition[j];
        }
    }
    for i in 0..n {
        for j in i..n {
            let symmetric = 0.5 * updated[(i, j)] + 0.5 * updated[(j, i)];
            updated[(i, j)] = symmetric;
            updated[(j, i)] = symmetric;
        }
    }
    if updated.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "damped BFGS update produced a nonfinite Hessian".into(),
        ));
    }
    record.skipped = false;
    Ok((updated, record))
}

/// Classify a displacement using ten floating-point spacings of each reference coordinate.
///
/// Supply a finite step and finite reference rows with one column per step coordinate.
/// Return (negligible, Euclidean step norm, per-coordinate tolerances).
/// Empty reference rows use the spacing at zero. Every coordinate must satisfy its own tolerance.
/// A large coordinate therefore cannot hide meaningful motion in a small coordinate.
pub fn is_negligible_step(
    step: ArrayView1<'_, f64>,
    reference: ArrayView2<'_, f64>,
) -> Result<(bool, f64, Array1<f64>)> {
    if reference.ncols() != step.len()
        || step.iter().chain(reference.iter()).any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "reference rows must match the finite step width".into(),
        ));
    }
    let tolerance = Array1::from_iter((0..step.len()).map(|i| {
        let scale = reference
            .column(i)
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        10.0 * (scale.next_up() - scale)
    }));
    let negligible = step.iter().zip(&tolerance).all(|(s, t)| s.abs() <= *t);
    Ok((negligible, stable_norm(&step.to_owned()), tolerance))
}

/// Validate a finite symmetric analytic Hessian and average its two triangle values.
///
/// Symmetry uses the global relative tolerance 1e-8*max(abs(H)), with no absolute floor.
fn validated_hessian(mut matrix: Array2<f64>, n: usize) -> Result<Array2<f64>> {
    if matrix.dim() != (n, n) || matrix.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "Hessian must be a finite square variable matrix".into(),
        ));
    }
    let scale = matrix.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for i in 0..n {
        for j in i + 1..n {
            if matches!(
                (matrix[(i, j)] - matrix[(j, i)])
                    .abs()
                    .partial_cmp(&(1e-8 * scale)),
                None | Some(Ordering::Greater)
            ) {
                return Err(DesignOptError::Evaluation(
                    "Hessian must be symmetric".into(),
                ));
            }
            let value = 0.5 * matrix[(i, j)] + 0.5 * matrix[(j, i)];
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
    Ok(matrix)
}

/// Calculate a complete analytic or numerical Hessian. None indicates a denied objective row.
pub(crate) fn calculate_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    analytic: &mut Option<&mut dyn Hessian>,
) -> Result<Option<Array2<f64>>> {
    let result = if let Some(callback) = analytic.as_mut() {
        *objective.counts.analytic_hessian.get_or_insert(0) += 1;
        let mut scalar = CountedScalar::new(objective, point.len());
        let computed = callback.evaluate_with_objective(&mut scalar, point.view());
        if scalar.exhausted() {
            return Ok(None);
        }
        Some(validated_hessian(computed?, point.len())?)
    } else {
        let stencils = prepare_stencils(point.view(), Some(bounds), relative_step, typical_x)?;
        second_order_sweep(objective, point, value, Some(bounds), &stencils)?.map(|(_, h)| h)
    };
    if result.is_some() {
        objective.counts.hessian += 1;
    }
    Ok(result)
}

/// Calculate a complete finite gradient. None indicates a denied objective probe.
pub(crate) fn calculate_gradient(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    analytic: &mut Option<&mut dyn Gradient>,
) -> Result<Option<Array1<f64>>> {
    let result = if let Some(callback) = analytic.as_mut() {
        *objective.counts.analytic_gradient.get_or_insert(0) += 1;
        let mut scalar = CountedScalar::new(objective, point.len());
        let computed = callback.evaluate_with_objective(&mut scalar, point.view());
        if scalar.exhausted() {
            return Ok(None);
        }
        let gradient = computed?;
        if gradient.len() != point.len() || gradient.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "gradient must return one finite value per variable".into(),
            ));
        }
        Some(gradient)
    } else {
        let stencils = prepare_stencils(point.view(), Some(bounds), relative_step, typical_x)?;
        gradient_sweep(objective, point, value, Some(bounds), &stencils)?
    };
    if result.is_some() {
        objective.counts.gradient += 1;
    }
    Ok(result)
}

/// Calculate both numerical derivatives with one stencil and count only a completed sweep.
pub(crate) fn calculate_gradient_and_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
) -> Result<Option<(Array1<f64>, Array2<f64>)>> {
    let stencils = prepare_stencils(point.view(), Some(bounds), relative_step, typical_x)?;
    let result = second_order_sweep(objective, point, value, Some(bounds), &stencils)?;
    if let Some((gradient, _)) = &result
        && let Some(i) = gradient.iter().position(|g| !g.is_finite())
    {
        return Err(DesignOptError::Numerical(format!(
            "finite-difference gradient entry {i} is not finite"
        )));
    }
    if result.is_some() {
        objective.counts.gradient += 1;
        objective.counts.hessian += 1;
    }
    Ok(result)
}

/// Identify an axial probe or a mixed probe without copying its complete design.
struct NumericalProbe {
    coordinate: usize,
    sample: usize,
    cross: Option<(usize, usize)>,
}

/// Materialize every planned finite-difference row in the existing probe order.
/// Return one design per row. Bounds remove only last-bit endpoint excursions.
fn probe_matrix(
    point: &Array1<f64>,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
    probes: &[NumericalProbe],
) -> Array2<f64> {
    Array2::from_shape_fn((probes.len(), point.len()), |(row, column)| {
        let probe = &probes[row];
        let value = if column == probe.coordinate {
            stencils[column].probes[probe.sample]
        } else if let Some((coordinate, sample)) = probe.cross {
            if column == coordinate {
                stencils[column].probes[sample]
            } else {
                point[column]
            }
        } else {
            point[column]
        };
        bounds.map_or(value, |domain| {
            value.clamp(domain.lower()[column], domain.upper()[column])
        })
    })
}

/// Sum nominal first-derivative differences, then divide by the coordinate step.
/// Admit the complete explicit probe batch before its first callback.
fn gradient_sweep(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    center: f64,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
) -> Result<Option<Array1<f64>>> {
    let mut probes = Vec::new();
    for (i, stencil) in stencils.iter().enumerate() {
        for a in 0..3 {
            if stencil.step != 0.0 && stencil.first[a] != 0.0 && stencil.probes[a] != point[i] {
                probes.push(NumericalProbe {
                    coordinate: i,
                    sample: a,
                    cross: None,
                });
            }
        }
    }
    let values = if probes.is_empty() {
        Array1::zeros(0)
    } else {
        let Some(values) =
            calls.evaluate_batch(probe_matrix(point, bounds, stencils, &probes).view())?
        else {
            return Ok(None);
        };
        values
    };
    let mut gradient = Array1::<f64>::zeros(point.len());
    for (probe, value) in probes.iter().zip(values.iter()) {
        gradient[probe.coordinate] +=
            stencils[probe.coordinate].first[probe.sample] * (value - center);
    }
    for (i, stencil) in stencils.iter().enumerate() {
        if stencil.step != 0.0 {
            gradient[i] /= stencil.step;
        }
        if !gradient[i].is_finite() {
            return Err(DesignOptError::Numerical(format!(
                "finite-difference derivative of output 0 with respect to design variable {i} is not finite"
            )));
        }
    }
    Ok(Some(gradient))
}

/// Reuse axial samples in tensor-product derivatives while admitting all explicit probes as one batch.
/// Keep the original weighted-sum order and divide after each sum, without forming h squared.
fn second_order_sweep(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    center: f64,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
) -> Result<Option<(Array1<f64>, Array2<f64>)>> {
    let n = point.len();
    let mut probes = Vec::new();
    let mut axial_indices = vec![[None; 3]; n];
    for i in 0..n {
        if stencils[i].step == 0.0 {
            continue;
        }
        for (a, index) in axial_indices[i].iter_mut().enumerate() {
            if stencils[i].probes[a] != point[i] {
                *index = Some(probes.len());
                probes.push(NumericalProbe {
                    coordinate: i,
                    sample: a,
                    cross: None,
                });
            }
        }
    }
    let axial_count = probes.len();
    for i in 0..n {
        if stencils[i].step == 0.0 {
            continue;
        }
        for j in i + 1..n {
            if stencils[j].step == 0.0 {
                continue;
            }
            for a in 0..3 {
                for b in 0..3 {
                    if stencils[i].first[a] * stencils[j].first[b] != 0.0
                        && stencils[i].probes[a] != point[i]
                        && stencils[j].probes[b] != point[j]
                    {
                        probes.push(NumericalProbe {
                            coordinate: i,
                            sample: a,
                            cross: Some((j, b)),
                        });
                    }
                }
            }
        }
    }
    let values = if probes.is_empty() {
        Array1::zeros(0)
    } else {
        let Some(values) =
            calls.evaluate_batch(probe_matrix(point, bounds, stencils, &probes).view())?
        else {
            return Ok(None);
        };
        values
    };
    let mut gradient = Array1::<f64>::zeros(n);
    let mut hessian = Array2::<f64>::zeros((n, n));
    let mut axial = vec![[center; 3]; n];
    for i in 0..n {
        let stencil = stencils[i];
        if stencil.step == 0.0 {
            continue;
        }
        let mut first = 0.0;
        let mut second = 0.0;
        for a in 0..3 {
            if let Some(index) = axial_indices[i][a] {
                axial[i][a] = values[index];
            }
            first += stencil.first[a] * (axial[i][a] - center);
            second += stencil.second[a] * (axial[i][a] - center);
        }
        gradient[i] = first / stencil.step;
        hessian[(i, i)] = (second / stencil.step) / stencil.step;
    }
    let mut mixed_index = axial_count;
    for i in 0..n {
        let a_stencil = stencils[i];
        if a_stencil.step == 0.0 {
            continue;
        }
        for j in i + 1..n {
            let b_stencil = stencils[j];
            if b_stencil.step == 0.0 {
                continue;
            }
            let mut sum = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    let weight = a_stencil.first[a] * b_stencil.first[b];
                    if weight == 0.0 {
                        continue;
                    }
                    let value = if a_stencil.probes[a] == point[i] {
                        axial[j][b]
                    } else if b_stencil.probes[b] == point[j] {
                        axial[i][a]
                    } else {
                        let value = values[mixed_index];
                        mixed_index += 1;
                        value
                    };
                    sum += weight * (value - center);
                }
            }
            let smaller = a_stencil.step.min(b_stencil.step);
            let larger = a_stencil.step.max(b_stencil.step);
            hessian[(i, j)] = (sum / smaller) / larger;
            hessian[(j, i)] = hessian[(i, j)];
        }
    }
    for i in 0..n {
        for j in 0..n {
            if !hessian[(i, j)].is_finite() {
                return Err(DesignOptError::Numerical(format!(
                    "finite-difference Hessian entry ({i},{j}) is not finite"
                )));
            }
        }
    }
    Ok(Some((gradient, hessian)))
}

/// Remove outward components only at exact active bounds.
pub(crate) fn project_direction(
    direction: &mut Array1<f64>,
    point: &Array1<f64>,
    bounds: &PointBounds,
) {
    for i in 0..point.len() {
        if (point[i] <= bounds.lower()[i] && direction[i] < 0.0)
            || (point[i] >= bounds.upper()[i] && direction[i] > 0.0)
        {
            direction[i] = 0.0;
        }
    }
}

/// Test the target's plain floating-point directional derivative.
///
/// Underflow to zero and NaN provide no descent evidence. Negative infinity still satisfies the test.
pub(crate) fn is_descent(direction: &Array1<f64>, gradient: &Array1<f64>) -> bool {
    direction
        .iter()
        .chain(gradient.iter())
        .all(|v| v.is_finite())
        && direction.dot(gradient) < 0.0
}

/// Compute a Euclidean norm with scaled squares, preserving finite extreme magnitudes where possible.
pub(crate) fn stable_norm(vector: &Array1<f64>) -> f64 {
    let scale = vector.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        0.0
    } else {
        scale
            * vector
                .iter()
                .map(|v| (v / scale).powi(2))
                .sum::<f64>()
                .sqrt()
    }
}

/// Return the largest nonnegative feasible multiplier, including infinity for an unrestricted ray.
pub(crate) fn maximum_step(
    point: &Array1<f64>,
    direction: &Array1<f64>,
    bounds: &PointBounds,
) -> f64 {
    bounds
        .maximum_step(point.view(), direction.view())
        .expect("validated finite point and direction")
}

/// Clip an endpoint and snap reached finite faces within four rounding units.
///
/// The stored endpoint is the evaluated design. Snapping never moves opposite the proposed direction.
pub(crate) fn bounded_step_point(
    point: &Array1<f64>,
    step: f64,
    direction: &Array1<f64>,
    bounds: &PointBounds,
) -> Array1<f64> {
    let mut trial = point + &(direction * step);
    for i in 0..point.len() {
        trial[i] = trial[i].clamp(bounds.lower()[i], bounds.upper()[i]);
        if step > 0.0 {
            let lo = bounds.lower()[i];
            let hi = bounds.upper()[i];
            if direction[i] < 0.0
                && lo.is_finite()
                && trial[i] - lo <= 4.0 * f64::EPSILON * point[i].abs().max(lo.abs())
            {
                trial[i] = lo;
            }
            if direction[i] > 0.0
                && hi.is_finite()
                && hi - trial[i] <= 4.0 * f64::EPSILON * point[i].abs().max(hi.abs())
            {
                trial[i] = hi;
            }
        }
    }
    trial
}

/// Normalize a finite nonzero direction without overflowing its raw squared norm.
pub(crate) fn normalize_direction(direction: &mut Array1<f64>) {
    let scale = direction.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale != 0.0 {
        *direction /= scale;
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        *direction /= norm;
    }
}

/// Evaluate one finite vector response at one finite design. Responses keep a constant width.
pub trait VectorFunction {
    /// Return the response. Empty vectors are valid for general numerical differentiation.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;

    /// Evaluate response rows for a complete finite design matrix.
    /// The default invokes one callback per row. Counted adapters can preflight the complete batch.
    fn evaluate_batch(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let mut rows = Vec::with_capacity(points.nrows());
        let mut width = None;
        for point in points.rows() {
            let values = self.evaluate(point)?;
            if values.iter().any(|value| !value.is_finite())
                || width.is_some_and(|size| values.len() != size)
            {
                return Err(DesignOptError::Evaluation(
                    "vector responses must keep their finite output width".into(),
                ));
            }
            width = Some(values.len());
            rows.push(values);
        }
        Ok(Array2::from_shape_fn(
            (points.nrows(), width.unwrap_or(0)),
            |(i, j)| rows[i][j],
        ))
    }
}
impl<F> VectorFunction for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    /// Invoke the mutable vector callback with the supplied finite design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self(point)
    }
}

/// Approximate a vector Jacobian with bounded nominal three-point differences.
///
/// Inputs follow finite_difference_gradient. A known center response avoids its callback.
/// Return one response per row and one variable per column. Responses must remain finite and keep their width.
/// Preflight all stencils, sum differences, then divide by h. Fixed coordinates produce zero columns.
pub fn finite_difference_jacobian(
    function: &mut dyn VectorFunction,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<ArrayView1<'_, f64>>,
) -> Result<Array2<f64>> {
    let stencils = prepare_stencils(point, bounds, relative_step, typical_x)?;
    let center = match value_at_point {
        Some(v) => v.to_owned(),
        None => function.evaluate(point)?,
    };
    if center.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "vector center must be finite".into(),
        ));
    }
    let point = point.to_owned();
    let mut probes = Vec::new();
    for (j, stencil) in stencils.iter().enumerate() {
        for a in 0..3 {
            if stencil.step != 0.0 && stencil.first[a] != 0.0 && stencil.probes[a] != point[j] {
                probes.push(NumericalProbe {
                    coordinate: j,
                    sample: a,
                    cross: None,
                });
            }
        }
    }
    let mut matrix = Array2::<f64>::zeros((center.len(), point.len()));
    if !probes.is_empty() {
        let values =
            function.evaluate_batch(probe_matrix(&point, bounds, &stencils, &probes).view())?;
        if values.dim() != (probes.len(), center.len())
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "vector responses must keep their finite output width".into(),
            ));
        }
        for (row, probe) in probes.iter().enumerate() {
            for i in 0..center.len() {
                matrix[(i, probe.coordinate)] +=
                    stencils[probe.coordinate].first[probe.sample] * (values[(row, i)] - center[i]);
            }
        }
    }
    for (j, stencil) in stencils.iter().enumerate() {
        if stencil.step == 0.0 {
            continue;
        }
        for i in 0..center.len() {
            matrix[(i, j)] /= stencil.step;
            if !matrix[(i, j)].is_finite() {
                return Err(DesignOptError::Numerical(format!(
                    "finite-difference derivative of output {i} with respect to design variable {j} is not finite"
                )));
            }
        }
    }
    Ok(matrix)
}
