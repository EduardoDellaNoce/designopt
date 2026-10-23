//! Approximate bounded derivatives and share stable projected-gradient numerical operations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1};

use crate::evaluation::{CountedObjective, CountedScalar, validate_point};
use crate::{EvaluationCounts, Gradient, Objective};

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

/// Approximate a bounded scalar gradient with central or one-sided three-point differences.
///
/// Supply a finite bounded vector and a positive finite relative step.
/// An optional finite `value_at_point` must equal the objective at the supplied design.
/// Return one derivative per coordinate; fixed coordinates contribute zero without probes.
/// Each free coordinate uses two bounded objective calls, reusing the center value.
/// Three distinct finite probes and normal finite squared steps are required.
/// Assume local smoothness and ordinary engineering magnitudes in double precision.
/// Smaller steps reduce truncation error but increase rounding error and callback noise.
pub fn finite_difference_gradient(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    relative_step: f64,
    value_at_point: Option<f64>,
) -> Result<Array1<f64>> {
    validate_derivative_input(point, bounds, relative_step, value_at_point)?;
    let point = point.to_owned();
    let mut calls = CountedObjective {
        objective,
        limit: None,
        counts: EvaluationCounts::default(),
    };
    let value = match value_at_point {
        Some(value) => value,
        None => calls.evaluate(&point)?.expect("unlimited objective"),
    };
    calculate_gradient(&mut calls, &point, value, bounds, relative_step, &mut None)?.ok_or_else(
        || {
            DesignOptError::Numerical(
                "unexpected budget exhaustion in an unlimited gradient".into(),
            )
        },
    )
}

/// Approximate a symmetric bounded scalar Hessian from tensor-product three-point stencils.
///
/// Inputs follow `finite_difference_gradient`; the output has shape `(dimension, dimension)`.
/// Fixed variables contribute zero rows and columns. All objective probes remain inside the box.
/// Reuse the optional center value and axial probes across mixed derivatives.
/// Quadratic interpolation determines diagonal weights. Products of first-derivative weights
/// determine mixed entries. Numerical work grows quadratically with free coordinates.
/// Require local smoothness, three representable probes per free coordinate, and finite arithmetic.
pub fn finite_difference_hessian(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    relative_step: f64,
    value_at_point: Option<f64>,
) -> Result<Array2<f64>> {
    validate_derivative_input(point, bounds, relative_step, value_at_point)?;
    let point = point.to_owned();
    let mut calls = CountedObjective {
        objective,
        limit: None,
        counts: EvaluationCounts::default(),
    };
    let value = match value_at_point {
        Some(value) => value,
        None => calls.evaluate(&point)?.expect("unlimited objective"),
    };
    calculate_hessian(&mut calls, &point, value, bounds, relative_step, &mut None)?.ok_or_else(
        || DesignOptError::Numerical("unexpected budget exhaustion in an unlimited Hessian".into()),
    )
}

/// Return stable box-stationarity evidence for finite matching design and gradient vectors.
///
/// Return the infinity norm of the exact-arithmetic mapping `x - clip(x - g)`.
/// Compute magnitudes from derivatives and available bound distances before coordinate subtraction.
/// This preserves small nonzero derivatives at large coordinates.
pub fn projected_gradient_norm(
    point: ArrayView1<'_, f64>,
    gradient: ArrayView1<'_, f64>,
    bounds: &DesignBox,
) -> Result<f64> {
    validate_point(point, bounds)?;
    if gradient.len() != point.len() || gradient.iter().any(|g| !g.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "gradient must have one finite entry per design coordinate".into(),
        ));
    }
    Ok(crate::evaluation::projected_gradient_norm(
        &point.to_owned(),
        &gradient.to_owned(),
        bounds,
    ))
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
        || !(0.0..1.0).contains(&curvature_tolerance)
    {
        return Err(DesignOptError::InvalidInput(
            "BFGS update requires matching finite dimensions and curvature_tolerance in [0, 1)"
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

/// Update a finite symmetric Hessian with guarded Broyden-Fletcher-Goldfarb-Shanno (BFGS) curvature.
///
/// Supply a nonempty square matrix and matching finite displacement `step` and `gradient_change`.
/// Require symmetry within relative `1e-8` and absolute `1e-12`, and `curvature_tolerance` in `[0, 1)`.
/// A usual tolerance is `1e-12`. Invalid input returns `InvalidInput` without modifying caller data.
/// Return an owned matrix and an application flag. Rejected curvature or arithmetic returns an unchanged copy and false.
/// Both `s^T*y > tolerance*norm(s)*norm(y)` and `s^T*B*s > tolerance*norm(s)*norm(B*s)` must pass.
/// The update is `B - (B*s)*(B*s)^T/(s^T*B*s) + y*y^T/(s^T*y)`.
/// Normalize each rank-one vector by its denominator's square root before multiplying components.
/// This avoids forming unnecessarily large or small raw outer products.
/// Unrepresentable inner products, scale products, normalized components, or rank-one terms reject the update conservatively.
/// The direct secant relation is `B_new*s = y` in exact arithmetic.
/// If the input is positive definite, positive curvature preserves that property in exact arithmetic.
pub fn bfgs_hessian_update(
    hessian: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    gradient_change: ArrayView1<'_, f64>,
    curvature_tolerance: f64,
) -> Result<(Array2<f64>, bool)> {
    let n = step.len();
    if n == 0
        || gradient_change.len() != n
        || hessian.dim() != (n, n)
        || hessian
            .iter()
            .chain(step.iter())
            .chain(gradient_change.iter())
            .any(|x| !x.is_finite())
        || !curvature_tolerance.is_finite()
        || !(0.0..1.0).contains(&curvature_tolerance)
    {
        return Err(DesignOptError::InvalidInput(
            "direct BFGS update requires matching finite nonempty dimensions and curvature_tolerance in [0, 1)"
                .into(),
        ));
    }
    for i in 0..n {
        for j in i + 1..n {
            if (hessian[(i, j)] - hessian[(j, i)]).abs()
                > 1e-12 + 1e-8 * hessian[(i, j)].abs().max(hessian[(j, i)].abs())
            {
                return Err(DesignOptError::InvalidInput(
                    "BFGS Hessian matrix must be symmetric".into(),
                ));
            }
        }
    }
    let step_vector = step.to_owned();
    let change_vector = gradient_change.to_owned();
    let hessian_step = hessian.dot(&step_vector);
    let gradient_curvature = step_vector.dot(&change_vector);
    let hessian_curvature = step_vector.dot(&hessian_step);
    let step_norm = stable_norm(&step_vector);
    let gradient_scale = step_norm * stable_norm(&change_vector);
    let hessian_scale = step_norm * stable_norm(&hessian_step);
    if !gradient_curvature.is_finite()
        || !hessian_curvature.is_finite()
        || !gradient_scale.is_finite()
        || !hessian_scale.is_finite()
        || gradient_scale == 0.0
        || hessian_scale == 0.0
        || gradient_curvature <= curvature_tolerance * gradient_scale
        || hessian_curvature <= curvature_tolerance * hessian_scale
    {
        return Ok((hessian.clone(), false));
    }
    let removal_vector = hessian_step.mapv(|value| value / hessian_curvature.sqrt());
    let addition_vector = change_vector.mapv(|value| value / gradient_curvature.sqrt());
    for (original, scaled) in hessian_step
        .iter()
        .zip(&removal_vector)
        .chain(change_vector.iter().zip(&addition_vector))
    {
        if !scaled.is_finite() || (*original != 0.0 && *scaled == 0.0) {
            return Ok((hessian.clone(), false));
        }
    }
    let mut updated = hessian.clone();
    for i in 0..n {
        for j in 0..n {
            let removal = removal_vector[i] * removal_vector[j];
            let addition = addition_vector[i] * addition_vector[j];
            if !removal.is_finite()
                || !addition.is_finite()
                || (removal_vector[i] != 0.0 && removal_vector[j] != 0.0 && removal == 0.0)
                || (addition_vector[i] != 0.0 && addition_vector[j] != 0.0 && addition == 0.0)
            {
                return Ok((hessian.clone(), false));
            }
            updated[(i, j)] = hessian[(i, j)] - removal + addition;
        }
    }
    if updated.iter().any(|value| !value.is_finite()) {
        return Ok((hessian.clone(), false));
    }
    for i in 0..n {
        for j in i + 1..n {
            let a = updated[(i, j)];
            let b = updated[(j, i)];
            let symmetric = if a == b { a } else { 0.5 * a + 0.5 * b };
            updated[(i, j)] = symmetric;
            updated[(j, i)] = symmetric;
        }
    }
    Ok((updated, true))
}

/// Classify a finite displacement with a reference-scaled floating-point threshold.
///
/// Supply finite step and reference vectors. Their lengths are independent; either can be empty.
/// Return `(negligible, step_norm, tolerance)`, where both numerical outputs are finite and nonnegative.
/// The decision is `norm(step) <= sqrt(f64::EPSILON) * max(1, norm(reference))`, using Euclidean norms.
/// Empty vectors have norm zero. Nonfinite inputs return `InvalidInput`.
/// Scaled squares preserve tiny nonzero steps and avoid raw-square overflow.
/// Scale the reference before its norm so an overflowing reference norm can still give a finite tolerance.
/// An unrepresentable returned norm or tolerance returns `Numerical` rather than a false classification.
/// A negligible step indicates numerical stagnation only. It does not certify feasibility or stationarity.
pub fn is_negligible_step(
    step: ArrayView1<'_, f64>,
    reference: ArrayView1<'_, f64>,
) -> Result<(bool, f64, f64)> {
    if step
        .iter()
        .chain(reference.iter())
        .any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "step classification requires finite step and reference vectors".into(),
        ));
    }
    let norm = stable_norm(&step.to_owned());
    let relative_tolerance = f64::EPSILON.sqrt();
    let tolerance =
        stable_norm(&reference.mapv(|value| value * relative_tolerance)).max(relative_tolerance);
    if !norm.is_finite() || !tolerance.is_finite() {
        return Err(DesignOptError::Numerical(
            "step norm or reference-scaled tolerance exceeds the finite supported range".into(),
        ));
    }
    Ok((norm <= tolerance, norm, tolerance))
}

/// Validate derivative domains and a supplied center scalar before objective work.
fn validate_derivative_input(
    point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    relative_step: f64,
    center: Option<f64>,
) -> Result<()> {
    validate_point(point, bounds)?;
    if !relative_step.is_finite()
        || relative_step <= 0.0
        || center.is_some_and(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "relative_step must be finite and positive; a supplied center scalar must be finite"
                .into(),
        ));
    }
    Ok(())
}

/// Calculate and count an analytic or bounded numerical Hessian. None denotes a budget stop.
pub(crate) fn calculate_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &DesignBox,
    relative_step: f64,
    analytic: &mut Option<&mut dyn Hessian>,
) -> Result<Option<Array2<f64>>> {
    objective.counts.hessian += 1;
    let n = point.len();
    if let Some(callback) = analytic.as_mut() {
        let mut scalar = CountedScalar::new(objective, point.len());
        let computed = callback.evaluate_with_objective(&mut scalar, point.view());
        if scalar.exhausted() {
            return Ok(None);
        }
        let mut matrix = computed?;
        if matrix.dim() != (n, n) || matrix.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "Hessian must be a finite square matrix matching the design dimension".into(),
            ));
        }
        for i in 0..n {
            for j in i + 1..n {
                let a = matrix[(i, j)];
                let b = matrix[(j, i)];
                if (a - b).abs() > 1e-12 + 1e-8 * a.abs().max(b.abs()) {
                    return Err(DesignOptError::Evaluation("Hessian must be symmetric within relative 1e-8 and absolute 1e-12 tolerance".into()));
                }
                let symmetric = 0.5 * a + 0.5 * b;
                matrix[(i, j)] = symmetric;
                matrix[(j, i)] = symmetric;
            }
        }
        return Ok(Some(matrix));
    }
    let mut matrix = Array2::<f64>::zeros((n, n));
    let mut stencils = Vec::with_capacity(n);
    let mut axial_values = Vec::with_capacity(n);
    for i in 0..n {
        if bounds.lower()[i] == bounds.upper()[i] {
            stencils.push(None);
            axial_values.push([value; 3]);
            continue;
        }
        let (probes, weights) = derivative_stencil(
            point[i],
            bounds.lower()[i],
            bounds.upper()[i],
            relative_step,
            i,
        )?;
        let mut values = [value; 3];
        for j in 0..3 {
            if probes[j] != point[i] {
                let mut trial = point.clone();
                trial[i] = probes[j];
                let Some(scalar) = objective.evaluate(&trial)? else {
                    return Ok(None);
                };
                values[j] = scalar;
            }
            let k = (j + 1) % 3;
            let l = (j + 2) % 3;
            let second_weight = 2.0 / (probes[j] - probes[k]) / (probes[j] - probes[l]);
            matrix[(i, i)] += second_weight * (values[j] - value);
        }
        stencils.push(Some((probes, weights)));
        axial_values.push(values);
    }
    for i in 0..n {
        let Some((probes, weights)) = stencils[i] else {
            continue;
        };
        for j in i + 1..n {
            let Some((other_probes, other_weights)) = stencils[j] else {
                continue;
            };
            for a in 0..3 {
                for b in 0..3 {
                    let weight = weights[a] * other_weights[b];
                    if weight == 0.0 {
                        continue;
                    }
                    let scalar = if probes[a] == point[i] {
                        axial_values[j][b]
                    } else if other_probes[b] == point[j] {
                        axial_values[i][a]
                    } else {
                        let mut trial = point.clone();
                        trial[i] = probes[a];
                        trial[j] = other_probes[b];
                        let Some(scalar) = objective.evaluate(&trial)? else {
                            return Ok(None);
                        };
                        scalar
                    };
                    matrix[(i, j)] += weight * (scalar - value);
                }
            }
            matrix[(j, i)] = matrix[(i, j)];
        }
    }
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::Numerical(
            "finite-difference Hessian contains a nonfinite entry".into(),
        ));
    }
    Ok(Some(matrix))
}

/// Calculate a finite analytic or bounded numerical gradient; None indicates budget exhaustion.
pub(crate) fn calculate_gradient(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &DesignBox,
    relative_step: f64,
    analytic: &mut Option<&mut dyn Gradient>,
) -> Result<Option<Array1<f64>>> {
    objective.counts.gradient += 1;
    if let Some(callback) = analytic.as_mut() {
        let mut scalar = CountedScalar::new(objective, point.len());
        let computed = callback.evaluate_with_objective(&mut scalar, point.view());
        if scalar.exhausted() {
            return Ok(None);
        }
        let result = computed?;
        if result.len() != point.len() || result.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "gradient must return one finite derivative per variable".into(),
            ));
        }
        return Ok(Some(result));
    }
    let mut result = Array1::zeros(point.len());
    for i in 0..point.len() {
        if bounds.lower()[i] == bounds.upper()[i] {
            continue;
        }
        let (probes, weights) = derivative_stencil(
            point[i],
            bounds.lower()[i],
            bounds.upper()[i],
            relative_step,
            i,
        )?;
        let mut derivative = 0.0_f64;
        for j in 0..3 {
            if probes[j] == point[i] {
                continue;
            }
            let mut trial = point.clone();
            trial[i] = probes[j];
            let Some(trial_value) = objective.evaluate(&trial)? else {
                return Ok(None);
            };
            // Subtract the known center value to reduce cancellation of constant offsets.
            derivative += weights[j] * (trial_value - value);
        }
        if !derivative.is_finite() {
            return Err(DesignOptError::Numerical(format!(
                "finite-difference gradient entry {i} is not finite"
            )));
        }
        result[i] = derivative;
    }
    Ok(Some(result))
}

/// Fit derivative weights through three bounded, representable coordinates for one variable.
///
/// Return absolute probes and first-derivative weights. Fixed variables are handled by the caller.
/// Use central probes inside the interval and one-sided probes near an endpoint.
pub(crate) fn derivative_stencil(
    x: f64,
    lower: f64,
    upper: f64,
    relative_step: f64,
    index: usize,
) -> Result<([f64; 3], [f64; 3])> {
    let mut h = relative_step * x.abs().max(1.0);
    let left = lower - x;
    let right = upper - x;
    let offsets = if left <= -h && right >= h {
        [-1.0, 0.0, 1.0]
    } else if right >= -left {
        h = h.min(right / 2.0);
        [0.0, 1.0, 2.0]
    } else {
        h = h.min(-left / 2.0);
        [-2.0, -1.0, 0.0]
    };
    let probes = offsets.map(|offset| x + offset * h);
    if !h.is_finite()
        || !(h * h).is_normal()
        || probes
            .iter()
            .any(|&p| !p.is_finite() || p < lower || p > upper)
        || probes[0] == probes[1]
        || probes[1] == probes[2]
        || probes[0] == probes[2]
    {
        return Err(DesignOptError::Numerical(format!(
            "gradient_step={relative_step} cannot place three valid probes for variable {index}; use an analytic gradient or a representable box/step"
        )));
    }
    // Lagrange polynomial derivatives use the actual rounded probe positions.
    let t = probes.map(|p| (p - x) / h);
    let mut weights = [0.0; 3];
    for j in 0..3 {
        let k = (j + 1) % 3;
        let l = (j + 2) % 3;
        weights[j] = -(t[k] + t[l]) / ((t[j] - t[k]) * (t[j] - t[l])) / h;
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(DesignOptError::Numerical(format!(
            "finite-difference weights are not finite for variable {index}"
        )));
    }
    Ok((probes, weights))
}

/// Remove outward direction entries at active bounds, including relative rounding-scale proximity.
pub(crate) fn project_direction(
    direction: &mut Array1<f64>,
    point: &Array1<f64>,
    bounds: &DesignBox,
) {
    for i in 0..point.len() {
        let lower_allowance = 8.0 * f64::EPSILON * point[i].abs().max(bounds.lower()[i].abs());
        let upper_allowance = 8.0 * f64::EPSILON * point[i].abs().max(bounds.upper()[i].abs());
        if (point[i] <= bounds.lower()[i] + lower_allowance && direction[i] < 0.0)
            || (point[i] >= bounds.upper()[i] - upper_allowance && direction[i] > 0.0)
        {
            direction[i] = 0.0;
        }
    }
}

/// Test finite strict descent after positive rescaling avoids raw dot-product overflow.
pub(crate) fn is_descent(direction: &Array1<f64>, gradient: &Array1<f64>) -> bool {
    if direction.iter().any(|x| !x.is_finite()) {
        return false;
    }
    let ds = direction.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    let gs = gradient.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    ds > 0.0
        && gs > 0.0
        && direction
            .iter()
            .zip(gradient)
            .map(|(d, g)| (d / ds) * (g / gs))
            .sum::<f64>()
            < 0.0
}

/// Calculate a Euclidean norm with scaled squares to avoid avoidable overflow or underflow.
pub(crate) fn stable_norm(vector: &Array1<f64>) -> f64 {
    let scale = vector.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    if scale == 0.0 {
        0.0
    } else {
        scale
            * vector
                .iter()
                .map(|x| (x / scale).powi(2))
                .sum::<f64>()
                .sqrt()
    }
}

/// Return a finite nonnegative ray multiplier, capped by finite floating-point representability.
pub(crate) fn maximum_step(
    point: &Array1<f64>,
    direction: &Array1<f64>,
    bounds: &DesignBox,
) -> f64 {
    let mut maximum = f64::MAX;
    for i in 0..point.len() {
        if direction[i] == 0.0 {
            continue;
        }
        let bound = if direction[i] > 0.0 {
            bounds.upper()[i]
        } else {
            bounds.lower()[i]
        };
        let distance = if direction[i] > 0.0 {
            bound - point[i]
        } else {
            point[i] - bound
        };
        let mut limit = distance / direction[i].abs();
        if !distance.is_finite() {
            let scale = bound.abs().max(point[i].abs()).max(direction[i].abs());
            limit = ((bound / scale - point[i] / scale) / (direction[i] / scale)).abs();
        }
        maximum = maximum.min(limit);
    }
    maximum.max(0.0)
}

/// Normalize a finite nonzero vector through scaled squares without overflowing its raw norm.
pub(crate) fn normalize_direction(direction: &mut Array1<f64>) {
    let scale = direction.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    if scale == 0.0 {
        return;
    }
    *direction /= scale;
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    *direction /= norm;
}

/// Evaluate one finite vector response at one finite design vector.
///
/// Keep the response dimension constant across numerical probes. Empty response vectors are valid.
/// Mutable implementations can hold counters, caches, or external numerical models.
pub trait VectorFunction {
    /// Return finite response components for the supplied design, with a stable output dimension.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;
}

impl<F> VectorFunction for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    /// Invoke the mutable vector-response closure at the supplied finite design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self(point)
    }
}

/// Approximate a bounded vector-response Jacobian with three-point coordinate differences.
///
/// Supply a finite bounded design, positive finite relative step, and mutable vector callback.
/// An optional finite `value_at_point` must equal the callback response at that design.
/// Return derivatives with response components in rows and design coordinates in columns.
/// Output width must remain constant, including an empty response with a zero-row Jacobian.
/// Fixed coordinates contribute zero columns. Every numerical probe remains inside the box.
/// Reuse a known center response and evaluate twice per free coordinate.
/// Require local smoothness, three representable probes per free coordinate, and normal squared steps.
/// Callback failures and invalid outputs return errors. Smaller steps can amplify noise and rounding.
pub fn finite_difference_jacobian(
    function: &mut dyn VectorFunction,
    point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    relative_step: f64,
    value_at_point: Option<ArrayView1<'_, f64>>,
) -> Result<Array2<f64>> {
    validate_derivative_input(point, bounds, relative_step, None)?;
    let center = match value_at_point {
        Some(values) => values.to_owned(),
        None => function.evaluate(point)?,
    };
    if center.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "vector response must contain finite values".into(),
        ));
    }
    let point = point.to_owned();
    let mut matrix = Array2::<f64>::zeros((center.len(), point.len()));
    for coordinate in 0..point.len() {
        if bounds.lower()[coordinate] == bounds.upper()[coordinate] {
            continue;
        }
        let (probes, weights) = derivative_stencil(
            point[coordinate],
            bounds.lower()[coordinate],
            bounds.upper()[coordinate],
            relative_step,
            coordinate,
        )?;
        for probe in 0..3 {
            if probes[probe] == point[coordinate] {
                continue;
            }
            let mut trial = point.clone();
            trial[coordinate] = probes[probe];
            let values = function.evaluate(trial.view())?;
            if values.len() != center.len() || values.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "vector response must keep its finite output dimension across probes".into(),
                ));
            }
            for response in 0..center.len() {
                matrix[(response, coordinate)] +=
                    weights[probe] * (values[response] - center[response]);
            }
        }
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "finite-difference Jacobian contains a nonfinite entry".into(),
        ));
    }
    Ok(matrix)
}
