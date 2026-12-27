//! Caller-coordinate evidence shared by the homogeneous and splitting methods.
//!
//! With nonnegative inequality weights and unrestricted equality weights,
//! the Lagrangian bounds the objective from below at every feasible point.
//! Write a displacement from the candidate as d. The Lagrangian changes by
//! `rᵀd + dᵀQd`, where r is its gradient. Dropping the nonnegative quadratic
//! gives a lower bound from the box alone. A positive definite Hessian also
//! gives an unrestricted minimum. The larger bound yields the tighter gap.
//! The gap uses the full gradient. Large curvature terms can cancel along a flat descent direction.
//! Scaling each coordinate to unit diagonal curvature keeps the eigenvalue check independent of its units.
//! If the box bound is infinite, equality rows can supply missing curvature.
//! Every feasible displacement has `E d = e - E x`, so adding `EᵀE` to the Hessian costs
//! half the squared norm of the equality residual. Normalizing each equality and its
//! residual before this addition removes the effect of row units.
//!
//! A Farkas certificate combines the original rows to contradict the bounds.
//! An improving ray also needs zero curvature, checked with exact dot signs.
//! A verified direction proves dual infeasibility. Unboundedness additionally
//! needs a feasible origin, checked with the simplex rounding allowances.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    InfeasibilityCertificate, LinearProgram, OptimizationStatus, ProgramBounds, ProgramIteration,
    ProgramResult, QuadraticProgram, exact_null_direction, kkt_evidence, max_abs, objective_value,
    relative_positive_difference, short_multipliers, simplex_verified_ray, vector,
    verified_contradiction,
};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::Array1;

/// Feasibility and the convex lower bound checked at the returned design.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct QuadraticOptimalityCertificate {
    /// The candidate passed the normalized primal test.
    pub primal_feasible: bool,
    /// Lower bound on the Lagrangian change over the box, when calculated.
    pub minimum_change_bound: Option<f64>,
    /// Candidate objective minus the lower bound in caller units, when finite.
    pub duality_gap: Option<f64>,
    /// Lower bound including the objective constant, when finite.
    pub dual_lower_bound: Option<f64>,
    /// Both the primal check and the finite relative gap check passed.
    pub certified: bool,
}

/// Normalize each affine row before applying the absolute part of the tolerance.
pub(super) fn feasible(program: &QuadraticProgram, point: &Array1<f64>, tolerance: f64) -> bool {
    let c = &program.constraints;
    for (j, &x) in point.iter().enumerate() {
        let lo = program.bounds.lower[j];
        let hi = program.bounds.upper[j];
        if !x.is_finite()
            || (lo.is_finite() && relative_positive_difference(lo, x) > tolerance)
            || (hi.is_finite() && relative_positive_difference(x, hi) > tolerance)
        {
            return false;
        }
    }
    for (matrix, rhs, equality) in [
        (&c.inequality_matrix, &c.inequality_rhs, false),
        (&c.equality_matrix, &c.equality_rhs, true),
    ] {
        for (row, &b) in matrix.rows().into_iter().zip(rhs) {
            let scale = max_abs(row.iter().copied()).max(b.abs());
            if scale == 0.0 {
                continue;
            }
            let mut size = 1.0 + (b / scale).abs();
            let mut value = 0.0;
            for (&a, &x) in row.iter().zip(point) {
                let term = (a / scale) * x;
                value += term;
                size += term.abs();
            }
            let residual = value - b / scale;
            let excess = if equality { residual.abs() } else { residual };
            if !size.is_finite() || !excess.is_finite() || excess > tolerance * size {
                return false;
            }
        }
    }
    true
}

/// Minimum linear change over a box. An unbounded descent term gives negative infinity.
fn box_support(residual: &DVector<f64>, point: &Array1<f64>, bounds: &ProgramBounds) -> f64 {
    let mut bound = 0.0;
    for (j, &r) in residual.iter().enumerate() {
        if r == 0.0 {
            continue;
        }
        let endpoint = if r > 0.0 {
            bounds.lower[j]
        } else {
            bounds.upper[j]
        };
        if !endpoint.is_finite() {
            return f64::NEG_INFINITY;
        }
        bound += r * (endpoint - point[j]);
    }
    bound
}

/// Check the gap using the unscaled symmetric objective matrix and caller multipliers.
pub(super) fn certificate(
    program: &QuadraticProgram,
    q: &DMatrix<f64>,
    result: &ProgramResult,
    tolerance: f64,
) -> QuadraticOptimalityCertificate {
    let x = &result.point;
    let mut proof = QuadraticOptimalityCertificate {
        primal_feasible: feasible(program, x, tolerance),
        ..Default::default()
    };
    if !proof.primal_feasible {
        return proof;
    }
    let c = &program.constraints;
    let mut hessian = q * 2.0;
    let point = vector(x);
    let mut residual = &hessian * &point + vector(&program.linear);
    let mut gap = 0.0;
    // The dual function requires nonnegative weights on all inequality rows.
    for (matrix, rhs, weights, positive) in [
        (
            &c.inequality_matrix,
            &c.inequality_rhs,
            &result.inequality_multipliers,
            true,
        ),
        (
            &c.equality_matrix,
            &c.equality_rhs,
            &result.equality_multipliers,
            false,
        ),
    ] {
        for ((row, &b), &weight) in matrix.rows().into_iter().zip(rhs).zip(weights) {
            if !weight.is_finite() {
                return proof;
            }
            let weight = if positive { weight.max(0.0) } else { weight };
            gap -= weight * (row.dot(x) - b);
            for (j, &a) in row.iter().enumerate() {
                residual[j] += weight * a;
            }
        }
    }
    for j in 0..x.len() {
        for (bound, weight, sign) in [
            (
                program.bounds.lower[j],
                result.lower_bound_multipliers[j],
                -1.0,
            ),
            (
                program.bounds.upper[j],
                result.upper_bound_multipliers[j],
                1.0,
            ),
        ] {
            if !weight.is_finite() {
                return proof;
            }
            if bound.is_finite() {
                let weight = weight.max(0.0);
                residual[j] += sign * weight;
                gap -= weight * sign * (x[j] - bound);
            }
        }
        if !residual[j].is_finite() {
            return proof;
        }
    }
    let mut bound = box_support(&residual, x, &program.bounds);
    if bound.is_nan() {
        return proof;
    }
    // A point just outside the box can pass the primal tolerance.
    bound = bound.min(0.0);
    if bound < 0.0 && q.iter().any(|&v| v != 0.0) {
        let mut penalty = 0.0;
        if bound == f64::NEG_INFINITY {
            for (row, &b) in c.equality_matrix.rows().into_iter().zip(&c.equality_rhs) {
                let scale = max_abs(row.iter().copied()).max(b.abs());
                if scale == 0.0 {
                    continue;
                }
                let normal = DVector::from_iterator(x.len(), row.iter().map(|a| a / scale));
                hessian += &normal * normal.transpose();
                penalty += 0.5 * (normal.dot(&point) - b / scale).powi(2);
            }
        }
        if !hessian.iter().all(|v| v.is_finite()) {
            return proof;
        }
        let scale = hessian
            .diagonal()
            .map(|d| if d > 0.0 { d.sqrt() } else { 1.0 });
        for j in 0..x.len() {
            for i in 0..x.len() {
                hessian[(i, j)] = hessian[(i, j)] / scale[i] / scale[j];
            }
        }
        let Some(decomposition) = SymmetricEigen::try_new(hessian, f64::EPSILON, 100 * x.len())
        else {
            return proof;
        };
        let eigenvalues = decomposition.eigenvalues;
        // A rounded positive eigenvalue in the null space cannot bound a linear descent.
        if eigenvalues.min() > 128.0 * x.len() as f64 * f64::EPSILON {
            let components =
                decomposition.eigenvectors.transpose() * residual.component_div(&scale);
            let mut unrestricted = -penalty;
            for (&r, &curvature) in components.iter().zip(eigenvalues.iter()) {
                unrestricted -= 0.5 * (r / curvature.sqrt()).powi(2);
            }
            bound = bound.max(unrestricted);
        }
    }
    gap -= bound;
    proof.minimum_change_bound = Some(bound);
    let Some(value) = objective_value(x, &program.linear, 0.0, Some(q)) else {
        return proof;
    };
    let Some(objective) = objective_value(x, &program.linear, program.constant, Some(q)) else {
        return proof;
    };
    let lower = objective - gap;
    if gap.is_finite() && lower.is_finite() {
        proof.dual_lower_bound = Some(lower);
        proof.duality_gap = Some(gap);
        proof.certified = gap.abs() <= tolerance * value.abs().max(1.0);
    }
    proof
}

/// Copy the affine model only when a ray or separating multiplier needs checking.
fn affine_model(program: &QuadraticProgram) -> LinearProgram {
    LinearProgram {
        linear: program.linear.clone(),
        constant: 0.0,
        bounds: program.bounds.clone(),
        constraints: program.constraints.clone(),
        integer_variables: Vec::new(),
    }
}

/// Check the supplied multipliers and then a short-grid candidate on the original rows.
pub(super) fn primal_infeasibility(
    program: &QuadraticProgram,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
) -> Option<InfeasibilityCertificate> {
    if inequality.iter().chain(equality).any(|x| !x.is_finite()) {
        return None;
    }
    let model = affine_model(program);
    let mut positive = inequality.mapv(|v| v.max(0.0));
    let mut signed = equality.clone();
    for shorten in [false, true] {
        if shorten {
            short_multipliers([&mut positive, &mut signed]);
        }
        if let Some(contradiction) = verified_contradiction(&positive, &signed, &model)
            .0
            .filter(|v| v.is_finite())
        {
            return Some(InfeasibilityCertificate {
                inequality_multipliers: positive,
                equality_multipliers: signed,
                contradiction,
            });
        }
    }
    None
}

/// Verify the ray in the recession cone with an exact zero-curvature test.
pub(super) fn dual_infeasibility(
    program: &QuadraticProgram,
    q: &DMatrix<f64>,
    direction: &Array1<f64>,
) -> Option<Array1<f64>> {
    if direction.iter().any(|v| !v.is_finite()) || direction.iter().all(|v| *v == 0.0) {
        return None;
    }
    let mut cone = affine_model(program);
    cone.constraints.inequality_rhs.fill(0.0);
    cone.constraints.equality_rhs.fill(0.0);
    for bound in cone.bounds.lower.iter_mut().chain(&mut cone.bounds.upper) {
        if bound.is_finite() {
            *bound = 0.0;
        }
    }
    let zero = Array1::zeros(direction.len());
    let mut ray = direction.clone();
    for shorten in [false, true] {
        if shorten {
            short_multipliers([&mut ray, &mut Array1::zeros(0)]);
        }
        if simplex_verified_ray(&zero, &ray, &cone) && exact_null_direction(q, &vector(&ray)) {
            return Some(ray);
        }
    }
    None
}

/// Check a candidate origin after verifying the direction separately.
pub(super) fn verified_origin(
    program: &QuadraticProgram,
    point: &Array1<f64>,
    ray: &Array1<f64>,
) -> bool {
    simplex_verified_ray(point, ray, &affine_model(program))
}

/// Report tight rows in caller units. This rule does not decide feasibility.
pub(super) enum Tightness {
    Absolute,
    Relative,
}

/// Recheck feasibility and fill the final diagnostics on the same returned candidate.
pub(super) fn finish(
    program: &QuadraticProgram,
    q: &DMatrix<f64>,
    result: &mut ProgramResult,
    tolerance: f64,
    tightness: Tightness,
) {
    result.objective_value =
        objective_value(&result.point, &program.linear, program.constant, Some(q));
    result.feasible = Some(
        result.infeasibility_certificate.is_none() && feasible(program, &result.point, tolerance),
    );
    let x = &result.point;
    let tight = |value: f64, rhs: f64, magnitude: f64| {
        let allowance = match tightness {
            Tightness::Absolute => tolerance,
            Tightness::Relative => tolerance * (1.0 + rhs.abs() + magnitude),
        };
        rhs.is_finite() && allowance.is_finite() && (value - rhs).abs() <= allowance
    };
    let rows = &program.constraints;
    let m = rows.inequality_rhs.len();
    for (i, row) in rows.inequality_matrix.outer_iter().enumerate() {
        let magnitude = row.iter().zip(x).map(|(a, b)| (a * b).abs()).sum();
        result.active_inequalities[i] = tight(row.dot(x), rows.inequality_rhs[i], magnitude);
    }
    for (j, &value) in x.iter().enumerate() {
        result.active_inequalities[m + j] = tight(value, program.bounds.upper[j], value.abs());
        result.active_inequalities[m + x.len() + j] =
            tight(value, program.bounds.lower[j], value.abs());
    }
    result.evidence = kkt_evidence(
        &result.point,
        &program.linear,
        program.constant,
        Some(q),
        &program.constraints,
        &program.bounds,
        result,
    );
    let certificate = result.optimality_certificate.as_ref();
    result.evidence.duality_gap = certificate.and_then(|proof| proof.duality_gap);
    result.evidence.dual_lower_bound = certificate.and_then(|proof| proof.dual_lower_bound);
    result.success = result.status == OptimizationStatus::Converged
        || (result.status == OptimizationStatus::Optimal
            && certificate.is_some_and(|proof| proof.certified)
            && result.feasible == Some(true)
            && result.objective_value.is_some());
}

/// Retain the first, stride and latest records within the limit. Every iteration reaches the callback.
pub(super) fn record(
    result: &mut ProgramResult,
    iteration: ProgramIteration,
    retain: bool,
    stride: usize,
    limit: Option<usize>,
    progress: &mut dyn FnMut(&ProgramIteration) -> bool,
) -> bool {
    if !retain || limit == Some(0) {
        return progress(&iteration);
    }
    let history = &mut result.history;
    if history
        .last()
        .is_some_and(|last| last.iteration != 1 && !last.iteration.is_multiple_of(stride))
    {
        history.pop();
    }
    history.push(iteration);
    if let Some(limit) = limit {
        history.drain(..history.len().saturating_sub(limit));
    }
    progress(
        history
            .last()
            .expect("a positive limit retains the newest iteration"),
    )
}

#[cfg(test)]
#[path = "../../tests/unit/quadratic_evidence.rs"]
mod tests;
