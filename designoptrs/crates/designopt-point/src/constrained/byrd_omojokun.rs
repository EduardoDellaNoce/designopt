//! Byrd-Omojokun steps in the coordinates of a Euclidean trust region.
//!
//! The least-squares dogleg lies in the Jacobian row space. The tangential
//! step lies in its null space. These spaces are orthogonal, so the two
//! squared lengths share the squared radius.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, SVD};
use ndarray::{Array1, Array2};

use crate::differentiation::stable_norm;
use crate::powell_hybrid::dogleg;

/// Reduce the linearized residual while reserving room for descent.
pub(crate) fn normal_step(
    residual: &Array1<f64>,
    jacobian: &Array2<f64>,
    radius: f64,
) -> Result<Array1<f64>> {
    if residual.iter().all(|&c| c == 0.) {
        return Ok(Array1::zeros(jacobian.ncols()));
    }
    dogleg(jacobian, residual, 0.8 * radius)
        .ok_or_else(|| DesignOptError::Numerical("The normal dogleg is unavailable.".into()))
}

/// Return an orthonormal basis for directions that preserve the linearized residual.
fn null_basis(jacobian: &Array2<f64>) -> Result<Array2<f64>> {
    let (m, n) = jacobian.dim();
    if m == 0 || n == 0 {
        return Ok(Array2::eye(n));
    }
    // Zero rows preserve the null space. Padding a wide matrix makes the
    // thin singular value decomposition return all n right singular vectors.
    let matrix = DMatrix::from_fn(
        m.max(n),
        n,
        |i, j| if i < m { jacobian[(i, j)] } else { 0. },
    );
    let svd = SVD::try_new(matrix, false, true, f64::EPSILON, 10000).ok_or_else(|| {
        DesignOptError::Numerical("The Jacobian decomposition did not converge.".into())
    })?;
    let cutoff = f64::EPSILON * m.max(n) as f64 * svd.singular_values.max();
    if !cutoff.is_finite() || svd.singular_values.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Jacobian rank is unavailable.".into(),
        ));
    }
    let rank = svd.singular_values.iter().filter(|&&s| s > cutoff).count();
    let vectors = svd.v_t.expect("requested right singular vectors");
    Ok(Array2::from_shape_fn((n, n - rank), |(i, j)| {
        vectors[(rank + j, i)]
    }))
}

/// Minimize the model from the normal step using projected conjugate gradients.
pub(crate) fn tangential_step(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    jacobian: &Array2<f64>,
    normal: &Array1<f64>,
    radius: f64,
) -> Result<Array1<f64>> {
    let basis = null_basis(jacobian)?;
    let reduced = basis.t().dot(hessian).dot(&basis);
    let mut residual = basis.t().dot(&(gradient + hessian.dot(normal)));
    let length = stable_norm(normal);
    let remaining = ((radius - length) * (radius + length)).max(0.).sqrt();
    let mut tangent = Array1::zeros(residual.len());
    let mut direction = -&residual;
    let mut squared = residual.dot(&residual);
    let threshold = f64::EPSILON * squared;
    for _ in 0..direction.len() {
        if !squared.is_finite() {
            return Err(DesignOptError::Numerical(
                "The projected residual is unavailable.".into(),
            ));
        }
        if squared <= threshold {
            break;
        }
        let product = reduced.dot(&direction);
        let curvature = direction.dot(&product);
        // Nonpositive curvature permits descent all the way to the sphere.
        let cross = tangent.dot(&direction);
        let gap = (remaining.powi(2) - tangent.dot(&tangent)).max(0.);
        let slope = direction.dot(&direction);
        let edge = ((cross.powi(2) + slope * gap).sqrt() - cross) / slope;
        if !edge.is_finite() || !curvature.is_finite() {
            return Err(DesignOptError::Numerical(
                "The tangential step is unavailable.".into(),
            ));
        }
        if curvature <= 0. || squared >= edge * curvature {
            tangent.scaled_add(edge, &direction);
            break;
        }
        let alpha = squared / curvature;
        tangent.scaled_add(alpha, &direction);
        residual.scaled_add(alpha, &product);
        let next = residual.dot(&residual);
        direction = -&residual + (next / squared) * direction;
        squared = next;
    }
    Ok(basis.dot(&tangent))
}

/// Reserve a fifth of the weighted feasibility gain for merit reduction.
pub(crate) fn merit_prediction(
    model_change: f64,
    violation_decrease: f64,
    mut penalty: f64,
) -> (f64, f64) {
    if violation_decrease > 0. && model_change > 0. {
        penalty = penalty.max(1.25 * model_change / violation_decrease);
    }
    (penalty, penalty * violation_decrease - model_change)
}
