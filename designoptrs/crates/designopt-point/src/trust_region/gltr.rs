//! Generalized Lanczos trust-region (GLTR) steps on the free coordinates.
//!
//! If q is the newest Lanczos vector, symmetry makes H q orthogonal to all
//! but the last two basis vectors. This gives a three-term recurrence and
//! a tridiagonal reduced Hessian. The change of variables p = Q y preserves
//! lengths because the columns of Q are orthonormal. The reduced model thus
//! uses the same radius (Gould, Lucidi, Roma and Toint, 1999, section 5).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use ndarray::{Array1, Array2};

use super::more_sorensen::more_sorensen_step;
use super::{GltrStopReason, KrylovOutcome, StepProducts, project_free};

/// Keep both candidates and their products for the bounded Cauchy comparison.
pub(super) struct LanczosSolution {
    pub step: Array1<f64>,
    pub products: StepProducts,
    pub cauchy_direction: Array1<f64>,
    pub cauchy_length: f64,
    pub iterations: usize,
    pub stop_reason: GltrStopReason,
    pub subspace_converged: bool,
}

/// Normalize in place and return the original length. A zero vector signals breakdown.
fn normalize(vector: &mut Array1<f64>) -> f64 {
    let scale = vector.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    // Dividing by a rounded subnormal length can produce a vector longer than one.
    *vector /= scale;
    let length = vector.dot(vector).sqrt();
    *vector /= length;
    scale * length
}

/// Expand the Krylov subspace until convergence, breakdown or full dimension.
pub(super) fn gltr_step(
    projected_negative: &Array1<f64>,
    apply: &mut impl FnMut(&Array1<f64>) -> Result<Option<Array1<f64>>>,
    free: &[bool],
    radius: f64,
    tolerance: f64,
) -> Result<KrylovOutcome<LanczosSolution>> {
    let dimension = free.iter().filter(|&&active| active).count();
    let mut direction = projected_negative.clone();
    let norm = normalize(&mut direction);
    if !norm.is_finite() || norm == 0.0 {
        return Ok(KrylovOutcome::Numerical);
    }
    let mut basis: Vec<Array1<f64>> = Vec::new();
    let mut products = Vec::new();
    let mut diagonal = Vec::new();
    let mut off_diagonal: Vec<f64> = Vec::new();
    loop {
        let Some(mut image) = apply(&direction)? else {
            return Ok(KrylovOutcome::Budget);
        };
        project_free(&mut image, free);
        let alpha = direction.dot(&image);
        diagonal.push(alpha);
        let size = diagonal.len();
        let mut remainder = &image - &(&direction * alpha);
        if size > 1 {
            remainder.scaled_add(-off_diagonal[size - 2], &basis[size - 2]);
        }
        basis.push(direction);
        // Remove components that reappear through rounding before normalization.
        for vector in &basis {
            let coefficient = vector.dot(&remainder);
            remainder.scaled_add(-coefficient, vector);
        }
        if !remainder.iter().all(|v| v.is_finite()) {
            return Ok(KrylovOutcome::Numerical);
        }
        let beta = normalize(&mut remainder);
        if !beta.is_finite() {
            return Ok(KrylovOutcome::Numerical);
        }
        direction = remainder;
        products.push(image);

        let mut model = Array2::zeros((size, size));
        for i in 0..size {
            model[(i, i)] = diagonal[i];
            if i > 0 {
                model[(i - 1, i)] = off_diagonal[i - 1];
                model[(i, i - 1)] = off_diagonal[i - 1];
            }
        }
        let mut reduced_gradient = Array1::zeros(size);
        reduced_gradient[0] = -norm;
        let Some(reduced) = more_sorensen_step(&model, &reduced_gradient, radius) else {
            return Ok(KrylovOutcome::Numerical);
        };

        // Differenced products can violate the three-term recurrence. Check
        // the shifted residual using every product already computed.
        let mut step = Array1::zeros(free.len());
        let mut product = Array1::zeros(free.len());
        for i in 0..size {
            step.scaled_add(reduced.step[i], &basis[i]);
            product.scaled_add(reduced.step[i], &products[i]);
        }
        let residual = &product - projected_negative + &step * reduced.lambda_;
        let residual_norm = residual.iter().copied().fold(0.0, f64::hypot);
        if !residual_norm.is_finite() {
            return Ok(KrylovOutcome::Numerical);
        }
        let converged = residual_norm <= tolerance * norm;
        let reason = if size == dimension {
            GltrStopReason::DimensionLimit
        } else {
            let image_norm = products[size - 1].iter().copied().fold(0.0, f64::hypot);
            if !image_norm.is_finite() {
                return Ok(KrylovOutcome::Numerical);
            }
            if beta <= 8.0 * f64::EPSILON * image_norm {
                GltrStopReason::Breakdown
            } else if converged {
                GltrStopReason::ResidualTolerance
            } else {
                off_diagonal.push(beta);
                continue;
            }
        };

        let scaled = &step / radius;
        if scaled.dot(&scaled).sqrt() > 1.0 + 128.0 * size as f64 * f64::EPSILON {
            return Ok(KrylovOutcome::Numerical);
        }
        let cauchy_length = if diagonal[0] > 0.0 {
            (norm / diagonal[0]).min(radius)
        } else {
            radius
        };
        return Ok(KrylovOutcome::Solved(LanczosSolution {
            step,
            products: StepProducts {
                step: product,
                first: products.swap_remove(0),
            },
            cauchy_direction: basis.swap_remove(0),
            cauchy_length,
            iterations: size,
            stop_reason: reason,
            subspace_converged: converged,
        }));
    }
}
