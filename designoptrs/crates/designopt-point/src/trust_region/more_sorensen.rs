//! Moré–Sorensen steps for dense and projected trust-region models.
//!
//! After the Newton test, an orthogonal change to eigenvector coordinates preserves
//! lengths and makes the shifted Cholesky factor diagonal. Above the smallest shift
//! that makes the model convex, the step length decreases with the shift. Safeguarded
//! Newton iterations solve the secular equation to place the step on the sphere.
//!
//! In the hard case the gradient is orthogonal to the eigenspace of the smallest
//! eigenvalue. Even at the singular shift the shortest solution is too short.
//! A null-space component completes the step without changing the shifted model
//! (Moré and Sorensen, *Computing a Trust Region Step*, 1983, section 2).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::{Array1, Array2};

use crate::trust_region_secular_equation;

pub(super) struct BallSolution {
    pub step: Array1<f64>,
    pub lambda_: f64,
    pub hard_case: bool,
    pub secular_iterations: usize,
}

impl BallSolution {
    /// Check stationarity, feasibility and complementarity, including after rounding.
    pub(super) fn certifies(
        &self,
        step: &Array1<f64>,
        hessian: &Array2<f64>,
        gradient: &Array1<f64>,
        radius: f64,
    ) -> bool {
        // The Cholesky factor or shifted eigenvalues already verified the curvature.
        let length = norm(step);
        let matrix_norm = hessian
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
            .fold(0.0, f64::max);
        let scale = gradient
            .iter()
            .map(|x| x.abs())
            .fold(0.0, f64::max)
            .max(matrix_norm * length)
            .max(self.lambda_ * length);
        let tolerance = 128.0 * step.len() as f64 * f64::EPSILON;
        let residual = hessian.dot(step) + step * self.lambda_ + gradient;
        length.is_finite()
            && scale.is_finite()
            && residual.iter().all(|x| x.abs() <= tolerance * scale)
            && length - radius <= tolerance * radius
            && (self.lambda_ == 0.0 || radius - length <= tolerance * radius)
    }
}

fn norm(values: &Array1<f64>) -> f64 {
    values.iter().copied().fold(0.0, f64::hypot)
}

/// Solve a symmetric model on the ball. A failed numerical check returns None.
pub(super) fn more_sorensen_step(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    radius: f64,
) -> Option<BallSolution> {
    let solution = solve_ball(hessian, gradient, radius)?;
    solution
        .certifies(&solution.step, hessian, gradient, radius)
        .then_some(solution)
}

fn solve_ball(hessian: &Array2<f64>, gradient: &Array1<f64>, radius: f64) -> Option<BallSolution> {
    let n = gradient.len();
    if !hessian.iter().chain(gradient).all(|x| x.is_finite()) {
        return None;
    }
    let matrix = DMatrix::from_fn(n, n, |i, j| hessian[(i, j)]);
    if let Some(factor) = matrix.clone().cholesky() {
        let newton = factor.solve(&DVector::from_iterator(n, gradient.iter().map(|x| -x)));
        let step = Array1::from_iter(newton.iter().copied());
        if norm(&step) <= radius {
            return Some(BallSolution {
                step,
                lambda_: 0.0,
                hard_case: false,
                secular_iterations: 0,
            });
        }
    }

    let eigen = SymmetricEigen::try_new(matrix, f64::EPSILON, 100 * n)?;
    let values = eigen.eigenvalues;
    if !values
        .iter()
        .chain(eigen.eigenvectors.iter())
        .all(|x| x.is_finite())
    {
        return None;
    }
    let basis = Array2::from_shape_fn((n, n), |(i, j)| eigen.eigenvectors[(i, j)]);
    let smallest = values.imin();
    let endpoint = (-values[smallest]).max(0.0);
    // Keep the distance above the endpoint separate. Adding it to a large shift
    // first can erase an essential small eigenvalue in a nearly hard case.
    let diagonal = Array1::from_iter(values.iter().map(|x| x + endpoint));
    let mut rhs = -basis.t().dot(gradient);
    let gradient_norm = norm(gradient);
    if !gradient_norm.is_finite() || !diagonal.iter().chain(&rhs).all(|x| x.is_finite()) {
        return None;
    }
    let roundoff = 8.0 * n as f64 * f64::EPSILON;
    let null_norm = |limit: f64| {
        (0..n)
            .filter(|&i| diagonal[i] <= limit)
            .map(|i| rhs[i])
            .fold(0.0, f64::hypot)
    };
    // A small positive gap can still determine a component of the step.
    // Keep it when the gradient distinguishes the clustered eigenvalues.
    let mut null_limit = roundoff * values.amax();
    if null_norm(null_limit) > roundoff * gradient_norm {
        null_limit = 0.0;
    }
    if diagonal[smallest] == 0.0 && null_norm(null_limit) <= roundoff * gradient_norm {
        // The minimum-norm solution has no component in the null space.
        let mut coordinates = Array1::zeros(n);
        for i in 0..n {
            if diagonal[i] <= null_limit {
                rhs[i] = 0.0;
            } else {
                coordinates[i] = rhs[i] / diagonal[i];
            }
        }
        let length = norm(&coordinates);
        // An overflowing component rules out this endpoint, not a larger shift.
        if length <= radius {
            let hard_case = endpoint > 0.0 && length < radius;
            if hard_case {
                coordinates[smallest] =
                    radius * (((radius - length) / radius) * (1.0 + length / radius)).sqrt();
            }
            return Some(BallSolution {
                step: basis.dot(&coordinates),
                lambda_: endpoint,
                hard_case,
                secular_iterations: 0,
            });
        }
    }

    // Each component must fit the radius. At the upper bound every denominator
    // is at least ||g|| / radius, so the entire step fits.
    let mut upper = gradient_norm / radius;
    if !upper.is_finite() {
        return None;
    }
    let mut lower = (0..n)
        .map(|i| rhs[i].abs() / radius - diagonal[i])
        .fold(0.0, f64::max);
    let mut distance = if diagonal[smallest] + lower > 0.0 {
        lower
    } else {
        upper
    };
    for iteration in 1..=100 {
        let cholesky = diagonal.mapv(|v| (v + distance).sqrt());
        if cholesky.iter().any(|v| *v <= 0.0 || !v.is_finite()) {
            return None;
        }
        let coordinates = (&rhs / &cholesky) / &cholesky;
        let length = norm(&coordinates);
        if !length.is_finite() {
            return None;
        }
        // Cholesky and the eigensolver can disagree on a tiny positive eigenvalue.
        if (distance == 0.0 && endpoint == 0.0 && length <= radius)
            || (length - radius).abs() <= roundoff * radius
        {
            let shift = endpoint + distance;
            if !shift.is_finite() || shift < 0.0 || values[smallest] + shift < 0.0 {
                return None;
            }
            return Some(BallSolution {
                step: basis.dot(&coordinates),
                lambda_: shift,
                hard_case: false,
                secular_iterations: iteration,
            });
        }
        if length > radius {
            lower = distance;
        } else {
            upper = distance;
        }
        let (residual, derivative) = trust_region_secular_equation(
            coordinates.view(),
            Array2::from_diag(&cholesky).view(),
            radius,
        )
        .ok()?;
        distance -= residual / derivative;
        if !(lower < distance && distance < upper) {
            distance = lower + (upper - lower) / 2.0;
        }
    }
    None
}
