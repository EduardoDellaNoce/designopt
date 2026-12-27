//! Nesterov-Todd scaling of slack s and multiplier z.
//!
//! The scaling W preserves cone membership and gives the common center
//! `w = W z = W^(-T) s`. Let p and q be the scaled slack and multiplier
//! steps. The Jordan product extends multiplication to the cone. It acts
//! componentwise on nonnegative entries. For pairs (a,b), (u,v) in a
//! second-order cone it gives (a u + b.v, a v + u b). For symmetric matrices
//! it gives the symmetric part of the matrix product.
//!
//! Linearization at w involves only the sum p + q. The predictor uses
//! `p + q = -w`. The corrector adds the solution of
//! `w ◦ v = target * e - p_aff ◦ q_aff`, with cone identity e.
//! On a matrix block w is diagonal, so each entry needs only a scalar division.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::SymmetricEigen;
use ndarray::Array2;

use crate::conic_program::PositiveSemidefiniteCone;

use super::{Cone, Matrix, Vector, array, matrix, vector};

pub(super) fn blocks(cones: &[Cone]) -> impl Iterator<Item = (Cone, usize, usize)> {
    cones.iter().scan(0, |offset, &cone| {
        let start = *offset;
        *offset += cone.dimension();
        Some((cone, start, cone.dimension()))
    })
}

/// The squared norm of the identity counts central products.
pub(super) fn identity(cones: &[Cone]) -> Vector {
    let mut result = Vector::zeros(cones.iter().map(Cone::dimension).sum());
    for (cone, start, size) in blocks(cones) {
        match cone {
            Cone::Nonnegative(_) => result.rows_mut(start, size).fill(1.0),
            Cone::SecondOrder(_) => result[start] = 1.0,
            Cone::PositiveSemidefinite(block) => {
                let mut index = start;
                for remaining in (1..=block.order()).rev() {
                    result[index] = 1.0;
                    index += remaining;
                }
            }
        }
    }
    result
}

pub(super) fn unpack(block: PositiveSemidefiniteCone, value: &Vector) -> Option<Matrix> {
    Some(matrix(&block.unpack(array(value).view()).ok()?))
}

/// Products can lose exact symmetry to rounding. Take the symmetric part before packing.
pub(super) fn pack(block: PositiveSemidefiniteCone, value: &Matrix) -> Option<Vector> {
    let symmetric = Array2::from_shape_fn(value.shape(), |(i, j)| {
        value[(i, j)].midpoint(value[(j, i)])
    });
    Some(vector(&block.pack(symmetric.view()).ok()?))
}

pub(super) fn eigen(value: Matrix) -> Option<(Vector, Matrix)> {
    if !value.iter().all(|v| v.is_finite()) {
        return None;
    }
    let n = value.nrows();
    let decomposition = SymmetricEigen::try_new(value, f64::EPSILON, 100 * n)?;
    if !decomposition.eigenvalues.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((decomposition.eigenvalues, decomposition.eigenvectors))
}

pub(super) fn radius(value: &Vector) -> f64 {
    value
        .iter()
        .skip(1)
        .fold(0.0, |norm, &x| f64::hypot(norm, x))
}

/// Largest t for which value minus t times the identity lies in the cone.
pub(super) fn margin(cone: Cone, value: &Vector) -> Option<f64> {
    if !value.iter().all(|v| v.is_finite()) {
        return None;
    }
    let result = match cone {
        Cone::Nonnegative(_) => value.min(),
        Cone::SecondOrder(_) => value[0] - radius(value),
        Cone::PositiveSemidefinite(block) => eigen(unpack(block, value)?)?.0.min(),
    };
    result.is_finite().then_some(result)
}

/// Square root of the Lorentz determinant inside the cone.
fn lorentz_norm(value: &Vector) -> Option<f64> {
    let r = radius(value);
    if value[0] <= r {
        return None;
    }
    let norm = (value[0] - r).sqrt() * (value[0] + r).sqrt();
    (norm.is_finite() && norm > 0.0).then_some(norm)
}

fn reflected(value: &Vector) -> Vector {
    let mut result = -value;
    result[0] = value[0];
    result
}

/// Lorentz boost taking the cone identity to a point of unit determinant.
fn boost(unit: &Vector) -> Matrix {
    Matrix::from_fn(unit.len(), unit.len(), |i, j| {
        if i == 0 {
            unit[j]
        } else if j == 0 {
            unit[i]
        } else {
            f64::from(i == j) + unit[i] * unit[j] / (1.0 + unit[0])
        }
    })
}

/// Form the packed operator X -> factor X factorᵀ on the symmetric basis.
fn congruence(block: PositiveSemidefiniteCone, factor: &Matrix) -> Option<Matrix> {
    let size = block.dimension();
    let mut map = Matrix::zeros(size, size);
    for j in 0..size {
        let mut unit = Vector::zeros(size);
        unit[j] = 1.0;
        let product = factor * unpack(block, &unit)? * factor.transpose();
        map.set_column(j, &pack(block, &product)?);
    }
    Some(map)
}

pub(super) struct Scaling {
    pub slack: Matrix,
    pub dual: Matrix,
    pub center: Vector,
}

impl Scaling {
    /// Build Wᵀ and inverse(W) for the current interior pair.
    pub fn new(cones: &[Cone], slack: &Vector, dual: &Vector) -> Option<Self> {
        let mut primal_map = Matrix::zeros(slack.len(), slack.len());
        let mut dual_map = Matrix::zeros(dual.len(), dual.len());
        let mut center = Vector::zeros(slack.len());
        for (cone, start, size) in blocks(cones) {
            let s = slack.rows(start, size).into_owned();
            let z = dual.rows(start, size).into_owned();
            let mut left = primal_map.view_mut((start, start), (size, size));
            let mut right = dual_map.view_mut((start, start), (size, size));
            let mut w = center.rows_mut(start, size);
            match cone {
                Cone::Nonnegative(_) => {
                    for i in 0..size {
                        let ratio = s[i].sqrt() / z[i].sqrt();
                        left[(i, i)] = ratio;
                        right[(i, i)] = ratio.recip();
                        w[i] = s[i].sqrt() * z[i].sqrt();
                    }
                }
                Cone::SecondOrder(_) => {
                    let a = lorentz_norm(&s)?;
                    let b = lorentz_norm(&z)?;
                    let midpoint = &s / a + reflected(&z) / b;
                    let unit = &midpoint / lorentz_norm(&midpoint)?;
                    let scale = (a / b).sqrt();
                    left.copy_from(&(scale * boost(&unit)));
                    right.copy_from(&(boost(&reflected(&unit)) / scale));
                    w.copy_from(&(&left * z));
                }
                Cone::PositiveSemidefinite(block) => {
                    // L Lᵀ = S and R Rᵀ = Z. The singular values of Lᵀ R form w.
                    let l = unpack(block, &s)?.cholesky()?.l();
                    let r = unpack(block, &z)?.cholesky()?.l();
                    let product = l.transpose() * &r;
                    if !product.iter().all(|v| v.is_finite()) {
                        return None;
                    }
                    let svd = product.try_svd(true, true, f64::EPSILON, 100 * block.order())?;
                    let values = svd.singular_values;
                    let inv = Matrix::from_diagonal(&values.map(|v| v.sqrt().recip()));
                    left.copy_from(&congruence(block, &(l * svd.u? * &inv))?);
                    right.copy_from(&congruence(block, &(r * svd.v_t?.transpose() * inv))?);
                    w.copy_from(&pack(block, &Matrix::from_diagonal(&values))?);
                }
            }
        }
        Some(Self {
            slack: primal_map,
            dual: dual_map,
            center,
        })
    }

    /// Solve the corrected Jordan equation for the sum of the scaled directions.
    pub fn corrected_sum(
        &self,
        cones: &[Cone],
        target: f64,
        slack: &Vector,
        dual: &Vector,
    ) -> Option<Vector> {
        let mut result = -&self.center;
        for (cone, start, size) in blocks(cones) {
            let w = self.center.rows(start, size).into_owned();
            let p = slack.rows(start, size).into_owned();
            let q = dual.rows(start, size).into_owned();
            let mut change = result.rows_mut(start, size);
            match cone {
                Cone::Nonnegative(_) => {
                    for i in 0..size {
                        change[i] += (target - p[i] * q[i]) / w[i];
                    }
                }
                Cone::SecondOrder(_) => {
                    let scalar = target - p.dot(&q);
                    let vector = -(p[0] * q.rows(1, size - 1) + q[0] * p.rows(1, size - 1));
                    let first = (w[0] * scalar - w.rows(1, size - 1).dot(&vector))
                        / lorentz_norm(&w)?.powi(2);
                    change[0] += first;
                    for i in 1..size {
                        change[i] += (vector[i - 1] - first * w[i]) / w[0];
                    }
                }
                Cone::PositiveSemidefinite(block) => {
                    let diagonal = unpack(block, &w)?.diagonal();
                    let product = unpack(block, &p)? * unpack(block, &q)?;
                    let correction = Matrix::from_fn(block.order(), block.order(), |i, j| {
                        let rhs = if i == j { target } else { 0.0 };
                        2.0 * (rhs - product[(i, j)].midpoint(product[(j, i)]))
                            / (diagonal[i] + diagonal[j])
                    });
                    change += pack(block, &correction)?;
                }
            }
        }
        Some(result)
    }

    /// Map the center to the identity. Its most negative slope sets the step limit.
    pub fn limiting_slope(&self, cones: &[Cone], step: &Vector) -> Option<f64> {
        let mut minimum = 0.0_f64;
        for (cone, start, size) in blocks(cones) {
            let w = self.center.rows(start, size).into_owned();
            let delta = step.rows(start, size).into_owned();
            let slope = match cone {
                Cone::Nonnegative(_) => delta.component_div(&w).min(),
                Cone::SecondOrder(_) => {
                    let norm = lorentz_norm(&w)?;
                    let inverse = boost(&(reflected(&w) / norm));
                    margin(cone, &(inverse * delta / norm))?
                }
                Cone::PositiveSemidefinite(block) => {
                    let root = unpack(block, &w)?.diagonal().map(f64::sqrt);
                    let matrix = unpack(block, &delta)?.component_div(&(&root * root.transpose()));
                    eigen(matrix)?.0.min()
                }
            };
            if !slope.is_finite() {
                return None;
            }
            minimum = minimum.min(slope);
        }
        Some(minimum)
    }
}
