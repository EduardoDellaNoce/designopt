//! Rational checks of the stored binary coefficients.
//!
//! A small sign error can change the conclusion. A positive row slope, however
//! small, eventually blocks a ray. A small equality error can open an infeasible
//! matrix face. A small dual error can hide a direction of decreasing cost.
//! Pivoted orthogonal factorization selects independent equations and variables.
//! An exact solve corrects the selected variables. Every equation and cone is
//! then checked on these rational coordinates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::DVector;
use ndarray::{Array1, Array2};
use num_bigint::BigInt;
use num_rational::BigRational as Rational;
use num_traits::{ToPrimitive, Zero};

use super::scaling::blocks;
use super::{Cone, ConicInfeasibilityCertificate, Matrix, Model, Vector, array};
use crate::branch_and_bound::rational_basis::{exact, round_up, solve_exact};

fn fractions(value: &Vector) -> Vec<Rational> {
    value.iter().copied().map(exact).collect()
}

fn rounded(values: &[Rational]) -> Option<Vector> {
    let entries: Vec<_> = values
        .iter()
        .map(ToPrimitive::to_f64)
        .collect::<Option<_>>()?;
    entries
        .iter()
        .all(|v| v.is_finite())
        .then(|| Vector::from_vec(entries))
}

fn dot<'a>(coefficients: impl Iterator<Item = &'a f64>, values: &[Rational]) -> Rational {
    coefficients
        .zip(values)
        .filter(|(c, _)| **c != 0.0)
        .map(|(&c, x)| exact(c) * x)
        .sum()
}

/// Check positive semidefiniteness by rational Schur complements.
fn positive_semidefinite(values: &[Rational], order: usize, factor: &Rational) -> bool {
    let mut matrix = vec![vec![Rational::zero(); order]; order];
    let mut index = 0;
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = values[index].clone();
        index += 1;
        for entry in &mut row[i + 1..] {
            *entry = &values[index] * factor;
            index += 1;
        }
    }
    for i in 0..order {
        let (top, below) = matrix.split_at_mut(i + 1);
        let row = &top[i];
        if row[i] < Rational::zero() {
            return false;
        }
        if row[i].is_zero() {
            // A zero diagonal in a semidefinite matrix requires a zero row.
            if row[i + 1..].iter().any(|entry| !entry.is_zero()) {
                return false;
            }
            continue;
        }
        for (offset, other) in below.iter_mut().enumerate() {
            let j = offset + i + 1;
            for k in j..order {
                other[k] -= &row[j] * &row[k] / &row[i];
            }
        }
    }
    true
}

fn in_cone(cones: &[Cone], values: &[Rational]) -> bool {
    for (cone, start, size) in blocks(cones) {
        let v = &values[start..start + size];
        match cone {
            Cone::Nonnegative(_) => {
                if v.iter().any(|entry| *entry < Rational::zero()) {
                    return false;
                }
            }
            Cone::SecondOrder(_) => {
                if v[0] < Rational::zero()
                    || &v[0] * &v[0] < v[1..].iter().map(|x| x * x).sum::<Rational>()
                {
                    return false;
                }
            }
            Cone::PositiveSemidefinite(block) => {
                // Enclose 1/sqrt(2) between adjacent rational factors. If both endpoint
                // matrices pass, their convex combination passes. This sufficient
                // condition can decline a certificate on the cone boundary.
                let lower = (BigInt::from(1u8) << 127usize).sqrt();
                let denominator = BigInt::from(1u8) << 64usize;
                for numerator in [lower.clone(), lower + 1] {
                    let factor = Rational::new(numerator, denominator.clone());
                    if !positive_semidefinite(v, block.order(), &factor) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Remove small components and round ratios to a short binary grid.
/// This only supplies a second candidate for the exact checks.
fn short(values: &Vector) -> Vector {
    let cutoff = values.amax() * 2.0_f64.powi(-30);
    let unit = values
        .iter()
        .map(|x| x.abs())
        .filter(|&x| x > cutoff)
        .fold(f64::INFINITY, f64::min);
    let grid = 2.0_f64.powi(20);
    values.map(|x| {
        if x.abs() > cutoff {
            (x / unit * grid).round_ties_even() / grid
        } else {
            0.0
        }
    })
}

/// A feasible slack would have zᵀ s = bᵀ y + hᵀ z, which cannot be negative.
pub(super) fn separation(
    model: &Model<'_>,
    y: &Vector,
    z: &Vector,
) -> Option<ConicInfeasibilityCertificate> {
    let m = y.len();
    let joined = Vector::from_iterator(m + z.len(), y.iter().chain(z.iter()).copied());
    let shortened = short(&joined);
    for weights in [&joined, &shortened] {
        let exact_weights = fractions(weights);
        let (signed, positive) = exact_weights.split_at(m);
        let contradiction = -(dot(model.b.iter(), signed) + dot(model.h.iter(), positive));
        if contradiction <= Rational::zero() || !in_cone(model.cones, positive) {
            continue;
        }
        if (0..model.c.len()).any(|j| {
            !(dot(model.a.column(j).iter(), signed) + dot(model.g.column(j).iter(), positive))
                .is_zero()
        }) {
            continue;
        }
        let value = contradiction.to_f64()?;
        if value.is_finite() && value > 0.0 {
            return Some(ConicInfeasibilityCertificate {
                equality_multipliers: Array1::from_iter(weights.iter().take(m).copied()),
                cone_multipliers: Array1::from_iter(weights.iter().skip(m).copied()),
                contradiction: value,
            });
        }
    }
    None
}

/// A d = 0, -G d in the cone and cᵀ d < 0 contradict dual feasibility.
pub(super) fn descent_ray(model: &Model<'_>, direction: &Vector) -> Option<Array1<f64>> {
    let shortened = short(direction);
    for ray in [direction, &shortened] {
        let values = fractions(ray);
        if dot(model.c.iter(), &values) >= Rational::zero()
            || model
                .a
                .row_iter()
                .any(|row| !dot(row.iter(), &values).is_zero())
        {
            continue;
        }
        let slopes: Vec<_> = model
            .g
            .row_iter()
            .map(|row| -dot(row.iter(), &values))
            .collect();
        if in_cone(model.cones, &slopes) {
            return Some(array(ray));
        }
    }
    None
}

/// Numerical rank only selects a candidate basis. All rows must pass exactly.
fn pivot_columns(mut matrix: Matrix) -> Option<Vec<usize>> {
    let scale = matrix.amax();
    if scale == 0.0 {
        return Some(Vec::new());
    }
    matrix /= scale;
    let (m, n) = matrix.shape();
    let qr = matrix.col_piv_qr();
    let r = qr.r();
    if !r.iter().all(|v| v.is_finite()) {
        return None;
    }
    let threshold = m.max(n) as f64 * f64::EPSILON * r.amax();
    let rank = (0..m.min(n))
        .take_while(|&i| r[(i, i)].abs() > threshold)
        .count();
    let mut order = DVector::from_iterator(n, 0..n);
    qr.p().permute_rows(&mut order);
    Some(order.as_slice()[..rank].to_vec())
}

fn witness(model: &Model<'_>, point: &Vector) -> Option<Vec<Rational>> {
    if !point.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut values = fractions(point);
    if !model.b.is_empty() {
        let rows = pivot_columns(model.a.transpose())?;
        let rank = rows.len();
        if rank > 0 {
            let columns = pivot_columns(Matrix::from_fn(rank, point.len(), |i, j| {
                model.a[(rows[i], j)]
            }))?;
            if columns.len() != rank {
                return None;
            }
            for &j in &columns {
                values[j] = Rational::zero();
            }
            let basis =
                Array2::from_shape_fn((rank, rank), |(i, j)| model.a[(rows[i], columns[j])]);
            let rhs = rows
                .iter()
                .map(|&i| exact(model.b[i]) - dot(model.a.row(i).iter(), &values))
                .collect();
            for (&j, value) in columns.iter().zip(solve_exact(&basis, rhs)?) {
                values[j] = value;
            }
        }
        for (row, &rhs) in model.a.row_iter().zip(model.b.iter()) {
            if dot(row.iter(), &values) != exact(rhs) {
                return None;
            }
        }
    }
    let slack: Vec<_> = model
        .g
        .row_iter()
        .zip(model.h.iter())
        .map(|(row, &rhs)| exact(rhs) - dot(row.iter(), &values))
        .collect();
    in_cone(model.cones, &slack).then_some(values)
}

pub(super) fn origin(model: &Model<'_>, point: &Vector) -> bool {
    witness(model, point)
        .and_then(|values| rounded(&values))
        .is_some_and(|p| p == *point)
}

pub(super) struct Bounds {
    pub point: Vector,
    pub y: Vector,
    pub z: Vector,
    pub upper: f64,
    pub lower: f64,
    pub gap: f64,
}

/// Both original and corrected candidates must pass the same membership test.
pub(super) fn verify(
    model: &Model<'_>,
    normalized: &Model<'_>,
    point: &Vector,
    y: &Vector,
    z: &Vector,
) -> Option<Bounds> {
    let primal = witness(model, point)
        .or_else(|| witness(model, &super::evidence::repair_point(normalized, point)?))?;
    let (m, k) = (y.len(), z.len());
    let weights = if model.c.amax() == 0.0 {
        vec![Rational::zero(); m + k]
    } else {
        if m + k == 0 {
            return None;
        }
        // Write dual feasibility as a conic program on (y,z). Its slack is z.
        let dual = Model {
            c: Vector::from_iterator(m + k, model.b.iter().chain(model.h.iter()).copied()),
            a: Matrix::from_fn(model.c.len(), m + k, |i, j| {
                if j < m {
                    model.a[(j, i)]
                } else {
                    model.g[(j - m, i)]
                }
            }),
            b: -&model.c,
            g: Matrix::from_fn(k, m + k, |i, j| -f64::from(j == m + i)),
            h: Vector::zeros(k),
            cones: model.cones,
        };
        let estimate = Vector::from_iterator(m + k, y.iter().chain(z.iter()).copied());
        witness(&dual, &estimate)
            .or_else(|| witness(&dual, &super::evidence::repair_point(&dual, &estimate)?))?
    };
    let (signed, positive) = weights.split_at(m);
    let upper = round_up(&dot(model.c.iter(), &primal))?;
    let lower = -round_up(&(dot(model.b.iter(), signed) + dot(model.h.iter(), positive)))?;
    if upper < lower {
        return None;
    }
    let gap = round_up(&(exact(upper) - exact(lower)))?;
    Some(Bounds {
        point: rounded(&primal)?,
        y: rounded(signed)?,
        z: rounded(positive)?,
        upper,
        lower,
        gap,
    })
}
