//! Gomory mixed-integer cuts for a branch-and-bound node.
//!
//! An exact basis solve gives a row `x_B + sum(a_j d_j) = beta` in the
//! original coordinates. The basic variable x_B must be integer. Each d_j
//! is a nonnegative distance from a bound or an inequality slack. For integer
//! distances, subtracting an integer from a_j preserves the equation modulo
//! one. We choose the shift that gives the smaller cut coefficient.
//!
//! Let f be the fractional part of beta, with `0 < f < 1`. The shifted sum
//! is at least f or at most f - 1. In the first case its positive terms sum
//! to at least f. In the second case the negative terms have total magnitude
//! at least 1 - f. Dividing each term's magnitude by its respective threshold
//! gives a nonnegative sum of at least one in either case.
//!
//! We substitute the slacks and bound distances exactly. For a cut
//! `a · x <= b`, changing a coefficient by delta requires adding at least
//! `max(delta * x_j)` over the node interval to b. Directed rounding selects
//! a finite endpoint for this maximum. Rounding the corrected b upward then
//! preserves every feasible integer design. This follows the safe rounding
//! principle of Cook, Dash, Fukasawa and Goycoolea (2009). Descendants retain
//! the bounds and rows used in this proof. A sibling need not satisfy them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::rational_basis::{active_basis, exact, round_up, rows, solve_exact};
use crate::programming::{LinearProgram, ProgramBounds, SimplexBasis};
use ndarray::{Array1, Array2, Axis};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// Convert the exact cut to binary coefficients and discard weak or poorly scaled rows.
fn safe_row(
    row: Vec<BigRational>,
    mut rhs: BigRational,
    bounds: &ProgramBounds,
    point: &Array1<f64>,
) -> Option<(Array1<f64>, f64)> {
    let scale = row.iter().map(Signed::abs).max()?;
    if scale.is_zero() {
        return None;
    }
    rhs /= &scale;
    let mut rounded = Array1::zeros(row.len());
    let mut activity = BigRational::zero();
    for (j, value) in row.into_iter().enumerate() {
        if value.is_zero() {
            continue;
        }
        let value = value / &scale;
        let lower = bounds.lower[j];
        let upper = bounds.upper[j];
        // Rounding down needs a lower bound. Rounding up needs an upper bound.
        let coefficient = if lower.abs() <= upper.abs() {
            -round_up(&(-&value))?
        } else {
            round_up(&value)?
        };
        let change = exact(coefficient) - value;
        if !change.is_zero() {
            let endpoint = if change.is_negative() { lower } else { upper };
            if !endpoint.is_finite() {
                return None;
            }
            rhs += change * exact(endpoint);
        }
        rounded[j] = coefficient;
        activity += exact(coefficient) * exact(point[j]);
    }

    // The largest magnitude is one. These filters affect cut quality only.
    let limit = round_up(&rhs)?;
    if activity - exact(limit) < BigRational::new(1.into(), 10_000_000.into())
        || rounded.iter().any(|&a| a != 0.0 && a.abs() < 1e-8)
    {
        return None;
    }
    Some((rounded, limit))
}

/// Nonbasic coordinates measure distance from the endpoint selected by the basis.
struct BoundDistance {
    endpoint: f64,
    at_upper: bool,
    integer: bool,
}

/// Apply integer shifts and substitute the distances and slacks.
fn mixed_integer_row(
    matrix: &Array2<f64>,
    rhs: &Array1<f64>,
    weights: &[BigRational],
    slack_rows: usize,
    target: usize,
    distances: &[BoundDistance],
) -> Option<(Vec<BigRational>, BigRational)> {
    let mut coefficients = vec![BigRational::zero(); distances.len()];
    let mut beta = BigRational::zero();
    for (i, weight) in weights.iter().enumerate() {
        if weight.is_zero() {
            continue;
        }
        beta += weight * exact(rhs[i]);
        for (j, &a) in matrix.row(i).iter().enumerate() {
            if a != 0.0 {
                coefficients[j] += weight * exact(a);
            }
        }
    }
    // The basis solve gives unit weight on the target and zero on other basic designs.
    coefficients[target] = BigRational::zero();
    for (value, distance) in coefficients.iter().zip(distances) {
        if !value.is_zero() {
            if !distance.endpoint.is_finite() {
                // The origin of a split variable does not give a one-sided distance.
                return None;
            }
            beta -= value * exact(distance.endpoint);
        }
    }
    let f = &beta - beta.floor();
    if f.is_zero() {
        return None;
    }
    let complement = BigRational::one() - &f;
    let weight_for = |value: &BigRational| {
        if value.is_negative() {
            -value / &complement
        } else {
            value / &f
        }
    };

    // Move the distance terms to the left of a <= inequality.
    let mut cut = vec![BigRational::zero(); distances.len()];
    let mut limit = -BigRational::one();
    for (j, mut value) in coefficients.into_iter().enumerate() {
        if value.is_zero() {
            continue;
        }
        let distance = &distances[j];
        let endpoint = exact(distance.endpoint);
        if distance.at_upper {
            value = -value;
        }
        if distance.integer && endpoint.is_integer() {
            value -= value.floor();
            if value > f {
                value -= BigRational::one();
            }
        }
        let weight = weight_for(&value);
        cut[j] = if distance.at_upper { weight } else { -weight };
        limit += &cut[j] * endpoint;
    }

    // An inequality slack is b_i - A_i x. Equality slacks are fixed at zero.
    for (i, weight) in weights.iter().take(slack_rows).enumerate() {
        if weight.is_zero() {
            continue;
        }
        let multiplier = weight_for(weight);
        limit += &multiplier * exact(rhs[i]);
        for (j, &a) in matrix.row(i).iter().enumerate() {
            if a != 0.0 {
                cut[j] += &multiplier * exact(a);
            }
        }
    }
    Some((cut, limit))
}

/// Return a violated `<=` row for this continuous node model, or None without a suitable row.
///
/// The finite relaxed point guides selection only. The supplied integer indices refer
/// to the original coordinates. The relaxation includes inherited cuts and node bounds.
pub(super) fn gomory_cut(
    relaxation: &LinearProgram,
    basis: &SimplexBasis,
    point: &Array1<f64>,
    integers: &[usize],
) -> Option<(Array1<f64>, f64)> {
    let (active, basic) = active_basis(relaxation, basis);
    let bounds = &relaxation.bounds;
    let mut distances: Vec<_> = basis
        .at_upper
        .iter()
        .enumerate()
        .map(|(j, &at_upper)| BoundDistance {
            endpoint: if at_upper {
                bounds.upper[j]
            } else {
                bounds.lower[j]
            },
            at_upper,
            integer: false,
        })
        .collect();
    for &j in integers {
        distances[j].integer = true;
    }
    let mut targets: Vec<_> = basic
        .iter()
        .copied()
        .filter(|&j| distances[j].integer && point[j].fract() != 0.0)
        .collect();
    if targets.is_empty() {
        return None;
    }
    let fractionality = |j: usize| (point[j] - point[j].round()).abs();
    targets.sort_by(|&a, &b| fractionality(b).total_cmp(&fractionality(a)));

    let (matrix, rhs) = rows(relaxation);
    let matrix = matrix.select(Axis(0), &active);
    let rhs = rhs.select(Axis(0), &active);
    let slack_rows = active.partition_point(|&i| i < basis.inequality_count);
    let transpose = matrix.select(Axis(1), &basic).reversed_axes();
    for target in targets {
        let unit = basic
            .iter()
            .map(|&j| {
                if j == target {
                    BigRational::one()
                } else {
                    BigRational::zero()
                }
            })
            .collect();
        let weights = solve_exact(&transpose, unit)?;
        if let Some((row, limit)) =
            mixed_integer_row(&matrix, &rhs, &weights, slack_rows, target, &distances)
            && let Some(cut) = safe_row(row, limit, bounds, point)
        {
            return Some(cut);
        }
    }
    None
}

#[cfg(test)]
#[path = "../../tests/unit/gomory.rs"]
mod tests;
