//! Independent checks of primal designs, dual bounds and infeasibility evidence.
//!
//! The simplex basis proposes which equalities to solve. Every check uses the
//! original coefficients and node bounds, including any inherited cut rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::rational_basis::{active_basis, exact, round_up, rows, solve_exact};
use crate::OptimizationStatus;
use crate::programming::{LinearProgram, ProgramBounds, ProgramResult};
use ndarray::{Array1, Array2, ArrayView1};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

fn dot(row: ArrayView1<'_, f64>, values: &[BigRational]) -> BigRational {
    let mut total = BigRational::zero();
    for (&a, x) in row.iter().zip(values) {
        if a != 0.0 {
            total += exact(a) * x;
        }
    }
    total
}

/// Minimize a weighted sum of row residuals and optionally the objective.
fn box_minimum(
    program: &LinearProgram,
    matrix: &Array2<f64>,
    rhs: &Array1<f64>,
    weights: &[BigRational],
    include_objective: bool,
) -> Option<BigRational> {
    let mut offset = BigRational::zero();
    let mut slopes = vec![BigRational::zero(); program.linear.len()];
    if include_objective {
        offset = exact(program.constant);
        for (slope, &c) in slopes.iter_mut().zip(&program.linear) {
            *slope = exact(c);
        }
    }
    for (i, weight) in weights.iter().enumerate() {
        if i < program.constraints.inequality_rhs.len() && weight.is_negative() {
            return None;
        }
        if !weight.is_zero() {
            offset -= weight * exact(rhs[i]);
            for (slope, &a) in slopes.iter_mut().zip(matrix.row(i)) {
                if a != 0.0 {
                    *slope += weight * exact(a);
                }
            }
        }
    }
    for (j, slope) in slopes.into_iter().enumerate() {
        if !slope.is_zero() {
            let endpoint = if slope.is_positive() {
                program.bounds.lower[j]
            } else {
                program.bounds.upper[j]
            };
            offset += slope * BigRational::from_float(endpoint)?;
        }
    }
    Some(offset)
}

fn weights(inequality: &Array1<f64>, equality: &Array1<f64>) -> Option<Vec<BigRational>> {
    inequality
        .iter()
        .chain(equality)
        .copied()
        .map(BigRational::from_float)
        .collect()
}

/// Require a strict contradiction over the entire node box.
pub(super) fn excludes(program: &LinearProgram, solved: &ProgramResult) -> bool {
    let Some(proof) = &solved.infeasibility_certificate else {
        return false;
    };
    let Some(weights) = weights(&proof.inequality_multipliers, &proof.equality_multipliers) else {
        return false;
    };
    let (matrix, rhs) = rows(program);
    box_minimum(program, &matrix, &rhs, &weights, false)
        .is_some_and(|minimum| minimum.is_positive())
}

/// Recover exact weights so a free variable can have exactly zero slope.
pub(super) fn lower_bound(program: &LinearProgram, solved: &ProgramResult) -> Option<f64> {
    let (matrix, rhs) = rows(program);
    if let Some(basis) = &solved.basis {
        let (active, basic) = active_basis(program, basis);
        let transpose = Array2::from_shape_fn((basic.len(), active.len()), |(j, i)| {
            matrix[[active[i], basic[j]]]
        });
        let cost = basic.iter().map(|&j| -exact(program.linear[j])).collect();
        if let Some(dual) = solve_exact(&transpose, cost) {
            let mut weights = vec![BigRational::zero(); rhs.len()];
            for (i, weight) in active.into_iter().zip(dual) {
                weights[i] = weight;
            }
            if let Some(bound) = box_minimum(program, &matrix, &rhs, &weights, true)
                && let Some(rounded) = round_up(&-bound)
            {
                return Some(-rounded);
            }
        }
    }
    // Redundant rows can leave the simplex without a usable basis.
    let weights = weights(&solved.inequality_multipliers, &solved.equality_multipliers)?;
    let bound = box_minimum(program, &matrix, &rhs, &weights, true)?;
    round_up(&-bound).map(|rounded| -rounded)
}

fn basis_point(program: &LinearProgram, solved: &ProgramResult) -> Option<Vec<BigRational>> {
    if let Some(basis) = &solved.basis {
        let (matrix, rhs) = rows(program);
        let (active, basic) = active_basis(program, basis);
        let mut point: Vec<_> = basis
            .at_upper
            .iter()
            .enumerate()
            .map(|(j, &at_upper)| {
                let endpoint = if at_upper {
                    program.bounds.upper[j]
                } else {
                    program.bounds.lower[j]
                };
                // The split of a free coordinate starts at zero.
                BigRational::from_float(endpoint).unwrap_or_default()
            })
            .collect();
        for &j in &basic {
            point[j] = BigRational::zero();
        }
        let reduced = Array2::from_shape_fn((active.len(), basic.len()), |(i, j)| {
            matrix[[active[i], basic[j]]]
        });
        let targets = active
            .iter()
            .map(|&i| exact(rhs[i]) - dot(matrix.row(i), &point))
            .collect();
        if let Some(values) = solve_exact(&reduced, targets) {
            for (j, value) in basic.into_iter().zip(values) {
                point[j] = value;
            }
            return Some(point);
        }
    }
    solved
        .point
        .iter()
        .copied()
        .map(BigRational::from_float)
        .collect()
}

/// Intersect the original rows along one coordinate of the proposed design.
fn interval_point(fixed: &LinearProgram, proposed: &Array1<f64>) -> Option<Vec<BigRational>> {
    let bounds = &fixed.bounds;
    let mut free: Vec<_> = (0..fixed.linear.len())
        .filter(|&j| bounds.lower[j] < bounds.upper[j])
        .collect();
    let mut base = bounds.lower.clone();
    if free.is_empty() {
        return Some(base.iter().copied().map(exact).collect());
    }
    if free.len() > 1 {
        // Nearly parallel outer approximation rows may disagree on the last bit
        // of the cost. Hold the other coordinates at the proposed values.
        free.retain(|&j| fixed.linear[j] != 0.);
        if free.len() != 1 || proposed.iter().any(|x| !x.is_finite()) {
            return None;
        }
        for (j, x) in base.iter_mut().enumerate() {
            *x = proposed[j].clamp(bounds.lower[j], bounds.upper[j]);
        }
    }
    let j = free[0];
    base[j] = 0.;
    let mut point: Vec<_> = base.iter().copied().map(exact).collect();
    let mut lower = BigRational::from_float(bounds.lower[j]);
    let mut upper = BigRational::from_float(bounds.upper[j]);
    let (matrix, rhs) = rows(fixed);
    for (i, row) in matrix.outer_iter().enumerate() {
        if row[j] == 0. {
            continue;
        }
        let limit = (exact(rhs[i]) - dot(row, &point)) / exact(row[j]);
        let equality = i >= fixed.constraints.inequality_rhs.len();
        if (row[j] < 0. || equality) && lower.as_ref().is_none_or(|x| x < &limit) {
            lower = Some(limit.clone());
        }
        if (row[j] > 0. || equality) && upper.as_ref().is_none_or(|x| x > &limit) {
            upper = Some(limit);
        }
    }
    if lower
        .as_ref()
        .zip(upper.as_ref())
        .is_some_and(|(lo, hi)| lo > hi)
    {
        return None;
    }
    point[j] = if fixed.linear[j] > 0. {
        lower?
    } else if fixed.linear[j] < 0. {
        upper?
    } else {
        lower
            .filter(Signed::is_positive)
            .or_else(|| upper.filter(Signed::is_negative))
            .unwrap_or_default()
    };
    Some(point)
}

/// Check the exact witness first, then its reported floating-point representation.
fn checked_design(
    original: &LinearProgram,
    bounds: &ProgramBounds,
    values: &[BigRational],
    tolerance: f64,
) -> Option<(Array1<f64>, f64)> {
    for (j, x) in values.iter().enumerate() {
        if (bounds.lower[j].is_finite() && *x < exact(bounds.lower[j]))
            || (bounds.upper[j].is_finite() && *x > exact(bounds.upper[j]))
        {
            return None;
        }
    }
    let point = Array1::from_vec(
        values
            .iter()
            .map(ToPrimitive::to_f64)
            .collect::<Option<Vec<_>>>()?,
    );
    if point.iter().any(|x| !x.is_finite()) {
        return None;
    }
    for &j in &original.integer_variables {
        // Above 2^53 a rounded float may represent a different integer.
        if !values[j].is_integer() || exact(point[j]) != values[j] {
            return None;
        }
    }
    let (matrix, rhs) = rows(original);
    for (i, row) in matrix.outer_iter().enumerate() {
        let residual = dot(row, values) - exact(rhs[i]);
        let reported = row.dot(&point) - rhs[i];
        let equality = i >= original.constraints.inequality_rhs.len();
        if residual.is_positive()
            || (equality && !residual.is_zero())
            || !reported.is_finite()
            || reported > tolerance
            || (equality && reported.abs() > tolerance)
        {
            return None;
        }
    }
    let upper = round_up(&(exact(original.constant) + dot(original.linear.view(), values)))?;
    Some((point, upper))
}

/// A fixed assignment may supply a feasible design. Its objective cannot bound the node below.
pub(super) fn assignment(
    original: &LinearProgram,
    fixed: &LinearProgram,
    solved: &ProgramResult,
    tolerance: f64,
) -> Option<(Array1<f64>, f64)> {
    if solved.status == OptimizationStatus::Optimal
        && let Some(values) = basis_point(fixed, solved)
        && let Some(candidate) = checked_design(original, &fixed.bounds, &values, tolerance)
    {
        return Some(candidate);
    }
    if matches!(
        solved.status,
        OptimizationStatus::Optimal | OptimizationStatus::NumericalError
    ) {
        let values = interval_point(fixed, &solved.point)?;
        return checked_design(original, &fixed.bounds, &values, tolerance);
    }
    None
}

pub(super) fn ray_origin(
    original: &LinearProgram,
    relaxation: &LinearProgram,
    solved: &ProgramResult,
    tolerance: f64,
) -> Option<(Array1<f64>, f64)> {
    let values = basis_point(relaxation, solved)?;
    checked_design(original, &relaxation.bounds, &values, tolerance)
}

/// Verify strict descent and every homogeneous constraint in the original coordinates.
pub(super) fn improves(program: &LinearProgram, ray: &Array1<f64>) -> bool {
    for (j, &d) in ray.iter().enumerate() {
        if !d.is_finite()
            || (d > 0. && program.bounds.upper[j].is_finite())
            || (d < 0. && program.bounds.lower[j].is_finite())
        {
            return false;
        }
    }
    let direction: Vec<_> = ray.iter().copied().map(exact).collect();
    dot(program.linear.view(), &direction).is_negative()
        && program
            .constraints
            .inequality_matrix
            .outer_iter()
            .all(|row| !dot(row, &direction).is_positive())
        && program
            .constraints
            .equality_matrix
            .outer_iter()
            .all(|row| dot(row, &direction).is_zero())
}
