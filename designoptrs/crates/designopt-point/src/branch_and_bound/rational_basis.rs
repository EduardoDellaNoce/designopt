//! Exact solves on the original simplex basis.
//!
//! Every basic slack absorbs one constraint row. Removing these slacks and
//! their rows leaves a square system on the basic design coordinates. This
//! system can be much smaller than the tableau.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) use crate::exact_bounds::exact;
use crate::exact_bounds::upward;
use crate::programming::{LinearProgram, SimplexBasis};
use ndarray::{Array1, Array2, Axis, concatenate};
use num_rational::BigRational;
use num_traits::Zero;

/// Round toward positive infinity, leaving an overflow unavailable.
pub(crate) fn round_up(value: &BigRational) -> Option<f64> {
    upward(value.clone())
}

/// Stack the caller's rows in simplex order.
pub(super) fn rows(program: &LinearProgram) -> (Array2<f64>, Array1<f64>) {
    let c = &program.constraints;
    (
        concatenate![Axis(0), c.inequality_matrix, c.equality_matrix],
        concatenate![Axis(0), c.inequality_rhs, c.equality_rhs],
    )
}

/// Return the rows with nonbasic slacks and the basic design columns.
pub(super) fn active_basis(
    program: &LinearProgram,
    basis: &SimplexBasis,
) -> (Vec<usize>, Vec<usize>) {
    let n = program.linear.len();
    let mut active = vec![true; basis.columns.len()];
    let mut basic = Vec::new();
    for &j in &basis.columns {
        if j < n {
            basic.push(j);
        } else {
            active[j - n] = false;
        }
    }
    let indices = (0..active.len()).filter(|&i| active[i]).collect();
    (indices, basic)
}

/// Solve a square system by exact Gaussian elimination. A singular matrix gives no solution.
pub(crate) fn solve_exact(matrix: &Array2<f64>, rhs: Vec<BigRational>) -> Option<Vec<BigRational>> {
    let n = rhs.len();
    let mut rows: Vec<_> = matrix
        .outer_iter()
        .zip(rhs)
        .map(|(row, target)| {
            let mut values: Vec<_> = row.iter().copied().map(exact).collect();
            values.push(target);
            values
        })
        .collect();
    for i in 0..n {
        let pivot = (i..n).find(|&j| !rows[j][i].is_zero())?;
        rows.swap(i, pivot);
        let (top, below) = rows.split_at_mut(i + 1);
        let current = &top[i];
        for row in below {
            if !row[i].is_zero() {
                let factor = &row[i] / &current[i];
                for k in i + 1..=n {
                    row[k] -= &factor * &current[k];
                }
            }
        }
    }
    let mut solution = vec![BigRational::zero(); n];
    for i in (0..n).rev() {
        let mut residual = rows[i][n].clone();
        for (j, value) in solution.iter().enumerate().skip(i + 1) {
            residual -= &rows[i][j] * value;
        }
        solution[i] = residual / &rows[i][i];
    }
    Some(solution)
}
