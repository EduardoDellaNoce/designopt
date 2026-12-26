//! Dense basic columns and tangent coordinates for equality-constrained steps.
//!
//! Basic columns B form a nonsingular square matrix. The remaining movable
//! columns N are independent coordinates. Each tangent column moves one
//! independent variable by a unit. The basic changes keep J Z zero.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};

/// Row-scaled Jacobian with its partition in original column order.
pub(super) struct ReducedBasis {
    pub(super) basic: Vec<usize>,
    pub(super) independent: Vec<usize>,
    scaled: DMatrix<f64>,
    scale: Array1<f64>,
}

impl ReducedBasis {
    /// Solve J_B x = rhs with an unscaled residual vector.
    pub(super) fn solve(&self, rhs: &Array1<f64>) -> Option<Array1<f64>> {
        if self.basic.is_empty() {
            return Some(Array1::zeros(0));
        }
        let b = DVector::from_iterator(rhs.len(), rhs.iter().zip(&self.scale).map(|(r, s)| r / s));
        let answer = self.scaled.select_columns(&self.basic).lu().solve(&b)?;
        answer
            .iter()
            .all(|v| v.is_finite())
            .then(|| Array1::from_iter(answer.iter().copied()))
    }

    /// Solve J_Bᵀ x = rhs and return multipliers in the original row units.
    pub(super) fn solve_transpose(&self, rhs: &Array1<f64>) -> Option<Array1<f64>> {
        if self.basic.is_empty() {
            return Some(Array1::zeros(0));
        }
        let b = DVector::from_iterator(rhs.len(), rhs.iter().copied());
        let answer = self
            .scaled
            .select_columns(&self.basic)
            .transpose()
            .lu()
            .solve(&b)?;
        let multipliers = Array1::from_iter(answer.iter().copied()) / &self.scale;
        multipliers
            .iter()
            .all(|x| x.is_finite())
            .then_some(multipliers)
    }

    /// Build Z with Z_N = I and Z_B = -solve(J_B, J_N). Fixed rows stay zero.
    pub(super) fn tangent(&self) -> Option<Array2<f64>> {
        let mut z = Array2::zeros((self.scaled.ncols(), self.independent.len()));
        for (k, &j) in self.independent.iter().enumerate() {
            z[(j, k)] = 1.;
        }
        if !self.basic.is_empty() && !self.independent.is_empty() {
            let changes = self
                .scaled
                .select_columns(&self.basic)
                .lu()
                .solve(&self.scaled.select_columns(&self.independent))?;
            if !changes.iter().all(|x| x.is_finite()) {
                return None;
            }
            for (i, &j) in self.basic.iter().enumerate() {
                for k in 0..self.independent.len() {
                    z[(j, k)] = -changes[(i, k)];
                }
            }
        }
        Some(z)
    }
}

/// Choose the largest remaining column norm at each Householder QR step.
/// A largest-entry pivot can select another basis on the same curved constraint.
fn pivots(mut matrix: DMatrix<f64>, pool: &[usize]) -> Vec<usize> {
    let m = matrix.nrows();
    let mut order = pool.to_vec();
    for k in 0..m {
        let mut pivot = k;
        let mut norm = 0.;
        for j in k..matrix.ncols() {
            let length = matrix.column(j).rows(k, m - k).norm();
            if length > norm {
                norm = length;
                pivot = j;
            }
        }
        matrix.swap_columns(k, pivot);
        order.swap(k, pivot);
        if norm == 0. || k + 1 == m {
            break;
        }
        // Reflect this column onto the first remaining axis. The sign
        // avoids cancellation when the column already points along that axis.
        let mut v = matrix.column(k).rows(k, m - k).into_owned() / norm;
        v[0] += 1_f64.copysign(v[0]);
        let factor = 2. / v.norm_squared();
        for j in k + 1..matrix.ncols() {
            let mut column = matrix.column_mut(j);
            let mut tail = column.rows_mut(k, m - k);
            let projection = factor * tail.dot(&v);
            tail.axpy(-projection, &v, 1.);
        }
    }
    order.truncate(m);
    order.sort_unstable();
    order
}

/// Find a stable basis on the available coordinates. Prefer interior columns
/// when possible. Return None if the row rank is numerically insufficient.
pub(super) fn select_basis(
    jacobian: &Array2<f64>,
    available: &[bool],
    preferred: Option<&[bool]>,
) -> Option<ReducedBasis> {
    let (m, n) = jacobian.dim();
    let columns: Vec<_> = (0..n).filter(|&j| available[j]).collect();
    if columns.len() < m {
        return None;
    }
    if m == 0 {
        return Some(ReducedBasis {
            basic: Vec::new(),
            independent: columns,
            scaled: DMatrix::zeros(0, n),
            scale: Array1::zeros(0),
        });
    }
    // A fixed column can dwarf every movable coefficient.
    let scale = Array1::from_shape_fn(m, |i| {
        columns
            .iter()
            .map(|&j| jacobian[(i, j)].abs())
            .fold(0., f64::max)
    });
    if scale.iter().any(|s| *s == 0. || !s.is_finite()) {
        return None;
    }
    let scaled = DMatrix::from_fn(m, n, |i, j| {
        if available[j] {
            jacobian[(i, j)] / scale[i]
        } else {
            0.
        }
    });
    let threshold = f64::EPSILON.sqrt();
    let priority: Vec<_> = columns
        .iter()
        .copied()
        .filter(|&j| preferred.is_some_and(|mask| mask[j]))
        .collect();
    // Try preferred columns alone first. A large bound column can dominate
    // even after weighting. Then complete a partial basis, then allow any pivot.
    for (pool, weighted) in [(&priority, true), (&columns, true), (&columns, false)] {
        if pool.len() < m || (weighted && (priority.is_empty() || priority.len() == columns.len()))
        {
            continue;
        }
        let mut candidates = scaled.select_columns(pool);
        if weighted && let Some(mask) = preferred {
            for (i, &j) in pool.iter().enumerate() {
                if !mask[j] {
                    candidates.column_mut(i).scale_mut(threshold);
                }
            }
        }
        let basic = pivots(candidates, pool);
        let Some(svd) = scaled
            .select_columns(&basic)
            .try_svd(false, false, f64::EPSILON, 1000)
        else {
            continue;
        };
        let singular = svd.singular_values;
        if singular.iter().all(|x| x.is_finite()) && singular.min() > threshold * singular.max() {
            let independent = columns
                .iter()
                .copied()
                .filter(|j| basic.binary_search(j).is_err())
                .collect();
            return Some(ReducedBasis {
                basic,
                independent,
                scaled,
                scale,
            });
        }
    }
    None
}
