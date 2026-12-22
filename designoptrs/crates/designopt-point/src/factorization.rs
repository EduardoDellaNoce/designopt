//! Symmetric indefinite systems and the trust-region secular equation.
//!
//! The inertia of a real symmetric matrix counts its positive, negative and zero eigenvalues.
//! For example, a negative eigenvalue identifies a direction of negative curvature in a Hessian.
//! Symmetric elimination preserves inertia by Sylvester's law of inertia. It reduces the matrix
//! to a block diagonal matrix D, where each block is a pivot.
//!
//! Bunch and Kaufman (1977) compare a diagonal element with the largest off-diagonal entry
//! in its column. If necessary, they also inspect the row of that entry. A large enough
//! diagonal element can serve as a scalar pivot. Otherwise the two indices form a pivot
//! with negative determinant, hence one eigenvalue of each sign. This choice limits growth
//! in the remaining matrix and works even when every diagonal element is zero.
//! An all-zero column gives a zero pivot and needs no elimination.
//!
//! In the trust-region method of Moré and Sorensen (1983), the shift λ changes the step p
//! through `(B + λI) p = -g`, with Hessian B and gradient g. When the shifted matrix is
//! positive definite, its Cholesky factor L gives `B + λI = L Lᵀ`. The secular equation
//! `1 / norm(p) - 1 / radius = 0` places the step on the sphere. Differentiating the linear
//! system gives `dp/dλ = -(B + λI)⁻¹ p`. A triangular solve then gives the derivative of
//! the secular equation for a Newton step. The singular endpoint requires separate treatment.
//!
//! ```
//! use designopt_point::bunch_kaufman;
//! use ndarray::array;
//!
//! let factors = bunch_kaufman(array![[0., 2.], [2., 0.]].view())?;
//! assert_eq!(factors.inertia(), (1, 1, 0));
//! assert_eq!(factors.solve(array![4., 6.].view())?, array![3., 2.]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

/// Permuted factors of a real symmetric matrix A.
///
/// With permutation p, `A[p[i], p[j]]` is entry `(i, j)` of `lower × block_diagonal × lowerᵀ`.
/// Near singularity, rounding can change the signs of the computed pivots.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BunchKaufmanFactorization {
    permutation: Vec<usize>,
    lower: Array2<f64>,
    block_diagonal: Array2<f64>,
    inertia: (usize, usize, usize),
}

impl BunchKaufmanFactorization {
    /// Original zero-based indices in elimination order.
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }

    /// Unit lower triangular factor.
    pub fn lower(&self) -> &Array2<f64> {
        &self.lower
    }

    /// Symmetric factor D with scalar and two-by-two pivots.
    /// A nonzero subdiagonal entry joins two adjacent indices into one pivot.
    pub fn block_diagonal(&self) -> &Array2<f64> {
        &self.block_diagonal
    }

    /// Positive, negative and zero eigenvalue counts of the computed D, in that order.
    /// Only an exactly zero pivot counts as zero. This is not a numerical rank estimate.
    pub fn inertia(&self) -> (usize, usize, usize) {
        self.inertia
    }

    /// Solve `A x = rhs` for one finite right-hand side of length n in the original order.
    ///
    /// # Errors
    ///
    /// Same as [`Self::solve_matrix`] for a single column.
    pub fn solve(&self, rhs: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        Ok(self
            .solve_matrix(rhs.insert_axis(Axis(1)))?
            .remove_axis(Axis(1)))
    }

    /// Solve `A X = rhs` for an n-by-m matrix of finite right-hand sides, one per column.
    ///
    /// Returns an n-by-m matrix of solutions in the original order.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a wrong row count or a nonfinite entry.
    /// [`DesignOptError::Numerical`] for a singular pivot or arithmetic outside the f64 range.
    pub fn solve_matrix(&self, rhs: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let n = self.permutation.len();
        if rhs.nrows() != n || !rhs.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::InvalidInput(format!(
                "rhs must have {n} finite rows"
            )));
        }
        if self.inertia.2 != 0 {
            return Err(DesignOptError::Numerical(
                "cannot solve with a zero pivot".into(),
            ));
        }
        let mut work = rhs.select(Axis(0), &self.permutation);
        for (j, mut column) in work.columns_mut().into_iter().enumerate() {
            if let Err(error) = self.solve_permuted(column.view_mut()) {
                // Normalize tiny columns. In a mixed column, lift subnormals by
                // one significand if the largest entry leaves enough exponent range.
                let largest = rhs.column(j).iter().map(|x| x.abs()).fold(0.0, f64::max);
                let exponent = libm::frexp(largest).1;
                let bits = f64::MANTISSA_DIGITS as i32;
                let mut shift = (-exponent).max(bits.min(f64::MAX_EXP - exponent));
                if shift <= 0 {
                    return Err(error);
                }
                let mut retry = |shift| {
                    for (i, value) in column.iter_mut().enumerate() {
                        *value = libm::ldexp(rhs[[self.permutation[i], j]], shift);
                    }
                    self.solve_permuted(column.view_mut())
                };
                if let Err(error) = retry(shift) {
                    // A subnormal pivot can overflow the normalized solve. Leave
                    // enough exponent range to divide by the smallest subnormal.
                    shift -= bits;
                    if shift <= 0 {
                        return Err(error);
                    }
                    retry(shift)?;
                }
                for value in &mut column {
                    let original = libm::ldexp(*value, -shift);
                    if original == 0.0 && *value != 0.0 {
                        return Err(range_error("solution"));
                    }
                    *value = original;
                }
            }
        }
        let mut solution = Array2::zeros(rhs.dim());
        for (i, &original) in self.permutation.iter().enumerate() {
            solution.row_mut(original).assign(&work.row(i));
        }
        Ok(solution)
    }

    fn solve_permuted(&self, mut column: ArrayViewMut1<'_, f64>) -> Result<()> {
        let n = self.permutation.len();
        let diagonal = &self.block_diagonal;
        // Reverse both axes to use forward substitution on the transpose.
        let mut reverse = self.lower.t();
        reverse.invert_axis(Axis(0));
        reverse.invert_axis(Axis(1));
        // Forward substitution with L, then solve each independent block of D.
        substitute(self.lower.view(), column.view_mut(), false)?;
        let mut k = 0;
        while k < n {
            if k + 1 < n && diagonal[[k + 1, k]] != 0.0 {
                let (x, y) = solve_pair(diagonal, k, column[k], column[k + 1])?;
                column[k] = x;
                column[k + 1] = y;
                k += 2;
            } else {
                column[k] = solve_scalar(diagonal[[k, k]], column[k])?;
                k += 1;
            }
        }
        column.invert_axis(Axis(0));
        substitute(reverse, column, true)?;
        Ok(())
    }
}

/// Only the backward solve can keep rounded products without a later pivot amplifying the error.
fn substitute(
    lower: ArrayView2<'_, f64>,
    mut rhs: ArrayViewMut1<'_, f64>,
    backward: bool,
) -> Result<()> {
    for i in 0..rhs.len() {
        for j in 0..i {
            let a = lower[[i, j]];
            let b = rhs[j];
            let product = a * b;
            if product == 0.0 && a != 0.0 && b != 0.0 {
                return Err(range_error("triangular update"));
            }
            if !backward && product.is_subnormal() && rhs[i] - product != rhs[i] {
                // Scale the smaller factor so the rounding error itself cannot underflow.
                let (small, large) = if a.abs() < b.abs() { (a, b) } else { (b, a) };
                let scale = 2.0_f64.powi(128);
                if (small * scale).mul_add(large, -(product * scale)) != 0.0 {
                    return Err(range_error("triangular update"));
                }
            }
            rhs[i] -= product;
        }
        if !rhs[i].is_finite() {
            return Err(range_error("triangular solve"));
        }
        if lower[[i, i]] != 1.0 {
            rhs[i] = solve_scalar(lower[[i, i]], rhs[i])?;
        }
    }
    Ok(())
}

fn range_error(operation: &str) -> DesignOptError {
    DesignOptError::Numerical(format!("{operation} is outside the f64 range"))
}

fn solve_scalar(pivot: f64, rhs: f64) -> Result<f64> {
    let value = rhs / pivot;
    if !value.is_finite() || (value == 0.0 && rhs != 0.0) {
        return Err(range_error("pivot quotient"));
    }
    Ok(value)
}

fn solve_pair(d: &Array2<f64>, k: usize, first: f64, second: f64) -> Result<(f64, f64)> {
    // Scale the off-diagonal entries to one. The pivot tests guarantee |a c| < α²,
    // so the denominator stays away from zero without squaring a large or tiny pivot.
    let scale = d[[k + 1, k]];
    let a = d[[k, k]] / scale;
    let c = d[[k + 1, k + 1]] / scale;
    let u = first / scale;
    let v = second / scale;
    let denominator = 1.0 - a * c;
    let x = (v - c * u) / denominator;
    let y = (u - a * v) / denominator;
    let usable = |value: f64, zero: bool| value.is_normal() || (value == 0.0 && zero);
    if usable(a, d[[k, k]] == 0.0)
        && usable(c, d[[k + 1, k + 1]] == 0.0)
        && usable(u, first == 0.0)
        && usable(v, second == 0.0)
        && usable(c * u, c == 0.0 || u == 0.0)
        && usable(a * v, a == 0.0 || v == 0.0)
        && usable(x, v == c * u)
        && usable(y, u == a * v)
    {
        return Ok((x, y));
    }

    // A common scale can erase the smaller component. For extreme intermediates,
    // evaluate both fractions exactly and round each solution only once.
    let exact = |value| BigRational::from_float(value).ok_or_else(|| range_error("pivot input"));
    let (a, b, c) = (exact(d[[k, k]])?, exact(scale)?, exact(d[[k + 1, k + 1]])?);
    let (u, v) = (exact(first)?, exact(second)?);
    let denominator = &b * &b - &a * &c;
    if denominator.is_zero() {
        return Err(DesignOptError::Numerical(
            "singular two-by-two pivot".into(),
        ));
    }
    let component = |numerator: BigRational| {
        let value = numerator / &denominator;
        value
            .to_f64()
            .filter(|x| x.is_finite() && (*x != 0.0 || value.is_zero()))
            .ok_or_else(|| range_error("pivot solution"))
    };
    Ok((component(&b * &v - &c * &u)?, component(&b * &u - &a * &v)?))
}

/// Choose the pivot size and the index to move to its last position.
fn pivot(work: &Array2<f64>, k: usize) -> (usize, usize) {
    let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
    let mut row = k;
    let mut column_max = 0.0;
    for i in k + 1..work.nrows() {
        let entry = work[[i, k]].abs();
        if entry > column_max {
            row = i;
            column_max = entry;
        }
    }
    let diagonal = work[[k, k]].abs();
    if diagonal >= column_max || diagonal / column_max >= alpha {
        return (1, k);
    }
    let row_max = (k..work.nrows())
        .filter(|&j| j != row)
        .map(|j| work[[row, j]].abs())
        .fold(0.0, f64::max);
    if diagonal > 0.0 && diagonal / column_max >= alpha * (column_max / row_max) {
        return (1, k);
    }
    let other = work[[row, row]].abs();
    if other >= row_max || other / row_max >= alpha {
        return (1, row);
    }
    (2, row)
}

/// Factor a finite, nonempty, exactly symmetric n-by-n matrix and determine its inertia.
///
/// Singular matrices are allowed. The returned factors support repeated solves when nonsingular.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for an empty, nonsquare, asymmetric or nonfinite matrix.
/// [`DesignOptError::Numerical`] if elimination leaves the f64 range.
pub fn bunch_kaufman(matrix: ArrayView2<'_, f64>) -> Result<BunchKaufmanFactorization> {
    let n = matrix.nrows();
    if n == 0
        || matrix.ncols() != n
        || !matrix.iter().all(|v| v.is_finite())
        || matrix != matrix.t()
    {
        return Err(DesignOptError::InvalidInput(
            "matrix must be nonempty, finite, square and symmetric".into(),
        ));
    }
    let mut work = matrix.to_owned();
    let mut lower = Array2::eye(n);
    let mut diagonal = Array2::zeros((n, n));
    let mut permutation: Vec<_> = (0..n).collect();
    let (mut positive, mut negative) = (0, 0);
    let mut k = 0;
    while k < n {
        let (size, source) = pivot(&work, k);
        let end = k + size;
        let target = end - 1;
        if source != target {
            for j in k..n {
                work.swap((target, j), (source, j));
            }
            for i in k..n {
                work.swap((i, target), (i, source));
            }
            for j in 0..k {
                lower.swap((target, j), (source, j));
            }
            permutation.swap(target, source);
        }

        diagonal[[k, k]] = work[[k, k]];
        if size == 1 {
            let value = work[[k, k]];
            if value == 0.0 {
                k += 1;
                continue;
            }
            positive += usize::from(value > 0.0);
            negative += usize::from(value < 0.0);
            for i in end..n {
                lower[[i, k]] = solve_scalar(value, work[[i, k]])?;
            }
        } else {
            diagonal[[k + 1, k]] = work[[k + 1, k]];
            diagonal[[k, k + 1]] = work[[k + 1, k]];
            diagonal[[k + 1, k + 1]] = work[[k + 1, k + 1]];
            positive += 1;
            negative += 1;
            for i in end..n {
                let (x, y) = solve_pair(&diagonal, k, work[[i, k]], work[[i, k + 1]])?;
                lower[[i, k]] = x;
                lower[[i, k + 1]] = y;
            }
        }

        // Eliminate the pivot. Mirror the lower triangle of the Schur complement.
        for i in end..n {
            for j in end..=i {
                let mut update = 0.0;
                let mut lost_term = false;
                for l in k..end {
                    let product = lower[[i, l]] * work[[j, l]];
                    lost_term |= product == 0.0 && lower[[i, l]] != 0.0 && work[[j, l]] != 0.0;
                    update += product;
                }
                let value = work[[i, j]] - update;
                if !value.is_finite() || (update == 0.0 && lost_term) {
                    return Err(range_error("Schur complement"));
                }
                work[[i, j]] = value;
                work[[j, i]] = value;
            }
        }
        k = end;
    }
    Ok(BunchKaufmanFactorization {
        permutation,
        lower,
        block_diagonal: diagonal,
        inertia: (positive, negative, n - positive - negative),
    })
}

/// Evaluate the trust-region secular equation and its derivative with respect to the shift.
///
/// `step` is the finite nonzero solution p of the shifted system. `lower_cholesky` is its
/// finite lower triangular Cholesky factor L with positive diagonal. The trust radius must
/// be positive and finite. Returns `1 / norm(p) - 1 / radius` and `norm(L⁻¹ p)² / norm(p)³`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for an invalid step, factor or radius.
/// [`DesignOptError::Numerical`] if the triangular solve, norm, residual or positive derivative
/// leaves the f64 range.
pub fn trust_region_secular_equation(
    step: ArrayView1<'_, f64>,
    lower_cholesky: ArrayView2<'_, f64>,
    radius: f64,
) -> Result<(f64, f64)> {
    let n = step.len();
    if !radius.is_finite() || radius <= 0.0 {
        return Err(DesignOptError::InvalidInput(
            "radius must be positive and finite".into(),
        ));
    }
    if !step.iter().all(|x| x.is_finite()) || step.iter().all(|x| *x == 0.0) {
        return Err(DesignOptError::InvalidInput(
            "step must be finite and nonzero".into(),
        ));
    }
    if lower_cholesky.dim() != (n, n)
        || lower_cholesky
            .indexed_iter()
            .any(|((i, j), &v)| !v.is_finite() || (i < j && v != 0.0) || (i == j && v <= 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "lower_cholesky must match step and have a positive diagonal and zeros above it".into(),
        ));
    }
    let length = step.iter().copied().fold(0.0, f64::hypot);
    let residual = ((radius - length) / length.max(radius)) / length.min(radius);
    if !residual.is_finite() || (residual == 0.0 && length != radius) {
        return Err(range_error("secular residual"));
    }
    // If normalization loses a component, solve first and normalize the norm instead.
    let mut scaled = &step / length;
    let lost = scaled.iter().zip(step).any(|(&x, &original)| {
        // A subnormal quotient can round back to the original component. Scale both
        // terms by an exact power of two so even the low bits of the product survive.
        if x.is_subnormal() {
            let scale = 2.0_f64.powi(128);
            (x * scale).mul_add(length, -(original * scale)) != 0.0
        } else {
            x == 0.0 && original != 0.0
        }
    });
    let norm = if lost || substitute(lower_cholesky, scaled.view_mut(), false).is_err() {
        scaled.assign(&step);
        substitute(lower_cholesky, scaled.view_mut(), false)?;
        scaled.iter().copied().fold(0.0, f64::hypot) / length
    } else {
        scaled.iter().copied().fold(0.0, f64::hypot)
    };
    let ratio = norm / length.sqrt();
    let derivative = ratio * ratio;
    if !derivative.is_finite() || derivative <= 0.0 {
        return Err(range_error("secular derivative"));
    }
    Ok((residual, derivative))
}
