//! Cholesky factorization of covariance and kernel matrices, in safe Rust.
//!
//! Behavior: [`cholesky`] factors a square symmetric matrix `A` into `A = L L^T`, with `L` lower triangular.
//! It returns the same stored matrix, bit for bit, as `nalgebra::linalg::Cholesky::new`, and it fails for
//! the same matrices. It only reads the lower triangle and keeps the input values in the strict upper triangle.
//! It is faster for every size that the Gaussian process and kernel ridge use, because it reuses each loaded
//! factor entry several times.
//!
//! Theory: the entries of `L` are `l_jj = sqrt(a_jj - sum_{k<j} l_jk^2)` and
//! `l_ij = (a_ij - sum_{k<j} l_ik l_jk) / l_jj` for `i > j`. The column algorithm of nalgebra subtracts the
//! products from `a_ij` one at a time, in increasing `k`, and then divides by the pivot `l_jj`.
//! Floating-point subtraction is not associative, so this order fixes the rounding of every entry.
//! Any loop order that keeps, for each entry, the order of its subtractions gives the same bits.
//! Two reorderings use that freedom:
//! - Column panels. The columns are factored in panels of [`PANEL`] columns. Before a panel is factored,
//!   the products of all earlier columns are subtracted from every panel entry. Each earlier column is then
//!   read once per panel instead of once per column. This is a left-looking blocked factorization.
//! - Register tiles. During that subtraction, a tile of [`TILE`] rows by [`TILE`] columns of the panel stays
//!   in registers while `k` runs over the earlier columns. Each step loads `2 * TILE` factor entries for
//!   `TILE * TILE` multiply-subtracts. The plain column algorithm loads two values and stores one for each.
//!
//! The decisions are the same too. The factorization stops at the first pivot `d` that is zero, negative,
//! or NaN, which is the test of `Cholesky::new`. With the same bits, the same pivot fails first.
//! The method does not pivot and does not estimate the condition number. A successful factorization does
//! not prove that the matrix is well conditioned.

use nalgebra::{DMatrix, Dyn, linalg::Cholesky};

/// Columns of one panel. Sixteen columns gave the shortest times in a release measurement for 20 to 1200 rows.
const PANEL: usize = 16;

/// Rows and columns of one register tile. A 4 by 4 tile fits the 16 vector registers of the baseline x86-64 target.
const TILE: usize = 4;

/// Return the Cholesky factor of a square symmetric matrix, or `None` when a pivot is zero, negative, or NaN.
///
/// Input: a square matrix whose lower triangle holds the matrix to factor. The strict upper triangle is
/// not read. Output: the factor in nalgebra's form, with `L` in the lower triangle and the input values in the
/// strict upper triangle, exactly as `Cholesky::new` returns it. See the module documentation for the method.
///
/// # Panics
///
/// Panics when the matrix is not square, as `Cholesky::new` does.
pub(crate) fn cholesky(mut matrix: DMatrix<f64>) -> Option<Cholesky<f64, Dyn>> {
    assert!(matrix.is_square(), "The input matrix must be square.");
    let n = matrix.nrows();
    let data = matrix.as_mut_slice();
    for start in (0..n).step_by(PANEL) {
        let end = (start + PANEL).min(n);
        // Column-major storage: the factored columns come first, then the columns of this panel.
        let (factored, rest) = data.split_at_mut(start * n);
        let panel = &mut rest[..(end - start) * n];
        subtract_factored_columns(factored, panel, n, start);
        factor_panel(panel, n, start)?;
    }
    Some(Cholesky::pack_dirty(matrix))
}

/// Subtract the products of the factored columns `0..start` from every lower entry of the panel.
/// `factored` holds those columns and `panel` the panel columns `start..`, both column-major with `n` rows.
/// Full tiles use registers; the rows and columns that do not fill a tile use the scalar loop.
/// Every entry receives its subtractions in increasing column order `k`.
fn subtract_factored_columns(factored: &[f64], panel: &mut [f64], n: usize, start: usize) {
    if start == 0 {
        return;
    }
    let width = panel.len() / n;
    let mut first_column = 0;
    while first_column + TILE <= width {
        // The first tile of a column group holds the diagonal, so its rows start at the group's first column.
        let mut first_row = start + first_column;
        while first_row + TILE <= n {
            subtract_tile(factored, panel, n, start, first_row, first_column);
            first_row += TILE;
        }
        for column in first_column..first_column + TILE {
            subtract_entries(
                factored,
                panel,
                n,
                start,
                column,
                first_row.max(start + column),
            );
        }
        first_column += TILE;
    }
    for column in first_column..width {
        subtract_entries(factored, panel, n, start, column, start + column);
    }
}

/// Subtract the products of the factored columns from one register tile: rows `first_row..first_row + TILE`
/// of the panel columns `first_column..first_column + TILE`. Entries above the diagonal are computed but
/// not stored, so the strict upper triangle keeps its input values.
fn subtract_tile(
    factored: &[f64],
    panel: &mut [f64],
    n: usize,
    start: usize,
    first_row: usize,
    first_column: usize,
) {
    let matrix_column = start + first_column;
    let mut tile = [[0.0_f64; TILE]; TILE];
    for (offset, values) in tile.iter_mut().enumerate() {
        let first = (first_column + offset) * n + first_row;
        values.copy_from_slice(&panel[first..first + TILE]);
    }
    for column in factored.chunks_exact(n) {
        let rows = &column[first_row..first_row + TILE];
        let columns = &column[matrix_column..matrix_column + TILE];
        for (values, &right) in tile.iter_mut().zip(columns) {
            for (value, &left) in values.iter_mut().zip(rows) {
                *value -= left * right;
            }
        }
    }
    for (offset, values) in tile.iter().enumerate() {
        for (row_offset, &value) in values.iter().enumerate() {
            if first_row + row_offset >= matrix_column + offset {
                panel[(first_column + offset) * n + first_row + row_offset] = value;
            }
        }
    }
}

/// Subtract the products of the factored columns from rows `first_row..n` of panel column `column`, entry by entry.
fn subtract_entries(
    factored: &[f64],
    panel: &mut [f64],
    n: usize,
    start: usize,
    column: usize,
    first_row: usize,
) {
    let matrix_column = start + column;
    for row in first_row..n {
        let mut value = panel[column * n + row];
        for factored_column in factored.chunks_exact(n) {
            value -= factored_column[row] * factored_column[matrix_column];
        }
        panel[column * n + row] = value;
    }
}

/// Factor the panel columns after the products of the earlier columns were subtracted.
/// This is the column algorithm of nalgebra inside the panel: subtract the earlier panel columns,
/// take the square root of the pivot, and divide the entries below it. Return `None` at the first pivot
/// that is zero, negative, or NaN.
fn factor_panel(panel: &mut [f64], n: usize, start: usize) -> Option<()> {
    for offset in 0..panel.len() / n {
        let pivot_row = start + offset;
        let (done, current) = panel.split_at_mut(offset * n);
        let column = &mut current[..n];
        for previous in done.chunks_exact(n) {
            let factor = previous[pivot_row];
            for (value, &entry) in column[pivot_row..].iter_mut().zip(&previous[pivot_row..]) {
                *value -= factor * entry;
            }
        }
        let pivot = column[pivot_row];
        if pivot.is_nan() || pivot <= 0.0 {
            return None;
        }
        let root = pivot.sqrt();
        column[pivot_row] = root;
        for value in &mut column[pivot_row + 1..] {
            *value /= root;
        }
    }
    Some(())
}

#[cfg(test)]
#[path = "../tests/private/gaussian_cholesky_bits.rs"]
mod cholesky_bit_regressions;
