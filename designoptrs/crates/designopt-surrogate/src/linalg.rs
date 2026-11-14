//! Dense linear algebra with explicit finite-result checks.

use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView2, Axis, Slice};

/// Query rows of one prediction block of the matrix-product models (kernel ridge, radial basis, polynomial).
/// A block of 16 384 rows and 200 centers needs 26 MB of kernel values, instead of 1.6 GB for a pool of
/// one million rows. The block size changes no value: every row is computed by the same operations.
pub(crate) const PREDICTION_BLOCK_ROWS: usize = 16_384;

/// Return the contiguous row ranges of `rows` query rows in blocks of at most `block_rows` rows.
/// Zero rows give one empty range, so a model still validates and shapes an empty query batch.
pub(crate) fn row_blocks(rows: usize, block_rows: usize) -> Vec<std::ops::Range<usize>> {
    if rows == 0 {
        return std::iter::once(0..0).collect();
    }
    let block_rows = block_rows.max(1);
    (0..rows)
        .step_by(block_rows)
        .map(|start| start..start.saturating_add(block_rows).min(rows))
        .collect()
}

/// Predict sample-major query rows block by block and write the block means into one result.
///
/// Inputs: the query rows, the output count, the block size, and `block`, which maps a contiguous row block
/// to its finite means (block rows by outputs). Output: the means of all rows, in row order.
/// The first block error is returned. One prediction request stays one call for the caller's counters.
///
/// Theory: a matrix product computes each output row from its own query row only, with the same operation
/// order whatever the other rows are. Blocking therefore keeps every value and bounds the temporary
/// per-call arrays by the block size instead of the query count. A bitwise comparison of 40 000-row pools
/// against row chunks of 1 to 20 000 rows confirmed this for the three models that use this helper.
pub(crate) fn predict_in_blocks(
    samples: ArrayView2<'_, f64>,
    outputs: usize,
    block_rows: usize,
    mut block: impl FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
) -> Result<Array2<f64>> {
    let ranges = row_blocks(samples.nrows(), block_rows);
    if ranges.len() == 1 {
        return block(samples);
    }
    let mut mean = Array2::zeros((samples.nrows(), outputs));
    for range in ranges {
        let rows = Slice::from(range.clone());
        let values = block(samples.slice_axis(Axis(0), rows))?;
        if values.dim() != (range.len(), outputs) {
            return Err(DesignOptError::Numerical(
                "a prediction block has an unexpected shape".into(),
            ));
        }
        mean.slice_axis_mut(Axis(0), rows).assign(&values);
    }
    Ok(mean)
}

/// Copy a sample-major ndarray into a nalgebra dense matrix without assuming memory layout.
pub(crate) fn dense(x: ArrayView2<'_, f64>) -> DMatrix<f64> {
    DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| x[[i, j]])
}

/// Copy a dense matrix into a sample-major ndarray.
pub(crate) fn array(x: &DMatrix<f64>) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), x.ncols()), |(i, j)| x[(i, j)])
}

/// Solve possibly rectangular least squares by singular value decomposition (SVD).
/// Return minimum-norm coefficients and the numerical rank. Reject nonfinite results.
/// Singular values below epsilon times the larger matrix dimension times the largest value are discarded.
pub(crate) fn least_squares(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    relative_tolerance: Option<f64>,
) -> Result<(DMatrix<f64>, usize)> {
    if a.nrows() != b.nrows()
        || a.ncols() == 0
        || a.nrows() == 0
        || !a.iter().chain(b.iter()).all(|v| v.is_finite())
    {
        return Err(DesignOptError::Numerical(
            "least-squares arrays must be finite and have compatible nonempty dimensions".into(),
        ));
    }
    let svd = a.clone().svd(true, true);
    let maximum = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let threshold =
        relative_tolerance.unwrap_or(f64::EPSILON * a.nrows().max(a.ncols()) as f64) * maximum;
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&s| s > threshold)
        .count();
    let solution = svd
        .solve(b, threshold)
        .map_err(|e| DesignOptError::Numerical(format!("least-squares solve failed: {e}")))?;
    if !solution.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "least-squares coefficients are not finite".into(),
        ));
    }
    Ok((solution, rank))
}
