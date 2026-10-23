//! Dense linear algebra with explicit finite-result checks.

use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView2};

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
