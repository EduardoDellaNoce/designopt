//! Built-in training covariance in the factorization's column-major storage.
//!
//! Stationary kernels depend on absolute coordinate differences. Reversing a pair changes only signs,
//! so every distance reduction below gives identical bits for either pair direction.
//! Each pair distance is a direct sum of squares when every square is a normal float and the sum is finite.
//! Otherwise the pair uses the stable `hypot` fold, which keeps subnormal and huge differences accurate.
//! This is the guarded distance of prediction (`prediction_kernel`), so a query at a training row gets the
//! covariance value that the fit used before its symmetry average. A direct square costs one multiplication
//! per coordinate instead of one `hypot` call.
//! Each pair retains coordinate order and the original half-plus-half symmetry average.
//! Interleaving eight independent pairs exposes parallel arithmetic without changing any pair's reduction.
//! The scaled pair distances are returned too, so the likelihood gradient reuses them without recomputation.
//! Custom covariance callbacks use the original full-matrix evaluator and its validation.

use super::{
    GaussianProcessOptions, kernel_from_distance, scaled_difference, stable_scaled_distance,
};
use nalgebra::DMatrix;
use ndarray::{ArrayView1, ArrayView2};

/// Evaluate symmetric built-in covariance for finite training rows and positive aligned length scales.
/// Return the full covariance matrix, with the half-plus-half symmetry rounding of checked self covariance.
/// Also return the symmetric matrix of scaled Euclidean pair distances, with a zero diagonal.
/// The distances use the guarded sum of squares of the module documentation.
/// The caller validates options and fitted coordinates before this private operation.
pub(super) fn builtin_covariance(
    samples: ArrayView2<'_, f64>,
    scales: ArrayView1<'_, f64>,
    options: &GaussianProcessOptions,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let rows = samples.nrows();
    let signal_variance = options
        .signal_standard_deviation
        .expect("resolved built-in signal")
        .powi(2);
    let mut covariance = DMatrix::zeros(rows, rows);
    let mut pair_distances = DMatrix::zeros(rows, rows);
    for column in 0..rows {
        covariance[(column, column)] = signal_variance;
        for start in (column + 1..rows).step_by(8) {
            let count = (rows - start).min(8);
            let mut squared = [0.0_f64; 8];
            let mut direct = [true; 8];
            for coordinate in 0..samples.ncols() {
                let right = samples[(column, coordinate)];
                let scale = scales[coordinate];
                for lane in 0..count {
                    let difference =
                        scaled_difference(samples[(start + lane, coordinate)], right, scale);
                    let term = difference * difference;
                    // An overflowing, subnormal, or underflowed square would lose accuracy in the direct sum.
                    direct[lane] &=
                        term.is_finite() && (difference == 0.0 || term >= f64::MIN_POSITIVE);
                    squared[lane] += term;
                }
            }
            for lane in 0..count {
                let row = start + lane;
                let distance = if direct[lane] && squared[lane].is_finite() {
                    squared[lane].sqrt()
                } else {
                    stable_scaled_distance(samples.row(row), samples.row(column), scales)
                };
                let value = signal_variance
                    * kernel_from_distance(
                        options.kernel,
                        samples.row(row),
                        samples.row(column),
                        scales,
                        options.rational_quadratic_alpha,
                        distance,
                    );
                // Multiplication by one half can round a subnormal covariance before addition.
                let average = 0.5 * value + 0.5 * value;
                covariance[(row, column)] = average;
                covariance[(column, row)] = average;
                pair_distances[(row, column)] = distance;
                pair_distances[(column, row)] = distance;
            }
        }
    }
    (covariance, pair_distances)
}
