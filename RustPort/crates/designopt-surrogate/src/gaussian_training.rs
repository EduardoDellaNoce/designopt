//! Exact built-in training covariance in the factorization's column-major storage.
//!
//! Stationary kernels depend on absolute coordinate differences. Reversing a pair changes only signs.
//! Stable Euclidean reductions therefore give identical covariance bits for either pair direction.
//! Each pair retains coordinate order and the original half-plus-half symmetry average.
//! Interleaving eight independent pairs exposes parallel arithmetic without changing any pair's reduction.
//! Custom covariance callbacks use the original full-matrix evaluator and its validation.

use super::{GaussianProcessOptions, kernel_from_distance, scaled_difference};
use nalgebra::DMatrix;
use ndarray::{ArrayView1, ArrayView2};

/// Evaluate symmetric built-in covariance for finite training rows and positive aligned length scales.
/// Return the same full matrix as checked self covariance, including subnormal symmetry rounding.
/// The caller validates options and fitted coordinates before this private operation.
pub(super) fn builtin_covariance(
    samples: ArrayView2<'_, f64>,
    scales: ArrayView1<'_, f64>,
    options: &GaussianProcessOptions,
) -> DMatrix<f64> {
    let rows = samples.nrows();
    let signal_variance = options
        .signal_standard_deviation
        .expect("resolved built-in signal")
        .powi(2);
    let mut covariance = DMatrix::zeros(rows, rows);
    for column in 0..rows {
        covariance[(column, column)] = signal_variance;
        for start in (column + 1..rows).step_by(8) {
            let count = (rows - start).min(8);
            let mut distances = [0.0_f64; 8];
            for coordinate in 0..samples.ncols() {
                let right = samples[(column, coordinate)];
                let scale = scales[coordinate];
                for lane in 0..count {
                    distances[lane] = distances[lane].hypot(scaled_difference(
                        samples[(start + lane, coordinate)],
                        right,
                        scale,
                    ));
                }
            }
            for (lane, &distance) in distances.iter().enumerate().take(count) {
                let row = start + lane;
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
            }
        }
    }
    covariance
}
