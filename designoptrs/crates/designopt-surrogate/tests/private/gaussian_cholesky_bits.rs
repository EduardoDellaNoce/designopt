//! Bit-identity fixtures of the tiled Cholesky factorization. Included only by the owning private module.

use super::*;

/// Return a symmetric positive definite squared-exponential kernel matrix with a small diagonal jitter.
/// The strict upper triangle holds unrelated finite values, which the factorization must neither read nor change.
/// Inputs: the size and a seed of the point coordinates. Output: an `n` by `n` matrix.
fn kernel_matrix(n: usize, seed: u64) -> DMatrix<f64> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let points: Vec<[f64; 2]> = (0..n).map(|_| [next(), next()]).collect();
    DMatrix::from_fn(n, n, |i, j| {
        if i < j {
            return 1.0e3 + (i * n + j) as f64;
        }
        let distance =
            (points[i][0] - points[j][0]).powi(2) + (points[i][1] - points[j][1]).powi(2);
        (-0.5 * distance / 0.04).exp() + if i == j { 1.0e-8 } else { 0.0 }
    })
}

/// Return true when both factorizations fail, or both succeed with the same stored bits.
fn same_factorization(matrix: &DMatrix<f64>) -> bool {
    match (Cholesky::new(matrix.clone()), cholesky(matrix.clone())) {
        (None, None) => true,
        (Some(expected), Some(actual)) => expected
            .l_dirty()
            .iter()
            .zip(actual.l_dirty().iter())
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        _ => false,
    }
}

/// The tiled factor keeps the bits of `Cholesky::new` for sizes below, at, and across tile and panel edges.
///
/// Regression: a reordered subtraction or a separate partial sum would change the factor's rounding, and
/// with it the seeded Gaussian-process likelihoods, hyperparameters, and fit diagnostics.
#[test]
fn tiled_factor_keeps_the_bits_of_the_column_algorithm() {
    for n in [0, 1, 3, 4, 5, 15, 16, 17, 21, 37, 70] {
        assert!(
            same_factorization(&kernel_matrix(n, n as u64 + 1)),
            "size {n}"
        );
    }
}

/// The tiled factorization fails for the same matrices as `Cholesky::new`: a negative, a zero, and a NaN pivot.
///
/// Regression: a changed pivot test would flip the covariance-factorization failure signal of a fit.
#[test]
fn tiled_factor_fails_at_the_same_pivots() {
    for n in [2, 19, 37] {
        let mut negative = kernel_matrix(n, 3);
        negative[(n - 1, n - 1)] = -1.0;
        let mut zero = kernel_matrix(n, 5);
        for index in 0..n {
            zero[(index, 0)] = 0.0;
        }
        let mut not_a_number = kernel_matrix(n, 7);
        not_a_number[(n - 1, n / 2)] = f64::NAN;
        for matrix in [negative, zero, not_a_number] {
            assert!(cholesky(matrix.clone()).is_none(), "size {n}");
            assert!(same_factorization(&matrix), "size {n}");
        }
    }
}
