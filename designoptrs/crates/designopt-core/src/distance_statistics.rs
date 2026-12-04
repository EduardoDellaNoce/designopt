//! Distance parameters estimated from a point population.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use super::{DistanceMetric, PreparedDistanceMetric, cholesky_factor};
use crate::{DesignOptError, Result};

/// A metric whose parameters [`PreparedDistanceMetric::from_population`] estimates from all points of an operation.
///
/// The serialized names are `seuclidean` and `mahalanobis`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StatisticalDistance {
    /// Standardized Euclidean distance with the unbiased sample variances of the population.
    #[serde(rename = "seuclidean")]
    StandardizedEuclidean,
    /// Mahalanobis distance with the inverse of the unbiased sample covariance of the population.
    Mahalanobis,
}

impl PreparedDistanceMetric {
    /// Estimate the parameters of `metric` from the finite population rows and prepare the metric.
    ///
    /// Variance and covariance use the unbiased divisor `n - 1`; fewer than two rows give zero estimates. The
    /// estimate centers and scales the coordinates first, so a large common offset loses no accuracy. Normalize the
    /// coordinates before this call, then reuse the metric for every comparison. Width zero gives empty parameters
    /// and zero distances, also without rows.
    ///
    /// For Mahalanobis distance, a symmetric Jacobi eigensolver decomposes the covariance; a refinement pass
    /// relative to the diagonal resolves weak correlations. The transform keeps every direction: each positive
    /// eigenvalue contributes its reciprocal. The Euclidean norm of the transformed difference is the distance.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] for a nonfinite value, a zero variance (standardized Euclidean), or a
    ///   covariance or inverse that fails the checks of [`new`](Self::new). An invalid estimate never selects
    ///   another metric; choose Euclidean distance explicitly if needed.
    /// - [`DesignOptError::Numerical`] when a statistic or an inverse parameter is not representable, or the
    ///   eigensolver does not converge.
    pub fn from_population(
        samples: ArrayView2<'_, f64>,
        metric: StatisticalDistance,
    ) -> Result<Self> {
        let dimension = samples.ncols();
        if samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "statistical distance preparation requires finite population rows".into(),
            ));
        }
        let covariance = pooled_covariance(
            samples,
            metric == StatisticalDistance::StandardizedEuclidean,
        )?;
        if metric == StatisticalDistance::StandardizedEuclidean {
            let variance = covariance.diag().to_owned();
            if variance.iter().any(|value| *value <= 0.0) {
                return Err(DesignOptError::InvalidInput(
                    "standardized Euclidean distance has a singular pooled variance; choose an explicit metric such as Euclidean".into(),
                ));
            }
            return Self::new(
                DistanceMetric::StandardizedEuclidean { variance },
                dimension,
            );
        }
        mahalanobis_factor(&covariance, dimension, "pooled covariance")?;
        let (eigenvalues, eigenvectors) = symmetric_eigen(&covariance)?;
        let mut transform = Array2::<f64>::zeros((dimension, dimension));
        let mut inverse_covariance = Array2::<f64>::zeros((dimension, dimension));
        for direction in 0..dimension {
            let eigenvalue = eigenvalues[direction];
            if eigenvalue <= 0.0 {
                return Err(DesignOptError::Numerical(
                    "positive-definite pooled covariance has an unresolved nonpositive eigenvalue"
                        .into(),
                ));
            }
            let inverse = 1.0 / eigenvalue;
            if !inverse.is_finite() {
                return Err(DesignOptError::Numerical(
                    "pooled inverse covariance is outside the finite numerical range".into(),
                ));
            }
            for row in 0..dimension {
                transform[(row, direction)] = eigenvectors[(row, direction)] * inverse.sqrt();
                for column in 0..dimension {
                    inverse_covariance[(row, column)] += eigenvectors[(row, direction)]
                        * eigenvectors[(column, direction)]
                        * inverse;
                }
            }
        }
        if inverse_covariance
            .iter()
            .chain(transform.iter())
            .any(|value| !value.is_finite())
        {
            return Err(DesignOptError::Numerical(
                "pooled inverse covariance reconstruction is not finite".into(),
            ));
        }
        mahalanobis_factor(&inverse_covariance, dimension, "pooled inverse covariance")?;
        Ok(Self {
            dimension,
            metric: DistanceMetric::Mahalanobis { inverse_covariance },
            transform: Some(transform),
            standard_deviations: None,
        })
    }

    /// Return the metric with its supplied or estimated parameters.
    pub fn metric(&self) -> &DistanceMetric {
        &self.metric
    }
}

/// Validate a dimension-matching Mahalanobis matrix and return its lower Cholesky factor.
/// Finite matrices use one global symmetry tolerance: `100 * spacing(max(abs(matrix)))`.
/// Cholesky requires positive definiteness. Reciprocal 1-norm condition must exceed `100 * EPSILON`.
/// Empty matrices return an empty factor. `name` identifies the supplied or pooled matrix in input errors.
/// Condition calculations scale all entries together; this preserves condition while extending the finite norm range.
/// Lower-upper factorization with row pivoting inverts the full matrix, including tolerated asymmetry.
/// The unscaled Cholesky arithmetic remains unchanged for the stored distance transform.
pub(super) fn mahalanobis_factor(
    matrix: &Array2<f64>,
    dimension: usize,
    name: &str,
) -> Result<Array2<f64>> {
    if matrix.dim() != (dimension, dimension) || matrix.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be finite and dimension-matching",
        )));
    }
    if dimension == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    let scale = matrix.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let tolerance = 100.0 * (scale.next_up() - scale);
    for row in 0..dimension {
        for column in 0..row {
            if (matrix[(row, column)] - matrix[(column, row)]).abs() > tolerance {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be symmetric"
                )));
            }
        }
    }
    let factor = cholesky_factor(matrix).map_err(|error| match error {
        DesignOptError::InvalidInput(_) => DesignOptError::InvalidInput(format!(
            "{name} must be positive definite with a finite Cholesky factorization; choose an explicit metric such as Euclidean",
        )),
        other => other,
    })?;
    let scaled = DMatrix::from_fn(dimension, dimension, |row, column| {
        matrix[(row, column)] / scale
    });
    let norm = matrix_one_norm(&scaled);
    let inverse = scaled
        .lu()
        .try_inverse()
        .ok_or_else(|| DesignOptError::InvalidInput(format!("{name} is ill-conditioned")))?;
    let reciprocal_condition = (1.0 / norm) / matrix_one_norm(&inverse);
    if !reciprocal_condition.is_finite() || reciprocal_condition <= 100.0 * f64::EPSILON {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} is ill-conditioned; reciprocal 1-norm condition must exceed 100 * EPSILON",
        )));
    }
    Ok(factor)
}

/// Return the largest absolute column sum of a nonempty matrix, or infinity for nonfinite inverse entries.
/// This induced 1-norm defines the matrix condition number together with the inverse matrix's norm.
fn matrix_one_norm(matrix: &DMatrix<f64>) -> f64 {
    if matrix.iter().any(|value| !value.is_finite()) {
        return f64::INFINITY;
    }
    matrix
        .column_iter()
        .map(|column| column.iter().map(|value| value.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Estimate finite symmetric covariance with the unbiased divisor, using centered scaled coordinate differences.
/// `diagonal_only` skips unused cross-covariances for standardized Euclidean preparation.
/// Zero and one row return zero estimates. Unrepresentable differences or covariance entries return numerical errors.
fn pooled_covariance(samples: ArrayView2<'_, f64>, diagonal_only: bool) -> Result<Array2<f64>> {
    let dimension = samples.ncols();
    let mut covariance = Array2::<f64>::zeros((dimension, dimension));
    if samples.nrows() < 2 {
        return Ok(covariance);
    }
    let mut centered = Array2::<f64>::zeros(samples.raw_dim());
    let mut scales = Array1::<f64>::zeros(dimension);
    for coordinate in 0..dimension {
        let origin = samples[(0, coordinate)];
        for row in 0..samples.nrows() {
            let difference = samples[(row, coordinate)] - origin;
            if !difference.is_finite() {
                return Err(DesignOptError::Numerical(
                    "pooled coordinate spread is not representable".into(),
                ));
            }
            centered[(row, coordinate)] = difference;
            scales[coordinate] = scales[coordinate].max(difference.abs());
        }
        if scales[coordinate] == 0.0 {
            continue;
        }
        let mean: f64 = centered
            .column(coordinate)
            .iter()
            .map(|value| (value / scales[coordinate]) / samples.nrows() as f64)
            .sum();
        for value in centered.column_mut(coordinate) {
            *value = *value / scales[coordinate] - mean;
        }
    }
    for row in 0..dimension {
        for column in 0..=row {
            if diagonal_only && column != row {
                continue;
            }
            let normalized: f64 = centered
                .column(row)
                .iter()
                .zip(centered.column(column))
                .map(|(first, second)| first * second / (samples.nrows() - 1) as f64)
                .sum();
            let value = (normalized * scales[row]) * scales[column];
            if !value.is_finite()
                || (normalized != 0.0
                    && scales[row] != 0.0
                    && scales[column] != 0.0
                    && value == 0.0)
            {
                return Err(DesignOptError::Numerical(
                    "pooled covariance is outside the representable numerical range".into(),
                ));
            }
            covariance[(row, column)] = value;
            covariance[(column, row)] = value;
        }
    }
    Ok(covariance)
}

/// Resolve finite symmetric covariance into eigenvalues and orthonormal eigenvector columns.
/// Cyclic Jacobi rotations remove off-diagonal entries. A finite sweep cap diagnoses nonconvergence.
/// Input covariance already passed positive-definite and condition checks. No estimated direction is truncated.
/// Original global-tolerance sweeps run first. Relative-diagonal refinement then resolves small covariance blocks.
/// Its threshold scales with both diagonal roots, so a small global residual cannot erase a meaningful local correlation.
/// Unrepresentable eigenvalue rescaling returns a numerical error.
fn symmetric_eigen(matrix: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
    let dimension = matrix.nrows();
    let scale = matrix.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let mut vectors = Array2::<f64>::eye(dimension);
    if scale == 0.0 {
        return Ok((Array1::zeros(dimension), vectors));
    }
    let mut work = matrix.mapv(|value| value / scale);
    let tolerance = f64::EPSILON * dimension as f64;
    let mut refine_weak_directions = false;
    for _ in 0..64 {
        let mut resolved = true;
        for first in 0..dimension {
            for second in first + 1..dimension {
                let threshold = if refine_weak_directions {
                    tolerance
                        * work[(first, first)].abs().sqrt()
                        * work[(second, second)].abs().sqrt()
                } else {
                    tolerance
                };
                resolved &= work[(first, second)].abs() <= threshold;
            }
        }
        if resolved && !refine_weak_directions {
            refine_weak_directions = true;
            continue;
        }
        if resolved {
            let values = work.diag().mapv(|value| value * scale);
            if values
                .iter()
                .zip(work.diag())
                .any(|(value, raw)| *value == 0.0 && *raw != 0.0)
            {
                return Err(DesignOptError::Numerical(
                    "pooled covariance eigenvalue underflowed during rescaling".into(),
                ));
            }
            if values.iter().any(|value| !value.is_finite()) {
                break;
            }
            return Ok((values, vectors));
        }
        for first in 0..dimension {
            for second in first + 1..dimension {
                let off = work[(first, second)];
                let threshold = if refine_weak_directions {
                    tolerance
                        * work[(first, first)].abs().sqrt()
                        * work[(second, second)].abs().sqrt()
                } else {
                    tolerance
                };
                if off.abs() <= threshold {
                    continue;
                }
                let delta = (work[(second, second)] - work[(first, first)]) * 0.5;
                let tangent = if delta == 0.0 {
                    1.0
                } else {
                    off / (delta + delta.signum() * delta.hypot(off))
                };
                let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
                let sine = tangent * cosine;
                work[(first, first)] -= tangent * off;
                work[(second, second)] += tangent * off;
                work[(first, second)] = 0.0;
                work[(second, first)] = 0.0;
                for row in 0..dimension {
                    if row != first && row != second {
                        let a = work[(row, first)];
                        let b = work[(row, second)];
                        work[(row, first)] = cosine * a - sine * b;
                        work[(first, row)] = work[(row, first)];
                        work[(row, second)] = sine * a + cosine * b;
                        work[(second, row)] = work[(row, second)];
                    }
                    let a = vectors[(row, first)];
                    let b = vectors[(row, second)];
                    vectors[(row, first)] = cosine * a - sine * b;
                    vectors[(row, second)] = sine * a + cosine * b;
                }
            }
        }
    }
    Err(DesignOptError::Numerical(
        "pooled covariance eigensolve did not reach its finite accuracy target".into(),
    ))
}
