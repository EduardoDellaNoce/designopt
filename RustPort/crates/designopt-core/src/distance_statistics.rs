//! Pooled covariance preparation fixes statistical geometry before later distance comparisons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use super::{DistanceMetric, PreparedDistanceMetric};
use crate::{DesignOptError, Result};

/// Statistical geometry estimated once from the complete participating point population.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StatisticalDistance {
    /// Divide coordinate differences by unbiased pooled standard deviations.
    StandardizedEuclidean,
    /// Account for joint coordinate variation with unbiased pooled covariance.
    Mahalanobis,
}

/// Explicit response to a singular pooled estimate or supplied Mahalanobis matrix.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DegenerateDistancePolicy {
    /// Reject singular or nonfinite population statistics.
    #[default]
    Error,
    /// Replace a singular or nonfinite estimate with Euclidean distance.
    Euclidean,
    /// For Mahalanobis only, invert resolved covariance eigenvalues and discard unresolved directions.
    /// Also permit an authoritative positive-semidefinite inverse covariance without inverting it again.
    Pseudoinverse,
}

impl PreparedDistanceMetric {
    /// Prepare supplied distance parameters with an explicit policy for semidefinite Mahalanobis geometry.
    ///
    /// Parameters remain authoritative. `Error` and `Euclidean` retain the strict `new` contract;
    /// neither replaces invalid supplied variances or inverse covariance with a fallback.
    /// `Pseudoinverse` additionally permits a finite symmetric positive-semidefinite inverse covariance.
    /// Its zero eigenvalues contribute zero distance. Negative eigenvalues remain invalid.
    /// Other metric kinds use the strict constructor unchanged.
    ///
    /// The supplied matrix is already an inverse covariance; this method never inverts it again.
    /// A symmetric eigensolve expresses it as `U * diag(eigenvalues) * U.transpose()`.
    /// The stored transform uses `U * diag(sqrt(eigenvalues))`, so its Euclidean norm gives the quadratic-form distance.
    /// Positive eigenvalues are not removed using the estimated-covariance rank threshold.
    /// Unrepresentable scaling or nonzero transform products return numerical errors, instead of false zero distances.
    pub fn new_with_policy(
        metric: DistanceMetric,
        dimension: usize,
        policy: DegenerateDistancePolicy,
    ) -> Result<Self> {
        if policy != DegenerateDistancePolicy::Pseudoinverse {
            return Self::new(metric, dimension);
        }
        let DistanceMetric::Mahalanobis { inverse_covariance } = &metric else {
            return Self::new(metric, dimension);
        };
        if inverse_covariance.dim() != (dimension, dimension)
            || inverse_covariance.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "inverse covariance must be finite and dimension-matching".into(),
            ));
        }
        for row in 0..dimension {
            for column in 0..row {
                let a = inverse_covariance[(row, column)];
                let b = inverse_covariance[(column, row)];
                if (a - b).abs() > 1e-12 * a.abs().max(b.abs()) {
                    return Err(DesignOptError::InvalidInput(
                        "inverse covariance must be symmetric".into(),
                    ));
                }
            }
        }
        let scale = inverse_covariance
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        if scale != 0.0
            && inverse_covariance
                .iter()
                .any(|value| *value != 0.0 && *value / scale == 0.0)
        {
            return Err(DesignOptError::Numerical(
                "supplied inverse covariance loses a nonzero entry during eigensolve scaling"
                    .into(),
            ));
        }
        let (eigenvalues, eigenvectors) = symmetric_eigen(inverse_covariance, true)?;
        if eigenvalues.iter().any(|value| *value < 0.0) {
            return Err(DesignOptError::InvalidInput(
                "supplied inverse covariance must be positive semidefinite under the pseudoinverse policy".into(),
            ));
        }
        let mut transform = Array2::<f64>::zeros((dimension, dimension));
        for direction in 0..dimension {
            let root = eigenvalues[direction].sqrt();
            for row in 0..dimension {
                let component = eigenvectors[(row, direction)];
                let value = component * root;
                if !value.is_finite() || (value == 0.0 && component != 0.0 && root != 0.0) {
                    return Err(DesignOptError::Numerical(
                        "supplied inverse covariance has an unrepresentable transform product"
                            .into(),
                    ));
                }
                transform[(row, direction)] = value;
            }
        }
        Ok(Self {
            dimension,
            metric,
            transform: Some(transform),
        })
    }

    /// Estimate and prepare a fixed statistical distance from finite sample-major population rows.
    ///
    /// At least one coordinate is required. Zero or one row gives zero, singular statistics.
    /// Variance and covariance use the unbiased `row_count - 1` divisor.
    /// Apply any coordinate normalization before this call. Reuse the returned metric for every later comparison.
    /// `Error` rejects singular estimates. `Euclidean` selects an explicit fallback.
    /// `Pseudoinverse` supports singular Mahalanobis covariance, but cannot repair zero coordinate variances.
    /// Supplied parameters remain authoritative through `new` or the explicit `new_with_policy` constructor.
    ///
    /// A symmetric Jacobi eigensolver resolves covariance directions without an external linear algebra runtime.
    /// Relative rank tolerance is `EPSILON * dimension`. Pseudoinverse truncation also applies a `1e-15` floor.
    /// Discarded covariance directions contribute zero distance, so a pseudoinverse defines a seminorm.
    /// The effective metric and its owned parameters are available through `metric()`.
    /// Nonconvergent eigensolves and unrepresentable inverse parameters return numerical errors.
    pub fn from_population(
        samples: ArrayView2<'_, f64>,
        metric: StatisticalDistance,
        policy: DegenerateDistancePolicy,
    ) -> Result<Self> {
        let dimension = samples.ncols();
        if dimension == 0 || samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput("statistical distance preparation requires finite rows with at least one coordinate".into()));
        }
        let covariance = match pooled_covariance(
            samples,
            metric == StatisticalDistance::StandardizedEuclidean,
        ) {
            Ok(matrix) => matrix,
            Err(_) if policy == DegenerateDistancePolicy::Euclidean => {
                return Self::new(DistanceMetric::Euclidean, dimension);
            }
            Err(error) => return Err(error),
        };
        if metric == StatisticalDistance::StandardizedEuclidean {
            let variance = covariance.diag().to_owned();
            if variance.iter().any(|value| *value <= 0.0) {
                return singular_metric(
                    dimension,
                    policy,
                    "pooled coordinate variance is singular",
                );
            }
            return Self::new(
                DistanceMetric::StandardizedEuclidean { variance },
                dimension,
            );
        }
        let (eigenvalues, eigenvectors) = symmetric_eigen(&covariance, false)?;
        let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
        let relative = f64::EPSILON * dimension as f64;
        let rank_threshold = largest * relative;
        if eigenvalues.iter().any(|value| *value < -rank_threshold) {
            return Err(DesignOptError::Numerical(
                "pooled covariance has a negative resolved eigenvalue".into(),
            ));
        }
        let singular = largest == 0.0 || eigenvalues.iter().any(|value| *value <= rank_threshold);
        if singular && policy != DegenerateDistancePolicy::Pseudoinverse {
            return singular_metric(dimension, policy, "pooled covariance is singular");
        }
        let threshold = if policy == DegenerateDistancePolicy::Pseudoinverse {
            largest * relative.max(1e-15)
        } else {
            0.0
        };
        let mut transform = Array2::<f64>::zeros((dimension, dimension));
        let mut inverse_covariance = Array2::<f64>::zeros((dimension, dimension));
        for direction in 0..dimension {
            let eigenvalue = eigenvalues[direction];
            if eigenvalue <= threshold {
                continue;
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
        Ok(Self {
            dimension,
            metric: DistanceMetric::Mahalanobis { inverse_covariance },
            transform: Some(transform),
        })
    }

    /// Return the effective metric and owned parameters used by every prepared comparison.
    /// An explicitly selected fallback appears as `DistanceMetric::Euclidean`.
    pub fn metric(&self) -> &DistanceMetric {
        &self.metric
    }
}

/// Return an explicitly permitted Euclidean fallback, or an input error naming the singular estimate.
fn singular_metric(
    dimension: usize,
    policy: DegenerateDistancePolicy,
    message: &str,
) -> Result<PreparedDistanceMetric> {
    if policy == DegenerateDistancePolicy::Euclidean {
        PreparedDistanceMetric::new(DistanceMetric::Euclidean, dimension)
    } else {
        Err(DesignOptError::InvalidInput(message.into()))
    }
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

/// Resolve a finite symmetric matrix into real eigenvalues and orthonormal eigenvector columns.
/// Cyclic Jacobi rotations remove off-diagonal entries. A finite sweep cap diagnoses nonconvergence.
/// `preserve_nonzero` diagnoses eigenvalue rescaling underflow for authoritative supplied parameters.
/// Estimated covariance permits unresolved directions because its explicit rank policy discards them later.
fn symmetric_eigen(
    matrix: &Array2<f64>,
    preserve_nonzero: bool,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let dimension = matrix.nrows();
    let scale = matrix.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let mut vectors = Array2::<f64>::eye(dimension);
    if scale == 0.0 {
        return Ok((Array1::zeros(dimension), vectors));
    }
    let mut work = matrix.mapv(|value| value / scale);
    let tolerance = f64::EPSILON * dimension as f64;
    for _ in 0..64 {
        let mut largest: f64 = 0.0;
        for first in 0..dimension {
            for second in first + 1..dimension {
                largest = largest.max(work[(first, second)].abs());
            }
        }
        if largest <= tolerance {
            let values = work.diag().mapv(|value| value * scale);
            if preserve_nonzero
                && values
                    .iter()
                    .zip(work.diag())
                    .any(|(value, raw)| *value == 0.0 && *raw != 0.0)
            {
                return Err(DesignOptError::Numerical(
                    "supplied inverse covariance eigenvalue underflowed during rescaling".into(),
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
                if off.abs() <= tolerance {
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
