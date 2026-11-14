//! Prepared distance metrics keep their coordinate scales fixed throughout later comparisons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

#[path = "distance_statistics.rs"]
mod statistics;
pub use statistics::StatisticalDistance;

#[path = "distance_matrices.rs"]
mod matrices;

#[path = "distance_decisions.rs"]
mod decisions;
pub(super) use decisions::{ColumnDecisions, DecisionDistances};

/// Distance settings for finite point rows.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DistanceMetric {
    /// Euclidean distance, the stable norm of coordinate differences.
    Euclidean,
    #[serde(rename = "sqeuclidean")]
    /// Squared Euclidean distance. The square can exceed the finite numerical range.
    SquaredEuclidean,
    /// Sum of absolute coordinate differences.
    #[serde(rename = "cityblock")]
    Manhattan,
    /// Largest absolute coordinate difference.
    Chebyshev,
    /// General positive-power distance. Powers below one do not satisfy the triangle inequality.
    Minkowski { power: f64 },
    #[serde(rename = "seuclidean")]
    /// Euclidean distance after dividing each coordinate by its positive standard deviation.
    StandardizedEuclidean { variance: Array1<f64> },
    /// Correlation-aware distance from a supplied symmetric inverse covariance matrix.
    /// The matrix must be positive definite and have reciprocal 1-norm condition above `100 * EPSILON`.
    Mahalanobis { inverse_covariance: Array2<f64> },
    /// One minus the cosine between vectors. A zero vector is undefined.
    Cosine,
    /// One minus centered cosine, also called correlation distance. Constant vectors are undefined.
    Correlation,
}

/// Validated metric settings and an optional precomputed coordinate transform.
/// No population statistics are recomputed during pairwise comparisons.
#[derive(Debug, Clone, Serialize)]
pub struct PreparedDistanceMetric {
    dimension: usize,
    metric: DistanceMetric,
    transform: Option<Array2<f64>>,
    /// Square roots of standardized-Euclidean variances, computed once. Derived data, not serialized.
    #[serde(skip)]
    standard_deviations: Option<Array1<f64>>,
}

impl PreparedDistanceMetric {
    /// Validate a metric for a fixed coordinate count and prepare any matrix factorization.
    /// Variance vectors must match the dimension and contain positive finite values.
    /// Mahalanobis inverse covariance must be finite, dimension-matching, positive definite, and well-conditioned.
    /// Symmetry uses the global absolute tolerance `100 * spacing(max(abs(matrix)))`.
    /// Reciprocal 1-norm condition must exceed `100 * EPSILON`. Empty coordinate geometry is valid.
    /// A Cholesky factor expresses that matrix as `L * L.transpose()` for a triangular `L`.
    /// Accepted roundoff asymmetry keeps the existing lower-triangle interpretation for this factor.
    /// The returned metric keeps the chosen geometry. Invalid statistics return an input error.
    /// Condition checks use a scaled matrix to avoid unnecessary overflow in matrix norms and inversion.
    pub fn new(metric: DistanceMetric, dimension: usize) -> Result<Self> {
        let cholesky = match &metric {
            DistanceMetric::Minkowski { power } if !power.is_finite() || *power <= 0.0 => {
                return Err(DesignOptError::InvalidInput(
                    "Minkowski power must be positive and finite".into(),
                ));
            }
            DistanceMetric::StandardizedEuclidean { variance }
                if variance.len() != dimension
                    || variance
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0) =>
            {
                return Err(DesignOptError::InvalidInput(
                    "distance variances must match dimension and be positive finite values".into(),
                ));
            }
            DistanceMetric::Mahalanobis { inverse_covariance } => {
                Some(statistics::mahalanobis_factor(
                    inverse_covariance,
                    dimension,
                    "inverse covariance",
                )?)
            }
            _ => None,
        };
        let standard_deviations = match &metric {
            DistanceMetric::StandardizedEuclidean { variance } => Some(variance.mapv(f64::sqrt)),
            _ => None,
        };
        Ok(Self {
            dimension,
            metric,
            transform: cholesky,
            standard_deviations,
        })
    }

    /// Return the validated coordinate count for point comparisons.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Compare two finite vectors with the validated metric and return a finite nonnegative distance.
    /// Vector lengths must match the prepared dimension. Undefined cosine or correlation inputs return numerical errors.
    /// Stable norm and scaled cosine reductions avoid unnecessary overflow.
    /// Unrepresentable positive weighted products or squared norms return numerical errors instead of exact zero distances.
    pub fn distance(&self, first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Result<f64> {
        if first.len() != self.dimension
            || second.len() != self.dimension
            || first
                .iter()
                .chain(second.iter())
                .any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "distance points must be finite vectors matching the prepared dimension".into(),
            ));
        }
        let mut workspace = DistanceWorkspace::default();
        self.distance_prevalidated(first, second, &mut workspace)
    }

    /// Compare one query vector with each row of a point matrix and return one distance per row, in row order.
    ///
    /// Inputs: a query of the prepared dimension and a matrix with one candidate point per row.
    /// Both must hold finite values. An empty matrix returns an empty vector without any check.
    /// Output: finite nonnegative distances. Each value has the bits of `distance(query, row)`.
    /// The first failing row decides the error, so the error equals that of a loop of `distance` calls.
    ///
    /// The query is checked once, before the first row. Each row is checked when its comparison starts.
    /// One temporary workspace serves all rows. Compared with repeated `distance` calls, this removes
    /// one vector check and one workspace per pair. The arithmetic of each pair does not change.
    pub fn distances_from(
        &self,
        query: ArrayView1<'_, f64>,
        points: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>> {
        let mut distances = Array1::zeros(points.nrows());
        if points.nrows() == 0 {
            return Ok(distances);
        }
        let invalid = || {
            DesignOptError::InvalidInput(
                "distance points must be finite vectors matching the prepared dimension".into(),
            )
        };
        if query.len() != self.dimension
            || points.ncols() != self.dimension
            || query.iter().any(|value| !value.is_finite())
        {
            return Err(invalid());
        }
        let mut workspace = DistanceWorkspace::new(self);
        for (point, distance) in points.rows().into_iter().zip(distances.iter_mut()) {
            if point.iter().any(|value| !value.is_finite()) {
                return Err(invalid());
            }
            *distance = self.distance_prevalidated(query, point, &mut workspace)?;
        }
        Ok(distances)
    }

    /// Compare finite vectors whose lengths match this metric's dimension.
    /// Callers validate both vectors. Use any workspace; it only holds Minkowski differences.
    /// Return the same finite nonnegative distance or numerical error as `distance`.
    ///
    /// Each coordinate difference is checked in coordinate order, so the first coordinate error wins.
    /// Euclidean, squared, standardized, city-block, and Chebyshev distances reduce while they iterate,
    /// with the same start values and coordinate order as a reduction over stored differences.
    /// Minkowski needs the largest magnitude before its power sum, so it stores the differences.
    /// Standardized distances divide by the square roots cached in the metric.
    pub(super) fn distance_prevalidated(
        &self,
        first: ArrayView1<'_, f64>,
        second: ArrayView1<'_, f64>,
        workspace: &mut DistanceWorkspace,
    ) -> Result<f64> {
        let result = match &self.metric {
            DistanceMetric::Cosine => cosine_distance(first, second, false)?,
            DistanceMetric::Correlation => cosine_distance(first, second, true)?,
            DistanceMetric::Mahalanobis { .. } => {
                let factor = self
                    .transform
                    .as_ref()
                    .expect("validated Mahalanobis metric has its factor");
                let mut norm: f64 = 0.0;
                for column in 0..self.dimension {
                    let mut transformed = 0.0;
                    for row in 0..self.dimension {
                        let difference = first[row] - second[row];
                        let contribution = if difference.is_finite() {
                            factor[(row, column)] * difference
                        } else {
                            factor[(row, column)] * first[row] - factor[(row, column)] * second[row]
                        };
                        if contribution == 0.0 && factor[(row, column)] != 0.0 && difference != 0.0
                        {
                            return Err(DesignOptError::Numerical(
                                "a Mahalanobis coordinate product underflowed".into(),
                            ));
                        }
                        transformed += contribution;
                    }
                    norm = norm.hypot(transformed);
                }
                norm
            }
            _ => {
                let differences = &mut workspace.differences;
                differences.clear();
                let scales = self.standard_deviations.as_ref();
                // Start values of the reductions: hypot and maximum folds start at zero.
                // An iterator sum starts at negative zero, so an empty city-block sum keeps that sign.
                let mut norm: f64 = 0.0;
                let mut sum: f64 = -0.0;
                let mut largest: f64 = 0.0;
                for coordinate in 0..self.dimension {
                    let difference = first[coordinate] - second[coordinate];
                    let value = if let Some(scales) = scales {
                        let scale = scales[coordinate];
                        if difference.is_finite() {
                            difference / scale
                        } else {
                            first[coordinate] / scale - second[coordinate] / scale
                        }
                    } else {
                        difference
                    };
                    if !value.is_finite() {
                        return Err(DesignOptError::Numerical(
                            "distance coordinate difference is not representable as finite".into(),
                        ));
                    }
                    if value == 0.0 && difference != 0.0 {
                        return Err(DesignOptError::Numerical(
                            "a standardized coordinate difference underflowed".into(),
                        ));
                    }
                    let magnitude = value.abs();
                    match &self.metric {
                        DistanceMetric::Manhattan => sum += magnitude,
                        DistanceMetric::Chebyshev => largest = largest.max(magnitude),
                        DistanceMetric::Minkowski { .. } => differences.push(magnitude),
                        _ => norm = norm.hypot(magnitude),
                    }
                }
                match &self.metric {
                    DistanceMetric::Manhattan => sum,
                    DistanceMetric::Chebyshev => largest,
                    DistanceMetric::Minkowski { power } => {
                        let largest = differences.iter().copied().fold(0.0, f64::max);
                        if largest == 0.0 {
                            0.0
                        } else {
                            let sum: f64 = differences
                                .iter()
                                .map(|value| (value / largest).powf(*power))
                                .sum();
                            (largest.ln() + sum.ln() / power).exp()
                        }
                    }
                    _ => {
                        if matches!(self.metric, DistanceMetric::SquaredEuclidean) {
                            let squared = norm * norm;
                            if squared == 0.0 && norm != 0.0 {
                                return Err(DesignOptError::Numerical(
                                    "squared Euclidean distance underflowed".into(),
                                ));
                            }
                            squared
                        } else {
                            norm
                        }
                    }
                }
            }
        };
        if !result.is_finite() || result < 0.0 {
            return Err(DesignOptError::Numerical(
                "distance is undefined or not representable as a finite nonnegative value".into(),
            ));
        }
        Ok(result)
    }
}

/// Operation-local temporary storage for comparisons with one fixed prepared metric.
/// This storage is private to the crate and does not change serialized metric fields.
#[derive(Default)]
pub(super) struct DistanceWorkspace {
    differences: Vec<f64>,
}

impl DistanceWorkspace {
    /// Prepare temporary difference storage with room for one difference per coordinate of `metric`.
    /// Return a workspace that callers use with this same fixed metric.
    pub(super) fn new(metric: &PreparedDistanceMetric) -> Self {
        Self {
            differences: Vec::with_capacity(metric.dimension),
        }
    }
}

/// Return finite pairwise distances with guarded sum-of-squares arithmetic for ordinary norm inputs.
/// Both widths must match the prepared metric. Output rows and columns follow the two input row orders.
/// Euclidean, squared Euclidean, and standardized Euclidean use four positive partial sums when safe.
/// Contiguous matrices can establish safety once from input coordinates and cached standard deviations.
/// Coordinates must be zero or have magnitude in `[2^-256, 2^256]`; scales must lie in `[2^-128, 2^128]`.
/// This domain removes repeated coordinate checks and difference storage from the ordinary pair loop.
/// Otherwise, at most 1024 coordinates and nonzero scaled differences in `[2^-450, 2^450]` permit per-pair guarding.
/// These bounds keep products and sums normal and finite. Other inputs retain the stable hypot calculation.
/// Ordinary norm results can differ from the scalar distance through floating-point rounding.
/// Coordinate validation, numerical errors, empty shapes, and exact zero results retain their checked contracts.
/// Core selection and path algorithms use the private stable path to preserve their original decisions.
/// Contiguous bounded Manhattan and Chebyshev batches retain scalar bits using four independent pair lanes.
/// Cosine and correlation retain scalar bits through cached rows and four independent dot-product lanes.
/// Mahalanobis retains the original difference-first transformed vector and guards its squared-sum norm reduction.
/// Its relative envelope against scalar hypot is `1024 * EPS * (d + 1)`, where `EPS = 2^-52`.
/// This assumes each library hypot has relative error at most `256 * EPS`, finite nonnegative representable norms, and positive-zero zero norms.
/// These are explicit library assumptions, not a universal Rust precision guarantee.
/// See the private matrix module for numerical bounds and temporary storage costs.
pub fn pairwise_distances(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
) -> Result<Array2<f64>> {
    if let Some(result) = matrices::try_fast_distances(first, second, metric) {
        return result;
    }
    if metric.dimension > 1024
        || !matches!(
            metric.metric,
            DistanceMetric::Euclidean
                | DistanceMetric::SquaredEuclidean
                | DistanceMetric::StandardizedEuclidean { .. }
        )
    {
        return pairwise_distances_stable(first, second, metric);
    }
    if first.ncols() != metric.dimension
        || second.ncols() != metric.dimension
        || first
            .iter()
            .chain(second.iter())
            .any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "distance matrices must be finite and match the prepared dimension".into(),
        ));
    }
    let mut distances = Array2::zeros((first.nrows(), second.nrows()));
    if distances.is_empty() || metric.dimension == 0 {
        return Ok(distances);
    }
    let mut workspace = DistanceWorkspace::new(metric);
    if first.is_standard_layout()
        && second.is_standard_layout()
        && whole_input_norm_domain(first, second, metric)
    {
        fill_domain_norms(first, second, metric, &mut distances);
        return Ok(distances);
    }
    for ((row, column), value) in distances.indexed_iter_mut() {
        *value = guarded_norm_distance(first.row(row), second.row(column), metric, &mut workspace)?;
    }
    Ok(distances)
}

/// Check a sufficient input domain for finite, normal sum-of-squares arithmetic without pairwise guards.
/// Both matrices already contain finite rows of the same positive width as `metric`.
/// Return true only for at most 1024 coordinates and bounded coordinate magnitudes and cached scales.
/// Distinct bounded binary64 inputs differ by at least `2^-308`. Standardization gives at least `2^-436`.
/// Scaled magnitudes cannot exceed `2^385`; their squares sum to at most `2^780`.
fn whole_input_norm_domain(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
) -> bool {
    const MINIMUM_COORDINATE: f64 = f64::from_bits(767_u64 << 52);
    const MAXIMUM_COORDINATE: f64 = f64::from_bits(1279_u64 << 52);
    const MINIMUM_SCALE: f64 = f64::from_bits(895_u64 << 52);
    const MAXIMUM_SCALE: f64 = f64::from_bits(1151_u64 << 52);
    first.ncols() <= 1024
        && metric.standard_deviations.as_ref().is_none_or(|scales| {
            scales.as_slice().is_some_and(|values| {
                values
                    .iter()
                    .all(|value| (MINIMUM_SCALE..=MAXIMUM_SCALE).contains(value))
            })
        })
        && first.iter().chain(second.iter()).all(|value| {
            let magnitude = value.abs();
            magnitude == 0.0 || (MINIMUM_COORDINATE..=MAXIMUM_COORDINATE).contains(&magnitude)
        })
}

/// Fill a nonempty standard-layout output for contiguous inputs in the certified whole-input norm domain.
/// Input width is positive and matches the metric. Return no error because all arithmetic is representable.
/// Preserve subtraction before division, four coordinate-modulo-four sums, and row-major pair order.
/// These operations equal the guarded sum path. Exact zero distances retain positive-zero bits.
fn fill_domain_norms(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    distances: &mut Array2<f64>,
) {
    let width = metric.dimension;
    let first_values = first.as_slice().expect("domain input is contiguous");
    let second_values = second.as_slice().expect("domain input is contiguous");
    let output = distances
        .as_slice_mut()
        .expect("pairwise output is contiguous");
    let squared = matches!(metric.metric, DistanceMetric::SquaredEuclidean);
    if let Some(scales) = &metric.standard_deviations {
        let scales = scales.as_slice().expect("domain scales are contiguous");
        for (first_row, output_row) in first_values
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(second.nrows()))
        {
            for (second_row, value) in second_values.chunks_exact(width).zip(output_row) {
                let sum = domain_standardized_sum(first_row, second_row, scales);
                *value = sum.sqrt();
            }
        }
    } else {
        for (first_row, output_row) in first_values
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(second.nrows()))
        {
            for (second_row, value) in second_values.chunks_exact(width).zip(output_row) {
                let sum = domain_unscaled_sum(first_row, second_row);
                *value = if squared { sum } else { sum.sqrt() };
            }
        }
    }
}

// RBT-14 (Rust Basics Teaching): Read contiguous chunks.
// &[f64] lends a contiguous sequence with a known length. Rust calls this a slice.
// [0.0_f64; 4] creates a fixed-size array containing four initialized values.
// as_chunks::<4>() returns full four-entry chunks and a shorter remainder.
// The size 4 is a compile-time argument, called a const generic argument.
// let (first_chunks, first_remainder) extracts the two returned tuple members.
// The numerical comments below explain the existing guards and addition order.

/// Return the squared distance for two equal-width contiguous rows in the whole-input norm domain.
/// Four positive partial sums keep the guarded path's coordinate order and final addition order.
/// Each nonzero product is normal. The finite output is positive exactly when the rows differ.
fn domain_unscaled_sum(first: &[f64], second: &[f64]) -> f64 {
    let mut partial = [0.0_f64; 4];
    let (first_chunks, first_remainder) = first.as_chunks::<4>();
    let (second_chunks, second_remainder) = second.as_chunks::<4>();
    for (left, right) in first_chunks.iter().zip(second_chunks) {
        let first_difference = left[0] - right[0];
        let second_difference = left[1] - right[1];
        let third_difference = left[2] - right[2];
        let fourth_difference = left[3] - right[3];
        partial[0] += first_difference * first_difference;
        partial[1] += second_difference * second_difference;
        partial[2] += third_difference * third_difference;
        partial[3] += fourth_difference * fourth_difference;
    }
    for (coordinate, (left, right)) in first_remainder.iter().zip(second_remainder).enumerate() {
        let difference = left - right;
        partial[coordinate] += difference * difference;
    }
    ((partial[0] + partial[1]) + partial[2]) + partial[3]
}

/// Return the squared standardized distance for equal-width contiguous rows and positive cached scales.
/// All inputs satisfy the whole-input norm domain. Subtract before dividing by the original cached square root.
/// Preserve the guarded path's four positive sums. Every nonzero product and nonzero output remain normal and finite.
fn domain_standardized_sum(first: &[f64], second: &[f64], scales: &[f64]) -> f64 {
    let mut partial = [0.0_f64; 4];
    let (first_chunks, first_remainder) = first.as_chunks::<4>();
    let (second_chunks, second_remainder) = second.as_chunks::<4>();
    let (scale_chunks, scale_remainder) = scales.as_chunks::<4>();
    for ((left, right), scale) in first_chunks.iter().zip(second_chunks).zip(scale_chunks) {
        let first_difference = (left[0] - right[0]) / scale[0];
        let second_difference = (left[1] - right[1]) / scale[1];
        let third_difference = (left[2] - right[2]) / scale[2];
        let fourth_difference = (left[3] - right[3]) / scale[3];
        partial[0] += first_difference * first_difference;
        partial[1] += second_difference * second_difference;
        partial[2] += third_difference * third_difference;
        partial[3] += fourth_difference * fourth_difference;
    }
    for (coordinate, ((left, right), scale)) in first_remainder
        .iter()
        .zip(second_remainder)
        .zip(scale_remainder)
        .enumerate()
    {
        let difference = (left - right) / scale;
        partial[coordinate] += difference * difference;
    }
    ((partial[0] + partial[1]) + partial[2]) + partial[3]
}

/// Return stable pairwise distances for decision algorithms that require the original rounding and tie order.
/// Both widths must match the prepared metric. Return a first-row-count by second-row-count matrix.
/// Empty point groups preserve their declared dimensions. Metric statistics remain fixed throughout the calculation.
/// Cosine and correlation cache scaled rows and norms, using additional linear input-sized storage.
/// This cache uses `O((first_rows + second_rows) * dimension)` coordinates, besides the pairwise output.
pub(super) fn pairwise_distances_stable(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
) -> Result<Array2<f64>> {
    if first.ncols() != metric.dimension
        || second.ncols() != metric.dimension
        || first
            .iter()
            .chain(second.iter())
            .any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "distance matrices must be finite and match the prepared dimension".into(),
        ));
    }
    let mut distances = Array2::zeros((first.nrows(), second.nrows()));
    if distances.is_empty() {
        return Ok(distances);
    }
    if matches!(
        metric.metric,
        DistanceMetric::Cosine | DistanceMetric::Correlation
    ) {
        return pairwise_cosine_distances(
            first,
            second,
            matches!(metric.metric, DistanceMetric::Correlation),
            distances,
        );
    }
    if matches!(
        metric.metric,
        DistanceMetric::Euclidean
            | DistanceMetric::SquaredEuclidean
            | DistanceMetric::StandardizedEuclidean { .. }
    ) {
        return pairwise_interleaved_norms(first, second, metric, distances, false);
    }
    let mut workspace = DistanceWorkspace::new(metric);
    for ((row, column), value) in distances.indexed_iter_mut() {
        *value =
            metric.distance_prevalidated(first.row(row), second.row(column), &mut workspace)?;
    }
    Ok(distances)
}

/// Return the stable pairwise distances of one point group with itself, as a square matrix.
///
/// The width must match the prepared metric. Values and the first error equal
/// `pairwise_distances_stable(points, points, metric)`, with half of the pair work for most metrics.
/// When two rows swap, every coordinate difference changes sign exactly, because rounding is symmetric.
/// Norm, city-block, Chebyshev, Minkowski, and Mahalanobis distances use only absolute values or norms
/// of these differences, so their matrices are symmetric bit for bit. Only pairs with `column >= row`
/// are computed, then mirrored. The first failing pair in row-major order always has `column >= row`,
/// because its mirror fails in the same way, so the reported error does not change.
/// Cosine and correlation divide in pair order and keep the full matrix computation.
pub(super) fn self_distances_stable(
    points: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
) -> Result<Array2<f64>> {
    if matches!(
        metric.metric,
        DistanceMetric::Cosine | DistanceMetric::Correlation
    ) {
        return pairwise_distances_stable(points, points, metric);
    }
    if points.ncols() != metric.dimension || points.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "distance matrices must be finite and match the prepared dimension".into(),
        ));
    }
    let distances = Array2::zeros((points.nrows(), points.nrows()));
    if distances.is_empty() {
        return Ok(distances);
    }
    if matches!(
        metric.metric,
        DistanceMetric::Euclidean
            | DistanceMetric::SquaredEuclidean
            | DistanceMetric::StandardizedEuclidean { .. }
    ) {
        return pairwise_interleaved_norms(points, points, metric, distances, true);
    }
    let mut distances = distances;
    let mut workspace = DistanceWorkspace::new(metric);
    for row in 0..points.nrows() {
        for column in row..points.nrows() {
            let value = metric.distance_prevalidated(
                points.row(row),
                points.row(column),
                &mut workspace,
            )?;
            distances[(row, column)] = value;
            distances[(column, row)] = value;
        }
    }
    Ok(distances)
}

/// Factor a finite symmetric positive-definite matrix into a lower triangular Cholesky factor.
fn cholesky_factor(matrix: &Array2<f64>) -> Result<Array2<f64>> {
    let dimension = matrix.nrows();
    let mut factor = Array2::<f64>::zeros(matrix.raw_dim());
    for row in 0..dimension {
        for column in 0..=row {
            let mut value = matrix[(row, column)];
            for earlier in 0..column {
                value -= factor[(row, earlier)] * factor[(column, earlier)];
            }
            if row == column {
                if !value.is_finite() || value <= 0.0 {
                    return Err(DesignOptError::InvalidInput(
                        "inverse covariance must be positive definite with a finite factorization"
                            .into(),
                    ));
                }
                factor[(row, column)] = value.sqrt();
            } else {
                factor[(row, column)] = value / factor[(column, column)];
                if !factor[(row, column)].is_finite() {
                    return Err(DesignOptError::Numerical(
                        "inverse covariance factorization is not finite".into(),
                    ));
                }
            }
        }
    }
    Ok(factor)
}

/// Compare finite dimension-matching norm vectors, using normal-range squares or the original hypot fold.
/// The metric is Euclidean, squared Euclidean, or standardized Euclidean. Workspace belongs to that metric.
/// Return a finite nonnegative value. Keep the first coordinate error ahead of any norm-result error.
/// Four partial sums shorten addition chains. Each square is normal and total squared magnitude is at most `2^910`.
/// A rejected guard completes all coordinate checks before applying the original stable reduction.
fn guarded_norm_distance(
    first: ArrayView1<'_, f64>,
    second: ArrayView1<'_, f64>,
    metric: &PreparedDistanceMetric,
    workspace: &mut DistanceWorkspace,
) -> Result<f64> {
    const MINIMUM: f64 = f64::from_bits(573_u64 << 52);
    const MAXIMUM: f64 = f64::from_bits(1473_u64 << 52);
    let differences = &mut workspace.differences;
    differences.clear();
    differences.reserve(metric.dimension);
    let mut ordinary = metric.dimension <= 1024;
    let mut partial = [0.0_f64; 4];
    for coordinate in 0..metric.dimension {
        let difference = first[coordinate] - second[coordinate];
        let value = if let Some(scales) = &metric.standard_deviations {
            let scale = scales[coordinate];
            if difference.is_finite() {
                difference / scale
            } else {
                first[coordinate] / scale - second[coordinate] / scale
            }
        } else {
            difference
        };
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "distance coordinate difference is not representable as finite".into(),
            ));
        }
        if value == 0.0 && difference != 0.0 {
            return Err(DesignOptError::Numerical(
                "a standardized coordinate difference underflowed".into(),
            ));
        }
        let magnitude = value.abs();
        differences.push(magnitude);
        if ordinary && (magnitude == 0.0 || (MINIMUM..=MAXIMUM).contains(&magnitude)) {
            partial[coordinate & 3] += magnitude * magnitude;
        } else {
            ordinary = false;
        }
    }
    let squared_metric = matches!(metric.metric, DistanceMetric::SquaredEuclidean);
    let result = if ordinary {
        let squared = ((partial[0] + partial[1]) + partial[2]) + partial[3];
        if squared_metric {
            squared
        } else {
            squared.sqrt()
        }
    } else {
        let norm = differences.iter().copied().fold(0.0, f64::hypot);
        if squared_metric {
            let squared = norm * norm;
            if squared == 0.0 && norm != 0.0 {
                return Err(DesignOptError::Numerical(
                    "squared Euclidean distance underflowed".into(),
                ));
            }
            squared
        } else {
            norm
        }
    };
    if !result.is_finite() || result < 0.0 {
        return Err(DesignOptError::Numerical(
            "distance is undefined or not representable as a finite nonnegative value".into(),
        ));
    }
    Ok(result)
}

/// Compute scaled cosine or centered cosine distance, rejecting zero-length or constant vectors.
fn cosine_distance(
    first: ArrayView1<'_, f64>,
    second: ArrayView1<'_, f64>,
    centered: bool,
) -> Result<f64> {
    if centered
        && (first.iter().all(|value| *value == first[0])
            || second.iter().all(|value| *value == second[0]))
    {
        return Err(DesignOptError::Numerical(
            "correlation distance is undefined for a constant vector".into(),
        ));
    }
    let first_scale = first.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let second_scale = second.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if first_scale == 0.0 || second_scale == 0.0 {
        return Err(DesignOptError::Numerical(
            "cosine or correlation distance is undefined for a zero vector".into(),
        ));
    }
    let first_mean = if centered {
        first
            .iter()
            .map(|value| (value / first_scale) / first.len() as f64)
            .sum()
    } else {
        0.0
    };
    let second_mean = if centered {
        second
            .iter()
            .map(|value| (value / second_scale) / second.len() as f64)
            .sum()
    } else {
        0.0
    };
    let mut product: f64 = 0.0;
    let mut first_norm: f64 = 0.0;
    let mut second_norm: f64 = 0.0;
    for (a, b) in first.iter().zip(second.iter()) {
        let a = a / first_scale - first_mean;
        let b = b / second_scale - second_mean;
        product += a * b;
        first_norm = first_norm.hypot(a);
        second_norm = second_norm.hypot(b);
    }
    if first_norm == 0.0 || second_norm == 0.0 {
        return Err(DesignOptError::Numerical(
            "correlation distance is undefined for a constant vector".into(),
        ));
    }
    let cosine = (product / first_norm) / second_norm;
    Ok(1.0 - cosine.clamp(-1.0, 1.0))
}

/// Store scaled coordinates and row norms without reporting row-domain errors early.
/// Arrays keep input row order. Each coordinate and norm uses the scalar method's arithmetic order.
/// Storage grows with the combined input row sizes, independently of the pairwise output size.
struct CosineRows {
    coordinates: Array2<f64>,
    norms: Vec<f64>,
    constant: Vec<bool>,
    zero_scale: Vec<bool>,
}

impl CosineRows {
    /// Prepare finite rows for cosine or centered-cosine comparisons.
    /// Input rows can be empty, zero, or constant. `centered` selects correlation centering.
    /// Return owned scaled coordinates, stable row norms, and deferred domain-error flags.
    /// Each mean retains `(value / scale) / length` and its original sum order.
    /// Fill coordinates first, then interleave four independent stable row norms.
    /// Each norm keeps coordinate order. Empty, constant, and zero rows retain positive-zero norms.
    /// The norm pass adds four scalar accumulators without another coordinate cache.
    fn new(points: ArrayView2<'_, f64>, centered: bool) -> Self {
        let mut result = Self {
            coordinates: Array2::zeros(points.raw_dim()),
            norms: vec![0.0; points.nrows()],
            constant: vec![false; points.nrows()],
            zero_scale: vec![false; points.nrows()],
        };
        for (index, point) in points.rows().into_iter().enumerate() {
            // Empty correlation rows are constant. The closure never indexes them.
            result.constant[index] = centered && point.iter().all(|value| *value == point[0]);
            let scale = point.iter().map(|value| value.abs()).fold(0.0, f64::max);
            result.zero_scale[index] = scale == 0.0;
            if result.constant[index] || result.zero_scale[index] {
                continue;
            }
            let mean = if centered {
                point
                    .iter()
                    .map(|value| (value / scale) / point.len() as f64)
                    .sum()
            } else {
                0.0
            };
            for coordinate in 0..point.len() {
                let value = point[coordinate] / scale - mean;
                result.coordinates[(index, coordinate)] = value;
            }
        }

        // The owned coordinate cache has standard layout, even for strided inputs.
        // Prepare all coordinates first. Then interleave four independent hypot folds.
        let width = result.coordinates.ncols();
        if width == 0 {
            return result;
        }
        let coordinates = result
            .coordinates
            .as_slice()
            .expect("owned cosine row coordinates have standard layout");
        let mut rows = coordinates.chunks_exact(width);
        let (norm_groups, norm_tail) = result.norms.as_chunks_mut::<4>();
        for norms in norm_groups {
            let first = rows.next().expect("first cached row exists");
            let second = rows.next().expect("second cached row exists");
            let third = rows.next().expect("third cached row exists");
            let fourth = rows.next().expect("fourth cached row exists");
            let mut first_norm: f64 = 0.0;
            let mut second_norm: f64 = 0.0;
            let mut third_norm: f64 = 0.0;
            let mut fourth_norm: f64 = 0.0;
            for coordinate in 0..width {
                first_norm = first_norm.hypot(first[coordinate]);
                second_norm = second_norm.hypot(second[coordinate]);
                third_norm = third_norm.hypot(third[coordinate]);
                fourth_norm = fourth_norm.hypot(fourth[coordinate]);
            }
            norms.copy_from_slice(&[first_norm, second_norm, third_norm, fourth_norm]);
        }
        for (row, norm) in rows.zip(norm_tail) {
            *norm = row.iter().copied().fold(0.0, f64::hypot);
        }
        result
    }
}

/// Fill a nonempty pairwise output with cached cosine row statistics.
/// Inputs contain finite equally wide rows. The output has their pairwise shape.
/// `centered` selects correlation. Return the completed matrix or the scalar pair's first error.
/// Row preparation defers errors until the original row-major pair reaches them.
/// Pair products keep coordinate order, division order, clamping, and final result checks.
fn pairwise_cosine_distances(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    centered: bool,
    mut distances: Array2<f64>,
) -> Result<Array2<f64>> {
    let first = CosineRows::new(first, centered);
    let second = CosineRows::new(second, centered);
    for ((row, column), value) in distances.indexed_iter_mut() {
        if first.constant[row] || second.constant[column] {
            return Err(DesignOptError::Numerical(
                "correlation distance is undefined for a constant vector".into(),
            ));
        }
        if first.zero_scale[row] || second.zero_scale[column] {
            return Err(DesignOptError::Numerical(
                "cosine or correlation distance is undefined for a zero vector".into(),
            ));
        }
        let mut product: f64 = 0.0;
        let first_row = first.coordinates.row(row);
        let second_row = second.coordinates.row(column);
        for (a, b) in first_row.iter().zip(second_row.iter()) {
            product += a * b;
        }
        if first.norms[row] == 0.0 || second.norms[column] == 0.0 {
            return Err(DesignOptError::Numerical(
                "correlation distance is undefined for a constant vector".into(),
            ));
        }
        let cosine = (product / first.norms[row]) / second.norms[column];
        let result = 1.0 - cosine.clamp(-1.0, 1.0);
        if !result.is_finite() || result < 0.0 {
            return Err(DesignOptError::Numerical(
                "distance is undefined or not representable as a finite nonnegative value".into(),
            ));
        }
        *value = result;
    }
    Ok(distances)
}

/// First coordinate failure for one norm lane, retained until row-major result selection.
#[derive(Clone, Copy)]
enum NormCoordinateFailure {
    /// The original coordinate calculation did not produce a finite value.
    Nonfinite,
    /// A nonzero standardized difference became zero during division.
    Underflow,
}

/// Fill finite pairwise Euclidean, squared, or standardized distances in groups of four pairs.
/// Inputs already passed the public finite-width checks. The output has a nonempty pairwise shape.
/// Each lane keeps coordinate-order subtraction, standardization, absolute value, and hypot reduction.
/// Standardization uses the same cached square roots and overflow-recovery division as the current kernel.
/// Return the matrix or the earliest row-major pair error, with its first coordinate error taking priority.
/// Norm overflow and squared underflow are checked only after that pair's coordinate checks complete.
/// Four independent norm chains may expose instruction overlap. No speed gain is assumed before measurement.
/// `symmetric` declares that both inputs are the same rows. Then only pairs with `column >= row` are
/// computed and each value is mirrored, which `self_distances_stable` justifies.
fn pairwise_interleaved_norms(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    mut distances: Array2<f64>,
    symmetric: bool,
) -> Result<Array2<f64>> {
    let standard_deviations = metric.standard_deviations.as_ref();
    let squared = matches!(metric.metric, DistanceMetric::SquaredEuclidean);
    for row in 0..first.nrows() {
        let first_point = first.row(row);
        let first_column = if symmetric { row } else { 0 };
        for start in (first_column..second.nrows()).step_by(4) {
            let lanes = (second.nrows() - start).min(4);
            let second_points: [ArrayView1<'_, f64>; 4] =
                std::array::from_fn(|lane| second.row(start + lane.min(lanes - 1)));
            let mut norms = [0.0_f64; 4];
            let mut coordinate_failures = [None; 4];
            for coordinate in 0..metric.dimension {
                for lane in 0..4 {
                    if lane >= lanes || coordinate_failures[lane].is_some() {
                        continue;
                    }
                    let difference = first_point[coordinate] - second_points[lane][coordinate];
                    let value = if let Some(scales) = standard_deviations {
                        let scale = scales[coordinate];
                        if difference.is_finite() {
                            difference / scale
                        } else {
                            first_point[coordinate] / scale
                                - second_points[lane][coordinate] / scale
                        }
                    } else {
                        difference
                    };
                    if !value.is_finite() {
                        coordinate_failures[lane] = Some(NormCoordinateFailure::Nonfinite);
                        continue;
                    }
                    if value == 0.0 && difference != 0.0 {
                        coordinate_failures[lane] = Some(NormCoordinateFailure::Underflow);
                        continue;
                    }
                    norms[lane] = norms[lane].hypot(value.abs());
                }
            }
            // Finish pairs in their original order, even when a later lane failed earlier in time.
            for lane in 0..lanes {
                if let Some(failure) = coordinate_failures[lane] {
                    return Err(DesignOptError::Numerical(match failure {
                        NormCoordinateFailure::Nonfinite => {
                            "distance coordinate difference is not representable as finite".into()
                        }
                        NormCoordinateFailure::Underflow => {
                            "a standardized coordinate difference underflowed".into()
                        }
                    }));
                }
                let norm = norms[lane];
                let result = if squared {
                    let squared = norm * norm;
                    if squared == 0.0 && norm != 0.0 {
                        return Err(DesignOptError::Numerical(
                            "squared Euclidean distance underflowed".into(),
                        ));
                    }
                    squared
                } else {
                    norm
                };
                if !result.is_finite() || result < 0.0 {
                    return Err(DesignOptError::Numerical(
                        "distance is undefined or not representable as a finite nonnegative value"
                            .into(),
                    ));
                }
                distances[(row, start + lane)] = result;
                if symmetric {
                    distances[(start + lane, row)] = result;
                }
            }
        }
    }
    Ok(distances)
}
