//! Region utilities prepare supplied or pooled distance geometry once before comparisons,
//! or take a caller-defined distance function instead.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

use crate::distance::{DecisionDistances, DistanceWorkspace};
use crate::{
    DesignBox, DesignOptError, DistanceMetric, PreparedDistanceMetric, Result, StatisticalDistance,
};

/// Source of the distance parameters used throughout one region operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DistanceMetricSource {
    /// Authoritative supplied parameters. Invalid parameters never trigger an estimated-statistic fallback.
    Supplied(DistanceMetric),
    /// Estimate unbiased variance or covariance once from every point participating in the operation.
    Pooled(StatisticalDistance),
}

impl Default for DistanceMetricSource {
    /// Select ordinary Euclidean distance, which needs no population statistics.
    fn default() -> Self {
        Self::Supplied(DistanceMetric::Euclidean)
    }
}

/// A caller-defined distance between two blocks of point rows, also called a custom metric.
///
/// Behavior: a distance function replaces a named metric in the `_with` variants of the four region selectors:
/// [`closest_points_with_different_labels_with`](crate::closest_points_with_different_labels_with),
/// [`boundary_samples_with`](crate::boundary_samples_with),
/// [`select_max_distance_with`](crate::select_max_distance_with), and
/// [`sort_min_distance_with`](crate::sort_min_distance_with). A closure
/// `FnMut(ArrayView2<'_, f64>, ArrayView2<'_, f64>) -> Result<Array2<f64>>` implements this trait through the
/// blanket implementation. Capture extra settings of the distance in the closure.
///
/// Contract:
/// - The inputs are two matrices `(n_first, d)` and `(n_second, d)`, one point per row, in the coordinates of the
///   operation, after any normalization of the selector.
/// - The output is the `(n_first, n_second)` matrix of finite nonnegative distances. Entry `(i, j)` is the
///   distance from row `i` of `first` to row `j` of `second`. A function need not be symmetric, so each selector
///   states which rows it passes as `first` and which as `second`.
/// - Each entry must depend only on its own two rows. The selectors pass blocks of rows, and the block size is
///   not part of the contract. A row-independent function therefore gives the same selections for every block
///   size.
///
/// The selectors check every returned matrix: a shape other than `(n_first, n_second)` returns `InvalidInput`,
/// and NaN, an infinity, or a negative entry returns `Numerical`. An error of the function propagates unchanged.
///
/// Theory: the named metrics of [`DistanceMetric`] cover the common geometries. Any other geometry needs no new
/// named metric, because a distance function computes it: for example a weighted city-block distance, the
/// fraction of differing coordinates (Hamming distance), or one minus the correlation of the coordinate ranks
/// (Spearman distance). The selection rules (nearest opposite label, farthest point, greedy path) do not depend
/// on the metric form. A block matrix fills many pairs in one call, which costs less than one call per pair.
pub trait DistanceFunction {
    /// Return the `(first.nrows(), second.nrows())` matrix of finite nonnegative distances.
    ///
    /// Inputs: `first` and `second` with one point per row and equal widths. Output: entry `(i, j)` is the
    /// distance from row `i` of `first` to row `j` of `second`. Errors: any error of the caller's computation.
    fn distances(
        &mut self,
        first: ArrayView2<'_, f64>,
        second: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>>;
}

impl<F> DistanceFunction for F
where
    F: for<'a, 'b> FnMut(ArrayView2<'a, f64>, ArrayView2<'b, f64>) -> Result<Array2<f64>>,
{
    /// Call the closure with the two blocks and return its matrix unchanged.
    fn distances(
        &mut self,
        first: ArrayView2<'_, f64>,
        second: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>> {
        self(first, second)
    }
}

/// Call a distance function on two blocks, check its matrix, and count the requested pairs.
///
/// Inputs: `first` and `second` blocks of finite rows; `distance`; and the running pair counter `work`.
/// Output: the `(first.nrows(), second.nrows())` matrix of finite nonnegative distances, with
/// `first.nrows() * second.nrows()` added to `work`.
/// Errors: `InvalidInput` when the matrix cannot be addressed or the returned shape differs (checked first);
/// `Numerical` for NaN, an infinity, or a negative entry, or when the counter overflows; and the errors of
/// `distance`, unchanged. A negative zero passes, because it compares equal to zero.
pub(super) fn function_distances(
    distance: &mut dyn DistanceFunction,
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    work: &mut usize,
) -> Result<Array2<f64>> {
    let pairs = checked_matrix_size(first.nrows(), second.nrows())?;
    let result = distance.distances(first, second)?;
    if result.dim() != (first.nrows(), second.nrows()) {
        return Err(DesignOptError::InvalidInput(
            "distance function must return an array of shape (n_first, n_second)".into(),
        ));
    }
    if result
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(DesignOptError::Numerical(
            "distance function produced undefined or unrepresentable distances".into(),
        ));
    }
    *work = work.checked_add(pairs).ok_or_else(|| {
        DesignOptError::Numerical("region distance-work counter overflowed".into())
    })?;
    Ok(result)
}

/// Fixed distance preparation that rejects invalid statistics without changing the chosen metric.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegionDistanceOptions {
    /// Supplied or pooled metric parameters. Defaults to supplied Euclidean distance.
    pub metric: DistanceMetricSource,
}

/// Prepare fixed checked distance parameters from a finite sample-major participating population.
///
/// Supplied variance and inverse covariance remain authoritative. Pooled parameters use all rows with the unbiased divisor.
/// Apply coordinate normalization before this call, then reuse the returned metric for every comparison.
/// Mahalanobis matrices must be finite, dimension-matching, positive definite, symmetric, and well-conditioned.
/// Symmetry uses `100 * spacing(max(abs(matrix)))`. Reciprocal 1-norm condition must exceed `100 * EPSILON`.
/// Singular estimates return input errors. Zero-coordinate statistical geometry has empty parameters and zero distance.
/// Invalid supplied settings return input errors. Unrepresentable arithmetic keeps the checked metric's numerical errors.
pub fn prepare_distance_metric(
    population: ArrayView2<'_, f64>,
    options: &RegionDistanceOptions,
) -> Result<PreparedDistanceMetric> {
    validate_points(population)?;
    match &options.metric {
        DistanceMetricSource::Supplied(metric) => {
            PreparedDistanceMetric::new(metric.clone(), population.ncols())
        }
        DistanceMetricSource::Pooled(metric) => {
            PreparedDistanceMetric::from_population(population, *metric)
        }
    }
}

/// Coordinate normalization and fixed metric settings for greedy point selection and path ordering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointDistanceOptions {
    /// Normalize the pooled bounding box to unit coordinates before metric preparation. Defaults to true.
    /// This changes origin-sensitive metrics and can create undefined zero-vector cosine inputs.
    pub normalize_dimensions: bool,
    /// Operation-fixed distance settings. Defaults to Euclidean distance without statistical fallback.
    pub distance: RegionDistanceOptions,
}

impl Default for PointDistanceOptions {
    /// Use source defaults: pooled-box coordinate normalization and ordinary Euclidean distance.
    fn default() -> Self {
        Self {
            normalize_dimensions: true,
            distance: RegionDistanceOptions::default(),
        }
    }
}

/// Validate finite point values without requiring any sample rows or positive coordinate count.
pub(super) fn validate_points(points: ArrayView2<'_, f64>) -> Result<()> {
    if points.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "region point coordinates must be finite".into(),
        ));
    }
    Ok(())
}

/// Validate finite points and exactly one Boolean label per sample row.
pub(super) fn validate_labels(
    points: ArrayView2<'_, f64>,
    labels: ndarray::ArrayView1<'_, bool>,
) -> Result<()> {
    validate_points(points)?;
    if labels.len() != points.nrows() {
        return Err(DesignOptError::InvalidInput(
            "region labels must contain one Boolean per sample row".into(),
        ));
    }
    Ok(())
}

/// Validate a numerical matrix's address domain and return its element count without allocating it.
pub(super) fn checked_matrix_size(rows: usize, columns: usize) -> Result<usize> {
    let elements = rows.checked_mul(columns).ok_or_else(|| {
        DesignOptError::InvalidInput("region matrix element count overflowed".into())
    })?;
    if rows
        .max(1)
        .checked_mul(columns.max(1))
        .is_none_or(|size| size > isize::MAX as usize)
        || elements
            .checked_mul(std::mem::size_of::<f64>())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "region matrix exceeds addressable memory".into(),
        ));
    }
    Ok(elements)
}

/// Join equally wide finite point matrices in their original row order for one metric population.
pub(super) fn pooled_points(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    validate_points(first)?;
    validate_points(second)?;
    if first.ncols() != second.ncols() {
        return Err(DesignOptError::InvalidInput(
            "region point widths must match".into(),
        ));
    }
    let rows = first
        .nrows()
        .checked_add(second.nrows())
        .ok_or_else(|| DesignOptError::InvalidInput("pooled region row count overflowed".into()))?;
    checked_matrix_size(rows, first.ncols())?;
    let mut result = Array2::zeros((rows, first.ncols()));
    result
        .slice_axis_mut(Axis(0), Slice::from(..first.nrows()))
        .assign(&first);
    result
        .slice_axis_mut(Axis(0), Slice::from(first.nrows()..))
        .assign(&second);
    Ok(result)
}

/// Copy points, optionally translating and scaling the complete nonempty population by its bounding box.
/// Return that box for diagnostic reconstruction. Normalization needs at least one coordinate and one row.
pub(super) fn normalize_points(
    points: ArrayView2<'_, f64>,
    normalize: bool,
) -> Result<(Array2<f64>, Option<DesignBox>)> {
    validate_points(points)?;
    if !normalize {
        return Ok((points.to_owned(), None));
    }
    if points.nrows() == 0 || points.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "point normalization requires a nonempty population with at least one coordinate"
                .into(),
        ));
    }
    let lower = Array1::from_iter(
        points
            .columns()
            .into_iter()
            .map(|column| column.iter().copied().fold(f64::INFINITY, f64::min)),
    );
    let upper = Array1::from_iter(
        points
            .columns()
            .into_iter()
            .map(|column| column.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
    );
    let bounds = DesignBox::new(lower, upper)?;
    let normalized = bounds.unit_coordinates(points)?;
    Ok((normalized, Some(bounds)))
}

/// Calculate one minimum finite distance per query from a nonempty reference set using fixed parameters.
/// Validate both matrices' widths and finite coordinates once. References must contain a row.
/// Callers prepare this same metric from their complete finite participating population.
/// Return one nearest distance per query row. Checked numerical metric errors remain errors.
/// Reuse local workspace. Increment work once for each completed logical pair.
///
/// Query rows are processed in blocks of at most one million pairs. Each block stores bounded decision
/// estimates and refines only pairs that can still be the minimum, so the result is the scalar minimum.
/// Blocks follow the query row order, so the first failing pair in row-major order still gives the error.
/// A reference set of more than one million rows cannot form such a block; it streams every scalar pair.
pub(super) fn nearest_distances(
    query: ArrayView2<'_, f64>,
    reference: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    work: &mut usize,
) -> Result<Array1<f64>> {
    if reference.nrows() == 0 {
        return Err(DesignOptError::InvalidInput(
            "nearest-distance references must not be empty".into(),
        ));
    }
    if query.ncols() != metric.dimension()
        || reference.ncols() != metric.dimension()
        || query
            .iter()
            .chain(reference.iter())
            .any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "distance points must be finite vectors matching the prepared dimension".into(),
        ));
    }
    let mut workspace = DistanceWorkspace::new(metric);
    let mut nearest = Array1::from_elem(query.nrows(), f64::INFINITY);
    // Keep the extra decision storage at one million pairs or fewer per block.
    const BLOCK_PAIRS: usize = 1_000_000;
    if reference.nrows() <= BLOCK_PAIRS {
        let block_rows = (BLOCK_PAIRS / reference.nrows()).max(1);
        for block_start in (0..query.nrows()).step_by(block_rows) {
            let block_end = (block_start + block_rows).min(query.nrows());
            let block = query.slice_axis(Axis(0), Slice::from(block_start..block_end));
            let distances = DecisionDistances::new(block, reference, metric)?;
            for row in 0..block.nrows() {
                let incumbent = &mut nearest[block_start + row];
                for column in 0..reference.nrows() {
                    if let Some(value) =
                        distances.competitive(row, column, *incumbent, &mut workspace)?
                    {
                        *incumbent = incumbent.min(value);
                    }
                    *work = work.checked_add(1).ok_or_else(|| {
                        DesignOptError::Numerical("region distance-work counter overflowed".into())
                    })?;
                }
            }
        }
        return Ok(nearest);
    }
    for (row, query_point) in query.rows().into_iter().enumerate() {
        for reference_point in reference.rows() {
            nearest[row] = nearest[row].min(metric.distance_prevalidated(
                query_point,
                reference_point,
                &mut workspace,
            )?);
            *work = work.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("region distance-work counter overflowed".into())
            })?;
        }
    }
    Ok(nearest)
}
