//! Distance metrics between point rows, prepared once and reused.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

use crate::parallel::{WorkerCount, try_map_ordered};
use crate::{DesignOptError, Result};

#[path = "distance_statistics.rs"]
mod statistics;
pub use statistics::StatisticalDistance;

#[path = "distance_matrices.rs"]
mod matrices;

#[path = "distance_decisions.rs"]
mod decisions;
pub(super) use decisions::{ColumnDecisions, DecisionDistances};

/// A distance between two finite points of equal width, with its parameters.
///
/// Prepare it with [`PreparedDistanceMetric::new`] before use. The serialized names follow SciPy `cdist`:
/// `euclidean`, `sqeuclidean`, `cityblock`, `chebyshev`, `minkowski`, `seuclidean`, `mahalanobis`, `cosine`, and
/// `correlation`.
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
    /// `(sum |difference|^power)^(1 / power)`, with a positive finite `power`. A power below one does not satisfy
    /// the triangle inequality.
    Minkowski { power: f64 },
    #[serde(rename = "seuclidean")]
    /// Euclidean distance after dividing each coordinate difference by the square root of its positive finite
    /// `variance`.
    StandardizedEuclidean { variance: Array1<f64> },
    /// `sqrt(d^T * inverse_covariance * d)` for the difference `d`: a distance that accounts for correlated
    /// coordinates. [`PreparedDistanceMetric::new`] states the checks of the matrix.
    Mahalanobis { inverse_covariance: Array2<f64> },
    /// One minus the cosine of the angle between the two vectors, in `[0, 2]`. A zero vector is an error.
    Cosine,
    /// One minus the cosine of the centered vectors (one minus the Pearson correlation), in `[0, 2]`. A constant
    /// vector is an error.
    Correlation,
}

/// A checked metric for a fixed width, with its derived data computed once.
///
/// A prepared metric keeps its parameters fixed for every later comparison. A statistical metric estimated from
/// a population ([`from_population`](Self::from_population)) therefore gives the same distance for a pair, whatever
/// other points an operation compares. The preparation also computes derived data once: the factor of a
/// Mahalanobis matrix and the square roots of standardized-Euclidean variances.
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
    /// Check `metric` for points of width `dimension` and prepare its derived data.
    ///
    /// A Mahalanobis matrix is factored as `L * L.transpose()` with a lower triangular `L` (a Cholesky factor).
    /// The factor reads the lower triangle, so a tolerated rounding asymmetry does not change it. Width zero is
    /// valid. Invalid parameters never fall back to another metric.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for:
    /// - a Minkowski power that is not positive and finite;
    /// - a variance vector of another length or with a value that is not positive and finite;
    /// - a Mahalanobis matrix that is not finite, not `dimension` by `dimension`, not symmetric within
    ///   `100 * spacing(max(abs(matrix)))`, not positive definite, or with a reciprocal 1-norm condition number of
    ///   at most `100 * f64::EPSILON`. The condition check scales the matrix first, so a large norm does not
    ///   overflow.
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

    /// Return the point width that this metric compares.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Return the finite nonnegative distance between two finite points.
    ///
    /// Norms use a stable fold of `hypot`, and cosine reductions scale the vectors first, so these reductions avoid
    /// intermediate overflow. The Mahalanobis sums can still overflow when the distance is representable.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] for a nonfinite value or a length other than
    ///   [`dimension`](Self::dimension).
    /// - [`DesignOptError::Numerical`] for a zero cosine vector or a constant correlation vector, a distance that
    ///   is not finite, or a positive weighted product or square that underflows (a false zero distance).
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

    /// Return the distance from `query` to each row of `points`, in row order.
    ///
    /// Each value has the bits of [`distance`](Self::distance)`(query, row)`. The call checks the query once and
    /// uses one workspace for all rows, so it costs less than a loop of `distance` calls. An empty matrix returns
    /// an empty vector without any check.
    ///
    /// # Errors
    ///
    /// The error of `distance` for the first failing row: the error of a loop of `distance` calls.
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

/// Return the matrix of distances from each row of `first` to each row of `second`.
///
/// Entry `(i, j)` is the distance from row `i` of `first` to row `j` of `second`. The batch uses faster
/// reductions than a loop of [`PreparedDistanceMetric::distance`] calls where they are safe:
///
/// - Manhattan, Chebyshev, cosine, and correlation: every value has the bits of the scalar distance.
/// - Euclidean, squared Euclidean, and standardized Euclidean, with at most 1024 coordinates: four partial sums
///   of squares replace the `hypot` fold when every square is normal and finite. This holds for contiguous inputs
///   whose coordinates are zero or have magnitudes in `[2^-256, 2^256]`, with scales in `[2^-128, 2^128]`, or
///   per pair when the nonzero scaled differences lie in `[2^-450, 2^450]`. A value can then differ from the
///   scalar distance by rounding. Other inputs keep the `hypot` fold.
/// - Mahalanobis: the transformed difference vector has the bits of the scalar path; its norm can differ by a
///   relative `1024 * EPS * (d + 1)` with `EPS = 2^-52` and width `d`. This bound assumes that the library
///   `hypot` has a relative error of at most `256 * EPS`, returns finite nonnegative values for representable
///   norms, and returns positive zero for two zeros. Rust does not guarantee this accuracy on every platform.
/// - Minkowski: the scalar path.
///
/// Exact zero distances, input checks, and numerical errors are those of the scalar path. The selection
/// functions of this crate do not use these reductions, so their decisions keep the scalar rounding and ties.
///
/// Memory besides the output: the bounded Manhattan, Chebyshev, cosine, correlation, and Mahalanobis kernels pack
/// `4 * ceil(n_second / 4) * d` values of `second`; cosine and correlation also cache the scaled rows of both
/// inputs; Mahalanobis also stores `d * d` factor coefficients.
///
/// [`pairwise_distances_with_workers`] gives the same matrix with the rows filled on several threads.
///
/// # Errors
///
/// The errors of [`PreparedDistanceMetric::distance`], for the first failing pair in row-major order.
pub fn pairwise_distances(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
) -> Result<Array2<f64>> {
    pairwise_distances_with_workers(first, second, metric, WorkerCount::ONE)
}

/// Return the matrix of [`pairwise_distances`], with the output rows filled on up to `workers` threads.
///
/// The output rows are cut into contiguous blocks of whole rows. An output row depends only on its own row of
/// `first` and on read-only shared data, and each pair keeps its arithmetic order, so every value keeps its bits
/// for any worker count. An output with too little work, about `2^18` coordinate operations per block, stays
/// serial. Every worker count is valid: the fill uses at most one thread per output row.
/// [`WorkerCount::ONE`] gives the serial fill on the calling thread.
///
/// # Errors
///
/// The errors of [`pairwise_distances`]: the error of the first failing pair in row-major order, as in the
/// serial fill.
pub fn pairwise_distances_with_workers(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    workers: WorkerCount,
) -> Result<Array2<f64>> {
    if let Some(result) = matrices::try_fast_distances(first, second, metric, workers) {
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
        return pairwise_distances_stable(first, second, metric, workers);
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
    let output = distances
        .as_slice_mut()
        .expect("pairwise output is contiguous");
    if first.is_standard_layout()
        && second.is_standard_layout()
        && whole_input_norm_domain(first, second, metric)
    {
        fill_row_blocks(
            workers,
            first.nrows(),
            metric.dimension,
            output,
            |rows, values| {
                fill_domain_norms(
                    first.slice_axis(Axis(0), Slice::from(rows)),
                    second,
                    metric,
                    values,
                );
            },
        );
        return Ok(distances);
    }
    try_fill_row_blocks(
        workers,
        first.nrows(),
        metric.dimension,
        output,
        |rows, values| {
            fill_guarded_norms(
                first.slice_axis(Axis(0), Slice::from(rows)),
                second,
                metric,
                values,
            )
        },
    )?;
    Ok(distances)
}

/// Smallest number of coordinate operations, pairs times dimension, in one block of output rows.
///
/// About `2^18` operations of the fast kernels take some tenths of a millisecond, about the cost of
/// the thread starts on a busy computer. The value changes only the run time, never a result.
const MINIMUM_BLOCK_WORK: usize = 1 << 18;

/// Fill a row-major pairwise output in blocks of whole rows, on up to `workers` threads.
///
/// Inputs: `workers`, the largest number of threads; `rows`, the number of output rows;
/// `dimension`, the coordinates per pair, which sizes the blocks; `output`, the row-major output;
/// and `fill`, which fills the output rows of one row range, given as their slice of `output`.
/// See `try_fill_row_blocks` for the blocks and the theory.
fn fill_row_blocks<F>(
    workers: WorkerCount,
    rows: usize,
    dimension: usize,
    output: &mut [f64],
    fill: F,
) where
    F: Fn(Range<usize>, &mut [f64]) + Sync,
{
    let filled = try_fill_row_blocks(workers, rows, dimension, output, |range, values| {
        fill(range, values);
        Ok::<(), std::convert::Infallible>(())
    });
    match filled {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// Fill a row-major pairwise output in blocks of whole rows and return the first row-major error.
///
/// Inputs: as for `fill_row_blocks`; here `fill` fills its rows in row-major order and returns
/// its first error. Output: `Ok(())`, or the error of the lowest failing block.
///
/// Behavior: with one worker, one output row, or when one block would hold all rows, `fill`
/// receives all rows on the calling thread. Otherwise the rows form contiguous blocks with at least
/// `MINIMUM_BLOCK_WORK` coordinate operations each, about four blocks per thread, so that
/// threads that finish early take more blocks. Each block owns its output rows; the mutex only
/// hands that exclusive borrow to the worker that takes the block.
/// The block sizes use at most one thread per row, so every accepted worker count, also
/// `usize::MAX`, gives a valid size; the arithmetic saturates instead of overflowing.
///
/// Theory: a block reads only shared read-only data and writes only its own rows, so the blocks
/// are independent. A serial fill stops at the first row-major error. That error lies in the
/// lowest failing block and is the first error of that block, so the returned error is the
/// serial one.
fn try_fill_row_blocks<E, F>(
    workers: WorkerCount,
    rows: usize,
    dimension: usize,
    output: &mut [f64],
    fill: F,
) -> std::result::Result<(), E>
where
    E: Send,
    F: Fn(Range<usize>, &mut [f64]) -> std::result::Result<(), E> + Sync,
{
    // A block holds at least one row, so more threads than rows cannot take work.
    let threads = workers.get().min(rows);
    if threads <= 1 || output.is_empty() {
        return fill(0..rows, output);
    }
    let columns = output.len() / rows;
    let minimum_rows = MINIMUM_BLOCK_WORK.div_ceil(columns.saturating_mul(dimension.max(1)));
    let block_rows = rows.div_ceil(threads.saturating_mul(4)).max(minimum_rows);
    if block_rows >= rows {
        return fill(0..rows, output);
    }
    let blocks: Vec<(Range<usize>, Mutex<&mut [f64]>)> = output
        .chunks_mut(block_rows * columns)
        .enumerate()
        .map(|(block, values)| {
            let start = block * block_rows;
            (start..start + values.len() / columns, Mutex::new(values))
        })
        .collect();
    try_map_ordered(workers, &blocks, |_, (range, values)| {
        let mut values = values.lock().unwrap_or_else(PoisonError::into_inner);
        fill(range.clone(), &mut values)
    })?;
    Ok(())
}

/// Fill the output rows of `first` with guarded norm distances to every row of `second`.
///
/// Inputs: finite rows of the metric's width, an Euclidean-family metric, and the row-major
/// output rows of `first`. Output: `Ok(())`, or the first row-major pair error.
/// Each pair uses `guarded_norm_distance`; one workspace serves all pairs of the block.
fn fill_guarded_norms(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    output: &mut [f64],
) -> Result<()> {
    let mut workspace = DistanceWorkspace::new(metric);
    for (point, output_row) in first
        .rows()
        .into_iter()
        .zip(output.chunks_exact_mut(second.nrows()))
    {
        for (other, value) in second.rows().into_iter().zip(output_row) {
            *value = guarded_norm_distance(point, other, metric, &mut workspace)?;
        }
    }
    Ok(())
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

/// Fill the nonempty row-major output rows of `first` for contiguous inputs in the certified whole-input norm domain.
/// Input width is positive and matches the metric. Return no error because all arithmetic is representable.
/// Preserve subtraction before division, four coordinate-modulo-four sums, and row-major pair order.
/// These operations equal the guarded sum path. Exact zero distances retain positive-zero bits.
fn fill_domain_norms(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    output: &mut [f64],
) {
    let width = metric.dimension;
    let first_values = first.as_slice().expect("domain input is contiguous");
    let second_values = second.as_slice().expect("domain input is contiguous");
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
/// `workers` fills blocks of output rows on several threads; values and errors do not change.
pub(super) fn pairwise_distances_stable(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    workers: WorkerCount,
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
            workers,
        );
    }
    if matches!(
        metric.metric,
        DistanceMetric::Euclidean
            | DistanceMetric::SquaredEuclidean
            | DistanceMetric::StandardizedEuclidean { .. }
    ) {
        return pairwise_interleaved_norms(first, second, metric, distances, false, workers);
    }
    let output = distances
        .as_slice_mut()
        .expect("pairwise output is contiguous");
    // Each output row compares its own first row with every second row.
    try_fill_row_blocks(
        workers,
        first.nrows(),
        metric.dimension,
        output,
        |rows, values| {
            let mut workspace = DistanceWorkspace::new(metric);
            for (point, output_row) in first
                .slice_axis(Axis(0), Slice::from(rows))
                .rows()
                .into_iter()
                .zip(values.chunks_exact_mut(second.nrows()))
            {
                for (other, value) in second.rows().into_iter().zip(output_row) {
                    *value = metric.distance_prevalidated(point, other, &mut workspace)?;
                }
            }
            Ok(())
        },
    )?;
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
        return pairwise_distances_stable(points, points, metric, WorkerCount::ONE);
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
        return pairwise_interleaved_norms(
            points,
            points,
            metric,
            distances,
            true,
            WorkerCount::ONE,
        );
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
/// `workers` fills blocks of output rows on several threads from the shared row caches.
fn pairwise_cosine_distances(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    centered: bool,
    mut distances: Array2<f64>,
    workers: WorkerCount,
) -> Result<Array2<f64>> {
    let first = CosineRows::new(first, centered);
    let second = CosineRows::new(second, centered);
    let (rows, columns) = distances.dim();
    let dimension = first.coordinates.ncols();
    let output = distances
        .as_slice_mut()
        .expect("pairwise output is contiguous");
    // Each output row reads only its own cached first row and the shared second-row cache.
    try_fill_row_blocks(workers, rows, dimension, output, |block, values| {
        for (row, output_row) in block.zip(values.chunks_exact_mut(columns)) {
            for (column, value) in output_row.iter_mut().enumerate() {
                *value = cached_cosine_distance(&first, &second, row, column)?;
            }
        }
        Ok(())
    })?;
    Ok(distances)
}

/// Return the cosine or correlation distance of one pair from cached row statistics.
///
/// Inputs: the two row caches and the indices of the pair. Output: a finite distance in
/// `[0, 2]`, or the error of the scalar method for a constant or zero row.
fn cached_cosine_distance(
    first: &CosineRows,
    second: &CosineRows,
    row: usize,
    column: usize,
) -> Result<f64> {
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
    Ok(result)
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
/// computed. After the fill, each value is mirrored, which `self_distances_stable` justifies.
/// `workers` fills blocks of output rows on several threads; each block writes only its rows.
fn pairwise_interleaved_norms(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    mut distances: Array2<f64>,
    symmetric: bool,
    workers: WorkerCount,
) -> Result<Array2<f64>> {
    let columns = second.nrows();
    let output = distances
        .as_slice_mut()
        .expect("pairwise output is contiguous");
    try_fill_row_blocks(
        workers,
        first.nrows(),
        metric.dimension,
        output,
        |rows, values| interleaved_norm_rows(first, second, metric, symmetric, rows, values),
    )?;
    if symmetric {
        for row in 0..columns {
            for column in row + 1..columns {
                distances[(column, row)] = distances[(row, column)];
            }
        }
    }
    Ok(distances)
}

/// Fill the output rows `rows` of `pairwise_interleaved_norms`, four pairs at a time.
///
/// Inputs: the inputs of `pairwise_interleaved_norms`, the row range, and its row-major output
/// rows. With `symmetric`, only the pairs with `column >= row` are written. Output: `Ok(())`, or
/// the earliest row-major pair error of the range.
fn interleaved_norm_rows(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    symmetric: bool,
    rows: Range<usize>,
    output: &mut [f64],
) -> Result<()> {
    let standard_deviations = metric.standard_deviations.as_ref();
    let squared = matches!(metric.metric, DistanceMetric::SquaredEuclidean);
    let columns = second.nrows();
    for (row, output_row) in rows.zip(output.chunks_exact_mut(columns)) {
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
                output_row[start + lane] = result;
            }
        }
    }
    Ok(())
}
