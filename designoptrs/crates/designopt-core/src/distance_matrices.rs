//! Bounded public matrix kernels and compact error terms for optional decision refinement.
//!
//! This module changes no scalar metric calculation. An ineligible input returns `None`.
//! The caller then retains its checked stable algorithm, including its first numerical error.
//! Error terms describe distance values, not squared distances. No second pairwise matrix is stored.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array2, ArrayView2};

use super::{CosineRows, DistanceMetric, PreparedDistanceMetric, fill_row_blocks};
use crate::parallel::WorkerCount;
use crate::{DesignOptError, Result};

#[cfg(test)]
#[path = "../tests/fixtures/matrix_error_envelopes.rs"]
mod matrix_error_envelopes;

/// Approximate distances and an absolute error envelope relative to stable scalar comparisons.
/// Rows and columns follow the two finite input row orders. The matrix is standard layout.
pub(super) struct FastDistanceMatrix {
    pub(super) values: Array2<f64>,
    pub(super) roundoff: MatrixRoundoff,
}

/// Compact rounding metadata for an entire matrix, in distance units.
/// The guarded norm variant compares two reductions of the same bitwise transformed vector.
pub(super) enum MatrixRoundoff {
    /// Coordinate order and arithmetic equal the scalar metric. Every output bit is retained.
    Exact,
    /// Direct squared sums replace scalar hypot only when every transformed square is normal and finite.
    /// The envelope assumes each library hypot has relative error at most `256 * f64::EPSILON`.
    /// Representable norms must return finite nonnegative values; hypot of two zeros must return positive zero.
    /// These are explicit library assumptions. Rust does not guarantee this accuracy on every platform.
    GuardedNorm { relative: f64 },
}

impl FastDistanceMatrix {
    /// Bound the absolute difference from a stable scalar distance at a valid output index.
    /// Return zero for exact kernels. Guarded norm bounds cover only the shared vector's norm reduction.
    /// Decision callers refine any candidate whose interval overlaps a competing candidate interval.
    pub(super) fn absolute_error(&self, row: usize, column: usize) -> f64 {
        match &self.roundoff {
            MatrixRoundoff::Exact => 0.0,
            MatrixRoundoff::GuardedNorm { relative } => relative * self.values[(row, column)],
        }
    }
}

/// Try a contiguous bounded matrix calculation for five fixed metric families.
/// Inputs have finite rows matching `metric`. Invalid widths or coordinates return the public input error.
/// Return `None` for unsupported metrics, empty products, zero width, strides, or an uncertified numerical range.
/// Empty and zero-width inputs use the existing caller, which retains signed zeros and angular error rules.
/// Angular row errors remain deferred to their first row-major pair. Other eligible kernels cannot fail numerically.
/// Angular and Mahalanobis memory grow with input coordinates. Mahalanobis also stores `dimension^2` factor coefficients.
/// `workers` fills blocks of output rows on several threads. Every value keeps its bits.
pub(super) fn try_fast_matrix(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    workers: WorkerCount,
) -> Option<Result<FastDistanceMatrix>> {
    if !matches!(
        metric.metric,
        DistanceMetric::Manhattan
            | DistanceMetric::Chebyshev
            | DistanceMetric::Cosine
            | DistanceMetric::Correlation
            | DistanceMetric::Mahalanobis { .. }
    ) || metric.dimension == 0
        || metric.dimension > 1024
        || first.nrows() == 0
        || second.nrows() == 0
        || !first.is_standard_layout()
        || !second.is_standard_layout()
    {
        return None;
    }
    if first.ncols() != metric.dimension
        || second.ncols() != metric.dimension
        || first
            .iter()
            .chain(second.iter())
            .any(|value| !value.is_finite())
    {
        return Some(Err(DesignOptError::InvalidInput(
            "distance matrices must be finite and match the prepared dimension".into(),
        )));
    }
    if !bounded_coordinates(first, second) {
        return None;
    }
    match &metric.metric {
        DistanceMetric::Manhattan | DistanceMetric::Chebyshev => {
            let kind = if matches!(metric.metric, DistanceMetric::Manhattan) {
                RowReduction::SumAbsolute
            } else {
                RowReduction::MaximumAbsolute
            };
            Some(Ok(FastDistanceMatrix {
                values: tiled_row_distances(first, second, kind, workers),
                roundoff: MatrixRoundoff::Exact,
            }))
        }
        DistanceMetric::Cosine | DistanceMetric::Correlation => {
            Some(angular_matrix(first, second, metric, workers))
        }
        DistanceMetric::Mahalanobis { .. } => {
            let factor = metric.transform.as_ref()?;
            if !factor.is_standard_layout() || !bounded_factor(factor) {
                return None;
            }
            Some(Ok(FastDistanceMatrix {
                values: difference_first_mahalanobis(first, second, factor, workers),
                roundoff: MatrixRoundoff::GuardedNorm {
                    relative: 1024.0 * f64::EPSILON * (metric.dimension + 1) as f64,
                },
            }))
        }
        _ => None,
    }
}

/// Try a public batch with exact reductions or a guarded shared-vector norm.
/// Input and eligibility rules match `try_fast_matrix`. Return `None` to keep the existing stable path.
/// Manhattan, Chebyshev, cosine, and correlation retain scalar bits.
/// Mahalanobis keeps every transformed coordinate bit and permits `1024 * EPS * (dimension + 1)` relative norm rounding.
/// Here `EPS = 2^-52`. This envelope assumes each library hypot has relative error at most `256 * EPS`.
/// Representable norms must return finite nonnegative values, and hypot of two zeros must return positive zero.
/// These are explicit library assumptions, not a universal Rust guarantee.
/// Unsafe transformed magnitudes retain the original hypot reduction. Exact zeros and numerical errors stay unchanged.
/// `workers` fills blocks of output rows on several threads. Every value keeps its bits.
pub(super) fn try_fast_distances(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    workers: WorkerCount,
) -> Option<Result<Array2<f64>>> {
    Some(
        try_fast_matrix(first, second, metric, workers)?.map(|matrix| {
            debug_assert!(matrix.absolute_error(0, 0).is_finite());
            matrix.values
        }),
    )
}

/// Check a sufficient domain for normal finite differences and products across every input pair.
/// Input width is in `1..=1024`. Return true for zero coordinates or magnitudes in `[2^-256, 2^256]`.
/// Distinct admitted binary64 coordinates differ by at least `2^-308` and at most `2^257`.
/// Manhattan sums cannot exceed `2^267`. Chebyshev needs no sum. Subtractions retain the scalar coordinate order.
pub(super) fn bounded_coordinates(first: ArrayView2<'_, f64>, second: ArrayView2<'_, f64>) -> bool {
    const MINIMUM: f64 = f64::from_bits(767_u64 << 52);
    const MAXIMUM: f64 = f64::from_bits(1279_u64 << 52);
    first.iter().chain(second.iter()).all(|value| {
        let magnitude = value.abs();
        magnitude == 0.0 || (MINIMUM..=MAXIMUM).contains(&magnitude)
    })
}

/// Certify zero or finite factor entries with magnitude in `[2^-128, 2^128]`.
/// Return false for a factor outside this sufficient domain, including extremely small nonzero entries.
/// Combined with bounded coordinates, every original nonzero difference product is at least `2^-436`.
/// Each product is at most `2^385`; 1024-term transformed sums are at most `2^395` in magnitude.
/// Products therefore cannot underflow or overflow in the original scalar algorithm. Its norm remains finite.
pub(super) fn bounded_factor(factor: &Array2<f64>) -> bool {
    const MINIMUM: f64 = f64::from_bits(895_u64 << 52);
    const MAXIMUM: f64 = f64::from_bits(1151_u64 << 52);
    factor.iter().all(|value| {
        let magnitude = value.abs();
        magnitude == 0.0 || (MINIMUM..=MAXIMUM).contains(&magnitude)
    })
}

/// Select one coordinate-order reduction for four independent output pairs.
#[derive(Clone, Copy)]
enum RowReduction {
    SumAbsolute,
    MaximumAbsolute,
}

/// Calculate bounded row distances with four independent lanes and contiguous coordinate loads.
/// Both matrices are standard layout with equal positive width. Return their standard-layout pairwise matrix.
/// Manhattan and Chebyshev use exactly the scalar coordinate order. No reassociation of a pair sum is requested.
/// Chebyshev uses ordered greater-than updates because all absolute differences and accumulators are finite and nonnegative.
/// Absolute zero is positive zero. Equal operands therefore have identical bits, so retaining the old accumulator is exact.
/// This avoids the extra NaN handling of a general floating-point maximum. The existing input domain excludes NaNs.
/// Packing duplicates at most three padding rows and uses `4 * ceil(second_rows/4) * dimension` doubles.
/// Each output row reads only its own first row and the shared packed second rows, so `workers`
/// can fill blocks of output rows on several threads.
fn tiled_row_distances(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    kind: RowReduction,
    workers: WorkerCount,
) -> Array2<f64> {
    let width = first.ncols();
    let first_values = first.as_slice().expect("certified contiguous first rows");
    let second_values = second.as_slice().expect("certified contiguous second rows");
    let mut packed = vec![[0.0_f64; 4]; second.nrows().div_ceil(4) * width];
    for (row, values) in second_values.chunks_exact(width).enumerate() {
        let tile = &mut packed[(row / 4) * width..(row / 4 + 1) * width];
        for (coordinate, lanes) in values.iter().zip(tile) {
            lanes[row & 3] = *coordinate;
        }
    }
    let mut output = Array2::zeros((first.nrows(), second.nrows()));
    let columns = second.nrows();
    let fill_rows = |rows: std::ops::Range<usize>, block: &mut [f64]| {
        let points = &first_values[rows.start * width..rows.end * width];
        for (point, output_row) in points
            .chunks_exact(width)
            .zip(block.chunks_exact_mut(columns))
        {
            tiled_row(point, &packed, width, kind, output_row);
        }
    };
    fill_row_blocks(
        workers,
        first.nrows(),
        width,
        output.as_slice_mut().expect("contiguous output"),
        fill_rows,
    );
    output
}

/// Fill one output row of `tiled_row_distances` from one first row and the packed second rows.
#[inline]
fn tiled_row(
    point: &[f64],
    packed: &[[f64; 4]],
    width: usize,
    kind: RowReduction,
    output_row: &mut [f64],
) {
    for (tile, values) in packed.chunks_exact(width).zip(output_row.chunks_mut(4)) {
        let mut sums = [0.0_f64; 4];
        // Dispatch once per tile. Each inner loop exposes four independent equal-order reductions.
        match kind {
            RowReduction::SumAbsolute => {
                for (a, b) in point.iter().zip(tile) {
                    sums[0] += (a - b[0]).abs();
                    sums[1] += (a - b[1]).abs();
                    sums[2] += (a - b[2]).abs();
                    sums[3] += (a - b[3]).abs();
                }
            }
            RowReduction::MaximumAbsolute => {
                for (a, b) in point.iter().zip(tile) {
                    let differences = [
                        (a - b[0]).abs(),
                        (a - b[1]).abs(),
                        (a - b[2]).abs(),
                        (a - b[3]).abs(),
                    ];
                    if differences[0] > sums[0] {
                        sums[0] = differences[0];
                    }
                    if differences[1] > sums[1] {
                        sums[1] = differences[1];
                    }
                    if differences[2] > sums[2] {
                        sums[2] = differences[2];
                    }
                    if differences[3] > sums[3] {
                        sums[3] = differences[3];
                    }
                }
            }
        }
        values.copy_from_slice(&sums[..values.len()]);
    }
}

/// Find the first row-major angular pair with deferred scalar domain flags.
/// Inputs contain at least one row. Return its two indices, or `None` when all pairs are valid.
/// A bad second row first appears in output row zero; a bad first row first appears in column zero.
/// The caller evaluates that pair with the scalar method to preserve constant-before-zero error priority.
fn first_angular_failure(first: &CosineRows, second: &CosineRows) -> Option<(usize, usize)> {
    let bad_first = (0..first.norms.len())
        .find(|&row| first.constant[row] || first.zero_scale[row] || first.norms[row] == 0.0);
    let bad_second = (0..second.norms.len())
        .find(|&row| second.constant[row] || second.zero_scale[row] || second.norms[row] == 0.0);
    if let Some(column) = bad_second {
        Some((0, if bad_first == Some(0) { 0 } else { column }))
    } else {
        bad_first.map(|row| (row, 0))
    }
}

/// Prepare stable scalar row statistics, then calculate four independent angular dot products per tile.
/// Inputs satisfy the bounded nonempty contiguous domain. Return distances in `[0, 2]` or the first scalar domain error.
/// Scaling, means, norms, dot coordinate order, division order, and clamping retain the scalar arithmetic.
/// Pair lanes expose independent arithmetic to automatic vectorization without changing any pair's addition order.
/// Storage includes the scaled input caches and one packed copy of the second scaled input.
/// Each output row reads only its own cached first row and the shared packed second rows, so
/// `workers` can fill blocks of output rows on several threads.
fn angular_matrix(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    workers: WorkerCount,
) -> Result<FastDistanceMatrix> {
    let centered = matches!(metric.metric, DistanceMetric::Correlation);
    let first_rows = CosineRows::new(first, centered);
    let second_rows = CosineRows::new(second, centered);
    if let Some((row, column)) = first_angular_failure(&first_rows, &second_rows) {
        return Err(metric
            .distance(first.row(row), second.row(column))
            .expect_err("deferred scalar domain failure"));
    }
    let width = metric.dimension;
    let mut packed = vec![[0.0_f64; 4]; second.nrows().div_ceil(4) * width];
    for (row, values) in second_rows
        .coordinates
        .as_slice()
        .expect("contiguous scaled rows")
        .chunks_exact(width)
        .enumerate()
    {
        for (value, lanes) in values
            .iter()
            .zip(&mut packed[(row / 4) * width..(row / 4 + 1) * width])
        {
            lanes[row & 3] = *value;
        }
    }
    let mut values = Array2::zeros((first.nrows(), second.nrows()));
    let columns = second.nrows();
    let coordinates = first_rows
        .coordinates
        .as_slice()
        .expect("contiguous scaled rows");
    let fill_rows = |rows: std::ops::Range<usize>, block: &mut [f64]| {
        let points = &coordinates[rows.start * width..rows.end * width];
        for (row, (point, output)) in rows.zip(
            points
                .chunks_exact(width)
                .zip(block.chunks_exact_mut(columns)),
        ) {
            angular_row(
                point,
                first_rows.norms[row],
                &second_rows.norms,
                &packed,
                width,
                output,
            );
        }
    };
    fill_row_blocks(
        workers,
        first.nrows(),
        width,
        values.as_slice_mut().expect("contiguous output"),
        fill_rows,
    );
    Ok(FastDistanceMatrix {
        values,
        roundoff: MatrixRoundoff::Exact,
    })
}

/// Fill one output row of `angular_matrix` from one scaled first row and its norm.
#[inline]
fn angular_row(
    point: &[f64],
    norm: f64,
    second_norms: &[f64],
    packed: &[[f64; 4]],
    width: usize,
    output: &mut [f64],
) {
    for (tile_index, (tile, output)) in packed
        .chunks_exact(width)
        .zip(output.chunks_mut(4))
        .enumerate()
    {
        let mut products = [0.0; 4];
        for (a, b) in point.iter().zip(tile) {
            products[0] += a * b[0];
            products[1] += a * b[1];
            products[2] += a * b[2];
            products[3] += a * b[3];
        }
        for (lane, value) in output.iter_mut().enumerate() {
            let cosine = (products[lane] / norm) / second_norms[4 * tile_index + lane];
            *value = 1.0 - cosine.clamp(-1.0, 1.0);
        }
    }
}

/// Calculate four independent Mahalanobis pairs from their original difference-first transformed vectors.
/// Inputs and factor satisfy the whole-input range proofs above. Return their finite nonnegative pairwise matrix.
/// Transpose factor columns once. Skip only each column's exact leading zeros and retain every remaining product order.
/// This handles triangular Cholesky factors and general pseudoinverse factors without assuming a triangular structure.
/// Pack four second-row coordinates together. Each lane retains its own differences, transformed vector, and norm state.
/// Missing tail lanes contain zero coordinates. Their results are discarded; valid lanes never depend on padding.
/// Independent lanes expose single instruction, multiple data (SIMD) operations without reassociating any pair's sum.
/// Original products cannot underflow or overflow in this domain. Unsafe inputs keep the original checked caller.
/// Four positive partial sums replace hypot only for transformed magnitudes in `[2^-450, 2^450]`, or exact zero.
/// These squares are normal and their total is at most `2^910`. Other transformed vectors use scalar-order hypot.
/// The transformed vector is bitwise unchanged, so cancellation and null directions need no extra uncertainty term.
/// For exact norm `N`, squared-sum norm `F`, and scalar norm `H`, let `u = EPS/2` and `gamma(n) = n*u/(1-n*u)`.
/// Round-to-nearest basic operations give `|F-N| <= alpha*N`, with `alpha = gamma(dimension + 8)`.
/// Assume each library hypot has relative error at most `256*EPS` and retains finite nonnegative representable norms.
/// The scalar fold then gives `|H-N| <= beta*N`, with `beta = gamma(512*dimension)`.
/// Thus `|F-H| <= (alpha+beta)/(1-alpha)*F < 1024*EPS*(dimension+1)*F` for widths `1..=1024`.
/// The library assumptions also require positive-zero output for hypot of two zeros. Rust supplies no universal precision guarantee.
/// Extra memory is `dimension^2` coefficients, `dimension` starts, two four-lane row buffers, and packed second rows.
/// Packing uses `4 * ceil(second_rows/4) * dimension` doubles. No allocation occurs inside a pair or tile loop.
/// Each output row reads only its own first row and the shared coefficients and packed rows, so
/// `workers` can fill blocks of output rows on several threads. Each block has its own two
/// four-lane row buffers.
fn difference_first_mahalanobis(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    factor: &Array2<f64>,
    workers: WorkerCount,
) -> Array2<f64> {
    let width = first.ncols();
    let coefficients: Vec<f64> = (0..width)
        .flat_map(|column| (0..width).map(move |row| factor[(row, column)]))
        .collect();
    let starts: Vec<usize> = coefficients
        .chunks_exact(width)
        .map(|column| {
            column
                .iter()
                .position(|value| *value != 0.0)
                .unwrap_or(width)
        })
        .collect();
    let mut packed = vec![[0.0_f64; 4]; second.nrows().div_ceil(4) * width];
    for (row, values) in second
        .as_slice()
        .expect("contiguous second rows")
        .chunks_exact(width)
        .enumerate()
    {
        let tile = &mut packed[(row / 4) * width..(row / 4 + 1) * width];
        for (coordinate, lanes) in values.iter().zip(tile) {
            lanes[row & 3] = *coordinate;
        }
    }
    let mut output = Array2::zeros((first.nrows(), second.nrows()));
    let columns = second.nrows();
    let first_values = first.as_slice().expect("contiguous first rows");
    let fill_rows = |rows: std::ops::Range<usize>, block: &mut [f64]| {
        let mut differences = vec![[0.0_f64; 4]; width];
        let mut transformed = vec![[0.0_f64; 4]; width];
        let points = &first_values[rows.start * width..rows.end * width];
        for (point, values) in points
            .chunks_exact(width)
            .zip(block.chunks_exact_mut(columns))
        {
            mahalanobis_row(
                point,
                &coefficients,
                &starts,
                &packed,
                &mut differences,
                &mut transformed,
                values,
            );
        }
    };
    fill_row_blocks(
        workers,
        first.nrows(),
        width,
        output.as_slice_mut().expect("contiguous output"),
        fill_rows,
    );
    output
}

/// Fill one output row of `difference_first_mahalanobis` from one first row.
///
/// Inputs: the first row, the transposed factor columns and their first nonzero rows, the packed
/// second rows, and two four-lane row buffers of the factor width. Output: the row's distances.
#[inline]
fn mahalanobis_row(
    point: &[f64],
    coefficients: &[f64],
    starts: &[usize],
    packed: &[[f64; 4]],
    differences: &mut [[f64; 4]],
    transformed: &mut [[f64; 4]],
    values: &mut [f64],
) {
    const MINIMUM: f64 = f64::from_bits(573_u64 << 52);
    const MAXIMUM: f64 = f64::from_bits(1473_u64 << 52);
    let width = point.len();
    for (tile, values) in packed.chunks_exact(width).zip(values.chunks_mut(4)) {
        for ((difference, a), b) in differences.iter_mut().zip(point).zip(tile) {
            difference[0] = a - b[0];
            difference[1] = a - b[1];
            difference[2] = a - b[2];
            difference[3] = a - b[3];
        }
        let mut ordinary = [true; 4];
        let mut partial = [[0.0_f64; 4]; 4];
        for (column, ((coefficient, start), coordinate)) in coefficients
            .chunks_exact(width)
            .zip(starts)
            .zip(transformed.iter_mut())
            .enumerate()
        {
            let mut sum = [0.0_f64; 4];
            for (coefficient, difference) in
                coefficient[*start..].iter().zip(&differences[*start..])
            {
                // Each lane keeps the baseline product and addition sequence for this column.
                sum[0] += coefficient * difference[0];
                sum[1] += coefficient * difference[1];
                sum[2] += coefficient * difference[2];
                sum[3] += coefficient * difference[3];
            }
            *coordinate = sum;
            for (lane, component) in sum.iter().enumerate() {
                let magnitude = component.abs();
                if magnitude == 0.0 || (MINIMUM..=MAXIMUM).contains(&magnitude) {
                    partial[column & 3][lane] += magnitude * magnitude;
                } else {
                    ordinary[lane] = false;
                }
            }
        }
        for (lane, value) in values.iter_mut().enumerate() {
            *value = if ordinary[lane] {
                (((partial[0][lane] + partial[1][lane]) + partial[2][lane]) + partial[3][lane])
                    .sqrt()
            } else {
                transformed
                    .iter()
                    .fold(0.0_f64, |norm, coordinate| norm.hypot(coordinate[lane]))
            };
        }
    }
}
