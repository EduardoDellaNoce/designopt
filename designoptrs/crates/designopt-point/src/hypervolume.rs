//! Hypervolume of a set of minimized objective vectors up to a reference point.
//!
//! The hypervolume of a Pareto archive is the measure of the objective-space region that the
//! archive dominates and that the reference point bounds. A larger value means a front that is
//! closer to the ideal point or that covers more of the tradeoff. It is the success measure of the
//! hypervolume target stop of `pareto_search`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};
use serde::Serialize;

/// A hypervolume target: stop a Pareto search when its archive dominates at least `target`.
///
/// Both values are given together. `reference_point` holds one finite value per objective, and
/// `target` is a positive finite measure in the product of the objective units.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HypervolumeTarget {
    /// Finite reference point, one value per minimized objective. Rows that are not strictly
    /// better than it in every objective add no measure.
    pub reference_point: Array1<f64>,
    /// Positive finite hypervolume that ends the search with `ObjectiveThreshold`.
    pub target: f64,
}

impl HypervolumeTarget {
    /// Check a nonempty finite reference point and a positive finite target.
    /// Return an input error otherwise. The objective count is checked when the archive is known.
    pub fn validate(&self) -> Result<()> {
        if self.reference_point.is_empty()
            || self.reference_point.iter().any(|value| !value.is_finite())
            || !self.target.is_finite()
            || self.target <= 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "a hypervolume target needs a nonempty finite reference point and a positive finite target"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Choose optional preprocessing and threads for `pareto_hypervolume_with_options`.
///
/// The default keeps every row and uses one thread, so it gives the same value as
/// `pareto_hypervolume`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypervolumeOptions {
    /// Remove each row whose box another row contains before the slicing. Default: false.
    ///
    /// A contained row adds no measure, so the exact measure does not change. The slicing then
    /// sorts and visits fewer rows. Tradeoff: the sum has other terms in another order, so the
    /// value can differ in the last bits, and a value near a target can change a stop decision.
    /// A removed row also cannot make the result unavailable, so the result can be a value where
    /// the default gives `None`. The filter costs at most `n^2 * m` comparisons for `n` rows and
    /// `m` objectives, which can exceed the work that it saves when few rows are contained.
    pub remove_dominated_rows: bool,
    /// Number of threads for the top-level slices of four or more objectives.
    /// Default: `WorkerCount::ONE`, the serial loop.
    ///
    /// The slices of the outer loop are independent, and their volumes are added in slice order,
    /// so the value and the unavailable signal are the same, bit for bit, for any worker count.
    /// Two and three objectives stay serial, and so do fronts whose slicing visits fewer than
    /// `2^20` rows (`n^(m-1) / (m-1)!` for `n` rows and `m` objectives, for example fewer than
    /// 185 rows of four objectives or 71 rows of five). One call is then short, and thread starts
    /// would cost more than they save.
    pub workers: WorkerCount,
}

/// Smallest estimated slicing work, in row visits, for which the top-level slices use threads.
///
/// About `2^20` visits take about one millisecond on one thread. Below this size the thread
/// starts cost about as much as the parallel slices save. The value changes only the run time,
/// never a result.
const PARALLEL_MINIMUM_VISITS: f64 = 1_048_576.0;

/// Return the estimated row visits `n^(m-1) / (m-1)!` of the slicing for `count` rows and
/// `columns` objectives. The estimate only chooses between the serial and the parallel loop.
fn slicing_visits(count: usize, columns: usize) -> f64 {
    (1..columns).fold(1.0, |visits, level| visits * count as f64 / level as f64)
}

/// Return the hypervolume that the rows of `objectives` dominate up to `reference`.
///
/// Inputs: one minimized objective vector per row (finite values, at least one column), and one
/// finite reference value per column. Zero rows are valid and give zero.
/// Output: `Some(value)` with `value >= 0`, or `None` when the value is unavailable: a distance or
/// the measure overflows the floating-point range, or a scaled distance, a slice product, or the
/// measure falls below the normal range, where measure can be lost. A row with any value at or
/// above its reference value adds no measure.
/// Errors: an input error for a nonfinite value, zero columns, or a reference of another width.
///
/// Behavior: each row `y` dominates the box of points `z` with `y_j <= z_j <= r_j` for every
/// objective `j`. The result is the measure of the union of these boxes. It is exact as an
/// algorithm (no sampling). Its floating-point value has the rounding of ordinary sums and
/// products.
///
/// Theory: with the distances `a_ij = r_j - y_ij`, every box becomes `[0, a_i]`.
/// - Two objectives: sort the rows by `a_i1`, largest first. The union is a staircase, so the
///   measure is the sum of `a_i1 * (a_i2 - h)` over rows that raise the running height `h`.
/// - More objectives: hypervolume by slicing objectives (HSO). Sort the rows by the last distance,
///   largest first. Between two successive last distances, the cross-section is the union of the
///   boxes of the rows above the slice, which is an `(m-1)`-objective hypervolume. The work grows
///   at most like `n^(m-1)` for `n` rows and `m` objectives.
///
/// Scaling: before any product, each objective's distances are multiplied by one power of two, so
/// that the largest distance of every objective lies in `[1, 2)`. A power-of-two scale is exact.
/// The scaled measure is at most `2^m`, so no intermediate cross-section overflows, and objectives
/// with very different units do not underflow because of their units alone. The scaling cannot
/// help a distance more than about `2^1022` times smaller than the largest distance of its
/// objective, or a slice product below the normal range: such a contribution would be lost or
/// rounded without a bound, so the function returns `None` instead of a value that is too small.
/// Tradeoff: a front with one such extreme row gives `None`, even when that row adds a negligible
/// share. The final value multiplies the scaled measure by the product of the scales, which is
/// exact while the result is a normal double; a result outside the normal range gives `None`.
pub fn pareto_hypervolume(
    objectives: ArrayView2<'_, f64>,
    reference: ArrayView1<'_, f64>,
) -> Result<Option<f64>> {
    pareto_hypervolume_with_options(objectives, reference, &HypervolumeOptions::default())
}

/// Return the hypervolume of `pareto_hypervolume`, with optional row preprocessing.
///
/// Inputs, output, errors, and the slicing method are those of `pareto_hypervolume`. `options`
/// selects the preprocessing; the default options give the same value as `pareto_hypervolume`.
/// With `remove_dominated_rows`, the rows that another row contains are removed after the
/// distances are formed. Of several equal rows, the first one stays. See `HypervolumeOptions`
/// for the effect on rounding and on the unavailable signal. With `workers` above one, four or
/// more objectives compute the top-level slices on several threads; the value does not change.
pub fn pareto_hypervolume_with_options(
    objectives: ArrayView2<'_, f64>,
    reference: ArrayView1<'_, f64>,
    options: &HypervolumeOptions,
) -> Result<Option<f64>> {
    let columns = objectives.ncols();
    if columns == 0
        || reference.len() != columns
        || objectives.iter().any(|value| !value.is_finite())
        || reference.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "hypervolume needs finite objective rows and one finite reference value per column"
                .into(),
        ));
    }
    // Distances to the reference point of the rows that dominate it strictly in every objective.
    // Row `i` occupies `distances[i * columns..(i + 1) * columns]` (row-major order).
    let mut distances: Vec<f64> = Vec::with_capacity(objectives.len());
    for row in objectives.rows() {
        if row
            .iter()
            .zip(reference)
            .all(|(value, limit)| value < limit)
        {
            distances.extend(
                row.iter()
                    .zip(reference)
                    .map(|(value, limit)| limit - value),
            );
        }
    }
    if distances.is_empty() {
        return Ok(Some(0.0));
    }
    // A finite difference of finite values can still overflow, for example 1e308 - (-1e308).
    if distances.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    if options.remove_dominated_rows {
        distances = without_contained_rows(&distances, columns);
    }
    let count = distances.len() / columns;
    // Scale each objective exactly by a power of two so that its largest distance lies in [1, 2).
    // A contained row never holds a column maximum alone, so the filter keeps every scale.
    let mut total_exponent = 0_i64;
    for column in 0..columns {
        let largest = distances
            .iter()
            .skip(column)
            .step_by(columns)
            .fold(0.0_f64, |high, value| high.max(*value));
        let exponent = binary_exponent(largest);
        total_exponent += i64::from(exponent);
        // The same exact factors, in the same order, as `scale_by_power_of_two(value, -exponent)`.
        let factors = power_of_two_factors(-exponent);
        for value in distances.iter_mut().skip(column).step_by(columns) {
            *value = factors
                .iter()
                .fold(*value, |scaled, factor| scaled * factor);
        }
    }
    if distances.iter().any(|value| *value < f64::MIN_POSITIVE) {
        return Ok(None);
    }
    let Some(scaled) = sliced_hypervolume(&distances, columns, count, options.workers) else {
        return Ok(None);
    };
    let exponent = i32::try_from(total_exponent).unwrap_or(if total_exponent > 0 {
        i32::MAX
    } else {
        i32::MIN
    });
    let value = scale_by_power_of_two(scaled, exponent);
    Ok(value.is_normal().then_some(value))
}

/// Return the row-major distance rows without the rows whose box another row contains.
///
/// Input: `count = distances.len() / columns` rows of positive distances, row-major.
/// Output: the kept rows in their input order. Row `i` is removed when another row `j` has
/// `a_j >= a_i` in every column, and either differs from `a_i` or comes first (`j < i`).
/// The box `[0, a_i]` then lies inside `[0, a_j]`, so the union and its measure do not change.
fn without_contained_rows(distances: &[f64], columns: usize) -> Vec<f64> {
    let rows: Vec<&[f64]> = distances.chunks_exact(columns).collect();
    let mut kept = Vec::with_capacity(distances.len());
    for (i, row) in rows.iter().enumerate() {
        let contained = rows.iter().enumerate().any(|(j, other)| {
            j != i && other.iter().zip(row.iter()).all(|(a, b)| a >= b) && (j < i || other != row)
        });
        if !contained {
            kept.extend_from_slice(row);
        }
    }
    kept
}

/// Return the measure of the union of the boxes `[0, row]` of `count` row-major distance rows.
///
/// Inputs: `count` rows of `columns` positive scaled distances (at least `f64::MIN_POSITIVE`).
/// Output: `Some(measure)`, or `None` when a positive slice product falls below the normal range,
/// because its contribution can be lost.
///
/// Behavior: the rows stay in place. Each recursion depth works on a list of row indices. The
/// top level sorts the indices once by its sort key: the first distance for two objectives,
/// otherwise the last distance, largest first. A stable sort keeps equal values in input order.
/// `workers` above one computes the top-level slices of four or more columns on several threads,
/// when the slicing visits at least `PARALLEL_MINIMUM_VISITS` rows. The value does not change.
fn sliced_hypervolume(
    distances: &[f64],
    columns: usize,
    count: usize,
    workers: WorkerCount,
) -> Option<f64> {
    let value = |row: usize, column: usize| distances[row * columns + column];
    if columns == 1 {
        return Some((0..count).map(|row| value(row, 0)).fold(0.0, f64::max));
    }
    let key = if columns == 2 { 0 } else { columns - 1 };
    let mut sorted: Vec<usize> = (0..count).collect();
    sorted.sort_by(|&first, &second| value(second, key).total_cmp(&value(first, key)));
    if columns == 2 {
        return staircase_area(distances, columns, &mut sorted);
    }
    if columns >= 4
        && !workers.is_serial()
        && slicing_visits(count, columns) >= PARALLEL_MINIMUM_VISITS
    {
        return parallel_top_slices(distances, columns, &sorted, workers);
    }
    // One reusable section list per slicing depth from three columns up to `columns`.
    let mut sections: Vec<Vec<usize>> = (2..columns).map(|_| Vec::with_capacity(count)).collect();
    sliced_measure(distances, columns, &sorted, columns, &mut sections)
}

/// Return the measure over the first `depth >= 3` columns of the rows in `sorted`.
///
/// Inputs: row-major distances with `width` columns per row, the rows of this cross-section
/// sorted by column `depth - 1` with the largest value first (equal values in their stable sort
/// order), and one section list per lower depth: `sections[depth - 3]` belongs to this depth.
/// Output: as for `sliced_hypervolume`.
///
/// Behavior (slicing): between the level of row `k` and the level of row `k + 1` in `sorted`, the
/// cross-section is the union of the boxes of the rows `sorted[..=k]`. Its measure over the first
/// `depth - 1` columns times the slice thickness is the slice volume.
///
/// The section list holds `sorted[..=k]` sorted by the sort key of the next depth. Row `k` enters
/// behind every entry with an equal or larger key, which is where a stable sort of the prefix puts
/// it, because it is the latest row of the prefix. So the list is the stable sort of the prefix,
/// and the next depth adds the same terms in the same order as a sort of a copied prefix would.
fn sliced_measure(
    distances: &[f64],
    width: usize,
    sorted: &[usize],
    depth: usize,
    sections: &mut [Vec<usize>],
) -> Option<f64> {
    let value = |row: usize, column: usize| distances[row * width + column];
    let last = depth - 1;
    // The next depth sorts by its first distance when it has two columns, else by its last one.
    let next_key = if depth == 3 { 0 } else { depth - 2 };
    let (lower_sections, own) = sections.split_at_mut(depth - 3);
    let section = &mut own[0];
    section.clear();
    let mut volume = 0.0;
    for k in 0..sorted.len() {
        let row = sorted[k];
        let entering = value(row, next_key);
        let position = section.partition_point(|&other| value(other, next_key) >= entering);
        section.insert(position, row);
        let upper = value(row, last);
        let lower = sorted.get(k + 1).map_or(0.0, |&next| value(next, last));
        let thickness = upper - lower;
        if thickness > 0.0 {
            let measure = if depth == 3 {
                staircase_area(distances, width, section)?
            } else {
                sliced_measure(distances, width, section, depth - 1, lower_sections)?
            };
            let slice = thickness * measure;
            if slice < f64::MIN_POSITIVE {
                return None;
            }
            volume += slice;
        }
    }
    Some(volume)
}

/// Return the measure over all `width >= 4` columns, with the top-level slices on several threads.
///
/// Inputs: row-major distances with `width` columns per row, all rows sorted by the last column
/// with the largest value first, and the worker count. Output: the value of `sliced_measure` at
/// depth `width`, bit for bit, or `None` in the same cases.
///
/// Slice `k` reads only the prefix `sorted[..=k]` and lower section lists of its own, so the slices
/// are independent. `top_slice_volume` computes one slice. The volumes are added in slice order,
/// as in `sliced_measure`, so the sum has the same rounding. A parallel reduction in another order
/// would change the last bits and could change a target stop decision.
/// After an unavailable slice, no new slice starts. Slices that already run are dropped.
fn parallel_top_slices(
    distances: &[f64],
    width: usize,
    sorted: &[usize],
    workers: WorkerCount,
) -> Option<f64> {
    let volumes = try_map_ordered(workers, sorted, |k, _| {
        top_slice_volume(distances, width, sorted, k).ok_or(())
    })
    .ok()?;
    let mut volume = 0.0;
    for slice in volumes {
        volume += slice;
    }
    Some(volume)
}

/// Return the volume of the top-level slice `k` of `sliced_measure` at depth `width >= 4`.
///
/// Inputs: as for `parallel_top_slices`, and the slice index `k`. Output: the slice thickness
/// times the cross-section measure, zero for a slice of zero thickness, or `None` when the
/// cross-section is unavailable or the slice product falls below the normal range.
///
/// `sliced_measure` builds the section list of slice `k` by insertion. That list is the stable
/// sort of the prefix `sorted[..=k]` by the next key, largest first (see `sliced_measure`), so a
/// stable sort of the prefix gives the same list and the same terms in the same order.
/// A slice of zero thickness adds no term there. Here it adds an exact zero to a nonnegative sum,
/// which does not change any bit of the sum.
fn top_slice_volume(distances: &[f64], width: usize, sorted: &[usize], k: usize) -> Option<f64> {
    let value = |row: usize, column: usize| distances[row * width + column];
    let last = width - 1;
    let upper = value(sorted[k], last);
    let lower = sorted.get(k + 1).map_or(0.0, |&next| value(next, last));
    let thickness = upper - lower;
    if thickness <= 0.0 {
        return Some(0.0);
    }
    let next_key = width - 2;
    let mut section = sorted[..=k].to_vec();
    section.sort_by(|&first, &second| value(second, next_key).total_cmp(&value(first, next_key)));
    // One section list per slicing depth from three columns up to `width - 1`.
    let mut sections: Vec<Vec<usize>> = (3..width).map(|_| Vec::with_capacity(k + 1)).collect();
    let measure = sliced_measure(distances, width, &section, width - 1, &mut sections)?;
    let slice = thickness * measure;
    (slice >= f64::MIN_POSITIVE).then_some(slice)
}

/// Return the staircase area over the first two columns of the rows in `sorted`.
///
/// Inputs: row-major distances with `width` columns per row, and the rows sorted by the first
/// distance with the largest value first. Output: as for `sliced_hypervolume`.
///
/// Behavior: sweep the rows in order. A row that raises the running height `h` adds
/// `a_1 * (a_2 - h)`. The list keeps only these rows. A removed row stays useless while rows only
/// enter the list: the rows in front of it stay, so the height in front of it cannot fall. The
/// three-column slicing adds rows to the same list between sweeps, so later sweeps skip the
/// removed rows. A removed row adds no term, so every sweep adds the same terms in the same order.
fn staircase_area(distances: &[f64], width: usize, sorted: &mut Vec<usize>) -> Option<f64> {
    let mut height = 0.0_f64;
    let mut area = 0.0;
    let mut kept = 0;
    for position in 0..sorted.len() {
        let row = sorted[position];
        let top = distances[row * width + 1];
        if top > height {
            let slice = distances[row * width] * (top - height);
            if slice < f64::MIN_POSITIVE {
                return None;
            }
            area += slice;
            height = top;
            sorted[kept] = row;
            kept += 1;
        }
    }
    sorted.truncate(kept);
    Some(area)
}

/// Return the exponent `e` with `2^e <= value < 2^(e+1)` for a positive finite value.
fn binary_exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // A subnormal value is mantissa * 2^-1074.
        let mantissa = bits & ((1_u64 << 52) - 1);
        -1074 + (63 - mantissa.leading_zeros() as i32)
    } else {
        biased - 1023
    }
}

/// Multiply `value` by `2^exponent`. Each step uses an exact power of two, and every step moves in
/// the same direction, so the product is exact whenever the result is a normal double.
fn scale_by_power_of_two(value: f64, exponent: i32) -> f64 {
    power_of_two_factors(exponent)
        .iter()
        .fold(value, |scaled, factor| scaled * factor)
}

/// Return the exact power-of-two factors whose product, applied in order, is `2^exponent`.
///
/// Input: any `i32`. Output: steps of `2^1000` or `2^-1000`, then one factor `2^e` with
/// `|e| <= 1000`. Every factor is a normal double, and all factors move in the same direction.
fn power_of_two_factors(mut exponent: i32) -> Vec<f64> {
    let mut factors = Vec::with_capacity(2);
    while exponent > 1000 {
        factors.push(2.0_f64.powi(1000));
        exponent -= 1000;
    }
    while exponent < -1000 {
        factors.push(2.0_f64.powi(-1000));
        exponent += 1000;
    }
    factors.push(2.0_f64.powi(exponent));
    factors
}
