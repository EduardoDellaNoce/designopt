//! Hypervolume of a set of minimized objective vectors up to a reference point.
//!
//! The hypervolume of a Pareto archive is the measure of the objective-space region that the
//! archive dominates and that the reference point bounds. A larger value means a front that is
//! closer to the ideal point or that covers more of the tradeoff. It is the success measure of the
//! hypervolume target stop ([`HypervolumeTarget`]) of [`crate::population::pareto_search`].
//!
//! # Method
//!
//! Each row `y` dominates the box of points `z` with `y_j <= z_j <= r_j` for every objective `j`,
//! where `r` is the reference point. The hypervolume is the measure of the union of these boxes.
//! The method is exact as an algorithm (no sampling). Its floating-point value has the rounding
//! of ordinary sums and products. With the distances `a_ij = r_j - y_ij`, every box becomes
//! `[0, a_i]`.
//!
//! - Two objectives: sort the rows by `a_i1`, largest first. The union is a staircase, so the
//!   measure is the sum of `a_i1 * (a_i2 - h)` over rows that raise the running height `h`.
//! - More objectives: hypervolume by slicing objectives (HSO). Sort the rows by the last distance,
//!   largest first. Between two successive last distances, the cross-section is the union of the
//!   boxes of the rows above the slice, which is an `(m-1)`-objective hypervolume. The work grows
//!   at most like `n^(m-1)` for `n` rows and `m` objectives. [`HypervolumeOptions`] selects
//!   shortcuts that reduce this work.
//!
//! # Scaling and the unavailable value
//!
//! Before any product, each objective's distances are multiplied by one power of two, so that the
//! largest distance of every objective lies in `[1, 2)`. A power-of-two scale is exact. The scaled
//! measure is at most `2^m`, so no intermediate cross-section overflows, and objectives with very
//! different units do not underflow because of their units alone. The scaling cannot help a
//! distance more than about `2^1022` times smaller than the largest distance of its objective, or
//! a slice product below the normal range: such a contribution would be lost or rounded without a
//! bound, so the hypervolume is unavailable (`None`) instead of a value that is too small. A front
//! with one such extreme row therefore gives `None`, even when that row adds a negligible share.
//! The final value multiplies the scaled measure by the product of the scales, which is exact
//! while the result is a normal double; a result outside the normal range is unavailable.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};
use serde::Serialize;
use std::collections::BTreeMap;
use std::ops::Bound;

/// A hypervolume target: stop a Pareto search when its archive dominates at least `target`.
///
/// Both values are given together. `reference_point` holds one finite value per objective, and
/// `target` is a positive finite measure in the product of the objective units.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HypervolumeTarget {
    /// Finite reference point, one value per minimized objective. Rows that are not strictly
    /// better than it in every objective add no measure.
    pub reference_point: Array1<f64>,
    /// Positive finite hypervolume that ends the search with
    /// [`OptimizationStatus::ObjectiveThreshold`](crate::OptimizationStatus::ObjectiveThreshold).
    pub target: f64,
}

impl HypervolumeTarget {
    /// Check a nonempty finite reference point and a positive finite target.
    ///
    /// The Pareto searches compare the reference width with the objective count at their first
    /// evaluated objective vector, whatever the archive holds.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty or nonfinite reference point, or a target that is not positive
    /// and finite.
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

/// Choose optional preprocessing, slicing shortcuts, and threads for
/// [`pareto_hypervolume_with_options`].
///
/// The default keeps every row, slices every cross-section, and uses one thread, so it gives the
/// same value as [`pareto_hypervolume`].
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
    /// Remove contained rows from every cross-section at every slicing depth, and reuse the last
    /// cross-section measure while its row list does not change. Default: false.
    ///
    /// The cross-section of a slice is the union of the boxes of the rows above the slice, over
    /// the first `depth - 1` objectives. A row whose box another row of that cross-section
    /// contains adds no measure there, and it never adds measure in a later slice either, because
    /// the cross-sections only grow. So the row leaves the list for good. An entering row that a
    /// kept row contains leaves the list unchanged, and its slice reuses the last measure. The
    /// exact measure does not change. Tradeoff: without the contained rows, a lower depth merges
    /// slices, so the sum has other terms and can differ in the last bits, and a value near a
    /// target can change a stop decision. A removed row makes no thin slice, so the result can be
    /// a value where the default gives `None`. Each entering row costs one containment pass over
    /// the kept rows of its cross-section. The gain is largest for four or more objectives.
    pub remove_contained_section_rows: bool,
    /// Measure every three-objective cross-section by a dimension sweep. Default: false.
    ///
    /// The default sweeps the two-objective staircase of every slice again, which costs
    /// `O(n^2 log n)` for `n` rows of three objectives. The dimension sweep keeps the staircase in
    /// an ordered map and keeps its area: an entering row adds the area that it covers beyond the
    /// staircase and removes the staircase rows that it dominates. Each row enters and leaves at
    /// most once, so three objectives cost `O(n log n)`, and `m` objectives about
    /// `n^(m-2) log n`. The area is then a running sum of added and removed terms. Its value is
    /// unavailable when any positive added or removed area term is below the normal range
    /// (`f64::MIN_POSITIVE`), as a staircase term is in the default. Tradeoff: the terms are added
    /// in another order, so the value can differ in the last bits, and a value near a target can
    /// change a stop decision.
    pub dimension_sweep: bool,
    /// Number of threads for the top-level slices of four or more objectives.
    /// Default: `WorkerCount::ONE`, the serial loop.
    ///
    /// The slices of the outer loop are independent, and their volumes are added in slice order,
    /// so the value and the unavailable signal are the same, bit for bit, for any worker count.
    /// Two and three objectives stay serial, and so do fronts whose slicing visits fewer than
    /// `2^20` rows (`n^(m-1) / (m-1)!` for `n` rows and `m` objectives, for example fewer than
    /// 185 rows of four objectives or 71 rows of five). One call is then short, and thread starts
    /// would cost more than they save. With `remove_contained_section_rows`, the section list of a
    /// slice depends on the lists before it, so one serial pass builds the lists and the threads
    /// measure them; the value is again the same, bit for bit.
    pub workers: WorkerCount,
}

/// The slicing shortcuts of `HypervolumeOptions` that every recursion depth reads.
#[derive(Debug, Clone, Copy)]
struct Slicing {
    /// Remove contained rows from each cross-section, and reuse an unchanged measure.
    contained: bool,
    /// Measure three-column cross-sections by a dimension sweep.
    sweep: bool,
}

/// Smallest estimated slicing work, in row visits, for which the top-level slices use threads.
///
/// About `2^20` visits take about one millisecond on one thread. Below this size the thread
/// starts cost about as much as the parallel slices save. The value changes only the run time,
/// never a result.
const PARALLEL_MINIMUM_VISITS: f64 = 1_048_576.0;

/// Largest number of row indices in the copied section lists of one block of
/// `parallel_contained_slices`, about 8 MB. The value changes only the memory and the run time,
/// never a result.
const CONTAINED_BLOCK_ENTRIES: usize = 1 << 20;

/// Return the estimated row visits `n^(m-1) / (m-1)!` of the slicing for `count` rows and
/// `columns` objectives. The estimate only chooses between the serial and the parallel loop.
fn slicing_visits(count: usize, columns: usize) -> f64 {
    (1..columns).fold(1.0, |visits, level| visits * count as f64 / level as f64)
}

/// Return the hypervolume that the rows of `objectives` dominate up to `reference`.
///
/// `objectives` holds one minimized objective vector per row (finite values, at least one column),
/// and `reference` one finite value per column. Zero rows are valid and give zero. A row with any
/// value at or above its reference value adds no measure. The output is `Some(value)` with
/// `value >= 0`, or `None` when the value is unavailable: a distance or the measure overflows the
/// floating-point range, or a scaled distance, a slice product, or the measure falls below the
/// normal range, where measure can be lost. The [module docs](crate::hypervolume) explain the
/// method and the scaling.
///
/// # Errors
///
/// `InvalidInput` for a nonfinite value, zero columns, or a reference of another width.
///
/// # Examples
///
/// ```
/// use designopt_point::hypervolume::pareto_hypervolume;
/// use ndarray::array;
///
/// // Two points of a two-objective front; the union of their boxes up to (2, 2) has area 3.
/// let front = array![[0.0, 1.0], [1.0, 0.0]];
/// let value = pareto_hypervolume(front.view(), array![2.0, 2.0].view())?;
/// assert_eq!(value, Some(3.0));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn pareto_hypervolume(
    objectives: ArrayView2<'_, f64>,
    reference: ArrayView1<'_, f64>,
) -> Result<Option<f64>> {
    pareto_hypervolume_with_options(objectives, reference, &HypervolumeOptions::default())
}

/// Return the hypervolume of [`pareto_hypervolume`], with optional preprocessing and threads.
///
/// Inputs, output, and errors are those of [`pareto_hypervolume`]. `options` selects the
/// preprocessing; the default options give the same value. With `remove_dominated_rows`, of
/// several equal rows the first one stays. [`HypervolumeOptions`] states the effect of each option
/// on rounding, on the unavailable value, and on the run time.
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
    let slicing = Slicing {
        contained: options.remove_contained_section_rows,
        sweep: options.dimension_sweep,
    };
    let Some(scaled) = sliced_hypervolume(&distances, columns, count, options.workers, slicing)
    else {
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
/// `slicing` selects the optional shortcuts of `HypervolumeOptions`.
fn sliced_hypervolume(
    distances: &[f64],
    columns: usize,
    count: usize,
    workers: WorkerCount,
    slicing: Slicing,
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
        return parallel_top_slices(distances, columns, &sorted, workers, slicing);
    }
    // One reusable section list per slicing depth from three columns up to `columns`.
    let mut sections: Vec<Vec<usize>> = (2..columns).map(|_| Vec::with_capacity(count)).collect();
    sliced_measure(distances, columns, &sorted, columns, &mut sections, slicing)
}

/// Return the measure over the first `depth >= 3` columns of the rows in `sorted`.
///
/// Inputs: row-major distances with `width` columns per row, the rows of this cross-section
/// sorted by column `depth - 1` with the largest value first (equal values in their stable sort
/// order), one section list per lower depth: `sections[depth - 3]` belongs to this depth, and the
/// slicing shortcuts. Output: as for `sliced_hypervolume`.
///
/// Behavior (slicing): between the level of row `k` and the level of row `k + 1` in `sorted`, the
/// cross-section is the union of the boxes of the rows `sorted[..=k]`. Its measure over the first
/// `depth - 1` columns times the slice thickness is the slice volume.
///
/// The section list holds `sorted[..=k]` sorted by the sort key of the next depth. Row `k` enters
/// behind every entry with an equal or larger key, which is where a stable sort of the prefix puts
/// it, because it is the latest row of the prefix. So the list is the stable sort of the prefix,
/// and the next depth adds the same terms in the same order as a sort of a copied prefix would.
///
/// With `slicing.contained`, the list keeps only the rows that no other row of the prefix contains
/// (see `enter_uncontained`). It is then the stable sort of those rows, and a slice whose list did
/// not change since the last measured slice reuses that measure. With `slicing.sweep`, a
/// three-column cross-section is measured by `swept_measure` instead.
fn sliced_measure(
    distances: &[f64],
    width: usize,
    sorted: &[usize],
    depth: usize,
    sections: &mut [Vec<usize>],
    slicing: Slicing,
) -> Option<f64> {
    if depth == 3 && slicing.sweep {
        return swept_measure(distances, width, sorted);
    }
    let value = |row: usize, column: usize| distances[row * width + column];
    let last = depth - 1;
    // The next depth sorts by its first distance when it has two columns, else by its last one.
    let next_key = if depth == 3 { 0 } else { depth - 2 };
    let (lower_sections, own) = sections.split_at_mut(depth - 3);
    let section = &mut own[0];
    section.clear();
    let mut volume = 0.0;
    // The measure of the last measured section. It stays valid while no row enters the section.
    let mut known: Option<f64> = None;
    for k in 0..sorted.len() {
        let row = sorted[k];
        if slicing.contained {
            if enter_uncontained(distances, width, section, row, last, next_key) {
                known = None;
            }
        } else {
            let entering = value(row, next_key);
            let position = section.partition_point(|&other| value(other, next_key) >= entering);
            section.insert(position, row);
        }
        let upper = value(row, last);
        let lower = sorted.get(k + 1).map_or(0.0, |&next| value(next, last));
        let thickness = upper - lower;
        if thickness > 0.0 {
            let measure = match known {
                Some(measure) => measure,
                None if depth == 3 => staircase_area(distances, width, section)?,
                None => sliced_measure(
                    distances,
                    width,
                    section,
                    depth - 1,
                    lower_sections,
                    slicing,
                )?,
            };
            if slicing.contained {
                known = Some(measure);
            }
            let slice = thickness * measure;
            if slice < f64::MIN_POSITIVE {
                return None;
            }
            volume += slice;
        }
    }
    Some(volume)
}

/// Insert `row` into a cross-section list unless a kept row contains it, and return whether the
/// list changed.
///
/// Inputs: row-major distances with `width` columns per row, the section list sorted by
/// `next_key` (largest first, equal keys in entry order), the entering row, and the number of
/// cross-section columns `columns`. Row `a` contains row `b` when `a_j >= b_j` for every
/// `j < columns`. Output: false when a kept row contains `row`, including an equal kept row; the
/// list then stays as it is. Otherwise the kept rows that `row` contains leave the list, `row`
/// enters behind every kept row with an equal or larger key, and the output is true.
///
/// Theory: the box of a contained row lies inside the box of the containing row, so it adds no
/// measure to this cross-section. The cross-sections of later slices hold every row of this one,
/// so the containing row, or a later row that contains it, is always present. A removed row
/// therefore never adds measure again. The list stays the stable sort of the kept rows.
fn enter_uncontained(
    distances: &[f64],
    width: usize,
    section: &mut Vec<usize>,
    row: usize,
    columns: usize,
    next_key: usize,
) -> bool {
    let value = |row: usize, column: usize| distances[row * width + column];
    let contains = |a: usize, b: usize| (0..columns).all(|j| value(a, j) >= value(b, j));
    if section.iter().any(|&kept| contains(kept, row)) {
        return false;
    }
    section.retain(|&kept| !contains(row, kept));
    let entering = value(row, next_key);
    let position = section.partition_point(|&other| value(other, next_key) >= entering);
    section.insert(position, row);
    true
}

/// Return the measure over the first three columns of the rows in `sorted` by a dimension sweep.
///
/// Inputs: row-major distances with `width` columns per row, and the rows sorted by the third
/// distance with the largest value first. Output: as for `sliced_measure` at depth three, or
/// `None` when a positive added or removed area term, or a slice product, falls below the normal
/// range.
///
/// Behavior: the rows enter in the slicing order. The staircase of the entered rows over the
/// first two distances stays in an ordered map, with its area. Each slice then adds its thickness
/// times that area. `enter_staircase` updates the map and the area for one row.
///
/// Theory: this is the dimension-sweep method for three objectives. Each row enters the staircase
/// once and leaves it at most once, so the work is `O(n log n)` for `n` rows instead of one
/// staircase sweep per slice.
fn swept_measure(distances: &[f64], width: usize, sorted: &[usize]) -> Option<f64> {
    let value = |row: usize, column: usize| distances[row * width + column];
    // First distance (as its bit pattern) -> second distance of the staircase rows.
    let mut staircase: BTreeMap<u64, f64> = BTreeMap::new();
    let mut removed = Vec::new();
    let mut area = 0.0;
    let mut volume = 0.0;
    for k in 0..sorted.len() {
        let row = sorted[k];
        area = enter_staircase(
            &mut staircase,
            &mut removed,
            area,
            value(row, 0),
            value(row, 1),
        )?;
        let upper = value(row, 2);
        let lower = sorted.get(k + 1).map_or(0.0, |&next| value(next, 2));
        let thickness = upper - lower;
        if thickness > 0.0 {
            let slice = thickness * area;
            if slice < f64::MIN_POSITIVE {
                return None;
            }
            volume += slice;
        }
    }
    Some(volume)
}

/// Add the box `[0, x] x [0, y]` to a two-objective staircase and return the new area.
///
/// Inputs: the staircase rows as a map from the bit pattern of the first distance `x_i` to the
/// second distance `y_i`, a reusable list for removed keys, the current area, and the positive
/// distances `x` and `y` of the entering row. The bit patterns of positive doubles sort like their
/// values. In the staircase, `y_i` falls strictly as `x_i` grows, so no row dominates another.
/// Output: the area of the union with the new box, or `None` when a positive added or removed area
/// term falls below the normal range. A removed term is positive when its height difference is
/// positive. The test reads that difference, because the product of a positive width and a positive
/// difference can round to zero.
///
/// Behavior: a row with `x_i >= x` and `y_i >= y` dominates the box, and the area does not change.
/// Otherwise the staircase in decreasing `x_i` reads: the rows with `x_i > x`, whose last height is
/// `base`; the rows with `x_i <= x` and `y_i <= y`, which the box dominates; and the next row `N`,
/// with `y_N > y`. In the staircase sum `sum x_i (y_i - y_(i-1))`, the box adds the term
/// `x (y - base)`. The dominated rows remove their terms `x_i (y_i - y_(i-1))`, and row `N` loses
/// the part `x_N (y - h)` of its term, where `h` is the height before `N`. The new area is the old
/// area plus the added term minus the removed terms, summed in this order.
fn enter_staircase(
    staircase: &mut BTreeMap<u64, f64>,
    removed: &mut Vec<u64>,
    area: f64,
    x: f64,
    y: f64,
) -> Option<f64> {
    let key = x.to_bits();
    // The row with the smallest x_i >= x has the largest height among the rows that reach x.
    if staircase
        .range(key..)
        .next()
        .is_some_and(|(_, &top)| top >= y)
    {
        return Some(area);
    }
    let base = staircase
        .range((Bound::Excluded(key), Bound::Unbounded))
        .next()
        .map_or(0.0, |(_, &top)| top);
    let added = x * (y - base);
    if added < f64::MIN_POSITIVE {
        return None;
    }
    let mut change = added;
    let mut height = base;
    removed.clear();
    // The rows with x_i <= x, in decreasing x_i, have increasing heights.
    for (&other, &top) in staircase.range(..=key).rev() {
        let width = f64::from_bits(other);
        // The height difference is zero when a removed row had the height y. Only a positive term can be lost.
        let rise = if top <= y {
            removed.push(other);
            top - height
        } else {
            y - height
        };
        let term = width * rise;
        // The positive rise decides, because a positive term below the normal range can round to zero.
        if rise > 0.0 && term < f64::MIN_POSITIVE {
            return None;
        }
        change -= term;
        if top > y {
            break;
        }
        height = top;
    }
    for other in removed.iter() {
        staircase.remove(other);
    }
    staircase.insert(key, y);
    Some(area + change)
}

/// Return the measure over all `width >= 4` columns, with the top-level slices on several threads.
///
/// Inputs: row-major distances with `width` columns per row, all rows sorted by the last column
/// with the largest value first, the worker count, and the slicing shortcuts. Output: the value of
/// `sliced_measure` at depth `width`, bit for bit, or `None` in the same cases.
///
/// Slice `k` reads only the prefix `sorted[..=k]` and lower section lists of its own, so the slices
/// are independent. `top_slice_volume` computes one slice. The volumes are added in slice order,
/// as in `sliced_measure`, so the sum has the same rounding. A parallel reduction in another order
/// would change the last bits and could change a target stop decision.
/// After an unavailable slice, no new slice starts. Slices that already run are dropped.
/// With `slicing.contained`, `parallel_contained_slices` computes the value instead.
fn parallel_top_slices(
    distances: &[f64],
    width: usize,
    sorted: &[usize],
    workers: WorkerCount,
    slicing: Slicing,
) -> Option<f64> {
    if slicing.contained {
        return parallel_contained_slices(distances, width, sorted, workers, slicing);
    }
    let volumes = try_map_ordered(workers, sorted, |k, _| {
        top_slice_volume(distances, width, sorted, k, slicing).ok_or(())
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
fn top_slice_volume(
    distances: &[f64],
    width: usize,
    sorted: &[usize],
    k: usize,
    slicing: Slicing,
) -> Option<f64> {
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
    let measure = sliced_measure(
        distances,
        width,
        &section,
        width - 1,
        &mut sections,
        slicing,
    )?;
    let slice = thickness * measure;
    (slice >= f64::MIN_POSITIVE).then_some(slice)
}

/// Return the measure of `sliced_measure` at depth `width >= 4` with contained rows removed from
/// every cross-section, with the top-level cross-section measures on several threads.
///
/// Inputs and output: as for `parallel_top_slices`, with `slicing.contained` set.
///
/// The section list of a slice depends on the lists before it, so one serial pass builds the
/// lists with `enter_uncontained`, as `sliced_measure` does. Each slice of positive thickness
/// whose list changed gets a copy of its list. A block of copies with about
/// `CONTAINED_BLOCK_ENTRIES` row indices in all is measured on several threads, which bounds the
/// memory of the copies; typical fronts need one block, so the threads start once. The slice
/// volumes of a block are then added in slice order; a slice with an unchanged list reuses the last
/// measure, as in `sliced_measure`. So the sum has the same terms in the same order, and an
/// unavailable measure or slice product gives `None`, as the serial slicing does.
fn parallel_contained_slices(
    distances: &[f64],
    width: usize,
    sorted: &[usize],
    workers: WorkerCount,
    slicing: Slicing,
) -> Option<f64> {
    let value = |row: usize, column: usize| distances[row * width + column];
    let last = width - 1;
    let next_key = width - 2;
    let mut section = Vec::with_capacity(sorted.len());
    // Lists to measure with their total row indices, and per pending slice its thickness and
    // whether it has a new list.
    let mut lists: Vec<Vec<usize>> = Vec::new();
    let mut entries = 0_usize;
    let mut pending: Vec<(f64, bool)> = Vec::new();
    let mut changed = false;
    let mut known = None;
    let mut volume = 0.0;
    for k in 0..sorted.len() {
        changed |= enter_uncontained(distances, width, &mut section, sorted[k], last, next_key);
        let upper = value(sorted[k], last);
        let lower = sorted.get(k + 1).map_or(0.0, |&next| value(next, last));
        let thickness = upper - lower;
        if thickness > 0.0 {
            if changed {
                entries += section.len();
                lists.push(section.clone());
            }
            pending.push((thickness, changed));
            changed = false;
        }
        if entries < CONTAINED_BLOCK_ENTRIES && k + 1 < sorted.len() {
            continue;
        }
        // Every list is a separate cross-section with lower section lists of its own.
        let measures = try_map_ordered(workers, &lists, |_, list| {
            let mut sections: Vec<Vec<usize>> =
                (3..width).map(|_| Vec::with_capacity(list.len())).collect();
            sliced_measure(distances, width, list, width - 1, &mut sections, slicing).ok_or(())
        })
        .ok()?;
        let mut fresh = measures.into_iter();
        for (thickness, new) in pending.drain(..) {
            if new {
                known = fresh.next();
            }
            let slice = thickness * known.expect("the first measured slice has a new list");
            if slice < f64::MIN_POSITIVE {
                return None;
            }
            volume += slice;
        }
        lists.clear();
        entries = 0;
    }
    Some(volume)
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
