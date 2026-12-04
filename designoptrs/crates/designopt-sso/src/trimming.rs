//! Trim boxes with greedy cuts, remove unsupported faces, and measure boxes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{BoxMeasure, BoxOrdering, TrimOptions, TrimResult, TrimmingOrderMode, TrimmingPasses};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::{Rng, seq::SliceRandom};
use std::sync::Mutex;

/// Return the volume of a box times a useful fraction in `[0, 1]`.
///
/// `bounds` is a finite, nonempty box. A fixed coordinate gives a true zero measure, also next to an
/// overflowing width, so no `0 * infinity` arises. Rescaled partial products avoid intermediate overflow.
/// A final overflow returns `+inf`, and a final underflow returns zero. The workflows reject a nonfinite
/// measure before they rank or adapt geometry.
///
/// # Errors
///
/// `InvalidInput` when `useful_fraction` is not finite or lies outside `[0, 1]`.
///
/// # Notes
///
/// A box measure ranks candidate boxes in trimming, leanness, and growth: a larger measure wins. It states
/// a geometric preference only and certifies nothing at unsampled designs. The volume variants
/// ([`box_measure_volume_with_weights`], [`box_measure_volume_with_reference`]) use weights as per-axis
/// exponents, which set how much expansion along each axis counts. The minimum-length variants
/// ([`box_measure_minimum_length`], [`box_measure_minimum_length_with_weights`]) use weights as per-axis
/// divisors, which set relative axis scales. A reference box divides the widths by the reference widths
/// first, which removes the dependence on physical units. A custom measure, such as a closure that
/// captures weights, goes to [`trim_box_with_measure`], [`trim_box_with_sync_measure`], or
/// [`BoxSsoCallbacks::measure`](crate::BoxSsoCallbacks::measure). Another measure can change the cuts and
/// the final solution quality.
pub fn box_measure_volume(bounds: &DesignBox, useful_fraction: f64) -> Result<f64> {
    box_measure_volume_with_weights(bounds, useful_fraction, ArrayView1::from(&[1.0][..]))
}

/// Return the smallest side length of a box.
///
/// `bounds` is a finite, nonempty box. A fixed coordinate gives zero. The function ignores
/// `useful_fraction`, which can have any value; the parameter exists to match [`BoxMeasure`].
///
/// # Errors
///
/// `Numerical` when the positive minimum overflows or rounds to zero.
pub fn box_measure_minimum_length(bounds: &DesignBox, useful_fraction: f64) -> Result<f64> {
    box_measure_minimum_length_with_weights(bounds, useful_fraction, ArrayView1::from(&[1.0][..]))
}

/// Return `useful_fraction * product(length_i.powf(weight_i))`.
///
/// `bounds` is a finite, nonempty box, and `useful_fraction` lies in `[0, 1]`. `weights` holds finite
/// positive exponents: one value that applies to every axis, or one per axis. The exponents change the
/// contribution of each axis before the product, not the final volume. A fixed coordinate gives a true
/// zero measure. A final overflow returns `+inf`, and a final underflow returns zero.
///
/// # Errors
///
/// `InvalidInput` for a useful fraction outside `[0, 1]`, for invalid weights, or when a weighted
/// side-length exponent exceeds the `f64` range.
pub fn box_measure_volume_with_weights(
    bounds: &DesignBox,
    useful_fraction: f64,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_fraction(useful_fraction)?;
    designopt_core::box_measure(bounds, useful_fraction, Some(weights), None)
}

/// Return `min(length_i / weight_i)`, the smallest weighted side length of a box.
///
/// `bounds` is a finite, nonempty box. `weights` holds finite positive divisors: one value that applies
/// to every axis, or one per axis. A fixed coordinate gives zero. An overflowing side length is divided
/// before the subtraction, so it cannot hide a smaller finite minimum. The function ignores
/// `useful_fraction`, which can have any value; the parameter exists to match [`BoxMeasure`].
///
/// # Errors
///
/// - `InvalidInput` for invalid weights.
/// - `Numerical` when the positive minimum overflows or rounds to zero.
pub fn box_measure_minimum_length_with_weights(
    bounds: &DesignBox,
    _useful_fraction: f64,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_measure_weights(weights, bounds.dimension())?;
    if bounds
        .lower()
        .iter()
        .zip(bounds.upper())
        .any(|(a, b)| a == b)
    {
        return Ok(0.0);
    }
    let mut minimum = f64::INFINITY;
    for axis in 0..bounds.dimension() {
        let lower = bounds.lower()[axis];
        let upper = bounds.upper()[axis];
        let weight = weights[if weights.len() == 1 { 0 } else { axis }];
        let length = upper - lower;
        // An overflowing difference has opposite-sign endpoints. Scaling first avoids that overflow
        // when the weighted interval is representable, without subtracting nearby rounded endpoints.
        let weighted_length = if length.is_finite() {
            length / weight
        } else {
            upper / weight - lower / weight
        };
        if weighted_length == 0.0 {
            return Err(DesignOptError::Numerical(
                "positive weighted box minimum length underflowed to zero".into(),
            ));
        }
        minimum = minimum.min(weighted_length);
    }
    checked_measure(minimum)
}

/// Validate scalar broadcasting or one positive finite weight per nonempty box dimension.
fn validate_measure_weights(weights: ArrayView1<'_, f64>, dimension: usize) -> Result<()> {
    if (weights.len() != 1 && weights.len() != dimension)
        || weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "box measure weights require one broadcast value or one per dimension, all finite and positive"
                .into(),
        ));
    }
    Ok(())
}

/// Reject a nonfinite or negative computed measure. Return its unchanged finite value otherwise.
pub(crate) fn checked_measure(value: f64) -> Result<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(DesignOptError::Numerical(
            "box measure must be finite and nonnegative".into(),
        ))
    }
}

/// Default box measure of the workflow: the volume, weighted by an available useful fraction.
/// An unavailable fraction leaves the volume unweighted.
pub(crate) fn default_box_measure(bounds: &DesignBox, useful_fraction: Option<f64>) -> Result<f64> {
    box_measure_volume(bounds, useful_fraction.unwrap_or(1.0))
}

/// Check a useful fraction's finite unit-interval domain.
fn validate_fraction(value: f64) -> Result<()> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(DesignOptError::InvalidInput(
            "useful fraction must be finite and in [0, 1]".into(),
        ))
    }
}

/// Return the removal orders of the rows that `exclude` selects.
///
/// `scores` holds one non-NaN score per row of `exclude`; infinite scores sort at their ends. Each order is
/// a list of row indices. Score sorts are stable. [`TrimmingOrderMode::ScoreAscendingThenDescending`] gives
/// two orders, and every other mode gives one. Without a selected row, the result is empty. Only
/// [`TrimmingOrderMode::Random`] draws from `rng`.
///
/// # Errors
///
/// `InvalidInput` when `exclude` and `scores` differ in length or a score is NaN.
pub fn trimming_order(
    exclude: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    mode: TrimmingOrderMode,
    rng: &mut impl Rng,
) -> Result<Vec<Vec<usize>>> {
    trimming_order_with(exclude, scores, mode, rng, None)
}

/// Return the removal orders of [`trimming_order`], or the checked orders of a custom callback.
///
/// The callback receives the scores of the selected rows and returns local indices into that selection.
/// Each returned order must hold each selected row exactly once. Without a selected row, the callback does
/// not run. With a callback, `mode` and `rng` are unused.
///
/// # Errors
///
/// - The errors of [`trimming_order`].
/// - `InvalidInput` when a custom order is not a permutation of the selection. Callback errors propagate.
pub fn trimming_order_with(
    exclude: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    mode: TrimmingOrderMode,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<Vec<Vec<usize>>> {
    if exclude.len() != scores.len() || scores.iter().any(|v| v.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "exclusion mask and scores must align; scores cannot contain NaN".into(),
        ));
    }
    let indices: Vec<usize> = exclude
        .iter()
        .enumerate()
        .filter_map(|(i, flag)| flag.then_some(i))
        .collect();
    if indices.is_empty() {
        return Ok(vec![]);
    }
    if let Some(ordering) = ordering {
        let selected = Array1::from_iter(indices.iter().map(|index| scores[*index]));
        let orders = ordering.order(selected.view())?;
        let expected: Vec<usize> = (0..indices.len()).collect();
        for order in &orders {
            let mut sorted = order.clone();
            sorted.sort_unstable();
            if sorted != expected {
                return Err(DesignOptError::InvalidInput(
                    "every custom trimming order must be a complete local exclusion permutation"
                        .into(),
                ));
            }
        }
        return Ok(orders
            .into_iter()
            .map(|order| order.into_iter().map(|index| indices[index]).collect())
            .collect());
    }
    let mut ascending = indices.clone();
    ascending.sort_by(|a, b| scores[*a].partial_cmp(&scores[*b]).unwrap());
    let mut descending = indices.clone();
    descending.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap());
    Ok(match mode {
        TrimmingOrderMode::ScoreAscending => vec![ascending],
        TrimmingOrderMode::ScoreDescending => vec![descending],
        TrimmingOrderMode::ScoreAscendingThenDescending => vec![ascending, descending],
        TrimmingOrderMode::Random => {
            let mut order = indices;
            order.shuffle(rng);
            vec![order]
        }
    })
}

/// Evaluate a candidate's useful fraction, measure, viable count, and residual exclusion count.
fn statistics(
    bounds: &DesignBox,
    inside: &[bool],
    viable: ArrayView1<'_, bool>,
    requested: &[bool],
    measure: &BoxMeasure<'_>,
) -> Result<(f64, usize, usize)> {
    let inside_count = inside.iter().filter(|v| **v).count();
    let viable_count = inside
        .iter()
        .zip(viable)
        .filter(|(a, b)| **a && **b)
        .count();
    let residual = inside
        .iter()
        .zip(requested)
        .filter(|(a, b)| **a && **b)
        .count();
    counted_statistics(bounds, inside_count, viable_count, residual, measure)
}

/// Return the ranking statistics `(measure, viable count, residual count)` of a box from its row counts.
///
/// Inputs: the box, the count of rows inside it, and the viable and requested subsets of these rows.
/// The useful fraction is `viable_count / inside_count` in `[0, 1]`, or zero for an empty box.
/// The measure must return a finite nonnegative value; other values return a numerical error.
fn counted_statistics(
    bounds: &DesignBox,
    inside_count: usize,
    viable_count: usize,
    residual: usize,
    measure: &BoxMeasure<'_>,
) -> Result<(f64, usize, usize)> {
    let fraction = if inside_count == 0 {
        0.0
    } else {
        viable_count as f64 / inside_count as f64
    };
    Ok((
        checked_measure(measure(bounds, Some(fraction))?)?,
        viable_count,
        residual,
    ))
}

/// One face move that can remove a target row: the new bound and the rows that the moved box keeps.
#[derive(Clone)]
struct FaceMove {
    /// New coordinate of the moved face.
    bound: f64,
    /// Rows inside the box after the move.
    inside: usize,
    /// Viable rows inside the box after the move.
    viable: usize,
    /// Requested exclusion rows inside the box after the move.
    requested: usize,
}

/// Find the lower-face and upper-face moves of every dimension for one target row, with their row counts.
///
/// Inputs: finite row-major samples, aligned viable and requested flags, the indices of the rows inside
/// the current box, the target row, and the slack in `[0, 1]`.
/// Output: one `[lower face, upper face]` pair per dimension, in dimension order.
///
/// Pass 1 finds, in each dimension, the nearest viable inside coordinates at or above and at or below the
/// target coordinate (`f64::total_cmp` order). The lower face moves to `target*slack + above*(1-slack)`,
/// and the upper face to `target*slack + below*(1-slack)`. Without such a coordinate, or with slack 1,
/// the face moves to the target coordinate.
/// Pass 2 counts, for every face, the inside rows that the moved face keeps, and their viable and requested subsets.
/// These counts equal the counts of a trial mask `inside && coordinate test`, so two passes over the inside rows
/// replace one mask and three counting passes per face.
fn face_moves(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    requested: &[bool],
    inside_rows: &[usize],
    target: usize,
    slack: f64,
) -> Vec<[FaceMove; 2]> {
    let remove = samples.row(target);
    let dimension = samples.ncols();
    let mut above: Vec<Option<f64>> = vec![None; dimension];
    let mut below: Vec<Option<f64>> = vec![None; dimension];
    for &i in inside_rows.iter().filter(|&&i| viable[i]) {
        for (axis, &value) in samples.row(i).iter().enumerate() {
            if value >= remove[axis] && above[axis].is_none_or(|old| value.total_cmp(&old).is_lt())
            {
                above[axis] = Some(value);
            }
            if value <= remove[axis] && below[axis].is_none_or(|old| value.total_cmp(&old).is_ge())
            {
                below[axis] = Some(value);
            }
        }
    }
    let new_bound = |axis: usize, closest: Option<f64>| match closest {
        Some(value) if slack < 1.0 => remove[axis] * slack + value * (1.0 - slack),
        _ => remove[axis],
    };
    let mut moves: Vec<[FaceMove; 2]> = (0..dimension)
        .map(|axis| {
            [above[axis], below[axis]].map(|closest| FaceMove {
                bound: new_bound(axis, closest),
                inside: 0,
                viable: 0,
                requested: 0,
            })
        })
        .collect();
    for &i in inside_rows {
        let (is_viable, is_requested) = (usize::from(viable[i]), usize::from(requested[i]));
        for (axis, &value) in samples.row(i).iter().enumerate() {
            let [lower, upper] = &mut moves[axis];
            if value >= lower.bound {
                lower.inside += 1;
                lower.viable += is_viable;
                lower.requested += is_requested;
            }
            if value <= upper.bound {
                upper.inside += 1;
                upper.viable += is_viable;
                upper.requested += is_requested;
            }
        }
    }
    moves
}

/// The face data of one trimming state that do not depend on the pass anchor.
///
/// A state is the current box, the rows inside it, and the target row. Its face moves and their counts follow from
/// the inside rows and the target (`face_moves`). The ranking statistics of a face follow from the moved box and
/// those counts. The anchor only decides which faces a pass may select.
#[derive(Clone)]
struct StateFaces {
    /// One `[lower face, upper face]` pair per dimension, from `face_moves`.
    moves: Vec<[FaceMove; 2]>,
    /// Ranking statistics of each face, filled at the first use of that face.
    /// A face that no pass examines needs no measure call.
    statistics: Vec<[Option<(f64, usize, usize)>; 2]>,
}

impl StateFaces {
    /// Hold the face moves of one state, with no statistics yet.
    fn new(moves: Vec<[FaceMove; 2]>) -> Self {
        let statistics = vec![[None; 2]; moves.len()];
        Self { moves, statistics }
    }
}

/// Exact key of one trimming state: the inside flags (one bit per row), the bit patterns of the box bounds, and the target.
///
/// Equal keys mean an equal inside set, a bitwise equal box, and the same target, so the face data are equal.
#[derive(PartialEq, Eq, Hash)]
struct StateKey {
    inside: Vec<u64>,
    bounds: Vec<u64>,
    target: usize,
}

impl StateKey {
    /// Return the key of the state `(inside, current, target)`.
    fn new(inside: &[bool], current: &DesignBox, target: usize) -> Self {
        let mut flags = vec![0u64; inside.len().div_ceil(64)];
        for (i, &flag) in inside.iter().enumerate() {
            flags[i / 64] |= u64::from(flag) << (i % 64);
        }
        Self {
            inside: flags,
            bounds: current
                .lower()
                .iter()
                .chain(current.upper())
                .map(|value| value.to_bits())
                .collect(),
            target,
        }
    }
}

/// Bounded store of the face data of the trimming states of one trim call.
///
/// Anchored passes resume where their unanchored pass removed the anchor. Anchors that leave at the same step start
/// from the same state, and they stay on equal states while they select the same faces. In the default box searches
/// about half of the states repeat a stored state (49 to 64 percent measured in Full mode, 2 to 6 coordinates).
/// A repeated state reuses its face moves and the statistics of the faces examined before, so it needs no pass over
/// the inside rows and no repeated measure call. A face that a pass examines for the first time is measured then.
/// The measure calls therefore remain a subsequence of those of the search without the store, and for a measure
/// that meets the contract of `trim_box_with_measure` the selected faces and every result are the same.
///
/// The store keeps states until its estimated size reaches `STATE_STORE_BYTES` (32 MiB).
/// It computes a later new state without keeping it. It is used only when anchored passes can run.
/// Parallel anchored passes share one store behind a lock (`PassStore::Shared`). Which states it keeps then
/// depends on the thread schedule, so the measure calls can differ, but the results cannot.
struct StateStore {
    /// Whether states are kept. False when at most one pass per order can run.
    enabled: bool,
    states: std::collections::HashMap<StateKey, StateFaces>,
    /// Estimated bytes of the kept states.
    bytes: usize,
    /// The face data of the current state when it is not kept.
    transient: Option<StateFaces>,
}

/// Byte limit of the trimming state store. A later new state is computed and not kept.
const STATE_STORE_BYTES: usize = 32 << 20;

impl StateStore {
    /// Start an empty store. `enabled` false keeps no state.
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            states: std::collections::HashMap::new(),
            bytes: 0,
            transient: None,
        }
    }

    /// Return the face data of the state `(inside, current, target)`, from the store or from `compute`.
    ///
    /// `compute` returns the face moves of the state. A new state is kept while the store stays below its byte limit.
    fn faces(
        &mut self,
        inside: &[bool],
        current: &DesignBox,
        target: usize,
        compute: impl FnOnce() -> Vec<[FaceMove; 2]>,
    ) -> &mut StateFaces {
        if !self.enabled {
            return self.transient.insert(StateFaces::new(compute()));
        }
        let key = StateKey::new(inside, current, target);
        if self.states.contains_key(&key) {
            return self.states.get_mut(&key).expect("state is stored");
        }
        let faces = StateFaces::new(compute());
        self.keep_new(key, faces)
    }

    /// Keep the face data of a new state while the store stays below its byte limit, else hold it as transient.
    fn keep_new(&mut self, key: StateKey, faces: StateFaces) -> &mut StateFaces {
        let size = std::mem::size_of::<(StateKey, StateFaces)>()
            + 8 * (key.inside.len() + key.bounds.len())
            + faces.moves.len()
                * (std::mem::size_of::<[FaceMove; 2]>()
                    + std::mem::size_of::<[Option<(f64, usize, usize)>; 2]>());
        if self.bytes + size > STATE_STORE_BYTES {
            return self.transient.insert(faces);
        }
        self.bytes += size;
        self.states.entry(key).or_insert(faces)
    }

    /// Add the face data of one state that a worker thread found: a new state, or new face statistics.
    ///
    /// A kept state receives the statistics that it lacks. Its existing statistics stay, because the measure
    /// returns the same value for the same face. A new state is kept under the byte limit.
    fn merge(&mut self, key: StateKey, faces: StateFaces) {
        match self.states.get_mut(&key) {
            Some(kept) => {
                for (kept, found) in kept.statistics.iter_mut().zip(&faces.statistics) {
                    for (kept, found) in kept.iter_mut().zip(found) {
                        if kept.is_none() {
                            *kept = *found;
                        }
                    }
                }
            }
            None => {
                self.keep_new(key, faces);
            }
        }
    }
}

/// Lock the state store that the anchored worker passes share. A panic in another worker cannot leave
/// the store invalid, because each update completes under the lock, so a poisoned lock stays usable.
fn lock_store(store: &Mutex<StateStore>) -> std::sync::MutexGuard<'_, StateStore> {
    store
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The state store of one greedy pass.
enum PassStore<'a> {
    /// The store of the serial search, used by the calling thread.
    Serial(&'a mut StateStore),
    /// The store that the anchored passes of Full mode share across worker threads.
    /// A pass copies a kept state out, works on the copy, and merges its findings back.
    Shared(&'a Mutex<StateStore>),
}

/// Return the current box with one face moved to `bound`: the lower face when `lower_face` is true, else the upper face.
/// The bound must keep the box valid. Errors are those of `DesignBox::new`.
fn moved_box(
    current: &DesignBox,
    dimension: usize,
    lower_face: bool,
    bound: f64,
) -> Result<DesignBox> {
    let mut lower = current.lower().clone();
    let mut upper = current.upper().clone();
    if lower_face {
        lower[dimension] = bound;
    } else {
        upper[dimension] = bound;
    }
    DesignBox::new(lower, upper)
}

/// Prefer greater measure, then fewer residual exclusions, then more viable rows. Exact ties keep the first candidate.
fn better(candidate: (f64, usize, usize), current: (f64, usize, usize)) -> bool {
    candidate.0 > current.0
        || (candidate.0 == current.0
            && (candidate.2 < current.2 || (candidate.2 == current.2 && candidate.1 > current.1)))
}

/// Retain one unanchored result and the geometry needed to resume an anchored pass.
struct UnanchoredPass {
    inside: Vec<bool>,
    statistics: (f64, usize, usize),
    boxes_before: Vec<DesignBox>,
    // The order length means that the sample never left. Initially outside rows stay outside.
    first_exit: Vec<usize>,
}

/// Validate finite aligned samples, viable labels, box dimensions, and in-range exclusion indices.
fn validate_inputs(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    bounds: &DesignBox,
) -> Result<()> {
    if samples.nrows() != viable.len()
        || samples.ncols() != bounds.dimension()
        || samples.iter().any(|v| !v.is_finite())
        || orders.iter().flatten().any(|i| *i >= samples.nrows())
    {
        return Err(DesignOptError::InvalidInput(
            "trimming samples, labels, orders and box dimensions must be valid and aligned".into(),
        ));
    }
    Ok(())
}

/// Return the strict bounding box of all sample rows, the usual start box of trimming.
///
/// `samples` is a finite matrix with at least one row and one column, one design per row. The faces are
/// the per-coordinate minimum and maximum, so every row lies inside. Pass `&trimming_bounding_box(samples)?`
/// as the `candidate` of [`trim_box`] or its variants to start there.
///
/// # Errors
///
/// `InvalidInput` for an empty matrix or a nonfinite coordinate.
///
/// # Notes
///
/// The smallest axis-aligned box that holds every row is the largest box that the rows support. Trimming
/// only moves faces inward, so a start from this box examines every row and claims no unsampled space.
pub fn trimming_bounding_box(samples: ArrayView2<'_, f64>) -> Result<DesignBox> {
    Ok(designopt_core::bounding_boxes(samples, None)?.0)
}

/// Return the relaxed bounding box of the kept rows, the usual start box of leanness.
///
/// `samples` is a finite matrix with at least one row and one column, and `keep` holds one flag per row,
/// at least one of them true. The result is the strict box of the kept rows, with each face moved outward
/// to the nearest row that is not kept and whose other coordinates lie inside the strict box projection.
/// Without such a row, the face moves to the extremum of all rows in that coordinate. Pass
/// `&leanness_bounding_box(samples, keep)?` as the `candidate` of [`make_box_lean`] to start there.
///
/// # Errors
///
/// `InvalidInput` without a kept row, for misaligned inputs, for an empty matrix, or for a nonfinite
/// coordinate.
///
/// # Notes
///
/// The strict box of the kept rows would cut at the kept rows themselves. The relaxed faces reach the
/// nearest rows that must leave, so leanness can place each face between a kept row and a removed row with
/// its slack. A face without such a row extends to the sampled extremum, the limit of the evidence.
pub fn leanness_bounding_box(
    samples: ArrayView2<'_, f64>,
    keep: ArrayView1<'_, bool>,
) -> Result<DesignBox> {
    if keep.len() != samples.nrows() {
        return Err(DesignOptError::InvalidInput(
            "leanness start box needs one keep flag per sample row".into(),
        ));
    }
    if !keep.iter().any(|flag| *flag) {
        return Err(DesignOptError::InvalidInput(
            "leanness start box needs at least one kept row".into(),
        ));
    }
    Ok(designopt_core::bounding_boxes(samples, Some(keep))?.1)
}

/// Trim a box with greedy face cuts so that it excludes requested rows and keeps the most measure.
///
/// `samples` holds finite designs, one per row, and `viable` flags the rows to protect. Each entry of
/// `orders` lists the zero-based rows to exclude, in removal order ([`trimming_order`]). `candidate` is the
/// start box ([`trimming_bounding_box`] gives the usual one). The measure is the volume weighted by the
/// viable fraction inside the box ([`box_measure_volume`]). It can be shared by threads, so
/// `options.workers` applies as in [`trim_box_with_sync_measure`].
///
/// # Errors
///
/// - `InvalidInput` for invalid options ([`TrimOptions::validate`]), for misaligned or nonfinite samples,
///   for a box of another width, or for an order index outside the rows.
/// - `Numerical` when a measure is not finite and nonnegative.
///
/// # Notes
///
/// One pass visits the rows of one order. For each requested row still inside, it tests a move of the
/// lower and of the upper face of each dimension. The moved face lies between the row coordinate and the
/// nearest viable coordinate beyond it: `slack = 1` puts it at the row, and `slack = 0` at the viable
/// coordinate. The pass keeps the best face: larger
/// measure, then fewer requested rows inside, then more viable rows, then the first one found. Inclusive
/// boundaries can keep a requested row at a coincident viable coordinate; [`TrimResult`] reports it.
///
/// [`TrimmingPasses::Full`] runs every order without an anchor, then again with each initially contained
/// viable row as an anchor: a row that no cut may remove. The best pass wins. This is a greedy search. It
/// does not enumerate every cut sequence, and it certifies nothing at unsampled designs.
pub fn trim_box(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
) -> Result<TrimResult> {
    trim_box_with_sync_measure(
        samples,
        viable,
        orders,
        candidate,
        options,
        &default_box_measure,
    )
}

/// Apply the trimming of [`trim_box`], and stop it early when `stop` returns true.
///
/// The search calls `stop` at the start of every pass, before it counts the pass. The result is
/// `Ok(Some(result))`, as [`trim_box`] gives, when `stop` returned false at every call, and `Ok(None)` when
/// it returned true. A stopped search returns no box, because a skipped pass could have found a better
/// one. Use `stop` for a cancellation flag or a deadline, so that a long trim ends at its next pass.
///
/// With `options.workers` above one, the anchored passes of [`TrimmingPasses::Full`] call `stop` on worker
/// threads, so `stop` must be `Sync`. They stop at the first pass, in pass order, that fails or sees
/// `stop`, as the serial search does. A predicate that never returns true changes no result.
///
/// # Errors
///
/// The errors of [`trim_box`].
pub fn trim_box_until(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<TrimResult>> {
    let measure: &SyncBoxMeasure<'_> = &default_box_measure;
    greedy_box_search(
        samples,
        viable,
        orders,
        candidate,
        options,
        measure,
        Some(measure),
        stop,
    )
}

/// Smallest work of the anchored passes of one Full-mode trim, in pass-row-coordinate products
/// (`anchored passes * rows * coordinates`), for which `TrimOptions::workers` starts threads.
///
/// One anchored pass visits at most one state per excluded row, and each new state passes twice over the
/// inside rows. Below this size the anchored passes took about one millisecond or less in a release build, so
/// starting and joining the threads would cost about as much as they save. The size changes no result.
pub const PARALLEL_BOX_WORK: usize = 1 << 15;

/// A box measure that threads may share: the `BoxMeasure` contract with a `Sync` bound.
///
/// Plain functions and closures over shared immutable data satisfy it. A measure that must run on the
/// calling thread uses [`BoxMeasure`] and [`trim_box_with_measure`] instead.
pub type SyncBoxMeasure<'a> = dyn Fn(&DesignBox, Option<f64>) -> Result<f64> + Sync + 'a;

/// Apply the trimming of [`trim_box`] with a custom measure of a box and its viable fraction.
///
/// The measure must return a finite nonnegative value, and the same value for the same box and viable
/// fraction in `[0, 1]`. The search reuses work, so the measure calls are a subsequence of those of passes
/// restarted at the input box. A measure whose value or error depends on the call count is not supported.
/// The measure need not be `Sync`, so every pass runs on the calling thread.
///
/// # Errors
///
/// - The errors of [`trim_box`].
/// - `InvalidInput` when `options.workers` is above one; [`trim_box_with_sync_measure`] accepts it.
/// - Measure errors propagate unchanged.
///
/// # Notes
///
/// An anchored pass starts where its unanchored pass of the same order first removes the anchor. The
/// earlier cuts kept the anchor, and removing disallowed alternatives cannot change these best cuts. An
/// anchor kept to the end reuses the whole unanchored pass. Both reuse paths count as completed passes.
/// A repeated state (the same box, inside rows, and target row) also reuses its face moves and the face
/// statistics of an earlier pass, so a face is measured at most once per state.
pub fn trim_box_with_measure(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
    measure: &BoxMeasure<'_>,
) -> Result<TrimResult> {
    let result = greedy_box_search(
        samples,
        viable,
        orders,
        candidate,
        options,
        measure,
        None,
        &|| false,
    )?;
    Ok(result.expect("a predicate that never asks to stop cannot stop the search"))
}

/// Apply the trimming of [`trim_box_with_measure`] with a measure that threads may share.
///
/// With [`TrimmingPasses::Full`] and `options.workers` above one, the anchored passes run on scoped
/// threads after the unanchored passes, one pass per work item. The selected box, its measure,
/// `passes_completed`, `search_complete`, and the first error are those of the serial search for every
/// worker count. Single and Reduced modes always run serially: a single pass has no anchors, and the
/// anchor skip of Reduced mode depends on the results of earlier anchor groups.
///
/// # Errors
///
/// The errors of [`trim_box`]. Measure errors propagate unchanged.
///
/// # Notes
///
/// In Full mode, an anchored pass reads only the input rows, the initial membership, and the finished
/// unanchored pass of its order, so the anchored passes are independent. The results are folded in the
/// serial pass order with the same tie rule, and a pass cap truncates the pass list before the threads
/// start. The passes share one state store behind a lock. The thread schedule decides which states the
/// store holds, so the measure calls can differ from those of the serial search. For a measure that meets
/// the contract, this changes the run time only.
pub fn trim_box_with_sync_measure(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
    measure: &SyncBoxMeasure<'_>,
) -> Result<TrimResult> {
    let result = greedy_box_search(
        samples,
        viable,
        orders,
        candidate,
        options,
        measure,
        Some(measure),
        &|| false,
    )?;
    Ok(result.expect("a predicate that never asks to stop cannot stop the search"))
}

/// Why the anchored passes of a parallel Full-mode search ended early.
enum PassStop {
    /// The stop predicate of `trim_box_until` returned true at the start of a pass.
    Stopped,
    /// A pass failed with this error.
    Failed(DesignOptError),
}

/// The rows, labels, and controls that every pass of one trim call reads.
struct BoxPassInputs<'a> {
    samples: ArrayView2<'a, f64>,
    viable: ArrayView1<'a, bool>,
    /// True for every row that some order requests to exclude.
    requested: &'a [bool],
    /// Membership of each row in the input box.
    initial_inside: &'a [bool],
    candidate: &'a DesignBox,
    slack: f64,
}

/// One finished greedy pass: its box, its inside rows, and its ranking statistics.
/// The replay data are filled only for a recorded unanchored pass; otherwise they are empty.
struct BoxPass {
    current: DesignBox,
    inside: Vec<bool>,
    statistics: (f64, usize, usize),
    boxes_before: Vec<DesignBox>,
    first_exit: Vec<usize>,
}

/// Run the order/anchor search of `trim_box_with_measure`, `trim_box_with_sync_measure`, and `trim_box_until`.
///
/// `shared` is the same measure in its `Sync` form, or `None` when the caller has only the plain form.
/// Without it, more than one worker is an input error. With it, Full mode and more than one worker run the
/// anchored passes on scoped threads (see `trim_box_with_sync_measure`).
/// `stop` is called at the start of every logical pass. When it returns true, the search returns `None`.
#[allow(
    clippy::too_many_arguments,
    reason = "The rows, labels, orders, box, options, two measure forms, and the stop predicate are independent inputs."
)]
fn greedy_box_search(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
    measure: &BoxMeasure<'_>,
    shared: Option<&SyncBoxMeasure<'_>>,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<TrimResult>> {
    options.validate()?;
    if shared.is_none() && !options.workers.is_serial() {
        return Err(DesignOptError::InvalidInput(
            "box trimming with more than one worker needs a measure that threads can share (trim_box_with_sync_measure)".into(),
        ));
    }
    validate_inputs(samples, viable, orders, candidate)?;
    let initial_inside = candidate.contains(samples)?.to_vec();
    let mut requested = vec![false; samples.nrows()];
    for i in orders.iter().flatten() {
        requested[*i] = true;
    }
    if !requested.iter().any(|v| *v) {
        return Ok(Some(TrimResult {
            candidate_box: candidate.clone(),
            measure: statistics(candidate, &initial_inside, viable, &requested, measure)?.0,
            passes_completed: 0,
            search_complete: true,
            residual_exclusions: 0,
            residual_exclusion_indices: Vec::new(),
        }));
    }
    let anchor_candidates: Vec<usize> = (0..samples.nrows())
        .filter(|i| viable[*i] && initial_inside[*i])
        .collect();
    let mut anchors = vec![None];
    if options.passes != TrimmingPasses::Single {
        anchors.extend(anchor_candidates.iter().copied().map(Some));
    }
    let keep_replay = options.passes != TrimmingPasses::Single
        && !anchor_candidates.is_empty()
        && options.maximum_passes.is_none_or(|cap| cap > orders.len());
    // Anchored passes revisit states of their unanchored passes, so the store pays off only when they can run.
    let mut states = StateStore::new(keep_replay);
    let mut unanchored: Vec<UnanchoredPass> = vec![];
    let mut covered = vec![false; samples.nrows()];
    let mut best_box = candidate.clone();
    let mut best_stats = (f64::NEG_INFINITY, 0, usize::MAX);
    let mut passes_completed = 0;
    let mut search_complete = true;
    let inputs = BoxPassInputs {
        samples,
        viable,
        requested: &requested,
        initial_inside: &initial_inside,
        candidate,
        slack: options.slack,
    };
    // Full mode with several workers runs only the unanchored group in this loop. The anchored passes follow below.
    let parallel =
        shared.filter(|_| options.passes == TrimmingPasses::Full && !options.workers.is_serial());
    let serial_anchors = if parallel.is_some() {
        &anchors[..1]
    } else {
        &anchors[..]
    };
    'anchors: for &anchor in serial_anchors {
        if options.passes == TrimmingPasses::Reduced && anchor.is_some_and(|index| covered[index]) {
            continue;
        }
        let mut group_best: Option<(Vec<bool>, (f64, usize, usize))> = None;
        for (column, order) in orders.iter().enumerate() {
            if options
                .maximum_passes
                .is_some_and(|cap| passes_completed >= cap)
            {
                search_complete = false;
                break 'anchors;
            }
            if stop() {
                return Ok(None);
            }
            passes_completed += 1;
            // An unanchored pass that retained this anchor makes the anchored pass identical.
            if anchor.is_some_and(|i| unanchored[column].inside[i]) {
                let cached = &unanchored[column];
                if group_best
                    .as_ref()
                    .is_none_or(|(_, old)| better(cached.statistics, *old))
                {
                    group_best = Some((cached.inside.clone(), cached.statistics));
                }
                continue;
            }
            let record = anchor.is_none() && keep_replay;
            let pass = greedy_box_pass(
                &inputs,
                order,
                anchor.map(|index| (index, &unanchored[column])),
                record,
                PassStore::Serial(&mut states),
                measure,
            )?;
            if record {
                unanchored.push(UnanchoredPass {
                    inside: pass.inside.clone(),
                    statistics: pass.statistics,
                    boxes_before: pass.boxes_before,
                    first_exit: pass.first_exit,
                });
            }
            if group_best
                .as_ref()
                .is_none_or(|(_, old)| better(pass.statistics, *old))
            {
                group_best = Some((pass.inside.clone(), pass.statistics));
            }
            if better(pass.statistics, best_stats) {
                best_box = pass.current;
                best_stats = pass.statistics;
            }
        }
        if options.passes == TrimmingPasses::Reduced {
            if let Some((inside, _)) = group_best {
                for &index in &anchor_candidates {
                    covered[index] |= inside[index];
                }
            }
            if let Some(index) = anchor {
                covered[index] = true;
            }
            if anchor_candidates.iter().all(|index| covered[*index]) {
                break;
            }
        }
    }
    if let Some(measure) = parallel
        && search_complete
    {
        // The anchored passes in serial order: anchor first, then order. A pass cap keeps the passes that the
        // serial loop would start, so the count and the completion flag are those of the serial loop.
        let mut passes: Vec<(usize, usize)> = anchor_candidates
            .iter()
            .flat_map(|&anchor| (0..orders.len()).map(move |column| (anchor, column)))
            .collect();
        if let Some(cap) = options.maximum_passes {
            let allowed = cap.saturating_sub(passes_completed);
            if passes.len() > allowed {
                passes.truncate(allowed);
                search_complete = false;
            }
        }
        passes_completed += passes.len();
        // A small search stays on the calling thread, because starting threads would cost more than its passes.
        let work = passes.len().saturating_mul(samples.len());
        let workers = if work >= PARALLEL_BOX_WORK {
            options.workers
        } else {
            WorkerCount::ONE
        };
        // The passes share the states of the unanchored passes and the states that they find themselves.
        let shared_states = Mutex::new(states);
        // In Full mode an anchored pass reads only the inputs and the finished unanchored pass of its order,
        // so the passes are independent. `try_map_ordered` returns the first stop or error in pass order,
        // where the serial loop returns.
        let outcomes = try_map_ordered(workers, &passes, |_, &(anchor, column)| {
            if stop() {
                return Err(PassStop::Stopped);
            }
            anchored_box_pass(
                &inputs,
                &orders[column],
                anchor,
                &unanchored[column],
                &shared_states,
                measure,
            )
            .map_err(PassStop::Failed)
        });
        let outcomes = match outcomes {
            Ok(outcomes) => outcomes,
            Err(PassStop::Stopped) => return Ok(None),
            Err(PassStop::Failed(error)) => return Err(error),
        };
        for pass in outcomes.into_iter().flatten() {
            if better(pass.statistics, best_stats) {
                best_box = pass.current;
                best_stats = pass.statistics;
            }
        }
    }
    // The residual rows are the requested exclusions inside the selected box, in ascending row order.
    let residual: Vec<usize> = best_box
        .contains(samples)?
        .iter()
        .zip(&requested)
        .enumerate()
        .filter(|(_, (inside, requested))| **inside && **requested)
        .map(|(row, _)| row)
        .collect();
    Ok(Some(TrimResult {
        candidate_box: best_box,
        measure: best_stats.0,
        passes_completed,
        search_complete,
        residual_exclusions: residual.len(),
        residual_exclusion_indices: residual,
    }))
}

/// Run one anchored pass of Full mode on a worker thread.
///
/// Inputs: the inputs of the trim call, the order, the anchor row, the finished unanchored pass of that order,
/// the state store that the anchored passes share, and the measure.
/// Output: the finished pass, or `None` when the unanchored pass keeps the anchor to the end.
/// That anchored pass equals the unanchored pass, so it cannot replace it as the best pass.
fn anchored_box_pass(
    inputs: &BoxPassInputs<'_>,
    order: &[usize],
    anchor: usize,
    replay: &UnanchoredPass,
    states: &Mutex<StateStore>,
    measure: &BoxMeasure<'_>,
) -> Result<Option<BoxPass>> {
    if replay.inside[anchor] {
        return Ok(None);
    }
    greedy_box_pass(
        inputs,
        order,
        Some((anchor, replay)),
        false,
        PassStore::Shared(states),
        measure,
    )
    .map(Some)
}

/// Run one greedy pass over `order` and return its final box, its inside rows, and its statistics.
///
/// Inputs: the inputs of the trim call; the order of the rows to exclude; the optional anchor row with the
/// finished unanchored pass of this order; `record`, which keeps the replay data of an unanchored pass;
/// the state store of this pass; and the measure.
/// An anchored pass resumes where its unanchored pass first removes the anchor, and it never moves a face past
/// the anchor. At each step the pass visits one requested row that is still inside, tests the lower and the
/// upper face of each dimension, and keeps the best face by `better`. Measure errors and box errors propagate.
fn greedy_box_pass(
    inputs: &BoxPassInputs<'_>,
    order: &[usize],
    anchor: Option<(usize, &UnanchoredPass)>,
    record: bool,
    mut store: PassStore<'_>,
    measure: &BoxMeasure<'_>,
) -> Result<BoxPass> {
    let BoxPassInputs {
        samples,
        viable,
        requested,
        initial_inside,
        candidate,
        slack,
    } = *inputs;
    let (start, mut current, mut inside) = if let Some((index, replay)) = anchor {
        let start = replay.first_exit[index];
        // Resume before the exit cut. Rows that leave at this position are still inside.
        let inside = initial_inside
            .iter()
            .zip(&replay.first_exit)
            .map(|(initial, exit)| *initial && *exit >= start)
            .collect();
        (start, replay.boxes_before[start].clone(), inside)
    } else {
        (0, candidate.clone(), initial_inside.to_vec())
    };
    let anchor = anchor.map(|(index, _)| index);
    let mut boxes_before = if record {
        Vec::with_capacity(order.len())
    } else {
        Vec::new()
    };
    let mut first_exit = if record {
        vec![order.len(); samples.nrows()]
    } else {
        Vec::new()
    };
    for (position, remove_index) in order.iter().enumerate().skip(start) {
        if record {
            boxes_before.push(current.clone());
        }
        if !inside[*remove_index] {
            continue;
        }
        // The face data of a state do not depend on the anchor, so a repeated state reuses them.
        let compute = || {
            let inside_rows: Vec<usize> = (0..samples.nrows()).filter(|&i| inside[i]).collect();
            face_moves(
                samples,
                viable,
                requested,
                &inside_rows,
                *remove_index,
                slack,
            )
        };
        // A shared store is not held during the face work: the pass works on a copy and merges it afterwards.
        let mut shared_copy: Option<(StateKey, StateFaces)> = None;
        let faces = match &mut store {
            PassStore::Serial(states) => states.faces(&inside, &current, *remove_index, compute),
            PassStore::Shared(states) => {
                let key = StateKey::new(&inside, &current, *remove_index);
                let kept = lock_store(states).states.get(&key).cloned();
                let faces = kept.unwrap_or_else(|| StateFaces::new(compute()));
                &mut shared_copy.insert((key, faces)).1
            }
        };
        // The selected face, with its dimension, its side (true for the lower face), and its new bound.
        let mut chosen: Option<(usize, bool, f64)> = None;
        let mut chosen_stats = (f64::NEG_INFINITY, 0, usize::MAX);
        // This order defines deterministic ties: dimension first, then lower face before upper face.
        for dimension in 0..faces.moves.len() {
            for (side, lower_face) in [(0, true), (1, false)] {
                let face = &faces.moves[dimension][side];
                let new_bound = face.bound;
                if anchor.is_some_and(|i| {
                    if lower_face {
                        samples[[i, dimension]] < new_bound
                    } else {
                        samples[[i, dimension]] > new_bound
                    }
                }) {
                    continue;
                }
                // The other coordinates keep the bounds of the current valid box, so only the moved
                // coordinate can cross its opposite bound.
                if (lower_face && new_bound > current.upper()[dimension])
                    || (!lower_face && current.lower()[dimension] > new_bound)
                {
                    continue;
                }
                let trial_stats = match faces.statistics[dimension][side] {
                    Some(value) => value,
                    None => {
                        let value = counted_statistics(
                            &moved_box(&current, dimension, lower_face, new_bound)?,
                            face.inside,
                            face.viable,
                            face.requested,
                            measure,
                        )?;
                        faces.statistics[dimension][side] = Some(value);
                        value
                    }
                };
                if better(trial_stats, chosen_stats) {
                    chosen = Some((dimension, lower_face, new_bound));
                    chosen_stats = trial_stats;
                }
            }
        }
        if let (PassStore::Shared(states), Some((key, faces))) = (&store, shared_copy) {
            lock_store(states).merge(key, faces);
        }
        if let Some((dimension, lower_face, new_bound)) = chosen {
            let bounds = moved_box(&current, dimension, lower_face, new_bound)?;
            // Only the selected face needs its membership mask.
            let mask: Vec<bool> = inside
                .iter()
                .enumerate()
                .map(|(i, flag)| {
                    *flag
                        && if lower_face {
                            samples[[i, dimension]] >= new_bound
                        } else {
                            samples[[i, dimension]] <= new_bound
                        }
                })
                .collect();
            if record {
                for (index, was_inside) in inside.iter().enumerate() {
                    if *was_inside && !mask[index] {
                        first_exit[index] = position;
                    }
                }
            }
            current = bounds;
            inside = mask;
        }
    }
    let statistics = statistics(&current, &inside, viable, requested, measure)?;
    Ok(BoxPass {
        current,
        inside,
        statistics,
        boxes_before,
        first_exit,
    })
}

/// Remove box space that no kept row supports, without changing which kept rows lie inside.
///
/// `samples` holds finite designs, one per row, `keep` flags the rows to keep, and `order` lists the
/// zero-based rows to remove, in removal order. `candidate` is the start box
/// ([`leanness_bounding_box`] gives the usual one). Each removal moves one face to a position between the
/// removed row and the kept rows, set by `slack` in `[0, 1]`. The result is contained in `candidate`, and
/// its kept rows inside are exactly those inside `candidate`.
///
/// # Errors
///
/// `InvalidInput` for `slack` outside `[0, 1]`, for misaligned or nonfinite samples, for a box of another
/// width, or for an index outside the rows.
pub fn make_box_lean(
    samples: ArrayView2<'_, f64>,
    keep: ArrayView1<'_, bool>,
    order: &[usize],
    candidate: &DesignBox,
    slack: f64,
) -> Result<DesignBox> {
    let controls = TrimOptions {
        slack,
        ..TrimOptions::default()
    };
    controls.validate()?;
    validate_inputs(samples, keep, &[order.to_vec()], candidate)?;
    let mut current = candidate.clone();
    let mut inside = current.contains(samples)?;
    let reference: Vec<bool> = inside.iter().zip(keep).map(|(a, b)| *a && *b).collect();
    // With every inside row kept, no row can leave the box.
    if inside.iter().zip(&reference).all(|(a, b)| a == b) {
        return Ok(current);
    }
    for remove_index in order {
        if !inside[*remove_index] {
            continue;
        }
        for dimension in 0..samples.ncols() {
            let remove = samples[[*remove_index, dimension]];
            for lower_face in [true, false] {
                let remaining = (0..samples.nrows()).filter(|i| {
                    inside[*i]
                        && keep[*i]
                        && if lower_face {
                            samples[[*i, dimension]] >= remove
                        } else {
                            samples[[*i, dimension]] <= remove
                        }
                });
                let closest = if lower_face {
                    remaining
                        .map(|i| samples[[i, dimension]])
                        .min_by(f64::total_cmp)
                } else {
                    remaining
                        .map(|i| samples[[i, dimension]])
                        .max_by(f64::total_cmp)
                }
                .unwrap_or(remove);
                if slack < 1.0 {
                    let nearest = (0..samples.nrows())
                        .filter(|i| {
                            inside[*i]
                                && if lower_face {
                                    samples[[*i, dimension]] >= remove
                                } else {
                                    samples[[*i, dimension]] <= remove
                                }
                        })
                        .map(|i| samples[[i, dimension]])
                        .reduce(|first, second| {
                            if lower_face {
                                first.min(second)
                            } else {
                                first.max(second)
                            }
                        });
                    if nearest == Some(closest) {
                        continue;
                    }
                }
                let new_bound = remove * slack + closest * (1.0 - slack);
                let mut lower = current.lower().clone();
                let mut upper = current.upper().clone();
                if lower_face {
                    lower[dimension] = new_bound;
                } else {
                    upper[dimension] = new_bound;
                }
                if lower.iter().zip(&upper).any(|(a, b)| a > b) {
                    continue;
                }
                let trial = DesignBox::new(lower, upper)?;
                // The trial differs from the current box in one bound. A bound that stays inside the current
                // interval only removes rows, so the trial keeps exactly the inside rows that pass the one
                // coordinate test. A rounded bound outside the interval could admit outside rows, so it tests every row.
                let tightens = if lower_face {
                    new_bound >= current.lower()[dimension]
                } else {
                    new_bound <= current.upper()[dimension]
                };
                let mask = if tightens {
                    Array1::from_shape_fn(samples.nrows(), |i| {
                        inside[i]
                            && if lower_face {
                                samples[[i, dimension]] >= new_bound
                            } else {
                                samples[[i, dimension]] <= new_bound
                            }
                    })
                } else {
                    trial.contains(samples)?
                };
                if mask
                    .iter()
                    .zip(keep)
                    .map(|(a, b)| *a && *b)
                    .eq(reference.iter().copied())
                {
                    current = trial;
                    inside = mask;
                }
            }
        }
    }
    Ok(current)
}

/// Return the weighted volume of [`box_measure_volume_with_weights`] in reference-box coordinates.
///
/// Each side length is divided by the side length of `reference` first, so the measure does not depend on
/// physical units. `bounds` and `reference` have the same positive dimension, and every reference side
/// length is positive.
///
/// # Errors
///
/// - The errors of [`box_measure_volume_with_weights`].
/// - `InvalidInput` for a reference box of another dimension or with a zero side length.
pub fn box_measure_volume_with_reference(
    bounds: &DesignBox,
    useful_fraction: f64,
    weights: ArrayView1<'_, f64>,
    reference: &DesignBox,
) -> Result<f64> {
    validate_fraction(useful_fraction)?;
    designopt_core::box_measure(bounds, useful_fraction, Some(weights), Some(reference))
}
