//! Greedy box cuts with explicit order, anchor, tie-breaking, and completeness evidence.
//! Inclusive boundaries can retain a requested exclusion at a coincident viable coordinate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{BoxMeasure, BoxOrdering, TrimOptions, TrimResult, TrimmingOrderMode, TrimmingPasses};
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::{Rng, seq::SliceRandom};

/// Return the product of interval lengths times a finite useful fraction in `[0, 1]`.
///
/// Supply a finite nonempty box. Fixed coordinates give a true zero measure.
/// Shared-core rescaling avoids intermediate product overflow. Final overflow returns infinity; final underflow returns zero.
/// High-level workflows require a finite result before using it to rank or adapt geometry.
pub fn box_measure_volume(bounds: &DesignBox, useful_fraction: f64) -> Result<f64> {
    box_measure_volume_with_weights(bounds, useful_fraction, ArrayView1::from(&[1.0][..]))
}

/// Return the smallest interval length and ignore the supplied useful fraction entirely.
///
/// Supply a finite nonempty box. The fraction can have any value, including NaN or infinity.
/// Fixed coordinates give zero. An unrepresentable positive minimum returns a numerical error.
pub fn box_measure_minimum_length(bounds: &DesignBox, useful_fraction: f64) -> Result<f64> {
    box_measure_minimum_length_with_weights(bounds, useful_fraction, ArrayView1::from(&[1.0][..]))
}

/// Return `useful_fraction * product(length_i.powf(weight_i))` using shared-core rescaled products.
///
/// Supply a finite nonempty box and a finite useful fraction in `[0, 1]`.
/// Weights must be finite and positive. One weight broadcasts; otherwise supply one per dimension.
/// Validate both options before arithmetic. Any fixed coordinate gives a true zero measure.
/// Avoid raw-width and intermediate-product overflow by combining binary fractions and exponents.
/// Final overflow returns positive infinity. Final underflow returns zero. An unrepresentable weighted exponent returns an error.
/// Exponents change each axis contribution before multiplication; they do not multiply the final volume.
pub fn box_measure_volume_with_weights(
    bounds: &DesignBox,
    useful_fraction: f64,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_fraction(useful_fraction)?;
    designopt_core::box_measure(bounds, useful_fraction, Some(weights), None)
}

/// Return `min(length_i / weight_i)` and ignore the useful fraction, including NaN or infinity.
///
/// Supply a finite nonempty box and finite positive weights. One weight broadcasts to every axis.
/// Otherwise supply one weight per dimension. Validate weights before calculating lengths.
/// A fixed coordinate gives a true zero minimum, regardless of the other interval magnitudes.
/// For an overflowing endpoint difference, divide endpoints before subtracting them.
/// Overflowing positive quotients cannot defeat a smaller finite minimum.
/// Return `Numerical` when the positive minimum overflows or rounds to zero.
/// Divisors rescale interval lengths before selecting the smallest weighted interval.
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

/// Return independent, stable score orders for the selected exclusions.
/// Scores are aligned to the Boolean mask and must exclude NaN. Infinite scores sort at their ends.
/// Empty exclusions return no orders. Random mode consumes only the supplied generator.
pub fn trimming_order(
    exclude: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    mode: TrimmingOrderMode,
    rng: &mut impl Rng,
) -> Result<Vec<Vec<usize>>> {
    trimming_order_with(exclude, scores, mode, rng, None)
}

/// Return built-in orders or checked custom permutations of the selected exclusion rows.
/// The callback receives selected scores and returns local indices into that selection.
/// Every returned order must contain each selected row exactly once. Empty selections bypass the callback.
/// Custom ordering does not consume random numbers unless its own callback does so.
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
/// The store keeps states until its estimated size reaches `STATE_STORE_BYTES` (32 MiB, as in DesignOptPy).
/// It computes a later new state without keeping it. It is used only when anchored passes can run.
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
        let mut flags = vec![0u64; inside.len().div_ceil(64)];
        for (i, &flag) in inside.iter().enumerate() {
            flags[i / 64] |= u64::from(flag) << (i % 64);
        }
        let key = StateKey {
            inside: flags,
            bounds: current
                .lower()
                .iter()
                .chain(current.upper())
                .map(|value| value.to_bits())
                .collect(),
            target,
        };
        if self.states.contains_key(&key) {
            return self.states.get_mut(&key).expect("state is stored");
        }
        let faces = StateFaces::new(compute());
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

/// Greedily trim a finite sample set using usefulness-weighted volume.
/// Each order lists zero-based row indices to exclude. The viable mask identifies protected evidence.
/// Return the best complete candidate and truthful pass-cap and residual diagnostics.
/// Full mode examines every order with no anchor and with each initially contained viable anchor.
/// It does not enumerate every possible cut sequence or certify unsampled feasibility.
pub fn trim_box(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
) -> Result<TrimResult> {
    trim_box_with_measure(
        samples,
        viable,
        orders,
        candidate,
        options,
        &default_box_measure,
    )
}

/// Apply greedy trimming with a custom finite nonnegative measure of box and viable fraction.
/// Supply finite samples, aligned viable flags, exclusion orders, a matching box, and trim options.
/// Return the selected box, measure, logical pass count, search completeness, and residual exclusion count.
/// Equal measures prefer fewer requested rows inside, then more viable rows, then the first found geometry.
///
/// The measure must return the same value for the same box and viable fraction in `[0, 1]`.
/// Reuse makes its calls a subsequence of those from passes restarted at the input box.
/// When anchored passes can run, a repeated state (the same box, inside rows, and target) also reuses the face moves
/// and the face statistics that an earlier pass computed for it, so a face is measured at most once per state.
/// Errors from calls that execute propagate unchanged. Call-count-dependent outputs or errors are unsupported.
///
/// An anchored pass starts where its unanchored pass first removes the anchor.
/// Earlier selected cuts retain the anchor. Removing disallowed alternatives cannot change these first-best cuts.
/// Reconstruct the starting membership from initial membership and each sample's first exit position.
/// An anchor retained to the end reuses the whole pass. Both reuse paths count as completed logical passes.
/// Replay storage is kept only when an anchor can run after the unanchored orders under the pass cap.
pub fn trim_box_with_measure(
    samples: ArrayView2<'_, f64>,
    viable: ArrayView1<'_, bool>,
    orders: &[Vec<usize>],
    candidate: &DesignBox,
    options: &TrimOptions,
    measure: &BoxMeasure<'_>,
) -> Result<TrimResult> {
    options.validate()?;
    validate_inputs(samples, viable, orders, candidate)?;
    let initial_inside = candidate.contains(samples)?.to_vec();
    let mut requested = vec![false; samples.nrows()];
    for i in orders.iter().flatten() {
        requested[*i] = true;
    }
    if !requested.iter().any(|v| *v) {
        return Ok(TrimResult {
            candidate_box: candidate.clone(),
            measure: statistics(candidate, &initial_inside, viable, &requested, measure)?.0,
            passes_completed: 0,
            search_complete: true,
            residual_exclusions: 0,
        });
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
    'anchors: for anchor in anchors {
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
            let (start, mut current, mut inside) = if let Some(index) = anchor {
                let replay = &unanchored[column];
                let start = replay.first_exit[index];
                // Resume before the exit cut. Rows that leave at this position are still inside.
                let inside = initial_inside
                    .iter()
                    .zip(&replay.first_exit)
                    .map(|(initial, exit)| *initial && *exit >= start)
                    .collect();
                (start, replay.boxes_before[start].clone(), inside)
            } else {
                (0, candidate.clone(), initial_inside.clone())
            };
            let record = anchor.is_none() && keep_replay;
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
                let faces = states.faces(&inside, &current, *remove_index, || {
                    let inside_rows: Vec<usize> =
                        (0..samples.nrows()).filter(|&i| inside[i]).collect();
                    face_moves(
                        samples,
                        viable,
                        &requested,
                        &inside_rows,
                        *remove_index,
                        options.slack,
                    )
                });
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
            let current_stats = statistics(&current, &inside, viable, &requested, measure)?;
            if record {
                unanchored.push(UnanchoredPass {
                    inside: inside.clone(),
                    statistics: current_stats,
                    boxes_before,
                    first_exit,
                });
            }
            if group_best
                .as_ref()
                .is_none_or(|(_, old)| better(current_stats, *old))
            {
                group_best = Some((inside.clone(), current_stats));
            }
            if better(current_stats, best_stats) {
                best_box = current;
                best_stats = current_stats;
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
    let residual = best_box
        .contains(samples)?
        .iter()
        .zip(&requested)
        .filter(|(a, b)| **a && **b)
        .count();
    Ok(TrimResult {
        candidate_box: best_box,
        measure: best_stats.0,
        passes_completed,
        search_complete,
        residual_exclusions: residual,
    })
}

/// Remove unsupported box edges without changing the retained viable sample set.
/// Inputs are finite row-major samples, aligned keep flags, and zero-based candidate row indices.
/// Return a contained box whose in-box keep flags exactly match the starting box.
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

/// Return a usefulness-weighted volume in reference-box coordinates.
/// Bounds and reference have equal positive dimensions. Every reference width must be positive.
/// Weights are positive finite scalars or per-axis powers. The useful fraction lies in `[0, 1]`.
/// Return a nonnegative measure, including infinity for final overflow and zero for final underflow.
/// Invalid options and unrepresentable weighted exponents return errors.
pub fn box_measure_volume_with_reference(
    bounds: &DesignBox,
    useful_fraction: f64,
    weights: ArrayView1<'_, f64>,
    reference: &DesignBox,
) -> Result<f64> {
    validate_fraction(useful_fraction)?;
    designopt_core::box_measure(bounds, useful_fraction, Some(weights), Some(reference))
}
