//! Sample-derived half-space and corner trimming proposals, and their application to regions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    check_work, finite_row_key, projection_rounding_factor, unavailable, validate_points,
};
use crate::hull::PreparedHullTrials;
use crate::{
    CandidateRegion, ConvexHullRegion, CornerCut, GeometryStatus, GeometryWorkPolicy, PlanarCut,
    Region, RegionError, RegionResult,
};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::collections::{BTreeSet, HashSet};

/// Reference rows that give the normal directions of planar trimming.
///
/// Each reference gives one normal, from the target toward the reference. Restricted modes cost less but can
/// miss cuts that preserve more evidence or region measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReferenceDesigns {
    /// Every row except the target, plus the keep centroid.
    All,
    /// Every preferred keep row, plus its centroid. This is the default.
    Keep,
    /// Preferred keep coordinate extrema, plus the keep centroid.
    Boundary,
    /// Only the preferred keep centroid.
    Center,
}

/// Options of [`planar_trimming_candidates`].
///
/// A cut is placed at the nearest allowed retained-side projection of the evidence along its normal.
#[derive(Debug, Clone, Serialize)]
pub struct PlanarTrimmingOptions {
    /// Reference rows of the normal directions. Default: `Keep` (every preferred keep row and the centroid).
    pub reference_designs: ReferenceDesigns,
    /// Fraction in `[0,1]` of the allowed motion that the cut gives up. Default: `0.5`.
    /// Zero uses the full allowed motion; one keeps the target on the plane.
    pub trimming_slack: f64,
    /// Let only the preferred keep rows limit the displacement. Default: `true`.
    pub consider_only_keep_in_slack: bool,
    /// Divide coordinates by the keep-row spans. Zero spans use scale one. Default: `true`.
    pub normalize_variables: bool,
    /// Nonnegative projection offset of the allowed displacement. Default: `None` (the automatic rounding allowance).
    pub tolerance: Option<f64>,
    /// Proposal-count cap, checked before enumeration. Default: `None` (no cap).
    pub maximum_candidates: Option<usize>,
    /// Threads that build the proposals of one target, one normal per work item.
    /// Default: `WorkerCount::ONE` (the serial loop on the calling thread).
    /// The proposals, their order, and the errors are the same for every worker count.
    /// A target with less work than `PARALLEL_PLANAR_WORK` runs serially, because starting threads would cost more.
    /// Measured (release build, 3 coordinates, 240 keep rows, a loaded 12-thread computer): 10300 rows took 59 to
    /// 109 ms with one worker and 17 to 33 ms with four.
    /// The value is a run-time control, so it is not serialized.
    #[serde(skip)]
    pub workers: WorkerCount,
}

impl Default for PlanarTrimmingOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            reference_designs: ReferenceDesigns::Keep,
            trimming_slack: 0.5,
            consider_only_keep_in_slack: true,
            normalize_variables: true,
            tolerance: None,
            maximum_candidates: None,
            workers: WorkerCount::ONE,
        }
    }
}

/// Smallest work of one planar proposal call, in row-normal pairs (`normals * rows`), for which
/// `PlanarTrimmingOptions::workers` starts threads.
///
/// Each normal makes two passes over the rows: its projections with their allowances, and its mask.
/// One row-normal pair took about 80 nanoseconds with three coordinates in a release build, so this size is
/// about half a millisecond of serial work. A smaller call stays serial, because starting and joining the
/// threads costs some tens of microseconds per thread. The size changes no result.
pub const PARALLEL_PLANAR_WORK: usize = 1 << 13;

impl PlanarTrimmingOptions {
    /// Check the options. A zero candidate cap is valid and requests no enumeration work.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a `trimming_slack` outside `[0,1]` (NaN included) or a negative or nonfinite `tolerance`.
    pub fn validate(&self) -> RegionResult<()> {
        if !self.trimming_slack.is_finite()
            || !(0.0..=1.0).contains(&self.trimming_slack)
            || self
                .tolerance
                .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RegionError::InvalidInput(
                "planar trimming needs slack in [0,1] and nonnegative finite tolerance".into(),
            ));
        }
        Ok(())
    }
}

/// Orientation search of corner trimming. `Away` is cheaper and can miss better orientations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CornerSearch {
    /// Enumerate every `2^dimension` direction. This is the default.
    ///
    /// The proposals come in one fixed order. Proposal `k` (zero-based) sets
    /// orientation entry `j` (zero-based) to bit `d - 1 - j` of `k`, with `d` the coordinate count. So the first
    /// coordinate is the most significant bit and the last coordinate changes fastest: for `d = 3` the order is
    /// `FFF, FFT, FTF, FTT, TFF, TFT, TTF, TTT` (F false, T true). The order does not change the set of proposals,
    /// but component trimming keeps the first of exactly tied proposals, so the order decides such ties.
    All,
    /// Use one orthant pointing away from the preferred keep centroid.
    Away,
}

/// Options of [`corner_removal_candidates`].
#[derive(Debug, Clone, Serialize)]
pub struct CornerTrimmingOptions {
    /// Complete or restricted orientation search. Default: `All`.
    pub corners_to_test: CornerSearch,
    /// Fraction in `[0,1]` of the limiting-face motion that the cut gives up. Default: `0.5`.
    /// Zero uses the full motion; one keeps the target at the anchor.
    pub trimming_slack: f64,
    /// Let only the preferred keep rows limit the face displacement. Default: `true`.
    pub consider_only_keep_in_slack: bool,
    /// Divide by the spans of all supplied rows. This can change limiting faces. Default: `true`.
    pub normalize_variables: bool,
    /// Orientation-count cap, checked before enumeration. Default: `None` (no cap).
    pub maximum_candidates: Option<usize>,
}

impl Default for CornerTrimmingOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            corners_to_test: CornerSearch::All,
            trimming_slack: 0.5,
            consider_only_keep_in_slack: true,
            normalize_variables: true,
            maximum_candidates: None,
        }
    }
}

impl CornerTrimmingOptions {
    /// Check the options. A zero candidate cap is valid and requests no enumeration work.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a `trimming_slack` outside `[0,1]` (NaN included).
    pub fn validate(&self) -> RegionResult<()> {
        if !self.trimming_slack.is_finite() || !(0.0..=1.0).contains(&self.trimming_slack) {
            return Err(RegionError::InvalidInput(
                "corner trimming slack must be finite and in [0,1]".into(),
            ));
        }
        Ok(())
    }
}

/// Defining geometry of a removal proposal.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionCut {
    /// An inclusive retained half-space. Box/hull updates use its removal labels to refit.
    Planar(PlanarCut),
    /// A strict removed orthant.
    Corner(CornerCut),
    /// A detached opaque provider description bound to its frozen source snapshot.
    Dynamic(crate::DynamicRegionCut),
}

/// A complete removal mask and the defining cut that produced it.
///
/// Preferred keep labels guide cut placement. They do not guarantee that every preferred row survives,
/// and the target can stay retained. The mask is the actual geometric removal, so a caller checks the
/// removal of the target and of the preferred rows.
#[derive(Debug, Clone, Serialize)]
pub struct TrimmingProposal {
    /// True means this sample is removed. The target can remain retained.
    pub removal: Array1<bool>,
    /// Geometric cut used to form the mask.
    pub cut: RegionCut,
}

/// Build planar proposals that remove the row `target` from finite sample rows, guided by preferred `keep` labels.
///
/// Each normal points from the target toward one reference ([`ReferenceDesigns`]) in normalized coordinates.
/// The nearest allowed retained-side projection limits the anchor motion. Each proposal holds the actual
/// removal mask of all rows, with the automatic membership tolerance. No keep row, or coincident references,
/// give an ordinary empty result.
///
/// # Errors
///
/// `InvalidInput` for invalid options, nonfinite or empty rows, a label count that differs from the row
/// count, or a target index out of range. `WorkLimit` above `maximum_candidates`. `ArithmeticUnavailable`
/// for a projection that cannot be represented.
pub fn planar_trimming_candidates(
    samples: ArrayView2<'_, f64>,
    target: usize,
    keep: ArrayView1<'_, bool>,
    options: &PlanarTrimmingOptions,
) -> RegionResult<Vec<TrimmingProposal>> {
    planar_trimming_candidates_with_tolerance(samples, target, keep, options, None)
}

/// Build planar proposals as [`planar_trimming_candidates`] does, with the membership tolerance of the masks.
///
/// `tolerance` is the nonnegative membership tolerance of the region that applies the cuts (`None`: the
/// automatic allowance); it is separate from the eligibility tolerance `options.tolerance`. The result
/// holds one proposal per distinct unit normal, in normal order. With `options.workers` above one and at
/// least [`PARALLEL_PLANAR_WORK`] row-normal pairs (`normals * rows`), the normals run on scoped threads. Each normal reads only shared data and builds its own cut and mask, so
/// the proposals and the error equal those of the serial loop: the first cut error in normal order, or else
/// the first mask error.
///
/// # Errors
///
/// The errors of [`planar_trimming_candidates`], and `InvalidInput` for a negative or nonfinite `tolerance`.
pub fn planar_trimming_candidates_with_tolerance(
    samples: ArrayView2<'_, f64>,
    target: usize,
    keep: ArrayView1<'_, bool>,
    options: &PlanarTrimmingOptions,
    tolerance: Option<f64>,
) -> RegionResult<Vec<TrimmingProposal>> {
    if tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(RegionError::InvalidInput(
            "membership tolerance must be finite and nonnegative".into(),
        ));
    }
    let Some(setup) = prepare_planar_normals(samples, target, keep, options)? else {
        return Ok(Vec::new());
    };
    let work = setup.normals.len().saturating_mul(samples.nrows());
    let workers = if work >= PARALLEL_PLANAR_WORK {
        options.workers
    } else {
        WorkerCount::ONE
    };
    // The serial search forms every cut before any mask. A cut error is therefore returned before every mask
    // error, so each item returns its cut error as `Err` and keeps its mask result inside `Ok`.
    let built = try_map_ordered(workers, &setup.normals, |_, normal| {
        let cut = planar_cut(&setup, normal, keep, options)?;
        let removal = planar_removal(&cut, samples, tolerance);
        Ok::<_, RegionError>((cut, removal))
    })?;
    built
        .into_iter()
        .map(|(cut, removal)| {
            Ok(TrimmingProposal {
                removal: removal?,
                cut: RegionCut::Planar(cut),
            })
        })
        .collect()
}

/// Return the removal mask of one planar cut: true for each row with a positive deficit.
///
/// `prepare_planar_normals` checks finite rows of the cut width, so each row passes the checks of `PlanarCut::deficit`.
/// The mask therefore uses the same prevalidated projection with the stored cut direction.
/// The error is the first unavailable projection in row order.
fn planar_removal(
    cut: &PlanarCut,
    samples: ArrayView2<'_, f64>,
    tolerance: Option<f64>,
) -> RegionResult<Array1<bool>> {
    Ok(Array1::from_iter(
        samples
            .rows()
            .into_iter()
            .map(|row| {
                cut.deficit_prevalidated(row, tolerance)
                    .map(|value| value > 0.0)
            })
            .collect::<RegionResult<Vec<_>>>()?,
    ))
}

/// The direction-independent data of the planar proposals of one target.
struct PlanarNormals {
    /// Distinct unit normals in normalized coordinates, in proposal order.
    normals: Vec<Array1<f64>>,
    /// Scaled displacement `(target - row) / scale` of every row, one row per sample.
    displacements: Array2<f64>,
    /// Upper bound of the eligibility allowance of each row, for every unit normal (see `prepare_planar_normals`).
    row_bounds: Vec<f64>,
    /// The allowance factor `K * eps`, with `K = max(10, d + 2)`.
    factor: f64,
    /// Coordinate scales of the normalized coordinates.
    scale: Array1<f64>,
    /// The target row.
    remove: Array1<f64>,
}

/// Validate the inputs and prepare the normals of the planar proposals of one target.
///
/// Return `None` when no row is a preferred keep row, so no proposal exists.
/// Eligibility allowance never increases the geometric slack.
fn prepare_planar_normals(
    samples: ArrayView2<'_, f64>,
    target: usize,
    keep: ArrayView1<'_, bool>,
    options: &PlanarTrimmingOptions,
) -> RegionResult<Option<PlanarNormals>> {
    options.validate()?;
    validate_proposal_inputs(samples, target, keep, options.trimming_slack)?;
    if options.tolerance.is_some_and(|v| !v.is_finite() || v < 0.0) {
        return Err(RegionError::InvalidInput(
            "planar tolerance must be finite and nonnegative".into(),
        ));
    }
    if !keep.iter().any(|value| *value) {
        return Ok(None);
    }
    let kept: Vec<usize> = keep
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i))
        .collect();
    let references: Vec<usize> = match options.reference_designs {
        ReferenceDesigns::All => (0..samples.nrows()).filter(|&i| i != target).collect(),
        ReferenceDesigns::Keep => kept.clone(),
        ReferenceDesigns::Boundary => {
            let mut indices = BTreeSet::new();
            for j in 0..samples.ncols() {
                let mut low = kept[0];
                let mut high = kept[0];
                for &i in &kept {
                    if samples[[i, j]] < samples[[low, j]] {
                        low = i;
                    }
                    if samples[[i, j]] > samples[[high, j]] {
                        high = i;
                    }
                }
                indices.insert(low);
                indices.insert(high);
            }
            indices.into_iter().collect()
        }
        ReferenceDesigns::Center => Vec::new(),
    };
    check_work(
        references.len() + 1,
        options.maximum_candidates,
        "planar trimming candidates",
    )?;
    let retained = samples.select(Axis(0), &kept);
    let center = retained
        .mean_axis(Axis(0))
        .ok_or_else(|| RegionError::InvalidInput("preferred keep rows are empty".into()))?;
    let scale = sample_spans(retained.view(), options.normalize_variables)?;
    let remove = samples.row(target);
    // The scaled displacement from each row to the target does not depend on the direction, so it is computed once.
    let displacements = Array2::from_shape_fn(samples.dim(), |(i, j)| {
        (remove[j] - samples[[i, j]]) / scale[j]
    });
    let mut normals: Vec<Array1<f64>> = Vec::new();
    // Each normal is finite, so its key is the bit pattern of each coordinate, with negative zero
    // mapped to positive zero. Two keys are equal exactly when the vectors compare equal with `==`,
    // so the set keeps the first occurrence of each normal, as a linear search of `normals` does.
    let mut seen: HashSet<Vec<u64>> = HashSet::new();
    for reference in references
        .iter()
        .map(|&i| samples.row(i))
        .chain(std::iter::once(center.view()))
    {
        let mut normal = (&reference - &remove) / &scale;
        let norm = normal.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
        if !norm.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar trimming direction overflowed",
            ));
        }
        if norm == 0.0 {
            continue;
        }
        normal /= norm;
        if seen.insert(finite_row_key(normal.view())) {
            normals.push(normal);
        }
    }
    // One coordinate has at most the normals -1 and +1, in this order.
    // An exact tie in the later ranking keeps the first proposal, so the order can select the cut.
    if samples.ncols() == 1 {
        normals.sort_by(|first, second| first[0].total_cmp(&second[0]));
    }
    // The eligibility allowance of planar membership is `K * eps * sum(|a_j * n_j|)` for the scaled
    // displacement `a` of a row and the unit normal `n`, with `K = max(10, d + 2)`. Each `|n_j|` is at
    // most one, and floating-point products and sums are monotone, so this allowance is at most
    // `K * eps * sum(|a_j|)`, formed with the same sum order. That row bound needs no normal, so it is formed once.
    // Twice this bound leaves room for the rounding of the unit normal, whose entries can exceed one by an ulp.
    let factor = projection_rounding_factor(samples.ncols()) * f64::EPSILON;
    let row_bounds: Vec<f64> = displacements
        .rows()
        .into_iter()
        .map(|displacement| 2.0 * (factor * displacement.iter().map(|a| a.abs()).sum::<f64>()))
        .collect();
    Ok(Some(PlanarNormals {
        normals,
        displacements,
        row_bounds,
        factor,
        scale,
        remove: remove.to_owned(),
    }))
}

/// Place the planar cut of one unit normal at the nearest allowed retained-side projection.
///
/// Inputs: the prepared data of the target, one of its normals, the keep labels, and the options.
/// Output: the cut, or the first unavailable projection in row order, or an invalid cut.
fn planar_cut(
    setup: &PlanarNormals,
    normal: &Array1<f64>,
    keep: ArrayView1<'_, bool>,
    options: &PlanarTrimmingOptions,
) -> RegionResult<PlanarCut> {
    let PlanarNormals {
        displacements,
        row_bounds,
        factor,
        scale,
        remove,
        ..
    } = setup;
    // A row limits the plane when `projection - allowance <= 0`, which holds exactly when
    // `projection <= allowance`. The allowance is never negative, so a nonpositive projection is always
    // eligible, and a projection above the row bound never is. Only the rows between these limits need
    // the exact allowance. Every projection still gets its finite check.
    let mut available = f64::INFINITY;
    for (i, displacement) in displacements.rows().into_iter().enumerate() {
        let projection = displacement.dot(normal);
        if !projection.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar trimming projection overflowed",
            ));
        }
        if options.consider_only_keep_in_slack && !keep[i] {
            continue;
        }
        let eligible = match options.tolerance {
            Some(tolerance) => projection - tolerance <= 0.0,
            None if projection <= 0.0 => true,
            None if projection > row_bounds[i] => false,
            None => {
                let allowance = factor
                    * displacement
                        .iter()
                        .zip(normal)
                        .map(|(a, b)| (a * b).abs())
                        .sum::<f64>();
                projection - allowance <= 0.0
            }
        };
        if eligible {
            available = available.min((-projection).max(0.0));
        }
    }
    if !available.is_finite() {
        available = 0.0;
    }
    let displacement = (1.0 - options.trimming_slack) * available;
    let anchor = remove + &(normal * scale * displacement);
    PlanarCut::new(anchor, normal.clone(), scale.clone())
}

/// Build strict-corner proposals that remove the row `target`, guided by preferred `keep` labels.
///
/// The orientations come from [`CornerTrimmingOptions::corners_to_test`], in the order that
/// [`CornerSearch::All`] states. For each orientation, the largest signed normalized difference of each row
/// identifies its limiting face. The nearest allowed evidence on that face limits the anchor motion, capped by
/// the sample extrema. Each proposal holds the actual removal mask. Slack one and blocked limiting faces can
/// leave the target retained. No keep row gives an empty result without classification work.
///
/// # Errors
///
/// `InvalidInput` for invalid options, nonfinite or empty rows, a label count that differs from the row
/// count, or a target index out of range. `WorkLimit` when the orientation count exceeds
/// `maximum_candidates`, checked before any orientation array is allocated. `ArithmeticUnavailable` when a
/// coordinate difference overflows, which needs a value above `f64::MAX / 2` in magnitude.
pub fn corner_removal_candidates(
    samples: ArrayView2<'_, f64>,
    target: usize,
    keep: ArrayView1<'_, bool>,
    options: &CornerTrimmingOptions,
) -> RegionResult<Vec<TrimmingProposal>> {
    let cuts = prepare_corner_cuts(samples, target, keep, options)?;
    // `prepare_corner_cuts` validates finite rows of the cut width. The mask needs only the sign of each
    // deficit, and for finite values `x - a > 0` exactly when `x > a`. A difference can overflow only
    // when a value exceeds `f64::MAX / 2` in magnitude, so below that range the comparison `removes`
    // gives the same labels as `deficit` and can raise no error. Larger values keep the `deficit` path,
    // which reports the overflow.
    let limit = f64::MAX / 2.0;
    let is_moderate = |value: &f64| value.abs() <= limit;
    let samples_are_moderate = samples.iter().all(is_moderate);
    cuts.into_iter()
        .map(|cut| {
            let removal = if samples_are_moderate && cut.anchor().iter().all(is_moderate) {
                Array1::from_iter(samples.rows().into_iter().map(|row| cut.removes(row)))
            } else {
                Array1::from_iter(
                    samples
                        .rows()
                        .into_iter()
                        .map(|row| cut.deficit(row).map(|value| value > 0.0))
                        .collect::<RegionResult<Vec<_>>>()?,
                )
            };
            Ok(TrimmingProposal {
                removal,
                cut: RegionCut::Corner(cut),
            })
        })
        .collect()
}

/// Prepare strict corner anchors without any membership or provider calls.
fn prepare_corner_cuts(
    samples: ArrayView2<'_, f64>,
    target: usize,
    keep: ArrayView1<'_, bool>,
    options: &CornerTrimmingOptions,
) -> RegionResult<Vec<CornerCut>> {
    options.validate()?;
    validate_proposal_inputs(samples, target, keep, options.trimming_slack)?;
    if !keep.iter().any(|value| *value) {
        return Ok(Vec::new());
    }
    let dimension = samples.ncols();
    let count = if options.corners_to_test == CornerSearch::All {
        1usize
            .checked_shl(dimension.try_into().unwrap_or(u32::MAX))
            .ok_or_else(|| {
                unavailable(
                    GeometryStatus::WorkLimit,
                    "corner direction count exceeds addressable memory",
                )
            })?
    } else {
        1
    };
    check_work(
        count,
        options.maximum_candidates,
        "corner trimming orientations",
    )?;
    let kept: Vec<usize> = keep
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i))
        .collect();
    let center = samples
        .select(Axis(0), &kept)
        .mean_axis(Axis(0))
        .ok_or_else(|| RegionError::InvalidInput("preferred keep rows are empty".into()))?;
    let scale = sample_spans(samples, options.normalize_variables)?;
    let target_row = samples.row(target);
    let mut lower = target_row.to_owned();
    let mut upper = target_row.to_owned();
    for row in samples.rows() {
        for j in 0..dimension {
            lower[j] = lower[j].min(row[j]);
            upper[j] = upper[j].max(row[j]);
        }
    }
    // The scaled difference `(row - target) / scale` does not depend on the orientation, so it is formed once.
    // An orientation only flips signs, and `(-x) / s` equals `-(x / s)` exactly in floating point, so each
    // signed distance below has the bits of `(row - target) * sign / scale`. Every orientation checks the same
    // magnitudes, so one finite check before the orientation loop raises the same error as the first orientation.
    let scaled = Array2::from_shape_fn(samples.dim(), |(i, j)| {
        (samples[[i, j]] - target_row[j]) / scale[j]
    });
    if scaled.iter().any(|v| !v.is_finite()) {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "corner trimming distance overflowed",
        ));
    }
    let mut proposals = Vec::new();
    let mut distance = vec![0.0; dimension];
    for candidate in 0..count {
        let direction = Array1::from_shape_fn(dimension, |j| {
            if options.corners_to_test == CornerSearch::All {
                // The first coordinate is the most significant bit, so the last coordinate changes fastest
                // (see `CornerSearch::All`). `j < dimension`, and the count check above bounds `dimension`,
                // so the shift cannot underflow or overflow.
                (candidate >> (dimension - 1 - j)) & 1 != 0
            } else {
                target_row[j] >= center[j]
            }
        });
        let sign = direction.mapv(|v| if v { -1.0 } else { 1.0 });
        let mut allowed = Array1::from_shape_fn(dimension, |j| {
            if sign[j] > 0.0 {
                upper[j] - target_row[j]
            } else {
                target_row[j] - lower[j]
            }
        });
        for (i, row) in scaled.rows().into_iter().enumerate() {
            for j in 0..dimension {
                distance[j] = if direction[j] { -row[j] } else { row[j] };
            }
            let mut limiting = 0;
            for j in 1..dimension {
                if distance[j] > distance[limiting] {
                    limiting = j;
                }
            }
            if distance[limiting] >= 0.0 && (!options.consider_only_keep_in_slack || keep[i]) {
                allowed[limiting] = allowed[limiting].min(distance[limiting] * scale[limiting]);
            }
        }
        let anchor = &target_row + &(&allowed * &sign * (1.0 - options.trimming_slack));
        if anchor.iter().any(|v| !v.is_finite()) {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "corner trimming anchor overflowed",
            ));
        }
        let cut = CornerCut::new(anchor, direction)?;
        proposals.push(cut);
    }
    Ok(proposals)
}

/// Rule that gave a trial membership without a trial region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialMembershipRule {
    /// The box rule. It gives the membership of the full trial without a fit. It is not a shortcut.
    BoxBounds,
    /// The guarded hull shortcut of `fast_trial_membership`. A separation proof gives the labels without a trial fit.
    /// Failures of the skipped trial fits are not recorded.
    HullGuard,
    /// The single-fit hull shortcut of `fast_trial_membership`. One fit of the sorted unique inside rows
    /// replaces the two fits of the full update. The skipped preliminary fit's rank test still runs, so a
    /// rank-deficient trial gets no membership. Another failure of the skipped fit is not recorded.
    HullSingleFit,
}

/// Membership of one trial that a region gives without its trial region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrialMembership {
    /// Membership of each trial row in the trial region.
    pub is_inside: Array1<bool>,
    /// Rule that gave the membership.
    pub rule: TrialMembershipRule,
}

impl Region {
    /// Return box or hull trial membership without the trial region, or `None` when no rule applies.
    ///
    /// `samples` holds finite rows, and `retained` holds one label per row. A result has one label per row,
    /// and it names its rule. `None` requires the ordinary full trial. It does not mean empty geometry.
    /// A box gives the exact membership of its full trial. A hull gives a membership only with
    /// `fast_trial_membership`, and then from a shortcut that does not record failures of skipped fits.
    /// A hull never gives a membership for a rank-deficient trial (see `trimming_trial_is_rank_deficient`).
    /// Other variants return `None` without validation or provider queries.
    /// A selected proposal still needs its ordinary full update, which retains evidence.
    pub fn trimming_trial_membership(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Option<TrialMembership>> {
        match self {
            Self::BoundingBox(region) => {
                Ok(region
                    .trial_membership(samples, retained)?
                    .map(|is_inside| TrialMembership {
                        is_inside,
                        rule: TrialMembershipRule::BoxBounds,
                    }))
            }
            Self::ConvexHull(region) => region.trial_membership(samples, retained, policy),
            _ => Ok(None),
        }
    }

    /// Return whether a hull trial update is rank-deficient: its inside rows cannot span a full-dimensional hull.
    ///
    /// `samples` and `retained` are the rows and labels of the trial update, as passed to
    /// `apply_trimmings_trial` or `trimming_trial_membership`. True means that the inside rows of one fit of the
    /// update number at most `dimension`, or fail the rank test of a hull fit. The fits are the preliminary fit
    /// of the new inside rows and the fit of the merged inside rows (see `ConvexHullRegion::refit`).
    /// False means that both fits pass that test. Other variants return false without validation.
    /// Invalid rows or labels, and an unavailable preliminary fit, return errors.
    /// The query fits nothing when the new inside rows fail the test. Otherwise it repeats the preliminary fit.
    ///
    /// Rank-deficient inside rows describe a point, a segment, or another set of zero measure.
    /// The trial geometry is then well defined, but a hull region needs a positive volume, so the fit returns
    /// `Degenerate`. Such a trial can never be the best proposal. Component trimming and leanness call this query
    /// after a degenerate trial failure. They reject a rank-deficient trial and count it, instead of recording
    /// unavailable geometry. Real arithmetic failures on full-rank rows keep the unavailable signal.
    pub fn trimming_trial_is_rank_deficient(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<bool> {
        match self {
            Self::ConvexHull(region) => region.refit_is_rank_deficient(samples, retained, policy),
            _ => Ok(false),
        }
    }

    /// Return whether proposal masks equal the removal that an applied cut performs on current members.
    ///
    /// This is true for planar regions, and for corner regions with zero `detach_tolerance`.
    /// A trial adds one cut to the current cuts. Current members already pass the earlier cuts and the envelope.
    /// An update keeps the envelope, and redundancy removal deletes only cuts that other cuts imply.
    /// A current member therefore leaves the trial exactly when its mask entry is true.
    /// Planar masks must use the tolerance of the region, as `propose_trimming` does.
    /// A positive `detach_tolerance` moves earlier anchors, which can change the membership of other rows.
    pub fn has_exact_proposal_masks(&self) -> bool {
        match self {
            Self::Planar(_) => true,
            Self::CornerRemoval(region) => region.options().detach_tolerance == 0.0,
            _ => false,
        }
    }

    /// Return the trial membership of one proposal from its mask, without a trial region.
    ///
    /// `is_inside` holds the current membership of each row, and `removal` holds the proposal mask of the same rows.
    /// The result is `is_inside & !removal`. `None` means that this region has no exact masks: use a trial or a full update.
    /// The proof is in `has_exact_proposal_masks`. The caller should still compare the applied membership of the selected cuts.
    pub fn proposal_membership(
        &self,
        is_inside: ArrayView1<'_, bool>,
        removal: ArrayView1<'_, bool>,
    ) -> RegionResult<Option<Array1<bool>>> {
        if is_inside.len() != removal.len() {
            return Err(RegionError::InvalidInput(
                "proposal masks must match the membership rows".into(),
            ));
        }
        if !self.has_exact_proposal_masks() {
            return Ok(None);
        }
        Ok(Some(Array1::from_iter(
            is_inside
                .iter()
                .zip(removal)
                .map(|(inside, removed)| *inside && !*removed),
        )))
    }

    /// Attach finite geometry-labeled evidence without changing the concrete candidate set.
    /// Hulls append their boundary vertices. Boxes retain nearest projected face supports.
    /// This refresh replaces box evidence without merging labels or refitting geometry.
    pub fn with_evidence(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        Ok(match self {
            Self::BoundingBox(region) => Self::BoundingBox(region.clone().with_evidence(samples)?),
            Self::ConvexHull(region) => Self::ConvexHull(region.clone().with_evidence(samples)?),
            Self::Planar(region) => Self::Planar(region.clone().with_evidence(samples)?),
            Self::CornerRemoval(region) => {
                Self::CornerRemoval(region.clone().with_evidence(samples)?)
            }
            Self::Dynamic(region) => Self::Dynamic(region.with_evidence(samples)?),
        })
    }

    /// Apply multiple defining cuts with one concrete refit or cut insertion sequence.
    /// Boxes and hulls refit once from retained labels. Cut regions store every supplied matching cut.
    /// An empty cut list is an evidence refresh that keeps earlier evidence.
    /// Planar and corner regions then keep earlier extrema and anchors. Boxes and hulls merge the labels and refit.
    /// The caller must verify actual membership; combined sample-backed cuts can differ from their mask union.
    pub fn apply_trimmings(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cuts: &[RegionCut],
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        self.apply_trimmings_trial(samples, retained, cuts, false, policy)
    }

    /// Apply all selected descriptions on detached geometry, with explicit trial-ranking mode.
    /// A dynamic result must certify containment in its source geometry. Sample agreement is insufficient.
    /// Box labels merge with prior evidence, also for an empty cut list. Plane descriptions do not define the box.
    /// A box trial omits evidence; a full selected apply retains the merged evidence, or only its defining rows
    /// with `BoxRegionOptions::keep_defining_rows_only`.
    pub fn apply_trimmings_trial(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cuts: &[RegionCut],
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        if let Self::Dynamic(region) = self {
            let payloads = cuts
                .iter()
                .map(|cut| match cut {
                    RegionCut::Dynamic(payload) => Ok(payload.clone()),
                    _ => Err(RegionError::InvalidInput(
                        "dynamic geometry requires provider-owned cut descriptions".into(),
                    )),
                })
                .collect::<RegionResult<Vec<_>>>()?;
            let updated = region.apply_trimmings(samples, retained, &payloads, trial, policy)?;
            if !updated.geometry_is_subset(self, policy)? {
                return Err(RegionError::InvalidInput(
                    "dynamic trimming expanded its source geometry".into(),
                ));
            }
            return Ok(Self::Dynamic(updated));
        }
        validate_points(samples, self.bounds().dimension())?;
        check_retained_labels(retained, samples.nrows())?;
        if let Self::ConvexHull(hull) = self
            && !hull.is_fitted()
        {
            return Ok(Self::ConvexHull(hull.refit(samples, retained, policy)?));
        }
        check_cut_dimensions(cuts, self.bounds().dimension())?;
        match self {
            Self::BoundingBox(region) => {
                if cuts.iter().any(|cut| !matches!(cut, RegionCut::Planar(_))) {
                    return Err(RegionError::InvalidInput(
                        "box trimming requires planar cuts".into(),
                    ));
                }
                Ok(Self::BoundingBox(region.trimmed(samples, retained, trial)?))
            }
            Self::ConvexHull(region) => {
                check_hull_cuts(cuts)?;
                Ok(Self::ConvexHull(region.refit(samples, retained, policy)?))
            }
            Self::Planar(region) => {
                let values = cuts
                    .iter()
                    .map(|cut| match cut {
                        RegionCut::Planar(value) => Ok(value.clone()),
                        _ => Err(RegionError::InvalidInput(
                            "planar region requires planar cuts".into(),
                        )),
                    })
                    .collect::<RegionResult<Vec<_>>>()?;
                Ok(Self::Planar(region.updated(samples, &values, trial)?))
            }
            Self::CornerRemoval(region) => {
                let values = cuts
                    .iter()
                    .map(|cut| match cut {
                        RegionCut::Corner(value) => Ok(value.clone()),
                        _ => Err(RegionError::InvalidInput(
                            "corner region requires corner cuts".into(),
                        )),
                    })
                    .collect::<RegionResult<Vec<_>>>()?;
                Ok(Self::CornerRemoval(
                    region.updated(samples, &values, trial)?,
                ))
            }
            Self::Dynamic(_) => Err(unavailable(
                GeometryStatus::CapabilityUnavailable,
                "dynamic trimming dispatch failed",
            )),
        }
    }
    /// Construct complete sample-based removal proposals using the region's concrete geometry type.
    /// Boxes and hulls use planar masks and refit after selection. Corner regions use strict corner masks.
    pub fn propose_trimming(
        &self,
        samples: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
        planar: &PlanarTrimmingOptions,
        corner: &CornerTrimmingOptions,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<TrimmingProposal>> {
        validate_points(samples, self.bounds().dimension())?;
        match self {
            Self::Dynamic(region) => region.propose_trimming(samples, target, keep, policy),
            Self::CornerRemoval(_) => corner_removal_candidates(samples, target, keep, corner),
            Self::Planar(region) => planar_trimming_candidates_with_tolerance(
                samples,
                target,
                keep,
                planar,
                region.options().tolerance,
            ),
            _ => planar_trimming_candidates(samples, target, keep, planar),
        }
    }

    /// Apply one selected proposal and attach refreshed finite evidence.
    ///
    /// `retained` labels select rows for a box/hull refit. At least one inside row is required.
    /// Planar and corner variants store the actual cut and recompute labels from geometry.
    /// A box/hull refit can retain rows removed by the proposal mask. Callers must inspect actual membership.
    pub fn apply_trimming(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cut: &RegionCut,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        self.apply_trimming_trial(samples, retained, cut, false, policy)
    }

    /// Apply one provider or native cut with explicit trial mode. Validate actual retained geometry after application.
    /// Boxes merge labeled evidence. Their trials keep the exact fitted box without its evidence record.
    /// Apply the selected box cut again with `trial=false` before retaining its full diagnostic evidence.
    pub fn apply_trimming_trial(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cut: &RegionCut,
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        if matches!(
            self,
            Self::Dynamic(_) | Self::Planar(_) | Self::CornerRemoval(_)
        ) {
            return self.apply_trimmings_trial(
                samples,
                retained,
                std::slice::from_ref(cut),
                trial,
                policy,
            );
        }
        validate_points(samples, self.bounds().dimension())?;
        check_retained_labels(retained, samples.nrows())?;
        check_cut_dimension(cut, self.bounds().dimension())?;
        match (self, cut) {
            (Self::BoundingBox(region), RegionCut::Planar(_)) => {
                Ok(Self::BoundingBox(region.trimmed(samples, retained, trial)?))
            }
            (Self::ConvexHull(region), RegionCut::Planar(_)) => {
                Ok(Self::ConvexHull(region.refit(samples, retained, policy)?))
            }
            (Self::Planar(region), RegionCut::Planar(cut)) => Ok(Self::Planar(
                region
                    .clone()
                    .with_cut(cut.clone())?
                    .with_evidence(samples)?,
            )),
            (Self::CornerRemoval(region), RegionCut::Corner(cut)) => Ok(Self::CornerRemoval(
                region
                    .clone()
                    .with_cut(cut.clone())?
                    .with_evidence(samples)?,
            )),
            _ => Err(RegionError::InvalidInput(
                "cut type does not match region geometry".into(),
            )),
        }
    }
}

/// Label-independent work of the trimming trials of one region on one sample matrix.
///
/// Component trimming and leanness try many proposals of one target. Every trial updates the same region with the
/// same rows, and only the retained labels change. For a convex hull, this value prepares the parts of the hull
/// update and of its `fast_trial_membership` shortcuts that do not depend on the labels, once at their first use,
/// and shares them between the trials: the prior rows, one sort of the merged rows, the domain test, the fit
/// coordinates of the guard, and the search of the prior inside rows. Other variants hold no prepared data.
///
/// Each method returns what the matching method of `Region` returns for the stored rows, bit for bit, also its
/// errors. A hull whose rows fail `validate_points`, or whose prepared part fails, runs the method of `Region`.
/// The value borrows the region and the rows, so it cannot outlive them or serve another region.
/// It belongs to one search step: build it again after the region changes.
pub struct PreparedTrimmingTrials<'a> {
    region: &'a Region,
    samples: ArrayView2<'a, f64>,
    /// Prepared hull trials. None for other variants, and for rows that fail `validate_points`.
    hull: Option<PreparedHullTrials<'a>>,
}

impl Region {
    /// Prepare the trimming trials of this region on finite `samples` (see `PreparedTrimmingTrials`).
    ///
    /// The preparation is lazy. It validates the rows of a hull now, and it prepares nothing else until a trial needs it.
    pub fn prepare_trimming_trials<'a>(
        &'a self,
        samples: ArrayView2<'a, f64>,
    ) -> PreparedTrimmingTrials<'a> {
        let hull = match self {
            Self::ConvexHull(region) => region.prepare_trials(samples).ok(),
            _ => None,
        };
        PreparedTrimmingTrials {
            region: self,
            samples,
            hull,
        }
    }
}

impl<'a> PreparedTrimmingTrials<'a> {
    /// Return the region of these trials.
    pub fn region(&self) -> &'a Region {
        self.region
    }

    /// Return the sample rows of these trials.
    pub fn samples(&self) -> ArrayView2<'a, f64> {
        self.samples
    }

    /// Return `Region::trimming_trial_membership` of the stored rows with the labels `retained`.
    pub fn trimming_trial_membership(
        &self,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Option<TrialMembership>> {
        match &self.hull {
            Some(hull) => hull.trial_membership(retained, policy),
            None => self
                .region
                .trimming_trial_membership(self.samples, retained, policy),
        }
    }

    /// Return `Region::apply_trimmings_trial` of the stored rows with the labels `retained` and the `cuts`.
    ///
    /// A hull runs the checks of that method in its order, and then the prepared refit. A hull update ignores `trial`.
    pub fn apply_trimmings_trial(
        &self,
        retained: ArrayView1<'_, bool>,
        cuts: &[RegionCut],
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Region> {
        let Some(hull) = self.shared_hull_trials() else {
            return self
                .region
                .apply_trimmings_trial(self.samples, retained, cuts, trial, policy);
        };
        Ok(Region::ConvexHull(
            hull.apply_trimmings_trial(retained, cuts, policy)?,
        ))
    }

    /// Return `Region::apply_trimming` of the stored rows with the labels `retained` and one `cut`.
    ///
    /// A hull runs the checks of `Region::apply_trimming_trial` in its order, and then the prepared refit.
    pub fn apply_trimming(
        &self,
        retained: ArrayView1<'_, bool>,
        cut: &RegionCut,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Region> {
        let Some(hull) = self.shared_hull_trials() else {
            return self
                .region
                .apply_trimming(self.samples, retained, cut, policy);
        };
        Ok(Region::ConvexHull(
            hull.apply_trimming(retained, cut, policy)?,
        ))
    }

    /// Return the hull trials of this step as a value that threads may share.
    ///
    /// Output: `None` for a region that is not a hull, and for a hull whose rows failed `validate_points`.
    /// A `Region` can cross threads, but threads cannot share one, because planar and corner regions
    /// keep single-thread caches. A hull holds only arrays and options, and its prepared parts are set
    /// once behind a `OnceLock`, so the returned value can serve several worker threads that try the
    /// proposals of one target at once.
    pub fn shared_hull_trials(&self) -> Option<SharedHullTrials<'_, 'a>> {
        self.hull.as_ref().map(|hull| SharedHullTrials { hull })
    }
}

/// The hull trials of one search step in a form that threads may share (see `shared_hull_trials`).
///
/// Each method returns the hull of the matching method of `PreparedTrimmingTrials`, bit for bit, also its
/// errors: the checks run in the same order, and then the same prepared refit runs.
#[derive(Clone, Copy)]
pub struct SharedHullTrials<'b, 'a> {
    hull: &'b PreparedHullTrials<'a>,
}

impl SharedHullTrials<'_, '_> {
    /// Return the updated hull of `PreparedTrimmingTrials::apply_trimmings_trial` for the labels `retained` and the `cuts`.
    ///
    /// Inputs: one label per prepared row, and planar cuts of the hull dimension; a pending hull checks no cut.
    /// Output: the refit hull, or the first failed check or the refit error.
    pub fn apply_trimmings_trial(
        &self,
        retained: ArrayView1<'_, bool>,
        cuts: &[RegionCut],
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<ConvexHullRegion> {
        // The rows passed `validate_points` at preparation.
        check_retained_labels(retained, self.hull.rows())?;
        // A pending hull refits without a cut check, as in `Region::apply_trimmings_trial`.
        if self.hull.region().is_fitted() {
            check_cut_dimensions(cuts, self.hull.region().bounds().dimension())?;
            check_hull_cuts(cuts)?;
        }
        self.hull.refit(retained, policy)
    }

    /// Return the updated hull of `PreparedTrimmingTrials::apply_trimming` for the labels `retained` and one `cut`.
    ///
    /// Inputs: one label per prepared row, and one planar cut of the hull dimension.
    /// Output: the refit hull, or the first failed check or the refit error.
    pub fn apply_trimming(
        &self,
        retained: ArrayView1<'_, bool>,
        cut: &RegionCut,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<ConvexHullRegion> {
        // The rows passed `validate_points` at preparation.
        check_retained_labels(retained, self.hull.rows())?;
        check_cut_dimension(cut, self.hull.region().bounds().dimension())?;
        if !matches!(cut, RegionCut::Planar(_)) {
            return Err(RegionError::InvalidInput(
                "cut type does not match region geometry".into(),
            ));
        }
        self.hull.refit(retained, policy)
    }
}

/// Require one retained label per sample row. Return no transformed data.
fn check_retained_labels(retained: ArrayView1<'_, bool>, rows: usize) -> RegionResult<()> {
    if retained.len() != rows {
        return Err(RegionError::InvalidInput(
            "retained labels must match sample rows".into(),
        ));
    }
    Ok(())
}

/// Require native cuts of the region dimension in a multi-cut update. A provider cut never matches.
fn check_cut_dimensions(cuts: &[RegionCut], dimension: usize) -> RegionResult<()> {
    if cuts.iter().any(|cut| match cut {
        RegionCut::Planar(value) => value.anchor().len() != dimension,
        RegionCut::Corner(value) => value.anchor().len() != dimension,
        RegionCut::Dynamic(_) => true,
    }) {
        return Err(RegionError::InvalidInput(
            "all trimming cut dimensions must match the region".into(),
        ));
    }
    Ok(())
}

/// Require a native cut of the region dimension in a one-cut update. A provider cut has no native dimension.
fn check_cut_dimension(cut: &RegionCut, dimension: usize) -> RegionResult<()> {
    let cut_dimension = match cut {
        RegionCut::Planar(value) => value.anchor().len(),
        RegionCut::Corner(value) => value.anchor().len(),
        RegionCut::Dynamic(_) => 0,
    };
    if cut_dimension != dimension {
        return Err(RegionError::InvalidInput(
            "cut dimension differs from the region".into(),
        ));
    }
    Ok(())
}

/// Require planar cuts for a fitted hull update. The hull refits its retained labels, so a planar cut only selects rows.
fn check_hull_cuts(cuts: &[RegionCut]) -> RegionResult<()> {
    if cuts.iter().any(|cut| !matches!(cut, RegionCut::Planar(_))) {
        return Err(RegionError::InvalidInput(
            "box/hull trimming requires planar cuts".into(),
        ));
    }
    Ok(())
}

/// Validate finite nonempty proposal evidence, aligned keep labels, a target index, and slack in `[0,1]`.
fn validate_proposal_inputs(
    samples: ArrayView2<'_, f64>,
    target: usize,
    keep: ArrayView1<'_, bool>,
    slack: f64,
) -> RegionResult<()> {
    validate_points(samples, samples.ncols())?;
    if samples.nrows() == 0
        || target >= samples.nrows()
        || keep.len() != samples.nrows()
        || !slack.is_finite()
        || !(0.0..=1.0).contains(&slack)
    {
        return Err(RegionError::InvalidInput(
            "trimming needs a valid target, aligned keep labels, and slack in [0,1]".into(),
        ));
    }
    Ok(())
}

/// Return per-coordinate sample spans, or ones when normalization is disabled. Replace zero spans by one.
fn sample_spans(samples: ArrayView2<'_, f64>, normalize: bool) -> RegionResult<Array1<f64>> {
    let mut scale = Array1::ones(samples.ncols());
    if normalize {
        for j in 0..samples.ncols() {
            let low = samples
                .column(j)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let high = samples
                .column(j)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let span = high - low;
            if !span.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "trimming coordinate span overflowed",
                ));
            }
            scale[j] = if span == 0.0 { 1.0 } else { span };
        }
    }
    Ok(scale)
}
