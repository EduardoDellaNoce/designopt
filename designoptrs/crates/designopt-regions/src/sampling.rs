//! Uniform proposal, rejection, exact-chord hit-and-run, and Monte Carlo measure calculations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{check_work, checked_volume, unavailable};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, Region, RegionError, RegionResult,
};
use designopt_core::{DesignBox, need_sized_batch, sample_box};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::time::Instant;

/// Limits and optional diagnostics of [`sample_rejection`].
#[derive(Debug, Clone, Serialize)]
pub struct RegionSamplingOptions {
    /// Maximum region membership rows per request, including rejected proposals. Default: `None` (no cap).
    pub maximum_evaluations: Option<usize>,
    /// Maximum proposal batches per request, and per component in a component request. Default: `Some(1000)`.
    /// `None` disables this cap.
    /// Fresh padding and shape fillers are not rejection batches, so this cap does not apply to them.
    pub maximum_batches: Option<usize>,
    /// Positive maximum proposal rows per batch (refill). Default: `None` (one batch holds the requested row count).
    pub maximum_refill_batch_size: Option<usize>,
    /// Size each rejection batch after the first by the rows still missing. Default: `false`.
    ///
    /// With `false`, every batch holds `min(count, maximum_refill_batch_size, remaining proposals)` rows.
    /// With `true`, a batch after the first that follows at least one accepted row holds
    /// `ceil(missing * proposals / accepted)` rows in exact integer arithmetic, at least one and at most the default
    /// batch size (`designopt_core::need_sized_batch`, the rule of `BoxRegionSamplingOptions::adaptive_batch_size`).
    /// `missing` is the count of rows still needed, and `proposals / accepted` is the inverse
    /// of the observed acceptance fraction. The rule has no safety factor.
    ///
    /// Rows after the last needed accepted row are discarded, so a full late batch at a high acceptance
    /// fraction labels many rows for nothing. At fraction 0.9 and 1000 rows, the second full batch labels
    /// 1000 rows to find about 100. A batch sized by the need labels about 112 rows instead. Its expected
    /// acceptance equals the need, so it falls short in about half of the cases, and one more batch follows.
    /// Every batch draws its rows one after another from the same generator and the same proposal box, so the
    /// batches only cut one proposal stream at other places. Both modes keep the first accepted rows of that
    /// stream, so the returned samples and padding rows are the same.
    /// Tradeoff: the generator advances less, so later draws of the caller from the same generator differ, and a
    /// seeded run that continues with that generator changes. `attempted_count`, `batches`, and the history also
    /// differ. A short batch needs one more batch, so the batch count can grow, and `maximum_batches` can stop
    /// a request that the default would complete.
    pub adaptive_batch_size: bool,
    /// Maximum rejected rows retained as padding. Default: `0` (no padding is stored).
    pub maximum_padding: usize,
    /// Retain the cumulative acceptance and work history. Default: `false`.
    pub retain_history: bool,
}

impl Default for RegionSamplingOptions {
    /// Return the defaults that each field states.
    /// An empty region therefore ends with an error after at most `1000 * count` proposals.
    fn default() -> Self {
        Self {
            maximum_evaluations: None,
            maximum_batches: Some(1000),
            maximum_refill_batch_size: None,
            adaptive_batch_size: false,
            maximum_padding: 0,
            retain_history: false,
        }
    }
}

/// Completion or work limit of a sampler result. A partial sample is never marked complete.
/// [`sample_rejection`] returns [`RegionError::SamplingLimit`](crate::RegionError::SamplingLimit) instead of a partial result.
/// Hit-and-run and custom providers report their limits with these values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionSamplingTermination {
    /// The requested count was returned.
    Complete,
    /// No further membership rows fit a proposal cap: the total cap, or the per-component cap of the
    /// independent component sampler of `designopt-sso`.
    ProposalLimit,
    /// No further proposal batches fit the batch cap.
    BatchLimit,
    /// A bounded seed search found no inside point.
    NoSeed,
    /// A chain transition exhausted its direction attempts.
    DirectionLimit,
}

/// Cumulative sampler counts after one batch or completed chain transition.
#[derive(Debug, Clone, Serialize)]
pub struct RegionSamplingRecord {
    /// Number of accepted output rows retained so far.
    pub accepted: usize,
    /// Number of membership rows evaluated so far.
    pub proposals: usize,
    /// Number of completed proposal batches or chain transitions.
    pub batches: usize,
}

/// Rows inside the region, optional rejected padding, and truthful sampler work signals.
#[derive(Debug, Clone, Serialize)]
pub struct RegionSamplingResult {
    /// Accepted rows. A limited request can return fewer than requested.
    /// The rows are finite, except the uncovered columns of a partial component layout, which the independent
    /// component sampler of `designopt-sso` (`sample_individual_feasible_with`) leaves NaN.
    pub samples: Array2<f64>,
    /// Rejected rows retained up to the configured padding cap. Finite, with the same NaN exception as `samples`.
    pub padding_samples: Array2<f64>,
    /// Requested output row count.
    pub requested: usize,
    /// Membership rows evaluated, including rejected proposals and seed rows.
    pub attempted_count: usize,
    /// Completed proposal batches or chain transitions.
    pub batches: usize,
    /// Direction draws of hit-and-run. Rejection and direct uniform draws use zero.
    pub direction_draws: usize,
    /// Completion or the work limit that stopped the sampler.
    pub termination: RegionSamplingTermination,
    /// Optional cumulative counts. None means diagnostics were not requested.
    pub history: Option<Vec<RegionSamplingRecord>>,
    /// Measured sampler duration in seconds.
    pub elapsed_seconds: f64,
}

/// Draw `count` independent uniform rows from finite inclusive box bounds.
/// Fixed coordinates retain their exact value. This performs no region membership work.
pub fn sample_uniform(
    bounds: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
) -> RegionResult<RegionSamplingResult> {
    let start = Instant::now();
    Ok(RegionSamplingResult {
        samples: sample_box(bounds, count, rng)?,
        padding_samples: Array2::zeros((0, bounds.dimension())),
        requested: count,
        attempted_count: 0,
        batches: usize::from(count > 0),
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: None,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Sample a region with its declared direct provider, otherwise with [`sample_rejection`].
///
/// The rows follow the distribution of the chosen sampler. This does not certify uniformity over the
/// whole region: rejection sees only the part inside the proposal box.
///
/// # Errors
///
/// The errors of the chosen sampler. `CapabilityUnavailable` for a custom region without either sampling capability.
pub fn sample_region(
    region: &Region,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> RegionResult<RegionSamplingResult> {
    if let Region::Dynamic(dynamic) = region
        && dynamic.capabilities().sampling
    {
        return dynamic.sample(count, rng, options);
    }
    sample_rejection(region, count, rng, options)
}

/// Draw independent uniform rows inside the region by rejecting uniform proposal-box rows outside it.
///
/// The output is independent and uniform over the region when the proposal box
/// ([`CandidateRegion::sampling_box`]) contains the region. The result holds exactly `count` rows. Each
/// batch holds `min(count, maximum_refill_batch_size, remaining proposals)` rows; with `adaptive_batch_size`,
/// a later batch is sized by the rows still missing instead. Rows after the last needed accepted row are
/// unused, so they do not become padding. Padding records rejected rows only. It does not show that a
/// requirement is met or violated. The default of 1000 batches ends a request for an empty or zero-measure
/// region; if every limit is disabled, such a request does not end.
///
/// # Errors
///
/// `CapabilityUnavailable` for a custom region that does not declare rejection sampling. `InvalidInput`
/// for a zero `maximum_refill_batch_size`. An exhausted limit returns
/// [`RegionError::SamplingLimit`](crate::RegionError::SamplingLimit) and no partial sample, because a partial
/// sample would not have the requested size. That error does not prove that the region is empty. It holds the
/// limit and the work counts, so a caller can charge that work. Membership errors of the region propagate.
pub fn sample_rejection<R: CandidateRegion + ?Sized>(
    region: &R,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> RegionResult<RegionSamplingResult> {
    if region
        .as_dynamic()
        .is_some_and(|dynamic| !dynamic.capabilities().rejection_sampling)
    {
        return Err(unavailable(
            GeometryStatus::CapabilityUnavailable,
            "dynamic region does not declare proposal-restricted rejection sampling",
        ));
    }
    if options.maximum_refill_batch_size == Some(0) {
        return Err(RegionError::InvalidInput(
            "sampling maximum_refill_batch_size must be positive".into(),
        ));
    }
    let start = Instant::now();
    let dimension = region.bounds().dimension();
    count.checked_mul(dimension).ok_or_else(|| {
        RegionError::InvalidInput("sample matrix exceeds addressable memory".into())
    })?;
    let mut samples = Vec::new();
    let mut padding = Vec::new();
    let mut accepted = 0;
    let mut proposals = 0usize;
    let mut batches = 0usize;
    let mut history = options.retain_history.then(Vec::new);
    while accepted < count {
        let limit = if options.maximum_batches.is_some_and(|cap| batches >= cap) {
            Some(RegionSamplingTermination::BatchLimit)
        } else if options
            .maximum_evaluations
            .is_some_and(|cap| proposals >= cap)
        {
            Some(RegionSamplingTermination::ProposalLimit)
        } else {
            None
        };
        if let Some(limit) = limit {
            return Err(RegionError::SamplingLimit {
                limit,
                attempted_count: proposals,
                batches,
                accepted,
                requested: count,
            });
        }
        let remaining = options
            .maximum_evaluations
            .map_or(usize::MAX, |cap| cap - proposals);
        let full_batch = options
            .maximum_refill_batch_size
            .unwrap_or(count)
            .min(count);
        let batch_count = if options.adaptive_batch_size && accepted > 0 {
            need_sized_batch(count - accepted, proposals, accepted, full_batch)
        } else {
            full_batch
        }
        .min(remaining);
        let points = sample_box(region.sampling_box(), batch_count, rng)?;
        let labels = region.inside_labels(points.view())?;
        proposals = proposals
            .checked_add(batch_count)
            .ok_or_else(|| RegionError::InvalidInput("sampler work counter overflowed".into()))?;
        batches += 1;
        for (i, row) in points.rows().into_iter().enumerate() {
            if accepted == count {
                break;
            }
            if labels[i] {
                samples.extend(row.iter().copied());
                accepted += 1;
            } else if padding.len() / dimension < options.maximum_padding {
                padding.extend(row.iter().copied());
            }
        }
        if let Some(history) = &mut history {
            history.push(RegionSamplingRecord {
                accepted,
                proposals,
                batches,
            });
        }
    }
    Ok(RegionSamplingResult {
        samples: rows_from_values(samples, dimension)?,
        padding_samples: rows_from_values(padding, dimension)?,
        requested: count,
        attempted_count: proposals,
        batches,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Work and retention options for an exact-chord hit-and-run Markov chain.
#[derive(Debug, Clone, Serialize)]
pub struct HitAndRunOptions {
    /// Initial transitions discarded before collecting rows. Default: `100`.
    pub burn_in: usize,
    /// Positive transitions between retained rows. Default: `10`.
    pub thinning: usize,
    /// Positive direction-attempt cap per transition. Default: `100`.
    pub maximum_direction_attempts: usize,
    /// Seed-search proposal cap when no valid explicit or evidence seed exists. Default: `10_000`.
    pub maximum_seed_proposals: usize,
    /// Finite initial point. It must pass region membership. Default: `None` (an evidence seed or a seed search).
    pub initial_point: Option<Array1<f64>>,
    /// Maximum membership rows per request, including seed rows. Default: `None` (no cap).
    pub maximum_proposals: Option<usize>,
    /// Maximum completed chain transitions per request. Default: `None` (no cap).
    pub maximum_transitions: Option<usize>,
    /// Retain the cumulative acceptance and work history. Default: `false`.
    pub retain_history: bool,
}

impl Default for HitAndRunOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            burn_in: 100,
            thinning: 10,
            maximum_direction_attempts: 100,
            maximum_seed_proposals: 10_000,
            initial_point: None,
            maximum_proposals: None,
            maximum_transitions: None,
            retain_history: false,
        }
    }
}

/// Draw rows inside a native region with a hit-and-run Markov chain over bounded line chords.
///
/// Each transition draws a Gaussian direction, isotropic in unit-domain coordinates, and then a point
/// uniformly from all line intervals of the region along that direction (the exact chord). Corner cuts can
/// split a chord into disconnected intervals; every interval is kept. Chords use the nominal planes and an
/// explicit tolerance. The automatic rounding allowance of membership can accept a slightly longer chord, so
/// a chord can be shorter than the accepted set by a rounding amount. An explicit seed, an evidence row, or a
/// bounded seed search initializes the chain. Every returned row passes membership.
///
/// The output follows a Markov chain. Finite burn-in and thinning do not prove mixing or independence, so
/// the rows can stay correlated. A work limit returns partial output with its
/// [`RegionSamplingTermination`] value.
///
/// # Errors
///
/// `CapabilityUnavailable` for a custom region. `InvalidInput` for a zero `thinning` or
/// `maximum_direction_attempts`, or an explicit seed that is invalid or outside the region.
/// `ArithmeticUnavailable` for a chord length that overflows. Membership errors of the region propagate.
pub fn sample_hit_and_run(
    region: &Region,
    count: usize,
    rng: &mut impl Rng,
    options: &HitAndRunOptions,
) -> RegionResult<RegionSamplingResult> {
    if region.as_dynamic().is_some() {
        return Err(unavailable(
            GeometryStatus::CapabilityUnavailable,
            "dynamic hit-and-run requires a provider for complete line intervals; proposal bounds are insufficient",
        ));
    }
    if options.thinning == 0 || options.maximum_direction_attempts == 0 {
        return Err(RegionError::InvalidInput(
            "hit-and-run thinning and direction attempts must be positive".into(),
        ));
    }
    let start = Instant::now();
    let dimension = region.bounds().dimension();
    let mut result = RegionSamplingResult {
        samples: Array2::zeros((0, dimension)),
        padding_samples: Array2::zeros((0, dimension)),
        requested: count,
        attempted_count: 0,
        batches: 0,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: options.retain_history.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    if count == 0 {
        return Ok(result);
    }
    let mut seed = options.initial_point.clone();
    if let Some(point) = &seed {
        if point.len() != dimension || point.iter().any(|v| !v.is_finite()) {
            return Err(RegionError::InvalidInput(
                "hit-and-run seed dimension or values are invalid".into(),
            ));
        }
        if options.maximum_proposals == Some(0) {
            result.termination = RegionSamplingTermination::ProposalLimit;
            return Ok(result);
        }
        result.attempted_count += 1;
        // `inside_labels` gives the labels of `classify` without the scores and their arithmetic.
        if !region.inside_labels(point.view().insert_axis(Axis(0)))?[0] {
            return Err(RegionError::InvalidInput(
                "explicit hit-and-run seed lies outside the region".into(),
            ));
        }
    } else if let Some(definition) = region.definition() {
        for (i, row) in definition.samples().rows().into_iter().enumerate() {
            if !definition.is_inside()[i] {
                continue;
            }
            if options
                .maximum_proposals
                .is_some_and(|cap| result.attempted_count >= cap)
            {
                break;
            }
            result.attempted_count += 1;
            if region.inside_labels(row.insert_axis(Axis(0)))?[0] {
                seed = Some(row.to_owned());
                break;
            }
        }
    }
    if seed.is_none() {
        let available = options
            .maximum_proposals
            .map_or(options.maximum_seed_proposals, |cap| {
                cap.saturating_sub(result.attempted_count)
                    .min(options.maximum_seed_proposals)
            });
        let seed_options = RegionSamplingOptions {
            maximum_evaluations: Some(available),
            maximum_batches: None,
            maximum_refill_batch_size: None,
            adaptive_batch_size: false,
            maximum_padding: 0,
            retain_history: false,
        };
        match sample_rejection(region, 1, rng, &seed_options) {
            Ok(found) => {
                result.attempted_count += found.attempted_count;
                seed = Some(found.samples.row(0).to_owned());
            }
            // The only limit of this request is `available` proposals.
            Err(RegionError::SamplingLimit {
                attempted_count, ..
            }) => {
                result.attempted_count += attempted_count;
                result.termination = if options
                    .maximum_proposals
                    .is_some_and(|cap| result.attempted_count >= cap)
                {
                    RegionSamplingTermination::ProposalLimit
                } else {
                    RegionSamplingTermination::NoSeed
                };
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            Err(error) => return Err(error),
        }
    }
    let mut current =
        seed.ok_or_else(|| RegionError::InvalidInput("hit-and-run seed is unavailable".into()))?;
    let transitions = count
        .checked_mul(options.thinning)
        .and_then(|v| v.checked_add(options.burn_in))
        .ok_or_else(|| {
            RegionError::InvalidInput("hit-and-run transition count overflowed".into())
        })?;
    let widths = region.bounds().lengths();
    let envelope_widths = region.sampling_box().lengths();
    let mut samples = Vec::new();
    'chain: for step in 0..transitions {
        if options
            .maximum_transitions
            .is_some_and(|cap| result.batches >= cap)
        {
            result.termination = RegionSamplingTermination::BatchLimit;
            break;
        }
        let mut completed = false;
        for _ in 0..options.maximum_direction_attempts {
            if options
                .maximum_proposals
                .is_some_and(|cap| result.attempted_count >= cap)
            {
                result.termination = RegionSamplingTermination::ProposalLimit;
                break 'chain;
            }
            let mut direction = Array1::zeros(dimension);
            for j in 0..dimension {
                if envelope_widths[j] > 0.0 {
                    let u: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
                    let angle: f64 = rng.random::<f64>() * std::f64::consts::TAU;
                    direction[j] = (-2.0 * u.ln()).sqrt() * angle.cos();
                }
            }
            let norm = direction.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            result.direction_draws += 1;
            if norm == 0.0 {
                // A point envelope has no moving coordinates. Returning the known point is exact.
                if envelope_widths.iter().all(|v| *v == 0.0) {
                    completed = true;
                    break;
                }
                continue;
            }
            for j in 0..dimension {
                direction[j] = direction[j] / norm * widths[j];
            }
            let intervals = line_intervals(region, current.view(), direction.view())?;
            let total: f64 = intervals.iter().map(|(a, b)| b - a).sum();
            if !total.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "hit-and-run chord length overflowed",
                ));
            }
            if total <= 0.0 {
                continue;
            }
            let mut distance = rng.random::<f64>() * total;
            let mut selected = intervals[intervals.len() - 1];
            for &(low, high) in &intervals {
                if distance < high - low {
                    selected = (low, high);
                    break;
                }
                distance -= high - low;
            }
            let t = (selected.0 + distance).clamp(selected.0, selected.1);
            let proposal = &current + &(&direction * t);
            result.attempted_count += 1;
            if region.inside_labels(proposal.view().insert_axis(Axis(0)))?[0] {
                current = proposal;
                completed = true;
                break;
            }
        }
        if !completed {
            result.termination = RegionSamplingTermination::DirectionLimit;
            break;
        }
        result.batches += 1;
        if step >= options.burn_in && (step - options.burn_in + 1).is_multiple_of(options.thinning)
        {
            samples.extend(current.iter().copied());
        }
        if let Some(history) = &mut result.history {
            history.push(RegionSamplingRecord {
                accepted: samples.len() / dimension,
                proposals: result.attempted_count,
                batches: result.batches,
            });
        }
    }
    result.samples = rows_from_values(samples, dimension)?;
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Explicit sample count, deterministic seed, and work cap for Monte Carlo measure estimation.
#[derive(Debug, Clone, Serialize)]
pub struct MeasureOptions {
    /// Confidence strictly between zero and one for Wilson score intervals. Default: `0.95`.
    pub confidence_level: f64,
    /// Ignore a cached inside count. Default: `false`.
    pub refresh: bool,
    /// Positive uniform proposal count. Default: `None`, which uses
    /// [`CandidateRegion::default_measure_samples`].
    pub number_samples: Option<usize>,
    /// Seed of the local generator. Caller random state is not used. Default: `0`.
    pub seed: u64,
    /// Maximum new membership rows: Monte Carlo points classified against the region. They are not
    /// model evaluations. The cap is checked against the full requested count before any classification.
    /// Default: `None` (no cap).
    pub maximum_membership_rows: Option<usize>,
    /// Use an exact measure when the region supplies one. Default: `true`.
    pub prefer_exact: bool,
    /// Positive cap on the Monte Carlo rows drawn and classified in one batch. Default: `None` (one batch).
    /// It bounds the temporary memory of the sample and its labels, not the work: every batch size gives the
    /// same estimate, counts, and intervals, bit for bit, and the count-and-seed cache stays valid. The reason is
    /// that the native draw fills rows one after another from one generator stream, so consecutive batches give
    /// the rows of one large draw. This needs a membership in which the label of a row does not depend on the other
    /// rows of its batch, which holds for the native regions. A dynamic provider with its own measure receives the
    /// options unchanged and decides its batching. A dynamic region without one gets one classification call per
    /// batch. `Some(0)` is an input error.
    pub evaluation_batch_size: Option<usize>,
}

impl Default for MeasureOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            confidence_level: 0.95,
            refresh: false,
            number_samples: None,
            seed: 0,
            maximum_membership_rows: None,
            prefer_exact: true,
            evaluation_batch_size: None,
        }
    }
}

/// Exact or estimated measure with its actual sampling evidence.
///
/// Undefined geometry returns `None` for the value, the standard error, the intervals, and the inside count,
/// with zero work; it never reports a measured zero. An exact measure has a degenerate interval and no
/// membership work. A final underflow gives zero; a final overflow stays unavailable. A Monte Carlo estimate
/// keeps the actual inside count and the binomial standard error. Its interval is the Wilson score interval,
/// which stays nonzero at zero or full hits, where the standard error is zero. An immutable region caches
/// inside counts by sample count and seed, so a new confidence level reuses them; evidence or geometry
/// changes clear the cache.
#[derive(Debug, Clone, Serialize)]
pub struct MeasureEstimate {
    /// Requested coverage of the Wilson score intervals.
    pub confidence_level: f64,
    /// Fraction interval; None for undefined geometry. An exact measure has one value, its measure
    /// divided by the proposal measure, or 1 for a zero-volume proposal box.
    pub fraction_interval: Option<(f64, f64)>,
    /// Fraction interval multiplied by the proposal measure. None for undefined geometry.
    pub measure_interval: Option<(f64, f64)>,
    /// Whether a count-and-seed inside-count cache avoided new membership work.
    pub cache_hit: bool,
    /// Nonnegative physical measure. A Monte Carlo zero means no accepted proposal, not proven emptiness.
    pub value: Option<f64>,
    /// Number of proposal rows used by this estimate. Exact calculations use zero.
    pub sample_count: usize,
    /// Membership rows evaluated during this request.
    pub evaluations: usize,
    /// Local random seed, also returned for exact calculations for reproducibility.
    pub seed: u64,
    /// Binomial standard error in measure units. It is not a guaranteed error bound.
    pub standard_error: Option<f64>,
    /// True only when an exact geometry calculation supplied the measure.
    pub exact: bool,
    /// Actual inside proposal count. None for exact geometry.
    pub inside_count: Option<usize>,
    /// Requested `MeasureOptions::evaluation_batch_size`, or None for one batch. Every return path echoes the
    /// request, also an exact measure, undefined geometry, a cache hit, and a dynamic provider estimate, which
    /// draw no native row. The batch size changes no other field.
    pub evaluation_batch_size: Option<usize>,
}

/// Return an exact region measure when available, otherwise a bounded Monte Carlo estimate.
///
/// The estimate samples the proposal box uniformly and multiplies its volume by the inside fraction. It uses
/// a local seeded generator, so the caller's random state stays unchanged. The rows are drawn and classified
/// in consecutive batches of at most `evaluation_batch_size` rows. The batches continue one generator stream,
/// so the estimate does not depend on the batch size. A zero estimate with zero standard error at zero hits
/// does not certify an empty region. [`MeasureEstimate`] describes the fields.
///
/// # Errors
///
/// `InvalidInput` before any work for a zero sample count, a confidence level outside the open unit
/// interval, or `evaluation_batch_size == Some(0)`. `WorkLimit` when the full requested count exceeds
/// `maximum_membership_rows`; the count is never lowered silently. Unavailable geometry propagates.
pub fn estimate_measure<R: CandidateRegion + ?Sized>(
    region: &R,
    options: &MeasureOptions,
    policy: &GeometryWorkPolicy,
) -> RegionResult<MeasureEstimate> {
    let count = options
        .number_samples
        .unwrap_or_else(|| region.default_measure_samples());
    if count == 0
        || !options.confidence_level.is_finite()
        || !(0.0..1.0).contains(&options.confidence_level)
        || options.confidence_level == 0.0
    {
        return Err(RegionError::InvalidInput("measure count must be positive and confidence_level must lie strictly between zero and one".into()));
    }
    if options.evaluation_batch_size == Some(0) {
        return Err(RegionError::InvalidInput(
            "evaluation_batch_size must be positive".into(),
        ));
    }
    if !region.measure_is_defined() {
        return Ok(MeasureEstimate {
            value: None,
            sample_count: 0,
            evaluations: 0,
            seed: options.seed,
            standard_error: None,
            exact: false,
            inside_count: None,
            confidence_level: options.confidence_level,
            fraction_interval: None,
            measure_interval: None,
            cache_hit: false,
            evaluation_batch_size: options.evaluation_batch_size,
        });
    }
    if let Some(dynamic) = region.as_dynamic()
        && dynamic.capabilities().measure
        && (!options.prefer_exact || !dynamic.capabilities().exact_measure)
    {
        let mut resolved = options.clone();
        resolved.number_samples = Some(count);
        return dynamic.measure(&resolved, policy);
    }
    if options.prefer_exact
        && let Some(value) = region.exact_measure(policy)?
    {
        // A zero-volume proposal box has no fraction to resolve, and its measure is zero.
        let box_measure = region.sampling_box().measure()?;
        let fraction = if box_measure > 0.0 {
            (value / box_measure).min(1.0)
        } else {
            1.0
        };
        return Ok(MeasureEstimate {
            value: Some(value),
            sample_count: 0,
            evaluations: 0,
            seed: options.seed,
            standard_error: Some(0.0),
            exact: true,
            inside_count: None,
            confidence_level: options.confidence_level,
            fraction_interval: Some((fraction, fraction)),
            measure_interval: Some((value, value)),
            cache_hit: false,
            evaluation_batch_size: options.evaluation_batch_size,
        });
    }
    if let Some(dynamic) = region.as_dynamic()
        && dynamic.capabilities().measure
    {
        let mut resolved = options.clone();
        resolved.number_samples = Some(count);
        return dynamic.measure(&resolved, policy);
    }
    let support = region.membership_box().ok_or_else(|| {
        unavailable(
            GeometryStatus::CapabilityUnavailable,
            "total measure needs certified finite membership support",
        )
    })?;
    let proposal = region.sampling_box();
    // Native tightened proposals contain the complete accepted set; custom proposals need a support certificate.
    let support = if region.is_dynamic() {
        support
    } else {
        proposal
    };
    let volume = checked_volume(support)?;
    let cached = if options.refresh {
        None
    } else {
        region
            .measure_count_cache()
            .and_then(|cache| cache.get(count, options.seed))
    };
    let accepted = if let Some(inside) = cached {
        inside
    } else {
        check_work(
            count,
            options.maximum_membership_rows,
            "measure membership evaluations",
        )?;
        let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
        // Each batch continues the same row-by-row stream, so the rows equal those of one large draw.
        let batch = options.evaluation_batch_size.unwrap_or(count).min(count);
        let mut inside = 0;
        let mut drawn = 0;
        while drawn < count {
            let rows = batch.min(count - drawn);
            let points = sample_box(support, rows, &mut rng)?;
            inside += region
                .inside_labels(points.view())?
                .iter()
                .filter(|inside| **inside)
                .count();
            drawn += rows;
        }
        if let Some(cache) = region.measure_count_cache() {
            cache.insert(count, options.seed, inside);
        }
        inside
    };
    let fraction = accepted as f64 / count as f64;
    let value = volume * fraction;
    let standard_error = volume * (fraction * (1.0 - fraction) / count as f64).sqrt();
    if !value.is_finite() || !standard_error.is_finite() {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "estimated measure is not finite",
        ));
    }
    let interval = wilson_interval(accepted, count, options.confidence_level)?;
    Ok(MeasureEstimate {
        value: Some(value),
        sample_count: count,
        evaluations: if cached.is_some() { 0 } else { count },
        seed: options.seed,
        standard_error: Some(standard_error),
        exact: false,
        inside_count: Some(accepted),
        confidence_level: options.confidence_level,
        fraction_interval: Some(interval),
        measure_interval: Some((volume * interval.0, volume * interval.1)),
        cache_hit: cached.is_some(),
        evaluation_batch_size: options.evaluation_batch_size,
    })
}

/// Return the Wilson score interval of a binomial fraction, including positive width at zero or full hits.
///
/// # Errors
///
/// `InvalidInput` for a zero `count`, `accepted > count`, or a `confidence` outside the open unit interval.
pub fn wilson_interval(accepted: usize, count: usize, confidence: f64) -> RegionResult<(f64, f64)> {
    if count == 0
        || accepted > count
        || !confidence.is_finite()
        || confidence <= 0.0
        || confidence >= 1.0
    {
        return Err(RegionError::InvalidInput(
            "invalid Wilson count or confidence".into(),
        ));
    }
    let tail = (1.0 - confidence) / 2.0;
    let mut lower = 0.0;
    let mut upper = 10.0;
    let mut converged = None;
    for _ in 0..80 {
        let middle = (lower + upper) / 2.0;
        // A midpoint equal to an endpoint means the interval has no float between its ends. Each later
        // step then keeps or collapses the interval onto that midpoint, so the final midpoint is this one.
        // Stopping here returns the same quantile with fewer tail evaluations.
        if middle == lower || middle == upper {
            converged = Some(middle);
            break;
        }
        if normal_upper_tail(middle) > tail {
            lower = middle
        } else {
            upper = middle
        }
    }
    let z = converged.unwrap_or((lower + upper) / 2.0);
    let n = count as f64;
    let fraction = accepted as f64 / n;
    let z2 = z * z;
    let denominator = 1.0 + z2 / n;
    let center = (fraction + z2 / (2.0 * n)) / denominator;
    let radius = z * (fraction * (1.0 - fraction) / n + z2 / (4.0 * n * n)).sqrt() / denominator;
    Ok((
        if accepted == 0 {
            0.0
        } else {
            (center - radius).max(0.0)
        },
        if accepted == count {
            1.0
        } else {
            (center + radius).min(1.0)
        },
    ))
}

/// Evaluate the standard-normal upper tail for nonnegative finite z through the regularized incomplete gamma function.
/// A convergent series covers small arguments; a continued fraction avoids cancellation in the tail.
fn normal_upper_tail(z: f64) -> f64 {
    if z == 0.0 {
        return 0.5;
    }
    let x = z * z / 2.0;
    let factor = (-x + 0.5 * x.ln() - 0.5 * std::f64::consts::PI.ln()).exp();
    if x < 1.5 {
        let mut sum = 2.0;
        let mut term = 2.0;
        let mut denominator = 0.5;
        for _ in 0..1000 {
            denominator += 1.0;
            term *= x / denominator;
            sum += term;
            if term.abs() <= sum.abs() * f64::EPSILON {
                break;
            }
        }
        return 0.5 * (1.0 - factor * sum);
    }
    let tiny = 1e-300;
    let mut b = x + 0.5;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut value = d;
    for iteration in 1..1000 {
        let i = iteration as f64;
        let coefficient = -i * (i - 0.5);
        b += 2.0;
        d = coefficient * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + coefficient / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let ratio = d * c;
        value *= ratio;
        if (ratio - 1.0).abs() <= 4.0 * f64::EPSILON {
            break;
        }
    }
    0.5 * factor * value
}

/// Calculate every retained line interval through an inside point of a native bounded region.
/// The line is `point + t * direction`. Half-spaces clip one interval; corner cuts subtract open intervals.
fn line_intervals(
    region: &Region,
    point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
) -> RegionResult<Vec<(f64, f64)>> {
    let envelope = region.sampling_box();
    let mut low = f64::NEG_INFINITY;
    let mut high = f64::INFINITY;
    for j in 0..point.len() {
        if direction[j] == 0.0 {
            continue;
        }
        let a = (envelope.lower()[j] - point[j]) / direction[j];
        let b = (envelope.upper()[j] - point[j]) / direction[j];
        low = low.max(a.min(b));
        high = high.min(a.max(b));
    }
    let clip = |low: &mut f64, high: &mut f64, projection: f64, slope: f64| {
        if slope > 0.0 {
            *high = high.min(-projection / slope);
        } else if slope < 0.0 {
            *low = low.max(-projection / slope);
        } else if projection > 0.0 {
            *low = 1.0;
            *high = 0.0;
        }
    };
    match region {
        Region::ConvexHull(hull) => {
            // Use the classification planes, so the chord follows the same offsets as membership.
            let (references, normals, offsets) = hull.classification_planes();
            let widths = region.bounds().lengths();
            let normalize = hull.options().normalize_variables;
            let tolerance = hull.classification_tolerance().unwrap_or(0.0);
            for facet in 0..offsets.len() {
                let mut projection = 0.0;
                let mut slope = 0.0;
                for j in 0..point.len() {
                    let scale = if normalize { widths[j] } else { 1.0 };
                    projection += (point[j] - references[[facet, j]]) / scale * normals[[facet, j]];
                    slope += direction[j] / scale * normals[[facet, j]];
                }
                clip(
                    &mut low,
                    &mut high,
                    projection - offsets[facet] - tolerance,
                    slope,
                );
            }
        }
        Region::Planar(planar) => {
            // The chain point passed membership, so it is finite, and the stored tolerance is validated.
            // The checks of `PlanarCut::deficit` therefore hold, and the stored direction needs no copy.
            let tolerance = Some(planar.options().tolerance.unwrap_or(0.0));
            for cut in planar.cuts() {
                clip(
                    &mut low,
                    &mut high,
                    cut.deficit_prevalidated(point, tolerance)?,
                    -cut.scaled_direction().dot(&direction),
                );
            }
        }
        _ => (),
    }
    if !low.is_finite() || !high.is_finite() {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "hit-and-run box chord is unavailable",
        ));
    }
    if low >= high {
        return Ok(Vec::new());
    }
    let mut intervals = vec![(low, high)];
    if let Region::CornerRemoval(corner) = region {
        for cut in corner.cuts() {
            let mut remove_low = f64::NEG_INFINITY;
            let mut remove_high = f64::INFINITY;
            let mut empty = false;
            for j in 0..point.len() {
                let sign = if cut.direction()[j] { 1.0 } else { -1.0 };
                let origin = sign * (point[j] - cut.anchor()[j]);
                let slope = sign * direction[j];
                if slope > 0.0 {
                    remove_low = remove_low.max(-origin / slope);
                } else if slope < 0.0 {
                    remove_high = remove_high.min(-origin / slope);
                } else if origin <= 0.0 {
                    empty = true;
                    break;
                }
            }
            if empty || remove_low >= remove_high {
                continue;
            }
            let mut retained = Vec::new();
            for (a, b) in intervals {
                if remove_high <= a || remove_low >= b {
                    retained.push((a, b));
                } else {
                    if a < remove_low {
                        retained.push((a, b.min(remove_low)));
                    }
                    if b > remove_high {
                        retained.push((a.max(remove_high), b));
                    }
                }
            }
            intervals = retained;
        }
    }
    Ok(intervals)
}

/// Convert a flat finite row buffer into a sample-major matrix of known positive width.
fn rows_from_values(values: Vec<f64>, dimension: usize) -> RegionResult<Array2<f64>> {
    Array2::from_shape_vec((values.len() / dimension, dimension), values)
        .map_err(|error| RegionError::InvalidInput(error.to_string()))
}
