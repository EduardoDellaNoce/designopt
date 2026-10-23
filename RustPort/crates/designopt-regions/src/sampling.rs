//! Uniform proposal, rejection, exact-chord hit-and-run, and Monte Carlo measure calculations.
//!
//! Rejection output is independent uniform output from the region when the proposal box contains it.
//! Hit-and-run output follows a Markov chain. Finite chains can remain correlated and are not independent draws.
//! Corner chords retain every line interval; disconnected intervals are not silently discarded.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{check_work, checked_volume, unavailable};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, Region, RegionError, RegionResult,
};
use designopt_core::{DesignBox, sample_box};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::time::Instant;

/// Explicit sampler limits and optional diagnostics.
/// Limits apply before new work. `None` leaves a limit disabled.
#[derive(Debug, Clone, Serialize)]
pub struct RegionSamplingOptions {
    /// Maximum region membership rows per request, including rejected proposals.
    pub maximum_proposals: Option<usize>,
    /// Maximum proposal batches per request.
    pub maximum_batches: Option<usize>,
    /// Positive proposal batch size. The final batch never exceeds the remaining requested rows.
    pub batch_size: usize,
    /// Maximum rejected rows retained as padding. Zero avoids their storage.
    pub maximum_padding: usize,
    /// Retain cumulative acceptance/work history when true.
    pub retain_history: bool,
}

impl Default for RegionSamplingOptions {
    /// Leave proposal work unlimited and retain no optional arrays.
    /// Set explicit caps when empty or very small regions are possible.
    fn default() -> Self {
        Self {
            maximum_proposals: None,
            maximum_batches: None,
            batch_size: 1024,
            maximum_padding: 0,
            retain_history: false,
        }
    }
}

/// Ordinary sampler completion or a declared work limit. A partial sample is never marked complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionSamplingTermination {
    /// The requested count was returned.
    Complete,
    /// No further membership rows fit the proposal cap.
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

/// Feasible rows, optional rejected padding, and truthful sampler work signals.
#[derive(Debug, Clone, Serialize)]
pub struct RegionSamplingResult {
    /// Accepted finite rows. A limited request can return fewer than requested.
    pub samples: Array2<f64>,
    /// Rejected finite rows retained up to the configured padding cap.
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

/// Use a declared direct provider, otherwise proposal-restricted rejection, for an owned region.
/// Returned rows follow the chosen provider's distribution. This does not certify total-support uniformity.
/// Dynamic providers without either sampling capability return CapabilityUnavailable.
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

/// Draw independent uniform feasible rows by rejecting uniform proposal-box rows outside the region.
///
/// Require a positive batch size and a proposal box containing every accepted point.
/// Return partial rows and an explicit stop reason when a caller work limit is reached.
/// With disabled limits, an empty or zero-measure region can keep this operation running indefinitely.
/// Padding records rejected rows only. It does not become model-feasible evidence.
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
    if options.batch_size == 0 {
        return Err(RegionError::InvalidInput(
            "sampling batch_size must be positive".into(),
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
    let mut termination = RegionSamplingTermination::Complete;
    while accepted < count {
        if options
            .maximum_proposals
            .is_some_and(|cap| proposals >= cap)
        {
            termination = RegionSamplingTermination::ProposalLimit;
            break;
        }
        if options.maximum_batches.is_some_and(|cap| batches >= cap) {
            termination = RegionSamplingTermination::BatchLimit;
            break;
        }
        let remaining = options
            .maximum_proposals
            .map_or(usize::MAX, |cap| cap - proposals);
        let batch_count = options.batch_size.min(count - accepted).min(remaining);
        let points = sample_box(region.sampling_box(), batch_count, rng)?;
        let labels = region.classify(points.view())?.is_inside;
        proposals = proposals
            .checked_add(batch_count)
            .ok_or_else(|| RegionError::InvalidInput("sampler work counter overflowed".into()))?;
        batches += 1;
        for (i, row) in points.rows().into_iter().enumerate() {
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
        termination,
        history,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Work and retention options for an exact-chord hit-and-run Markov chain.
#[derive(Debug, Clone, Serialize)]
pub struct HitAndRunOptions {
    /// Initial transitions discarded before collecting rows. Default 100.
    pub burn_in: usize,
    /// Positive transitions between retained rows. Default 10.
    pub thinning: usize,
    /// Positive direction-attempt cap per transition. Default 100.
    pub maximum_direction_attempts: usize,
    /// Finite bounded seed-search cap when no valid explicit/evidence seed exists. Default 10,000.
    pub maximum_seed_proposals: usize,
    /// Optional finite initial point. It must pass region membership.
    pub initial_point: Option<Array1<f64>>,
    /// Membership budget and optional history/padding. The batch cap counts completed chain transitions.
    pub sampling: RegionSamplingOptions,
}

impl Default for HitAndRunOptions {
    /// Return explicit finite seed/transition controls without claiming independent finite-chain output.
    fn default() -> Self {
        Self {
            burn_in: 100,
            thinning: 10,
            maximum_direction_attempts: 100,
            maximum_seed_proposals: 10_000,
            initial_point: None,
            sampling: RegionSamplingOptions::default(),
        }
    }
}

/// Draw feasible rows with exact bounded line chords for all native region variants.
///
/// Gaussian directions are isotropic in unit-domain coordinates. Each transition samples uniformly
/// from all retained line intervals. Corner cuts can split a chord into disconnected intervals.
/// A bounded seed search or explicit seed initializes the chain. Every returned row passes membership.
/// Finite burn-in and thinning do not prove mixing or independence. Limits return partial output.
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
    if options.thinning == 0
        || options.maximum_direction_attempts == 0
        || options.sampling.batch_size == 0
    {
        return Err(RegionError::InvalidInput(
            "hit-and-run thinning, direction attempts, and batch size must be positive".into(),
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
        history: options.sampling.retain_history.then(Vec::new),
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
        if options.sampling.maximum_proposals == Some(0) {
            result.termination = RegionSamplingTermination::ProposalLimit;
            return Ok(result);
        }
        result.attempted_count += 1;
        if !region
            .classify(point.view().insert_axis(Axis(0)))?
            .is_inside[0]
        {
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
                .sampling
                .maximum_proposals
                .is_some_and(|cap| result.attempted_count >= cap)
            {
                break;
            }
            result.attempted_count += 1;
            if region.classify(row.insert_axis(Axis(0)))?.is_inside[0] {
                seed = Some(row.to_owned());
                break;
            }
        }
    }
    if seed.is_none() {
        let available =
            options
                .sampling
                .maximum_proposals
                .map_or(options.maximum_seed_proposals, |cap| {
                    cap.saturating_sub(result.attempted_count)
                        .min(options.maximum_seed_proposals)
                });
        let seed_options = RegionSamplingOptions {
            maximum_proposals: Some(available),
            maximum_batches: None,
            batch_size: options.sampling.batch_size,
            maximum_padding: 0,
            retain_history: false,
        };
        let found = sample_rejection(region, 1, rng, &seed_options)?;
        result.attempted_count += found.attempted_count;
        if found.samples.nrows() == 1 {
            seed = Some(found.samples.row(0).to_owned());
        } else {
            result.termination = if options
                .sampling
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
            .sampling
            .maximum_batches
            .is_some_and(|cap| result.batches >= cap)
        {
            result.termination = RegionSamplingTermination::BatchLimit;
            break;
        }
        let mut completed = false;
        for _ in 0..options.maximum_direction_attempts {
            if options
                .sampling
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
            if region
                .classify(proposal.view().insert_axis(Axis(0)))?
                .is_inside[0]
            {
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
    /// Positive uniform proposal count when an exact measure is unavailable. Default 10,000.
    pub number_samples: usize,
    /// Seed of the local generator. Caller random state is not used.
    pub seed: u64,
    /// Maximum new membership rows. None disables the cap. Default 100,000.
    pub maximum_evaluations: Option<usize>,
    /// Use an exact measure when the region supplies one. Default true.
    pub prefer_exact: bool,
}

impl Default for MeasureOptions {
    /// Return a reproducible 10,000-row estimate with an explicit 100,000-row work cap.
    fn default() -> Self {
        Self {
            number_samples: 10_000,
            seed: 0,
            maximum_evaluations: Some(100_000),
            prefer_exact: true,
        }
    }
}

/// Exact or estimated ambient measure with its actual sampling evidence.
#[derive(Debug, Clone, Serialize)]
pub struct MeasureEstimate {
    /// Nonnegative physical measure. A Monte Carlo zero means no accepted proposal, not proven emptiness.
    pub value: f64,
    /// Number of proposal rows used by this estimate. Exact calculations use zero.
    pub sample_count: usize,
    /// Membership rows evaluated during this request.
    pub evaluations: usize,
    /// Local random seed, also returned for exact calculations for reproducibility.
    pub seed: u64,
    /// Binomial standard error in measure units. It is not a guaranteed error bound.
    pub standard_error: f64,
    /// True only when an exact geometry calculation supplied the measure.
    pub exact: bool,
    /// Actual inside proposal count. None for exact geometry.
    pub inside_count: Option<usize>,
}

/// Return an exact region measure when available, otherwise a bounded Monte Carlo estimate.
///
/// Uniformly sample the containing proposal box and multiply its volume by the inside fraction.
/// Use a local seeded generator; caller random state remains unchanged.
/// Check the complete requested count against the cap before sampling. Never silently lower the count.
/// Zero estimated measure and zero standard error at zero hits do not certify an empty region.
pub fn estimate_measure<R: CandidateRegion + ?Sized>(
    region: &R,
    options: &MeasureOptions,
    policy: &GeometryWorkPolicy,
) -> RegionResult<MeasureEstimate> {
    if options.number_samples == 0 {
        return Err(RegionError::InvalidInput(
            "measure number_samples must be positive".into(),
        ));
    }
    if let Some(dynamic) = region.as_dynamic()
        && dynamic.capabilities().measure
        && (!options.prefer_exact || !dynamic.capabilities().exact_measure)
    {
        return dynamic.measure(options, policy);
    }
    if options.prefer_exact
        && let Some(value) = region.exact_measure(policy)?
    {
        return Ok(MeasureEstimate {
            value,
            sample_count: 0,
            evaluations: 0,
            seed: options.seed,
            standard_error: 0.0,
            exact: true,
            inside_count: None,
        });
    }
    if let Some(dynamic) = region.as_dynamic()
        && options.prefer_exact
        && dynamic.capabilities().measure
        && dynamic.capabilities().exact_measure
    {
        return dynamic.measure(options, policy);
    }
    let support = region.membership_box().ok_or_else(|| unavailable(GeometryStatus::CapabilityUnavailable,
        "total measure needs a finite certified membership support or an explicit measure provider"))?;
    check_work(
        options.number_samples,
        options.maximum_evaluations,
        "measure membership evaluations",
    )?;
    let volume = checked_volume(support)?;
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let points = sample_box(support, options.number_samples, &mut rng)?;
    let accepted = region
        .classify(points.view())?
        .is_inside
        .iter()
        .filter(|v| **v)
        .count();
    let fraction = accepted as f64 / options.number_samples as f64;
    let value = volume * fraction;
    let standard_error =
        volume * (fraction * (1.0 - fraction) / options.number_samples as f64).sqrt();
    if !value.is_finite()
        || !standard_error.is_finite()
        || (value == 0.0 && volume > 0.0 && accepted > 0)
    {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "estimated measure is unrepresentable",
        ));
    }
    Ok(MeasureEstimate {
        value,
        sample_count: options.number_samples,
        evaluations: options.number_samples,
        seed: options.seed,
        standard_error,
        exact: false,
        inside_count: Some(accepted),
    })
}

/// Calculate every retained line interval through a feasible point for a native bounded region.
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
            let widths = region.bounds().lengths();
            let unit = Array1::from_shape_fn(point.len(), |j| {
                (point[j] - region.bounds().lower()[j]) / widths[j]
            });
            let unit_direction = &direction / &widths;
            for face in hull.facets() {
                clip(
                    &mut low,
                    &mut high,
                    face.normal.dot(&unit) - face.offset - hull.classification_tolerance(),
                    face.normal.dot(&unit_direction),
                );
            }
        }
        Region::Planar(planar) => {
            for cut in planar.cuts() {
                clip(
                    &mut low,
                    &mut high,
                    cut.deficit(point, Some(0.0))?,
                    -cut.direction().dot(&direction),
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
