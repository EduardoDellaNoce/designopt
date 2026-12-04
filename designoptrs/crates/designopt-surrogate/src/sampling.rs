//! Two-ray boundary and exploration samplers: [`sample_limit_line_search`] and [`sample_exploration_line_search`].

use crate::learning::retain_novel;
use crate::{
    CandidateRequest, CandidateSelection, CandidateStrategy, Prediction, RegionalSamplingMode,
    novel_rows,
};
use designopt_core::{
    DesignBox, DesignOptError, DistanceMetric, PreparedDistanceMetric, RaySearchStrategy, Result,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::{Rng, RngCore, seq::SliceRandom};
use std::collections::HashMap;
use std::time::Instant;

/// Return the default random-pool candidate count for the design width `dimension`.
///
/// The count is `min(1_000_000, floor(53_687_091 / (3*d+8)))`. An explicit count can exceed it. A random pool
/// predicts each candidate once, so this count is also the predicted-row budget of one default pool. The two-ray
/// samplers size their default ray count to the same budget ([`default_ray_count`]).
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for a zero width, or a width so large that the count is zero.
pub fn default_candidate_count(dimension: usize) -> Result<usize> {
    let denominator = dimension
        .checked_mul(3)
        .and_then(|value| value.checked_add(8));
    let count = denominator.map_or(0, |value| (53_687_091 / value).min(1_000_000));
    if dimension == 0 || count == 0 {
        return Err(DesignOptError::InvalidInput(
            "the default candidate rule needs a positive dimension and at least one candidate"
                .into(),
        ));
    }
    Ok(count)
}

/// Resolve an omitted pool size from the design width. Reject explicit zero and preserve every positive explicit count.
pub(crate) fn resolve_candidate_count(count: Option<usize>, dimension: usize) -> Result<usize> {
    match count {
        Some(0) => Err(DesignOptError::InvalidInput(
            "candidate count must be positive".into(),
        )),
        Some(count) => Ok(count),
        None => default_candidate_count(dimension),
    }
}

/// Predicted rows per ray that size the default ray count of [`sample_limit_line_search`].
///
/// The value is `1 + 2 * (2 * 20 + 1) + 2`: one start row for both directions, the first probe and up to
/// 20 probe and 20 refinement rows per direction with the default options, and two final boundary
/// candidates. It is the largest number of rows that one ray predicts with the default options.
pub const LIMIT_RAY_PREDICTION_ROWS: usize = 85;

/// Predicted rows per ray that size the default ray count of [`sample_exploration_line_search`].
///
/// The value is the limit bound minus one, because exploration predicts one chord point per ray instead of
/// two boundary candidates. It is the largest number of rows that one ray predicts with the default options.
pub const EXPLORATION_RAY_PREDICTION_ROWS: usize = 84;

/// Return the default ray count of a two-ray sampler for the design width `d`.
///
/// The count is `max(1, floor(default_candidate_count(d) / r))`, with `r` = [`LIMIT_RAY_PREDICTION_ROWS`] (85)
/// for limit sampling and [`EXPLORATION_RAY_PREDICTION_ROWS`] (84) for exploration. This is 11,764 limit rays
/// and 11,904 exploration rays for `d <= 15`.
///
/// One ray predicts up to `r` rows with the default 20 line-search iterations, so a default call predicts about
/// as many rows as one default random pool. More rays give more boundary or chord points for the maximin choice,
/// but no ray count guarantees that a sampled crossing is found. The count does not depend on
/// `maximum_line_search_iterations`: a larger allowance makes each ray more expensive, so pass an explicit ray
/// count to keep the budget.
///
/// # Errors
///
/// As [`default_candidate_count`].
pub fn default_ray_count(dimension: usize, mode: RegionalSamplingMode) -> Result<usize> {
    let rows_per_ray = match mode {
        RegionalSamplingMode::Limit => LIMIT_RAY_PREDICTION_ROWS,
        RegionalSamplingMode::Exploration => EXPLORATION_RAY_PREDICTION_ROWS,
    };
    Ok((default_candidate_count(dimension)? / rows_per_ray).max(1))
}

/// Resolve an omitted ray count with [`default_ray_count`]. Reject explicit zero and preserve every positive explicit count.
fn resolve_ray_count(
    count: Option<usize>,
    dimension: usize,
    mode: RegionalSamplingMode,
) -> Result<usize> {
    match count {
        Some(0) => Err(DesignOptError::InvalidInput(
            "candidate count must be positive".into(),
        )),
        Some(count) => Ok(count),
        None => default_ray_count(dimension, mode),
    }
}

/// Response column and limits that define the region of a boundary or exploration sampler.
///
/// Limit sampling looks for the boundary of the closed interval `[lower, upper]` of the predicted response; an
/// absent limit is unbounded on that side. Exploration looks for designs in a region: with two limits, the
/// closed interval `[lower, upper]`; with only `upper`, the values strictly above `upper`; with only `lower`, the
/// values strictly below `lower`. Exploration needs at least one limit.
///
/// The boundary margin of a predicted value is its distance to the nearer limit, divided by a scale: the
/// interval width if it is finite and positive, otherwise `|upper|`, `|lower|`, or `1`, the first that is finite
/// and positive. The regional margin is the signed distance to the nearer limit, positive inside the region.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingTarget {
    /// Index of the response column.
    pub output: usize,
    /// Lower limit, not NaN; `None` for no lower limit.
    pub lower: Option<f64>,
    /// Upper limit, not NaN and not below `lower`; `None` for no upper limit.
    pub upper: Option<f64>,
}

/// Options of the two-ray samplers.
#[derive(Debug, Clone)]
pub struct LineSearchSamplingOptions {
    /// Power `p` of the vector norm that normalizes the ray directions, `p >= 1` or positive infinity.
    /// Default: `2.0`. Ray steps are lengths in this norm.
    pub vector_norm: f64,
    /// Positive count of probe iterations, and also of bisection refinements, in each direction. Default: `20`.
    ///
    /// One ray predicts up to `2 * maximum_line_search_iterations + 1` rows per direction (the first probe, the
    /// probe iterations, and the refinements), plus its start row, which both directions share.
    pub maximum_line_search_iterations: usize,
    /// Probe schedule along a ray. Default: [`RaySearchStrategy::Bracketing`], which doubles the step from
    /// `2^-iterations` times the box step. `Linear` uses equal steps; `None` probes only the box face.
    pub first_search: RaySearchStrategy,
    /// Stop a bisection when the bracket is at most this absolute step width, finite and positive.
    /// Default: `None`, which uses the full refinement allowance.
    pub step_tolerance: Option<f64>,
    /// Draw the ray starts with replacement. Default: `true`. Without replacement, the ray count must not exceed
    /// the available starts.
    pub sample_starts_with_replacement: bool,
    /// Finite increasing interval of the uniform direction components before normalization. Default: `(-1.0, 1.0)`.
    pub direction_bounds: (f64, f64),
    /// First boundary-margin cutoff of limit sampling, finite and positive. Default: `1e-6`.
    ///
    /// The candidates with a boundary margin at or below the cutoff are eligible. While none is, the cutoff grows
    /// tenfold up to `maximum_tolerance_cutoff`. If none is eligible at the maximum, the closest candidate is
    /// selected and [`LineSearchSamplingDiagnostics::used_closest_boundary_fallback`] is set.
    pub minimum_tolerance_cutoff: f64,
    /// Largest boundary-margin cutoff of limit sampling, finite and not below the minimum. Default: `1e-1`.
    pub maximum_tolerance_cutoff: f64,
    /// Metric of the maximin distance, in design coordinates. Default: [`DistanceMetric::Euclidean`].
    pub distance_metric: DistanceMetric,
    /// Keep the ray starts, directions, and results in [`LineSearchSamplingDiagnostics::rays`]. Default: `false`.
    pub retain_rays: bool,
    /// Keep the rays as `retain_rays` does, plus every predictor query of the ray search. Default: `false`.
    pub retain_history: bool,
    /// Keep the novel candidates, their predictions, and their margins. Default: `false`.
    pub retain_candidates: bool,
}

impl Default for LineSearchSamplingOptions {
    fn default() -> Self {
        Self {
            vector_norm: 2.0,
            maximum_line_search_iterations: 20,
            first_search: RaySearchStrategy::Bracketing,
            step_tolerance: None,
            sample_starts_with_replacement: true,
            direction_bounds: (-1.0, 1.0),
            minimum_tolerance_cutoff: 1e-6,
            maximum_tolerance_cutoff: 1e-1,
            distance_metric: DistanceMetric::Euclidean,
            retain_rays: false,
            retain_history: false,
            retain_candidates: false,
        }
    }
}

/// Custom choice of the ray starts among the training rows in the region. Closures with the signature of
/// [`RayStartSelector::select`] implement it.
pub trait RayStartSelector {
    /// Return exactly `count` indices below `available`. An index can repeat.
    ///
    /// # Errors
    ///
    /// The error that stops the sampler.
    fn select(
        &mut self,
        available: usize,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<usize>>;
}

impl<F> RayStartSelector for F
where
    F: FnMut(usize, usize, &mut dyn RngCore) -> Result<Vec<usize>>,
{
    fn select(
        &mut self,
        available: usize,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<usize>> {
        self(available, count, rng)
    }
}

/// Custom ray directions. Closures with the signature of [`RayDirectionSampler::sample`] implement it.
pub trait RayDirectionSampler {
    /// Return a finite `count` by `dimension` matrix without a zero row. The sampler normalizes the rows.
    ///
    /// # Errors
    ///
    /// The error that stops the sampler.
    fn sample(
        &mut self,
        count: usize,
        dimension: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>>;
}

impl<F> RayDirectionSampler for F
where
    F: FnMut(usize, usize, &mut dyn RngCore) -> Result<Array2<f64>>,
{
    fn sample(
        &mut self,
        count: usize,
        dimension: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>> {
        self(count, dimension, rng)
    }
}

/// Optional custom collaborators of the two-ray samplers.
#[derive(Default)]
pub struct RaySamplingCallbacks<'a> {
    /// Choice of the ray starts. `None` draws uniform indices, with or without replacement as
    /// [`LineSearchSamplingOptions::sample_starts_with_replacement`] sets.
    pub start_selector: Option<&'a mut dyn RayStartSelector>,
    /// Ray directions. `None` draws uniform components in [`LineSearchSamplingOptions::direction_bounds`].
    pub direction_sampler: Option<&'a mut dyn RayDirectionSampler>,
}

/// Why the search along one ray direction stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SamplingRayTermination {
    /// No probe up to the box face changed the membership. This does not prove that the membership is constant.
    NoSampledChange,
    /// A change was found, and the bisection used all its iterations.
    RefinementLimit,
    /// A change was found, and the bracket reached [`LineSearchSamplingOptions::step_tolerance`].
    StepTolerance,
    /// A change was found, and the bracket midpoint equals an end in `f64`.
    FloatingPointResolution,
}

/// One batched predictor query of the ray search. Row indices refer to the ray batch.
///
/// The `Initial` query predicts each distinct ray start once for both directions, and its indices name the first
/// ray of each start. It is the first entry of the positive history; the negative history has none.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingRayIteration {
    /// Search phase of the query.
    pub phase: SamplingRayPhase,
    /// Ray of each queried row.
    pub ray_indices: Vec<usize>,
    /// Step of each queried row along its ray.
    pub steps: Array1<f64>,
    /// Queried designs, one row per entry of `ray_indices`.
    pub designs: Array2<f64>,
    /// Predicted region membership of each queried design.
    pub membership: Array1<bool>,
}

/// Phase of a ray-search query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SamplingRayPhase {
    /// Prediction of the ray starts.
    Initial,
    /// Probe step that looks for a membership change.
    Probe,
    /// Bisection step inside a bracket.
    Refinement,
}

/// Result of the search along one direction of every ray.
///
/// The initial membership of a ray can be `true` or `false`; "same state" and "changed state" refer to it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingRayResult {
    /// Predicted membership of each ray start.
    pub initial_membership: Array1<bool>,
    /// Largest known step with the initial membership; the box step when no change was found.
    pub same_state_steps: Array1<f64>,
    /// Smallest known step with the other membership; `None` when no change was found.
    pub changed_state_steps: Vec<Option<f64>>,
    /// Step to the box face along each ray.
    pub box_boundary_steps: Array1<f64>,
    /// Why each ray stopped.
    pub termination: Vec<SamplingRayTermination>,
    /// Predictor queries, with [`LineSearchSamplingOptions::retain_history`].
    pub history: Option<Vec<SamplingRayIteration>>,
}

/// Starts, directions, and search results of both ray directions.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TwoRaySamplingEvidence {
    /// Ray starts, clamped to the bounds.
    pub starts: Array2<f64>,
    /// Normalized positive directions. The negative search uses their negatives.
    pub directions: Array2<f64>,
    /// Search along `directions`.
    pub positive: SamplingRayResult,
    /// Search along the negated directions.
    pub negative: SamplingRayResult,
    /// Interpolation fraction of each exploration chord; `None` for limit sampling.
    pub chord_fractions: Option<Array1<f64>>,
}

/// Work and optional evidence of one two-ray sampler call.
///
/// The prediction counts include the start prediction, both ray searches, and the candidate prediction. They count
/// each distinct ray start once.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LineSearchSamplingDiagnostics {
    /// Predictor calls.
    pub predictor_calls: usize,
    /// Predicted rows over all calls.
    pub predictor_rows: usize,
    /// Candidates before the novelty filter: two per ray for limit sampling, one per ray for exploration.
    pub proposed_candidates: usize,
    /// Candidates after the novelty filter.
    pub novel_candidates: usize,
    /// Candidates that the cutoff or the region admitted to the maximin choice.
    pub eligible_candidates: usize,
    /// Selected designs, `0` or `1`.
    pub selected_rows: usize,
    /// No training row was in the region, so the rays started from all training rows.
    pub used_all_training_starts: bool,
    /// Final boundary-margin cutoff of limit sampling; `None` for exploration or without a novel candidate.
    pub boundary_cutoff: Option<f64>,
    /// No candidate met the largest cutoff, so limit sampling selected the closest candidate.
    pub used_closest_boundary_fallback: bool,
    /// Ray evidence, with [`LineSearchSamplingOptions::retain_rays`] or `retain_history`.
    pub rays: Option<TwoRaySamplingEvidence>,
    /// Novel candidates, with [`LineSearchSamplingOptions::retain_candidates`].
    pub candidates: Option<Array2<f64>>,
    /// Predicted target response of each novel candidate, with the same option.
    pub predicted_measures: Option<Array1<f64>>,
    /// Boundary margin of each novel candidate, or its regional margin for exploration ([`SamplingTarget`]), with
    /// the same option.
    pub candidate_margins: Option<Array1<f64>>,
    /// Predicted region membership of each novel candidate, with the same option; exploration only.
    pub candidate_membership: Option<Array1<bool>>,
    /// Wall-clock time of the call, in seconds.
    pub elapsed_seconds: f64,
}

/// Selection and diagnostics of one two-ray sampler call.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LineSearchSamplingResult {
    /// Selected design, at most one row.
    pub selection: CandidateSelection,
    /// Exploration only: whether the prediction puts the selected design in the region. `false` marks the
    /// fallback. It describes the prediction, not the unevaluated response.
    pub is_in_requested_region: Option<Array1<bool>>,
    /// Work and evidence of the call.
    pub diagnostics: LineSearchSamplingDiagnostics,
}

/// [`CandidateStrategy`] of [`sample_limit_line_search`]. Each call proposes at most one design.
pub struct LimitLineSearchStrategy<'a> {
    /// Response column and limits.
    pub target: SamplingTarget,
    /// Positive ray count.
    pub ray_count: usize,
    /// Sampler options.
    pub options: LineSearchSamplingOptions,
    /// Custom starts and directions.
    pub callbacks: RaySamplingCallbacks<'a>,
    /// Diagnostics of the last successful call.
    pub last_diagnostics: Option<LineSearchSamplingDiagnostics>,
}

impl LimitLineSearchStrategy<'_> {
    /// Create the strategy with default options. The first selection validates the settings.
    pub fn new(target: SamplingTarget, ray_count: usize) -> Self {
        Self {
            target,
            ray_count,
            options: LineSearchSamplingOptions::default(),
            callbacks: RaySamplingCallbacks::default(),
            last_diagnostics: None,
        }
    }
}

impl CandidateStrategy for LimitLineSearchStrategy<'_> {
    /// Run [`sample_limit_line_search`] and keep its diagnostics.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let result = sample_limit_line_search(
            request,
            &self.target,
            self.ray_count,
            &self.options,
            Some(&mut self.callbacks),
            rng,
        )?;
        self.last_diagnostics = Some(result.diagnostics);
        Ok(result.selection)
    }
}

/// [`CandidateStrategy`] of [`sample_exploration_line_search`]. Each call proposes at most one design.
pub struct ExplorationLineSearchStrategy<'a> {
    /// Response column and limits.
    pub target: SamplingTarget,
    /// Positive ray count.
    pub ray_count: usize,
    /// Sampler options.
    pub options: LineSearchSamplingOptions,
    /// Custom starts and directions.
    pub callbacks: RaySamplingCallbacks<'a>,
    /// Diagnostics of the last successful call.
    pub last_diagnostics: Option<LineSearchSamplingDiagnostics>,
    /// [`LineSearchSamplingResult::is_in_requested_region`] of the last successful call.
    pub last_membership: Option<Array1<bool>>,
}

impl ExplorationLineSearchStrategy<'_> {
    /// Create the strategy with default options. The first selection validates the settings.
    pub fn new(target: SamplingTarget, ray_count: usize) -> Self {
        Self {
            target,
            ray_count,
            options: LineSearchSamplingOptions::default(),
            callbacks: RaySamplingCallbacks::default(),
            last_diagnostics: None,
            last_membership: None,
        }
    }
}

impl CandidateStrategy for ExplorationLineSearchStrategy<'_> {
    /// Run [`sample_exploration_line_search`] and keep its diagnostics and membership label.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let result = sample_exploration_line_search(
            request,
            &self.target,
            self.ray_count,
            &self.options,
            Some(&mut self.callbacks),
            rng,
        )?;
        self.last_diagnostics = Some(result.diagnostics);
        self.last_membership = result.is_in_requested_region;
        Ok(result.selection)
    }
}

/// Propose one novel design near the boundary of the predicted limit interval, by search along random rays.
///
/// Each ray starts at a training design inside the interval of [`SamplingTarget`] (all training designs when
/// none is inside), clamped to the bounds, and has a random direction. The search runs in both directions. It
/// probes increasing steps until the predicted membership changes or the box face is reached, then bisects the
/// bracket. The last step with the start membership is a candidate, so a ray gives two candidates. The sampler
/// removes repeated candidates, keeps those within the boundary-margin cutoff
/// ([`LineSearchSamplingOptions::minimum_tolerance_cutoff`]), and selects the one farthest from its nearest
/// training design (the maximin choice). The model needs no uncertainty.
///
/// The membership can change more than once along a ray, and the probes can miss a narrow or an earlier crossing.
/// So a candidate is not always the nearest boundary point.
///
/// `ray_count` is positive; `None` uses [`default_ray_count`]. Each ray predicts up to
/// `1 + 2 * (2 * maximum_line_search_iterations + 1) + 2` rows, 85 with the default options. Rays whose clamped
/// starts are equal bit for bit share one start prediction. `callbacks` replaces the random starts or directions.
/// A request for zero designs returns an empty selection without a prediction.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid options, limits, or training data, a zero ray count, more rays than
/// starts without replacement, or invalid callback output. [`DesignOptError::Numerical`] for a ray point or margin
/// outside the `f64` range. Model and callback errors propagate.
pub fn sample_limit_line_search(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    ray_count: impl Into<Option<usize>>,
    options: &LineSearchSamplingOptions,
    callbacks: Option<&mut RaySamplingCallbacks<'_>>,
    rng: &mut dyn RngCore,
) -> Result<LineSearchSamplingResult> {
    let ray_count = resolve_ray_count(
        ray_count.into(),
        request.bounds.dimension(),
        RegionalSamplingMode::Limit,
    )?;
    sample_rays(request, target, ray_count, options, callbacks, rng, false)
}

/// Propose one novel design inside the predicted region, by interpolation along chords of random rays.
///
/// The rays and their search are those of [`sample_limit_line_search`], with the region of [`SamplingTarget`]
/// for exploration. The last steps with the start membership in both directions are the ends of a chord. A random
/// fraction `t` in `[0, 1)` gives one candidate `(1 - t) * first + t * second` per chord. Each term is at most the
/// larger end magnitude, so the sum cannot overflow before its final rounding, and the point is clipped to the
/// box to remove a rounding excess. The sampler removes repeated candidates and selects, among those inside the
/// predicted region, the one farthest from its nearest training design. If no candidate is inside, it selects the
/// candidate with the largest regional margin and marks the fallback in
/// [`CandidateSelection::used_region_fallback`] and [`LineSearchSamplingResult::is_in_requested_region`].
///
/// `ray_count` is positive; `None` uses [`default_ray_count`]. Each ray predicts up to
/// `1 + 2 * (2 * maximum_line_search_iterations + 1) + 1` rows, 84 with the default options.
///
/// # Errors
///
/// As [`sample_limit_line_search`], and [`DesignOptError::InvalidInput`] for a target without a limit.
/// [`DesignOptError::Numerical`] for a chord point that is not finite.
pub fn sample_exploration_line_search(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    ray_count: impl Into<Option<usize>>,
    options: &LineSearchSamplingOptions,
    callbacks: Option<&mut RaySamplingCallbacks<'_>>,
    rng: &mut dyn RngCore,
) -> Result<LineSearchSamplingResult> {
    let ray_count = resolve_ray_count(
        ray_count.into(),
        request.bounds.dimension(),
        RegionalSamplingMode::Exploration,
    )?;
    sample_rays(request, target, ray_count, options, callbacks, rng, true)
}

/// Run the shared two-ray preparation while preserving the distinct endpoint and chord selection algorithms.
fn sample_rays(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    ray_count: usize,
    options: &LineSearchSamplingOptions,
    callbacks: Option<&mut RaySamplingCallbacks<'_>>,
    rng: &mut dyn RngCore,
    exploration: bool,
) -> Result<LineSearchSamplingResult> {
    let started = Instant::now();
    validate_sampling(request, target, ray_count, options, exploration)?;
    let training = request
        .model
        .training_data()
        .ok_or_else(crate::protocol::unfitted)?;
    let mut diagnostics = LineSearchSamplingDiagnostics {
        predictor_calls: 0,
        predictor_rows: 0,
        proposed_candidates: 0,
        novel_candidates: 0,
        eligible_candidates: 0,
        selected_rows: 0,
        used_all_training_starts: false,
        boundary_cutoff: None,
        used_closest_boundary_fallback: false,
        rays: None,
        candidates: None,
        predicted_measures: None,
        candidate_margins: None,
        candidate_membership: None,
        elapsed_seconds: 0.0,
    };
    if request.requested_count == 0 {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(LineSearchSamplingResult {
            selection: empty_selection(request.bounds.dimension(), exploration),
            is_in_requested_region: None,
            diagnostics,
        });
    }
    let appropriate: Vec<usize> = (0..training.samples.nrows())
        .filter(|&i| membership(training.measures[[i, target.output]], target, exploration))
        .collect();
    diagnostics.used_all_training_starts = appropriate.is_empty();
    let available: Vec<usize> = if appropriate.is_empty() {
        (0..training.samples.nrows()).collect()
    } else {
        appropriate
    };
    let mut defaults = RaySamplingCallbacks::default();
    let callbacks = callbacks.unwrap_or(&mut defaults);
    let indices = match &mut callbacks.start_selector {
        Some(selector) => selector.select(available.len(), ray_count, rng)?,
        None if options.sample_starts_with_replacement => (0..ray_count)
            .map(|_| rng.random_range(0..available.len()))
            .collect(),
        None => {
            if ray_count > available.len() {
                return Err(DesignOptError::InvalidInput(
                    "ray count exceeds available starts without replacement".into(),
                ));
            }
            let mut indices: Vec<usize> = (0..available.len()).collect();
            indices.shuffle(rng);
            indices.truncate(ray_count);
            indices
        }
    };
    if indices.len() != ray_count || indices.iter().any(|&i| i >= available.len()) {
        return Err(DesignOptError::InvalidInput(
            "ray start selector returned invalid indices".into(),
        ));
    }
    let starts = Array2::from_shape_fn((ray_count, request.bounds.dimension()), |(i, j)| {
        training.samples[[available[indices[i]], j]]
            .clamp(request.bounds.lower()[j], request.bounds.upper()[j])
    });
    let raw = match &mut callbacks.direction_sampler {
        Some(sampler) => sampler.sample(ray_count, request.bounds.dimension(), rng)?,
        None => Array2::from_shape_fn(starts.dim(), |_| {
            let fraction = rng.random::<f64>();
            (1.0 - fraction) * options.direction_bounds.0 + fraction * options.direction_bounds.1
        }),
    };
    let directions = normalize_directions(raw, starts.dim(), options.vector_norm)?;
    let negative_directions = directions.mapv(|v| -v);
    // Check the box steps of both directions before the first prediction.
    let positive_maximum = box_ray_steps(&starts, &directions, request.bounds)?;
    let negative_maximum = box_ray_steps(&starts, &negative_directions, request.bounds)?;
    let mut predictor = SamplingPredictor {
        request,
        target,
        calls: 0,
        rows: 0,
    };
    // Both directions start at the same rows, and rays drawn with replacement repeat training starts.
    // Equal training rows, and rows that clamp to one point, also share a start row.
    // Predict each distinct start row once (at step zero) and give its membership to every ray from that start.
    let (first_rays, start_of_ray) = distinct_starts(&starts);
    let start_rows = ray_points(
        &starts,
        &directions,
        &first_rays,
        &Array1::zeros(first_rays.len()),
        request.bounds,
    )?;
    let start_states = predictor
        .predict(start_rows.view())?
        .mapv(|value| membership(value, target, exploration));
    let initial = Array1::from_shape_fn(ray_count, |ray| start_states[start_of_ray[ray]]);
    let mut positive = search_rays(
        &mut predictor,
        &starts,
        &directions,
        positive_maximum,
        &initial,
        request.bounds,
        options,
        exploration,
    )?;
    if let Some(history) = &mut positive.history {
        // The shared start query belongs to the history once, before the first positive probe.
        history.insert(
            0,
            SamplingRayIteration {
                phase: SamplingRayPhase::Initial,
                steps: Array1::zeros(first_rays.len()),
                ray_indices: first_rays,
                designs: start_rows,
                membership: start_states,
            },
        );
    }
    let negative = search_rays(
        &mut predictor,
        &starts,
        &negative_directions,
        negative_maximum,
        &initial,
        request.bounds,
        options,
        exploration,
    )?;
    let every_ray: Vec<usize> = (0..ray_count).collect();
    let first = ray_points(
        &starts,
        &directions,
        &every_ray,
        &positive.same_state_steps,
        request.bounds,
    )?;
    let second = ray_points(
        &starts,
        &negative_directions,
        &every_ray,
        &negative.same_state_steps,
        request.bounds,
    )?;
    let fractions = exploration.then(|| Array1::from_shape_fn(ray_count, |_| rng.random::<f64>()));
    let proposals = if let Some(fractions) = &fractions {
        // The weighted sum cannot overflow before its final rounding; second - first can.
        let chord = Array2::from_shape_fn(starts.dim(), |(i, j)| {
            (1.0 - fractions[i]) * first[[i, j]] + fractions[i] * second[[i, j]]
        });
        // The clip below would turn an infinite chord point into a box face, so it raises first.
        if !chord.iter().all(|value| value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "a chord point is not finite, outside the f64 range; rescale the coordinates"
                    .into(),
            ));
        }
        // Rounding can put a chord point one unit in the last place past a box face.
        Array2::from_shape_fn(starts.dim(), |(i, j)| {
            chord[[i, j]].clamp(request.bounds.lower()[j], request.bounds.upper()[j])
        })
    } else {
        ndarray::concatenate(Axis(0), &[first.view(), second.view()])
            .map_err(|error| DesignOptError::InvalidInput(error.to_string()))?
    };
    crate::learning::validate_designs(proposals.view(), request.bounds)?;
    diagnostics.proposed_candidates = proposals.nrows();
    let novel = novel_rows(
        proposals.view(),
        request.evaluation_ledger,
        request.allow_repeated_evaluations,
    )?;
    let candidates = retain_novel(proposals, &novel);
    diagnostics.novel_candidates = candidates.nrows();
    let mut selection = empty_selection(request.bounds.dimension(), exploration);
    let mut selected_membership = None;
    if !candidates.is_empty() {
        let measures = predictor.predict(candidates.view())?;
        let margin = if exploration {
            Array1::from_vec(
                measures
                    .iter()
                    .map(|&value| region_margin(value, target))
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            boundary_margins(&measures, target)?
        };
        let metric = PreparedDistanceMetric::new(
            options.distance_metric.clone(),
            request.bounds.dimension(),
        )?;
        let (eligible, fallback) = if exploration {
            let valid: Vec<usize> = measures
                .iter()
                .enumerate()
                .filter_map(|(i, &value)| membership(value, target, true).then_some(i))
                .collect();
            if valid.is_empty() {
                (vec![largest_margin(&margin)?], true)
            } else {
                (valid, false)
            }
        } else {
            let (eligible, cutoff, fallback) = boundary_cutoff(
                &margin,
                options.minimum_tolerance_cutoff,
                options.maximum_tolerance_cutoff,
            )?;
            diagnostics.boundary_cutoff = Some(cutoff);
            diagnostics.used_closest_boundary_fallback = fallback;
            (eligible, false)
        };
        diagnostics.eligible_candidates = eligible.len();
        let selected = if exploration && fallback {
            eligible[0]
        } else {
            maximin_index(
                training.samples.view(),
                candidates.view(),
                &eligible,
                &metric,
            )?
        };
        selection.designs = candidates.select(Axis(0), &[selected]);
        if exploration {
            selection.used_region_fallback = Some(fallback);
            selected_membership = Some(Array1::from_vec(vec![!fallback]));
        }
        diagnostics.selected_rows = 1;
        if options.retain_candidates {
            diagnostics.candidates = Some(candidates.clone());
            diagnostics.predicted_measures = Some(measures.clone());
            diagnostics.candidate_margins = Some(margin);
            if exploration {
                diagnostics.candidate_membership = Some(Array1::from_iter(
                    measures
                        .iter()
                        .map(|&value| membership(value, target, true)),
                ));
            }
        }
    }
    diagnostics.predictor_calls = predictor.calls;
    diagnostics.predictor_rows = predictor.rows;
    if options.retain_rays || options.retain_history {
        diagnostics.rays = Some(TwoRaySamplingEvidence {
            starts,
            directions,
            positive,
            negative,
            chord_fractions: fractions,
        });
    }
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(LineSearchSamplingResult {
        selection,
        is_in_requested_region: selected_membership,
        diagnostics,
    })
}

/// Count and validate every model prediction without assuming the predictor's public arrays are already valid.
struct SamplingPredictor<'a, 'b> {
    request: &'a CandidateRequest<'b>,
    target: &'a SamplingTarget,
    calls: usize,
    rows: usize,
}

impl SamplingPredictor<'_, '_> {
    /// Return finite selected means for exactly the query rows. Callback and numerical errors propagate.
    /// Only the target output mean is requested, so a model can skip the other outputs and every deviation.
    fn predict(&mut self, designs: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self.calls += 1;
        self.rows += designs.nrows();
        predicted_means(
            self.request.model,
            designs,
            self.target.output,
            "ray prediction rows or selected response width are invalid",
        )
    }
}

/// Predict only the mean of one output for finite query rows, through `predict_mean_selected`.
/// Return one finite mean per query row, or a numerical error with `shape_message` for a malformed result.
/// Samplers that rank boundary or regional margins read no uncertainty, so no deviation is computed.
/// Model input, callback, and numerical errors propagate unchanged.
pub(crate) fn predicted_means(
    model: &dyn crate::SurrogateModel,
    designs: ArrayView2<'_, f64>,
    output: usize,
    shape_message: &str,
) -> Result<Array1<f64>> {
    // A custom model can return any array, so check finiteness as `Prediction` does for every result.
    let mean = Prediction::new(model.predict_mean_selected(designs, &[output])?, None, None)?.mean;
    if mean.dim() != (designs.nrows(), 1) {
        return Err(DesignOptError::Numerical(shape_message.into()));
    }
    Ok(mean.column(0).to_owned())
}

/// Return the first ray of each distinct start and, for each ray, the position of its start in that list.
///
/// Input: the clamped start row of every ray. Output: `(first_rays, start_of_ray)`.
/// Two rays share a start when their start rows are equal bit for bit. Rays from one training row share a start,
/// and so do rays from two training rows with equal coordinates or with coordinates that clamp to the same row.
/// `first_rays` lists, in ray order, the first ray of each distinct start row.
/// Ray `i` starts at the start of ray `first_rays[start_of_ray[i]]`.
fn distinct_starts(starts: &Array2<f64>) -> (Vec<usize>, Vec<usize>) {
    let mut position: HashMap<Vec<u64>, usize> = HashMap::new();
    let mut first_rays = Vec::new();
    let start_of_ray = starts
        .rows()
        .into_iter()
        .enumerate()
        .map(|(ray, row)| {
            let key = row.iter().map(|value| value.to_bits()).collect();
            *position.entry(key).or_insert_with(|| {
                first_rays.push(ray);
                first_rays.len() - 1
            })
        })
        .collect();
    (first_rays, start_of_ray)
}

/// Search a batch of bounded rays by initial bracketing and binary refinement, retaining the initial-state endpoint.
///
/// Inputs: the ray starts and normalized directions, the box step `maximum` of each ray, and the predicted
/// membership `initial` of each start. The caller predicts the starts once for both directions, so this
/// search queries only probe and refinement steps, and its history holds only those queries.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the ray batch, its shared start states, and the search controls explicit."
)]
fn search_rays(
    predictor: &mut SamplingPredictor<'_, '_>,
    starts: &Array2<f64>,
    directions: &Array2<f64>,
    maximum: Array1<f64>,
    initial: &Array1<bool>,
    bounds: &DesignBox,
    options: &LineSearchSamplingOptions,
    exploration: bool,
) -> Result<SamplingRayResult> {
    let count = starts.nrows();
    let indices: Vec<usize> = (0..count).collect();
    let mut history = options.retain_history.then(Vec::new);
    let mut query = |rows: &[usize], steps: &Array1<f64>, phase| -> Result<Array1<bool>> {
        let designs = ray_points(starts, directions, rows, steps, bounds)?;
        let states = predictor
            .predict(designs.view())?
            .mapv(|value| membership(value, predictor.target, exploration));
        if let Some(history) = &mut history {
            history.push(SamplingRayIteration {
                phase,
                ray_indices: rows.to_vec(),
                steps: steps.clone(),
                designs,
                membership: states.clone(),
            });
        }
        Ok(states)
    };
    let mut low = Array1::zeros(count);
    let mut high = maximum.mapv(|maximum| match options.first_search {
        RaySearchStrategy::Bracketing => {
            let fraction = 2.0_f64.powi(-(options.maximum_line_search_iterations.min(1074) as i32));
            let step = maximum * fraction;
            if step == 0.0 && maximum > 0.0 {
                f64::from_bits(1).min(maximum)
            } else {
                step
            }
        }
        RaySearchStrategy::Linear => maximum / options.maximum_line_search_iterations as f64,
        RaySearchStrategy::None => maximum,
    });
    let current = query(&indices, &high, SamplingRayPhase::Probe)?;
    let mut found: Vec<bool> = (0..count).map(|i| initial[i] != current[i]).collect();
    for _ in 0..options.maximum_line_search_iterations {
        let active: Vec<usize> = (0..count)
            .filter(|&i| !found[i] && high[i] < maximum[i])
            .collect();
        if active.is_empty() {
            break;
        }
        for &i in &active {
            low[i] = high[i];
            high[i] = match options.first_search {
                RaySearchStrategy::Bracketing => high[i] + high[i].min(maximum[i] - high[i]),
                RaySearchStrategy::Linear => (high[i]
                    + maximum[i] / options.maximum_line_search_iterations as f64)
                    .min(maximum[i]),
                RaySearchStrategy::None => maximum[i],
            };
        }
        let states = query(
            &active,
            &high.select(Axis(0), &active),
            SamplingRayPhase::Probe,
        )?;
        for (k, &i) in active.iter().enumerate() {
            found[i] = states[k] != initial[i];
        }
    }
    let mut termination = vec![SamplingRayTermination::NoSampledChange; count];
    for i in 0..count {
        if found[i] {
            termination[i] = SamplingRayTermination::RefinementLimit;
        } else {
            low[i] = maximum[i];
            high[i] = maximum[i];
        }
    }
    let mut refining = found.clone();
    for _ in 0..options.maximum_line_search_iterations {
        let mut active = Vec::new();
        let mut middle = Vec::new();
        for i in 0..count {
            if !refining[i] {
                continue;
            }
            if options
                .step_tolerance
                .is_some_and(|tolerance| high[i] - low[i] <= tolerance)
            {
                termination[i] = SamplingRayTermination::StepTolerance;
                refining[i] = false;
                continue;
            }
            let step = low[i] + 0.5 * (high[i] - low[i]);
            if step == low[i] || step == high[i] {
                termination[i] = SamplingRayTermination::FloatingPointResolution;
                refining[i] = false;
                continue;
            }
            active.push(i);
            middle.push(step);
        }
        if active.is_empty() {
            break;
        }
        let middle = Array1::from_vec(middle);
        let states = query(&active, &middle, SamplingRayPhase::Refinement)?;
        for (k, &i) in active.iter().enumerate() {
            if states[k] == initial[i] {
                low[i] = middle[k];
            } else {
                high[i] = middle[k];
            }
        }
    }
    let changed = (0..count).map(|i| found[i].then_some(high[i])).collect();
    Ok(SamplingRayResult {
        initial_membership: initial.clone(),
        same_state_steps: low,
        changed_state_steps: changed,
        box_boundary_steps: maximum,
        termination,
        history,
    })
}

/// Validate finite retained observations, proposal ledger, region settings, and numerical search controls before callbacks run.
fn validate_sampling(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    ray_count: usize,
    options: &LineSearchSamplingOptions,
    exploration: bool,
) -> Result<()> {
    let data = request
        .model
        .training_data()
        .ok_or_else(crate::protocol::unfitted)?;
    if ray_count == 0
        || data.samples.nrows() == 0
        || data.samples.ncols() != request.bounds.dimension()
        || data.samples.nrows() != data.measures.nrows()
        || target.output >= data.measures.ncols()
        || !data
            .samples
            .iter()
            .chain(data.measures.iter())
            .all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput("ray count and finite retained observations must match the proposal domain and selected output".into()));
    }
    if target.lower.is_some_and(f64::is_nan)
        || target.upper.is_some_and(f64::is_nan)
        || target
            .lower
            .zip(target.upper)
            .is_some_and(|(lo, hi)| lo > hi)
        || (exploration && target.lower.is_none() && target.upper.is_none())
    {
        return Err(DesignOptError::InvalidInput(
            "sampling target needs ordered non-NaN limits and exploration needs at least one side"
                .into(),
        ));
    }
    if options.vector_norm.is_nan()
        || options.vector_norm < 1.0
        || options.maximum_line_search_iterations == 0
        || options
            .step_tolerance
            .is_some_and(|t| !t.is_finite() || t <= 0.0)
        || !options.direction_bounds.0.is_finite()
        || !options.direction_bounds.1.is_finite()
        || options.direction_bounds.0 >= options.direction_bounds.1
    {
        return Err(DesignOptError::InvalidInput(
            "ray norm, search allowance, tolerance, and direction interval are invalid".into(),
        ));
    }
    if !exploration
        && (!options.minimum_tolerance_cutoff.is_finite()
            || options.minimum_tolerance_cutoff <= 0.0
            || !options.maximum_tolerance_cutoff.is_finite()
            || options.maximum_tolerance_cutoff < options.minimum_tolerance_cutoff)
    {
        return Err(DesignOptError::InvalidInput(
            "boundary cutoffs must be positive, finite, and ordered".into(),
        ));
    }
    novel_rows(
        Array2::zeros((0, request.bounds.dimension())).view(),
        request.evaluation_ledger,
        request.allow_repeated_evaluations,
    )?;
    PreparedDistanceMetric::new(options.distance_metric.clone(), request.bounds.dimension())?;
    Ok(())
}

/// Normalize finite nonzero direction rows after dividing by their largest magnitude, preserving extreme-scale rays.
fn normalize_directions(
    mut directions: Array2<f64>,
    shape: (usize, usize),
    power: f64,
) -> Result<Array2<f64>> {
    if directions.dim() != shape || !directions.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "direction sampler must return finite rows matching ray starts".into(),
        ));
    }
    for mut row in directions.rows_mut() {
        let magnitude = row.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if magnitude == 0.0 {
            return Err(DesignOptError::InvalidInput(
                "direction sampler returned a zero ray".into(),
            ));
        }
        row.mapv_inplace(|v| v / magnitude);
        let norm = if power == f64::INFINITY {
            1.0
        } else {
            row.iter()
                .map(|v| v.abs().powf(power))
                .sum::<f64>()
                .powf(1.0 / power)
        };
        row.mapv_inplace(|v| v / norm);
    }
    Ok(directions)
}

/// Return the first nonnegative box-boundary step on each normalized ray. Unrepresentable steps are numerical failures.
fn box_ray_steps(
    starts: &Array2<f64>,
    directions: &Array2<f64>,
    bounds: &DesignBox,
) -> Result<Array1<f64>> {
    let steps = Array1::from_shape_fn(starts.nrows(), |i| {
        (0..starts.ncols())
            .filter_map(|j| {
                let direction = directions[[i, j]];
                if direction == 0.0 {
                    None
                } else {
                    Some(if direction > 0.0 {
                        (bounds.upper()[j] - starts[[i, j]]) / direction
                    } else {
                        (starts[[i, j]] - bounds.lower()[j]) / -direction
                    })
                }
            })
            .fold(f64::INFINITY, f64::min)
    });
    if !steps.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(DesignOptError::Numerical(
            "bounded ray step exceeds finite numerical range".into(),
        ));
    }
    Ok(steps)
}

/// Form the bounded point `start + step * direction` of each listed ray in one pass over the coordinates.
/// Row `k` of the result belongs to ray `rays[k]` and uses `steps[k]`. Each coordinate is one fused multiply-add.
/// Clip the final roundoff to the finite inclusive box bounds.
/// Return a numerical error when any coordinate is not finite. The check precedes the clip, so a clip cannot hide it.
fn ray_points(
    starts: &Array2<f64>,
    directions: &Array2<f64>,
    rays: &[usize],
    steps: &Array1<f64>,
    bounds: &DesignBox,
) -> Result<Array2<f64>> {
    let mut points = Array2::zeros((rays.len(), starts.ncols()));
    for (k, &ray) in rays.iter().enumerate() {
        for j in 0..starts.ncols() {
            let value = directions[[ray, j]].mul_add(steps[k], starts[[ray, j]]);
            if !value.is_finite() {
                return Err(DesignOptError::Numerical(
                    "ray coordinates are not finite".into(),
                ));
            }
            points[[k, j]] = value.clamp(bounds.lower()[j], bounds.upper()[j]);
        }
    }
    Ok(points)
}

/// Apply the membership rule of [`SamplingTarget`] to one finite response.
pub(crate) fn membership(value: f64, target: &SamplingTarget, exploration: bool) -> bool {
    if exploration {
        match (target.lower, target.upper) {
            (Some(lo), Some(hi)) => value >= lo && value <= hi,
            (None, Some(hi)) => value > hi,
            (Some(lo), None) => value < lo,
            (None, None) => false,
        }
    } else {
        value >= target.lower.unwrap_or(f64::NEG_INFINITY)
            && value <= target.upper.unwrap_or(f64::INFINITY)
    }
}

/// Return positive interior or negative exterior response distance. One-sided boundary points have zero margin and remain outside.
/// Reject overflow in the selected finite response difference. Explicit infinite limits can produce legitimate infinite margins.
pub(crate) fn region_margin(value: f64, target: &SamplingTarget) -> Result<f64> {
    let checked = |margin: f64, limit: f64| {
        if !value.is_finite() || margin.is_nan() || (limit.is_finite() && !margin.is_finite()) {
            Err(DesignOptError::Numerical(
                "finite regional response distance exceeds numerical range".into(),
            ))
        } else {
            Ok(margin)
        }
    };
    match (target.lower, target.upper) {
        (Some(lo), Some(hi)) => {
            let lower_margin = value - lo;
            let upper_margin = hi - value;
            // An overflowing distant side does not invalidate a finite nearer side.
            if lower_margin <= upper_margin {
                checked(lower_margin, lo)
            } else {
                checked(upper_margin, hi)
            }
        }
        (None, Some(hi)) => checked(value - hi, hi),
        (Some(lo), None) => checked(lo - value, lo),
        (None, None) => Ok(f64::NEG_INFINITY),
    }
}

/// Return the boundary margins of [`SamplingTarget`]: distances to the nearer limit, divided by the scale.
pub(crate) fn boundary_margins(
    measures: &Array1<f64>,
    target: &SamplingTarget,
) -> Result<Array1<f64>> {
    let lower = target.lower.unwrap_or(f64::NEG_INFINITY);
    let upper = target.upper.unwrap_or(f64::INFINITY);
    let span = upper - lower;
    let scale = [span, upper.abs(), lower.abs(), 1.0]
        .into_iter()
        .find(|v| v.is_finite() && *v > 0.0)
        .expect("unit scale is valid");
    let distance = |value: f64, limit: f64| {
        let difference = (value - limit).abs();
        if difference.is_finite() {
            difference / scale
        } else if value.is_finite() && limit.is_finite() {
            (value / scale - limit / scale).abs()
        } else {
            f64::INFINITY
        }
    };
    let margins = measures.mapv(|value| distance(value, lower).min(distance(value, upper)));
    if !margins.iter().any(|v| v.is_finite() && *v >= 0.0) {
        return Err(DesignOptError::InvalidInput(
            "no candidate has a finite nonnegative boundary margin".into(),
        ));
    }
    Ok(margins)
}

/// Grow the boundary cutoff tenfold from `minimum` to `maximum`; keep the nearest margin if the maximum admits none.
pub(crate) fn boundary_cutoff(
    margins: &Array1<f64>,
    minimum: f64,
    maximum: f64,
) -> Result<(Vec<usize>, f64, bool)> {
    let valid: Vec<usize> = (0..margins.len())
        .filter(|&i| margins[i].is_finite() && margins[i] >= 0.0)
        .collect();
    if valid.is_empty() {
        return Err(DesignOptError::Numerical(
            "boundary candidates have no finite nonnegative margin".into(),
        ));
    }
    let mut cutoff = minimum;
    loop {
        let eligible: Vec<usize> = valid
            .iter()
            .copied()
            .filter(|&i| margins[i] <= cutoff)
            .collect();
        if !eligible.is_empty() {
            return Ok((eligible, cutoff, false));
        }
        if cutoff >= maximum {
            break;
        }
        cutoff = (10.0 * cutoff).min(maximum);
    }
    let closest = *valid
        .iter()
        .min_by(|&&a, &&b| margins[a].total_cmp(&margins[b]))
        .expect("nonempty valid margins");
    Ok((vec![closest], cutoff, true))
}

/// Choose the largest signed regional margin, retaining the first tie and rejecting undefined arithmetic.
pub(crate) fn largest_margin(margins: &Array1<f64>) -> Result<usize> {
    if margins.is_empty() || margins.iter().any(|v| v.is_nan()) {
        return Err(DesignOptError::Numerical(
            "regional prediction margins are undefined".into(),
        ));
    }
    let mut selected = 0;
    for i in 1..margins.len() {
        if margins[i] > margins[selected] {
            selected = i;
        }
    }
    Ok(selected)
}

/// Maximize exact nearest-observation distance under the prepared core metric, with bounded temporary memory.
/// Inputs are finite training rows, finite candidate rows of the same width, and nonempty eligible candidate indices.
/// Return the first eligible index with the strictly largest nearest-training distance.
///
/// The scan of one candidate stops when its running nearest distance falls to the best nearest distance so far.
/// The running distance only decreases, and selection needs a strictly larger value, so that candidate cannot win.
/// This early exit is a branch-and-bound step: the selected index is the same as with complete scans.
/// A distance error on a training row that the shortened scan does not visit is not raised.
pub(crate) fn maximin_index(
    training: ArrayView2<'_, f64>,
    candidates: ArrayView2<'_, f64>,
    eligible: &[usize],
    metric: &PreparedDistanceMetric,
) -> Result<usize> {
    let mut selected: Option<(usize, f64)> = None;
    for &i in eligible {
        let mut nearest = f64::INFINITY;
        for observation in training.rows() {
            nearest = nearest.min(metric.distance(candidates.row(i), observation)?);
            if selected.is_some_and(|(_, best)| nearest <= best) {
                break;
            }
        }
        if selected.is_none_or(|(_, distance)| nearest > distance) {
            selected = Some((i, nearest));
        }
    }
    selected.map(|(index, _)| index).ok_or_else(|| {
        DesignOptError::InvalidInput("maximin selection requires an eligible candidate".into())
    })
}

/// Return no fabricated score, optimizer result, or region membership when no novel proposal remains.
pub(crate) fn empty_selection(dimension: usize, exploration: bool) -> CandidateSelection {
    CandidateSelection {
        designs: Array2::zeros((0, dimension)),
        acquisition: None,
        candidates: None,
        candidate_acquisition: None,
        optimizer_result: None,
        used_region_fallback: exploration.then_some(false),
    }
}
