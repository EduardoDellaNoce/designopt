//! Random-pool boundary and exploration samplers: [`sample_limit_random`] and [`sample_exploration_random`].

use crate::learning::retain_novel;
use crate::sampling::{
    boundary_cutoff, boundary_margins, empty_selection, largest_margin, maximin_index, membership,
    predicted_means, region_margin,
};
use crate::{CandidateRequest, CandidateSelection, CandidateStrategy, SamplingTarget, novel_rows};
use designopt_core::{
    DesignBox, DesignOptError, DistanceMetric, PreparedDistanceMetric, Result, sample_box,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::RngCore;
use std::time::Instant;

/// Custom sampler of designs in a box, for example a space-filling design. Closures with the signature of
/// [`BoxSamplingFunction::sample`] implement it.
pub trait BoxSamplingFunction {
    /// Return exactly `count` finite rows inside the closed box `bounds`, with one column per coordinate.
    ///
    /// # Errors
    ///
    /// The error that stops the caller.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>>;
}

impl<F> BoxSamplingFunction for F
where
    F: FnMut(&DesignBox, usize, &mut dyn RngCore) -> Result<Array2<f64>>,
{
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>> {
        self(bounds, count, rng)
    }
}

/// Draw `count` designs uniformly in the closed box `bounds`. A coordinate with equal bounds keeps its value.
///
/// # Errors
///
/// The errors of the core box sampler.
pub fn uniform_design_box_sampler(
    bounds: &DesignBox,
    count: usize,
    mut rng: &mut dyn RngCore,
) -> Result<Array2<f64>> {
    sample_box(bounds, count, &mut rng)
}

/// Options of the random-pool samplers.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionalPoolOptions {
    /// Growth of the sampling box on each side, as a fraction of the side lengths of the bounds, finite and
    /// nonnegative. Default: `0.1`. The grown box stays inside the bounds.
    pub region_growth_rate: f64,
    /// First boundary-margin cutoff of limit sampling, finite and positive. Default: `1e-6`.
    /// The cutoff rule is that of [`LineSearchSamplingOptions::minimum_tolerance_cutoff`](crate::LineSearchSamplingOptions::minimum_tolerance_cutoff).
    pub minimum_tolerance_cutoff: f64,
    /// Largest boundary-margin cutoff of limit sampling, finite and not below the minimum. Default: `1e-1`.
    pub maximum_tolerance_cutoff: f64,
    /// Metric of the maximin distance, in design coordinates. Default: [`DistanceMetric::Euclidean`].
    pub distance_metric: DistanceMetric,
    /// Keep the pool, the novel candidates, their predictions, and their margins. Default: `false`.
    pub retain_candidates: bool,
}

impl Default for RegionalPoolOptions {
    fn default() -> Self {
        Self {
            region_growth_rate: 0.1,
            minimum_tolerance_cutoff: 1e-6,
            maximum_tolerance_cutoff: 1e-1,
            distance_metric: DistanceMetric::Euclidean,
            retain_candidates: false,
        }
    }
}

/// Kind of region sampling. The membership rules are those of [`SamplingTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionalSamplingMode {
    /// Sample near the boundary of the limit interval.
    Limit,
    /// Sample inside the region.
    Exploration,
}

/// Work and optional evidence of one random-pool sampler call.
///
/// The margins are response distances ([`SamplingTarget`]), not acquisition values.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionalSamplingDiagnostics {
    /// Response column and limits.
    pub target: SamplingTarget,
    /// Kind of sampling.
    pub mode: RegionalSamplingMode,
    /// Options of the call.
    pub effective_options: RegionalPoolOptions,
    /// Grown box that the pool was drawn in.
    pub sampling_region: DesignBox,
    /// Pool size; `0` for a request of zero designs.
    pub proposed_candidates: usize,
    /// Candidates after the novelty filter.
    pub novel_candidates: usize,
    /// Candidates that the cutoff or the region admitted to the maximin choice.
    pub eligible_candidates: usize,
    /// Selected designs, `0` or `1`.
    pub selected_rows: usize,
    /// Predictor calls, `0` or `1`.
    pub predictor_calls: usize,
    /// Predicted rows.
    pub predictor_rows: usize,
    /// No training row was in the region, so the sampling box covers all training rows.
    pub used_all_training_region: bool,
    /// Final boundary-margin cutoff of limit sampling; `None` for exploration or without a novel candidate.
    pub boundary_cutoff: Option<f64>,
    /// No candidate met the largest cutoff, so limit sampling selected the closest candidate.
    pub used_closest_boundary_fallback: bool,
    /// Full pool, with [`RegionalPoolOptions::retain_candidates`].
    pub proposals: Option<Array2<f64>>,
    /// Novel candidates, with the same option.
    pub candidates: Option<Array2<f64>>,
    /// Predicted target response of each novel candidate, with the same option.
    pub predicted_measures: Option<Array1<f64>>,
    /// Boundary margin of each novel candidate, or its regional margin for exploration, with the same option.
    pub candidate_margins: Option<Array1<f64>>,
    /// Predicted region membership of each novel candidate, with the same option; exploration only.
    pub candidate_membership: Option<Array1<bool>>,
    /// Wall-clock time of the call, in seconds.
    pub elapsed_seconds: f64,
}

/// Selection and diagnostics of one random-pool sampler call.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionalSamplingResult {
    /// Selected design, at most one row.
    pub selection: CandidateSelection,
    /// Exploration with a selected design only: whether the prediction puts it in the region. `false` marks the
    /// fallback. It describes the prediction, not the unevaluated response.
    pub is_in_requested_region: Option<Array1<bool>>,
    /// Work and evidence of the call.
    pub diagnostics: RegionalSamplingDiagnostics,
}

/// [`CandidateStrategy`] of the random-pool samplers. Each call proposes at most one design.
pub struct RegionalPoolStrategy<'a> {
    /// Response column and limits.
    pub target: SamplingTarget,
    /// Kind of sampling.
    pub mode: RegionalSamplingMode,
    /// Positive pool size.
    pub candidate_count: usize,
    /// Sampler options.
    pub options: RegionalPoolOptions,
    /// Pool sampler. `None` draws uniformly.
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    /// Diagnostics of the last successful call.
    pub last_diagnostics: Option<RegionalSamplingDiagnostics>,
    /// [`RegionalSamplingResult::is_in_requested_region`] of the last successful call.
    pub last_membership: Option<Array1<bool>>,
}

impl RegionalPoolStrategy<'_> {
    /// Create the strategy with default options. The first selection validates the settings.
    pub fn new(target: SamplingTarget, candidate_count: usize, mode: RegionalSamplingMode) -> Self {
        Self {
            target,
            mode,
            candidate_count,
            options: RegionalPoolOptions::default(),
            sampler: None,
            last_diagnostics: None,
            last_membership: None,
        }
    }
}

impl CandidateStrategy for RegionalPoolStrategy<'_> {
    /// Run the sampler of `mode` and keep its diagnostics and membership label.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let sampler = self
            .sampler
            .as_mut()
            .map(|sampler| &mut **sampler as &mut dyn BoxSamplingFunction);
        let result = match self.mode {
            RegionalSamplingMode::Limit => sample_limit_random(
                request,
                &self.target,
                self.candidate_count,
                &self.options,
                sampler,
                rng,
            )?,
            RegionalSamplingMode::Exploration => sample_exploration_random(
                request,
                &self.target,
                self.candidate_count,
                &self.options,
                sampler,
                rng,
            )?,
        };
        self.last_diagnostics = Some(result.diagnostics);
        self.last_membership = result.is_in_requested_region;
        Ok(result.selection)
    }
}

/// Propose one novel design near the boundary of the predicted limit interval, from a random pool.
///
/// The sampling box is the bounding box of the training designs inside the interval of [`SamplingTarget`] (all
/// training designs when none is inside), clipped to the bounds and grown by
/// [`RegionalPoolOptions::region_growth_rate`]. The sampler draws `candidate_count` designs in it, removes repeated
/// designs, predicts the target response once per candidate, keeps the candidates within the boundary-margin
/// cutoff, and selects the one farthest from its nearest training design (the maximin choice). The model needs no
/// uncertainty. `candidate_count` is positive; `None` uses [`default_candidate_count`](crate::default_candidate_count).
/// A request for zero designs returns an empty selection without a draw.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid options, limits, or training data, a zero count, or a pool that
/// is not `candidate_count` finite rows inside the sampling box. [`DesignOptError::Numerical`] for a margin outside
/// the `f64` range. Model and sampler errors propagate.
pub fn sample_limit_random(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    candidate_count: impl Into<Option<usize>>,
    options: &RegionalPoolOptions,
    sampler: Option<&mut dyn BoxSamplingFunction>,
    rng: &mut dyn RngCore,
) -> Result<RegionalSamplingResult> {
    let candidate_count = crate::sampling::resolve_candidate_count(
        candidate_count.into(),
        request.bounds.dimension(),
    )?;
    sample_regional_pool(
        request,
        target,
        candidate_count,
        options,
        sampler,
        rng,
        RegionalSamplingMode::Limit,
    )
}

/// Propose one novel design inside the predicted region, from a random pool.
///
/// The pool is drawn as in [`sample_limit_random`], from the training designs inside the region of
/// [`SamplingTarget`]. Among the novel candidates inside the predicted region, the sampler selects the one
/// farthest from its nearest training design. If no candidate is inside, it selects the candidate with the
/// largest regional margin and marks the fallback in [`CandidateSelection::used_region_fallback`] and
/// [`RegionalSamplingResult::is_in_requested_region`].
///
/// # Errors
///
/// As [`sample_limit_random`], and [`DesignOptError::InvalidInput`] for a target without a limit.
pub fn sample_exploration_random(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    candidate_count: impl Into<Option<usize>>,
    options: &RegionalPoolOptions,
    sampler: Option<&mut dyn BoxSamplingFunction>,
    rng: &mut dyn RngCore,
) -> Result<RegionalSamplingResult> {
    let candidate_count = crate::sampling::resolve_candidate_count(
        candidate_count.into(),
        request.bounds.dimension(),
    )?;
    sample_regional_pool(
        request,
        target,
        candidate_count,
        options,
        sampler,
        rng,
        RegionalSamplingMode::Exploration,
    )
}

/// Prepare a bounded observed region, then preserve the distinct cutoff and predicted-region ranking decisions.
fn sample_regional_pool(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    candidate_count: usize,
    options: &RegionalPoolOptions,
    sampler: Option<&mut dyn BoxSamplingFunction>,
    rng: &mut dyn RngCore,
    mode: RegionalSamplingMode,
) -> Result<RegionalSamplingResult> {
    let started = Instant::now();
    let exploration = mode == RegionalSamplingMode::Exploration;
    validate_regional_request(request, target, exploration, false)?;
    if candidate_count == 0
        || !options.region_growth_rate.is_finite()
        || options.region_growth_rate < 0.0
        || (!exploration
            && (!options.minimum_tolerance_cutoff.is_finite()
                || options.minimum_tolerance_cutoff <= 0.0
                || !options.maximum_tolerance_cutoff.is_finite()
                || options.maximum_tolerance_cutoff < options.minimum_tolerance_cutoff))
    {
        return Err(DesignOptError::InvalidInput(
            "regional pool count, growth, or boundary cutoffs are invalid".into(),
        ));
    }
    let metric =
        PreparedDistanceMetric::new(options.distance_metric.clone(), request.bounds.dimension())?;
    let data = request
        .model
        .training_data()
        .ok_or_else(crate::protocol::unfitted)?;
    let appropriate: Vec<usize> = (0..data.samples.nrows())
        .filter(|&i| membership(data.measures[[i, target.output]], target, exploration))
        .collect();
    let used_all = appropriate.is_empty();
    let rows: Vec<usize> = if used_all {
        (0..data.samples.nrows()).collect()
    } else {
        appropriate
    };
    let region = grown_training_box(
        data.samples.select(Axis(0), &rows).view(),
        request.bounds,
        options.region_growth_rate,
    )?;
    let mut diagnostics = RegionalSamplingDiagnostics {
        target: target.clone(),
        mode,
        effective_options: options.clone(),
        sampling_region: region.clone(),
        proposed_candidates: 0,
        novel_candidates: 0,
        eligible_candidates: 0,
        selected_rows: 0,
        predictor_calls: 0,
        predictor_rows: 0,
        used_all_training_region: used_all,
        boundary_cutoff: None,
        used_closest_boundary_fallback: false,
        proposals: None,
        candidates: None,
        predicted_measures: None,
        candidate_margins: None,
        candidate_membership: None,
        elapsed_seconds: 0.0,
    };
    let mut selection = empty_selection(request.bounds.dimension(), exploration);
    let mut selected_membership = None;
    if request.requested_count != 0 {
        let proposals = match sampler {
            Some(sampler) => sampler.sample(&region, candidate_count, rng)?,
            None => uniform_design_box_sampler(&region, candidate_count, rng)?,
        };
        validate_sampled_pool(proposals.view(), &region, candidate_count)?;
        diagnostics.proposed_candidates = proposals.nrows();
        let novel = novel_rows(
            proposals.view(),
            request.evaluation_ledger,
            request.allow_repeated_evaluations,
        )?;
        // Retained diagnostics keep both arrays. Otherwise an all-novel pool becomes the candidates without a copy.
        let candidates = if options.retain_candidates {
            let candidates = proposals.select(Axis(0), &novel);
            diagnostics.proposals = Some(proposals);
            diagnostics.candidates = Some(candidates.clone());
            candidates
        } else {
            retain_novel(proposals, &novel)
        };
        diagnostics.novel_candidates = candidates.nrows();
        if candidates.nrows() != 0 {
            diagnostics.predictor_calls += 1;
            diagnostics.predictor_rows += candidates.nrows();
            // Margins and maximin read only the target mean, so no other output or deviation is predicted.
            let measures = predicted_means(
                request.model,
                candidates.view(),
                target.output,
                "regional pool prediction rows or output width are invalid",
            )?;
            let margins = if exploration {
                Array1::from_vec(
                    measures
                        .iter()
                        .map(|&value| region_margin(value, target))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                boundary_margins(&measures, target)?
            };
            let (eligible, fallback) = if exploration {
                let valid: Vec<usize> = measures
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &value)| membership(value, target, true).then_some(i))
                    .collect();
                if valid.is_empty() {
                    (vec![largest_margin(&margins)?], true)
                } else {
                    (valid, false)
                }
            } else {
                let (eligible, cutoff, fallback) = boundary_cutoff(
                    &margins,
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
                maximin_index(data.samples.view(), candidates.view(), &eligible, &metric)?
            };
            selection.designs = candidates.select(Axis(0), &[selected]);
            diagnostics.selected_rows = 1;
            if exploration {
                selection.used_region_fallback = Some(fallback);
                selected_membership = Some(Array1::from_vec(vec![!fallback]));
            }
            if options.retain_candidates {
                if exploration {
                    diagnostics.candidate_membership =
                        Some(measures.mapv(|value| membership(value, target, true)));
                }
                diagnostics.predicted_measures = Some(measures);
                diagnostics.candidate_margins = Some(margins);
            }
        }
    }
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(RegionalSamplingResult {
        selection,
        is_in_requested_region: selected_membership,
        diagnostics,
    })
}

/// Validate finite training data and the target. Optimal exploration can permit a target without a limit.
pub(crate) fn validate_regional_request(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    exploration: bool,
    allow_empty_region: bool,
) -> Result<()> {
    let data = request
        .model
        .training_data()
        .ok_or_else(crate::protocol::unfitted)?;
    if data.samples.nrows() == 0
        || data.samples.ncols() != request.bounds.dimension()
        || data.measures.nrows() != data.samples.nrows()
        || target.output >= data.measures.ncols()
        || !data
            .samples
            .iter()
            .chain(data.measures.iter())
            .all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput("regional sampling requires aligned finite observations matching the domain and selected output".into()));
    }
    if target.lower.is_some_and(f64::is_nan)
        || target.upper.is_some_and(f64::is_nan)
        || target
            .lower
            .zip(target.upper)
            .is_some_and(|(lo, hi)| lo > hi)
        || (exploration && !allow_empty_region && target.lower.is_none() && target.upper.is_none())
    {
        return Err(DesignOptError::InvalidInput("regional limits must be ordered and non-NaN; random exploration needs at least one side".into()));
    }
    novel_rows(
        Array2::zeros((0, request.bounds.dimension())).view(),
        request.evaluation_ledger,
        request.allow_repeated_evaluations,
    )?;
    Ok(())
}

/// Clip observed bounding coordinates into the proposal box, then grow within it. Historical rows remain unchanged.
fn grown_training_box(
    points: ArrayView2<'_, f64>,
    bounds: &DesignBox,
    rate: f64,
) -> Result<DesignBox> {
    let lower = Array1::from_shape_fn(points.ncols(), |j| {
        points
            .column(j)
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .clamp(bounds.lower()[j], bounds.upper()[j])
    });
    let upper = Array1::from_shape_fn(points.ncols(), |j| {
        points
            .column(j)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(bounds.lower()[j], bounds.upper()[j])
    });
    DesignBox::new(lower, upper)?.grow(bounds, rate)
}

/// Require exactly the requested finite bounded pool before invoking a predictor or optimizer.
pub(crate) fn validate_sampled_pool(
    samples: ArrayView2<'_, f64>,
    bounds: &DesignBox,
    count: usize,
) -> Result<()> {
    if samples.dim() != (count, bounds.dimension())
        || !samples.iter().all(|v| v.is_finite())
        || !bounds.contains(samples)?.iter().all(|inside| *inside)
    {
        return Err(DesignOptError::InvalidInput(
            "box sampler must return exactly the requested finite in-box rows".into(),
        ));
    }
    Ok(())
}
