//! Regional random-pool sampling with source-compatible response cutoffs and maximin selection.

use crate::sampling::{
    boundary_cutoff, boundary_margins, empty_selection, largest_margin, maximin_index, membership,
    region_margin,
};
use crate::{
    CandidateRequest, CandidateSelection, CandidateStrategy, Prediction, SamplingTarget, novel_rows,
};
use designopt_core::{
    DesignBox, DesignOptError, DistanceMetric, PreparedDistanceMetric, Result, sample_box,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::RngCore;
use std::time::Instant;

/// Mutable bounded-design sampler. Capture typed collaborator settings in the callback instead of untyped keyword maps.
pub trait BoxSamplingFunction {
    /// Return exactly `count` finite rows inside the supplied inclusive box, with one column per coordinate.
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

/// Draw uniform bounded rows with the core sampler and caller-owned random stream. Fixed coordinates remain fixed.
pub fn uniform_design_box_sampler(
    bounds: &DesignBox,
    count: usize,
    mut rng: &mut dyn RngCore,
) -> Result<Array2<f64>> {
    sample_box(bounds, count, &mut rng)
}

/// Regional pool controls. Growth is a fraction of proposal-box side lengths, applied after projecting observed bounds.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionalPoolOptions {
    pub region_growth_rate: f64,
    pub minimum_tolerance_cutoff: f64,
    pub maximum_tolerance_cutoff: f64,
    pub distance_metric: DistanceMetric,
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

/// Source regional request mode. Exploration uses strict one-sided exterior membership; limit sampling uses an inclusive interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionalSamplingMode {
    Limit,
    Exploration,
}

/// Actual random-pool work and optional predictions. Stored margins are response distances, not acquisition scores.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionalSamplingDiagnostics {
    pub target: SamplingTarget,
    pub mode: RegionalSamplingMode,
    pub effective_options: RegionalPoolOptions,
    pub sampling_region: DesignBox,
    pub proposed_candidates: usize,
    pub novel_candidates: usize,
    pub eligible_candidates: usize,
    pub selected_rows: usize,
    pub predictor_calls: usize,
    pub predictor_rows: usize,
    pub used_all_training_region: bool,
    pub boundary_cutoff: Option<f64>,
    pub used_closest_boundary_fallback: bool,
    pub proposals: Option<Array2<f64>>,
    pub candidates: Option<Array2<f64>>,
    pub predicted_measures: Option<Array1<f64>>,
    pub candidate_margins: Option<Array1<f64>>,
    pub candidate_membership: Option<Array1<bool>>,
    pub elapsed_seconds: f64,
}

/// Existing selection plus explicit selected regional membership and random-pool work. Empty pools have no selected labels.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionalSamplingResult {
    pub selection: CandidateSelection,
    pub is_in_requested_region: Option<Array1<bool>>,
    pub diagnostics: RegionalSamplingDiagnostics,
}

/// Replaceable regional random-pool strategy. It proposes at most one design and retains the last successful diagnostics.
pub struct RegionalPoolStrategy<'a> {
    pub target: SamplingTarget,
    pub mode: RegionalSamplingMode,
    pub candidate_count: usize,
    pub options: RegionalPoolOptions,
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    pub last_diagnostics: Option<RegionalSamplingDiagnostics>,
    pub last_membership: Option<Array1<bool>>,
}

impl RegionalPoolStrategy<'_> {
    /// Construct a boundary or regional strategy with explicit target and positive pool count. Settings validate before sampling.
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
    /// Run the selected source regional algorithm and retain independent membership and prediction counts.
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

/// Sample a grown observed interval region, filter repeats, and select maximin among points near either response limit.
/// Expand the normalized cutoff tenfold, then explicitly report a closest-boundary fallback when the maximum misses every point.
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

/// Sample a grown observed response region, filter repeats, then maximize nearest-training distance among predicted regional members.
/// If no eligible point belongs, choose the largest signed regional margin and report outside-region membership and fallback.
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
        let candidates = proposals.select(Axis(0), &novel);
        diagnostics.novel_candidates = candidates.nrows();
        if options.retain_candidates {
            diagnostics.proposals = Some(proposals);
            diagnostics.candidates = Some(candidates.clone());
        }
        if candidates.nrows() != 0 {
            diagnostics.predictor_calls += 1;
            diagnostics.predictor_rows += candidates.nrows();
            let prediction = request.model.predict(candidates.view())?;
            let prediction = Prediction::new(
                prediction.mean,
                prediction.standard_deviation,
                prediction.uncertainty_kind,
            )?;
            if prediction.mean.nrows() != candidates.nrows()
                || target.output >= prediction.mean.ncols()
            {
                return Err(DesignOptError::Numerical(
                    "regional pool prediction rows or output width are invalid".into(),
                ));
            }
            let measures = prediction.mean.column(target.output).to_owned();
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

/// Validate finite retained arrays and a selected output. Optimized exploration can explicitly permit an empty requested region.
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
