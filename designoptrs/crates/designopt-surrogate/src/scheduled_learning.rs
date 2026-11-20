//! Per-output top-down request scheduling with combined limits, individual limits, and exterior exploration.
//!
//! Every request shares the same pre-round model and ledger. The workflow runner applies joint novelty and budgets afterwards.
//! [`crate::TopDownModelType`] gives a matched default model and a regional selector for both selector slots.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::learning::retain_novel;
use crate::sampling::membership;
use crate::validation::validate_prediction_width;
use crate::{
    CandidateRequest, CandidateSelection, LearningWorkflowSelection, LearningWorkflowStrategy,
    Prediction, RegionalSamplingMode, ResponseLimits, SamplingTarget,
    gaussian_straddle_acquisition, novel_rows, uniform_design_box_sampler,
};
use designopt_core::{DesignOptError, DistanceMetric, PreparedDistanceMetric, Result};
use ndarray::{Array1, Array2, Axis};
use rand::RngCore;

/// Limit scheduling. Combined rounds request both limits of each bounded output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum IndividualLimitCadence {
    Disabled,
    CombinedOnly,
    /// Split rounds request all finite upper limits first, then all finite lower limits.
    Every(usize),
}

/// One typed regional request. One-sided exploration means the strict exterior; two-sided exploration means the closed interval.
pub struct ScheduledRegionalRequest<'a, 'b> {
    pub base: &'a CandidateRequest<'b>,
    pub target: &'a SamplingTarget,
    pub limits: &'a ResponseLimits,
    pub mode: RegionalSamplingMode,
    pub iteration: usize,
}

/// Replace a regional selector with ray, pool, optimal-acquisition, or application-specific native sampling.
pub trait ScheduledRegionalSelector {
    /// Return bounded proposals and optional evidence for this target. Callback errors and numerical failures propagate.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection>;
}

impl<F> ScheduledRegionalSelector for F
where
    F: FnMut(
        &ScheduledRegionalRequest<'_, '_>,
        &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection>,
{
    /// Forward a typed regional request to its mutable collaborator.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection> {
        self(request, rng)
    }
}

/// Top-down scheduling with split cadence three and a dimension-based default pool per request.
/// Each selector owns its settings. Requests carry the current model, region, ledger, and iteration.
/// Custom collaborators retain captured settings. Their state is not serialized or rolled back after errors.
pub struct ScheduledTopDownStrategy<'a> {
    pub limits: ResponseLimits,
    pub individual_limit_cadence: IndividualLimitCadence,
    pub exploration_cadence: Option<usize>,
    pub limit_selector: Option<&'a mut dyn ScheduledRegionalSelector>,
    pub exploration_selector: Option<&'a mut dyn ScheduledRegionalSelector>,
    pub candidate_count: Option<usize>,
    pub exploration_factor: f64,
    pub retain_candidates: bool,
    /// Let every default-selector request of one round rank one shared pool. Default: `false`.
    ///
    /// `false` draws, filters, and predicts one independent pool per request, as DesignOptPy does.
    /// `true` draws and filters one pool per round and predicts all outputs of it once.
    /// Each default request then ranks that shared prediction for its own output and region.
    /// This cuts the pool sampling, novelty filtering, and prediction of a round from one per request to one.
    /// Tradeoff: the requests no longer see independent pools, so the search is less thorough.
    /// Two requests can select the same row, and the round then evaluates fewer designs.
    /// A seeded run draws fewer random numbers, so it proposes other designs than the default.
    /// Custom selectors keep their own request calls.
    pub share_round_pool: bool,
}

impl ScheduledTopDownStrategy<'_> {
    /// Construct a scheduler from ordered response limits. Validate public option mutations at run entry.
    pub fn new(limits: ResponseLimits) -> Self {
        Self {
            limits,
            individual_limit_cadence: IndividualLimitCadence::Every(3),
            exploration_cadence: None,
            limit_selector: None,
            exploration_selector: None,
            candidate_count: None,
            exploration_factor: 0.5,
            retain_candidates: false,
            share_round_pool: false,
        }
    }
}

impl LearningWorkflowStrategy for ScheduledTopDownStrategy<'_> {
    type RoundState = ();
    /// Validate limits, positive cadences and candidate count, and a nonnegative non-NaN exploration factor.
    fn validate(&self, outputs: usize) -> Result<()> {
        self.limits.validate(outputs)?;
        if self.individual_limit_cadence == IndividualLimitCadence::Every(0)
            || self.exploration_cadence == Some(0)
            || self.candidate_count == Some(0)
            || self.exploration_factor.is_nan()
            || self.exploration_factor < 0.0
        {
            return Err(DesignOptError::InvalidInput("scheduled learning requires positive cadences/candidate count and a nonnegative exploration factor".into()));
        }
        Ok(())
    }
    /// Skip an iteration only when neither limits nor exploration schedule a regional request.
    fn is_scheduled(&self, iteration: usize, outputs: usize) -> bool {
        let limit = self.individual_limit_cadence != IndividualLimitCadence::Disabled
            && self
                .limits
                .lower
                .iter()
                .chain(self.limits.upper.iter())
                .any(|v| v.is_finite());
        let explore = outputs > 0
            && self
                .exploration_cadence
                .is_some_and(|cadence| cadence > 0 && iteration.is_multiple_of(cadence));
        limit || explore
    }
    /// Return unit diagnostics because each regional selector owns its acquisition settings.
    fn snapshot_state(&self) {}
    /// Issue source-order per-output requests. Do not mutate the shared ledger between requests in this round.
    fn propose(
        &mut self,
        base: &CandidateRequest<'_>,
        iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        let outputs = base
            .model
            .training_data()
            .ok_or_else(crate::protocol::unfitted)?
            .measures
            .ncols();
        self.validate(outputs)?;
        let mut targets = Vec::new();
        match self.individual_limit_cadence {
            IndividualLimitCadence::Disabled => {}
            IndividualLimitCadence::Every(cadence) if iteration.is_multiple_of(cadence) => {
                for output in 0..outputs {
                    if self.limits.upper[output].is_finite() {
                        targets.push((
                            RegionalSamplingMode::Limit,
                            SamplingTarget {
                                output,
                                lower: None,
                                upper: Some(self.limits.upper[output]),
                            },
                        ));
                    }
                }
                for output in 0..outputs {
                    if self.limits.lower[output].is_finite() {
                        targets.push((
                            RegionalSamplingMode::Limit,
                            SamplingTarget {
                                output,
                                lower: Some(self.limits.lower[output]),
                                upper: None,
                            },
                        ));
                    }
                }
            }
            _ => {
                for output in 0..outputs {
                    if self.limits.lower[output].is_finite()
                        || self.limits.upper[output].is_finite()
                    {
                        targets.push((
                            RegionalSamplingMode::Limit,
                            SamplingTarget {
                                output,
                                lower: Some(self.limits.lower[output]),
                                upper: Some(self.limits.upper[output]),
                            },
                        ));
                    }
                }
            }
        }
        if self
            .exploration_cadence
            .is_some_and(|cadence| iteration.is_multiple_of(cadence))
        {
            for output in 0..outputs {
                targets.push((
                    RegionalSamplingMode::Exploration,
                    SamplingTarget {
                        output,
                        lower: Some(self.limits.lower[output]),
                        upper: Some(self.limits.upper[output]),
                    },
                ));
                if self.limits.upper[output].is_finite() {
                    targets.push((
                        RegionalSamplingMode::Exploration,
                        SamplingTarget {
                            output,
                            lower: None,
                            upper: Some(self.limits.upper[output]),
                        },
                    ));
                }
                if self.limits.lower[output].is_finite() {
                    targets.push((
                        RegionalSamplingMode::Exploration,
                        SamplingTarget {
                            output,
                            lower: Some(self.limits.lower[output]),
                            upper: None,
                        },
                    ));
                }
            }
        }
        let one = CandidateRequest {
            requested_count: 1,
            ..*base
        };
        let mut selections = Vec::with_capacity(targets.len());
        // With `share_round_pool`, the first default request draws and predicts the pool of the round.
        let mut shared: Option<SharedRoundPool> = None;
        for (mode, target) in targets {
            let request = ScheduledRegionalRequest {
                base: &one,
                target: &target,
                limits: &self.limits,
                mode,
                iteration,
            };
            let callback = match mode {
                RegionalSamplingMode::Limit => &mut self.limit_selector,
                RegionalSamplingMode::Exploration => &mut self.exploration_selector,
            };
            let selected = if let Some(selector) = callback {
                selector.select(&request, rng)?
            } else {
                let count = crate::sampling::resolve_candidate_count(
                    self.candidate_count,
                    base.bounds.dimension(),
                )?;
                if self.share_round_pool {
                    let pool = match shared {
                        Some(ref pool) => pool,
                        None => shared.insert(SharedRoundPool::draw(&request, count, rng)?),
                    };
                    pool.select(&request, self.exploration_factor, self.retain_candidates)?
                } else {
                    default_scheduled_selection(
                        &request,
                        count,
                        self.exploration_factor,
                        self.retain_candidates,
                        rng,
                    )?
                }
            };
            selections.push(selected);
        }
        Ok(selections)
    }
}

/// Draw one uniform default pool and keep its novel rows. Return `None` when no novel row remains.
fn draw_novel_pool(
    base: &CandidateRequest<'_>,
    count: usize,
    rng: &mut dyn RngCore,
) -> Result<Option<Array2<f64>>> {
    let pool = uniform_design_box_sampler(base.bounds, count, rng)?;
    let novel = novel_rows(
        pool.view(),
        base.evaluation_ledger,
        base.allow_repeated_evaluations,
    )?;
    let candidates = retain_novel(pool, &novel);
    Ok((candidates.nrows() != 0).then_some(candidates))
}

/// Return the empty selection of a request whose pool has no novel row.
fn empty_scheduled_selection(
    request: &ScheduledRegionalRequest<'_, '_>,
) -> LearningWorkflowSelection {
    crate::sampling::empty_selection(
        request.base.bounds.dimension(),
        request.mode == RegionalSamplingMode::Exploration,
    )
    .into()
}

/// Draw the full default pool, rank selected-output latent uncertainty or boundary margins, and report regional fallback.
/// A mean-only model uses domain-scaled nearest-training distance for exploration. Default limit acquisition requires uncertainty.
/// Only the requested output is predicted, because the ranking reads no other output.
fn default_scheduled_selection(
    request: &ScheduledRegionalRequest<'_, '_>,
    count: usize,
    factor: f64,
    retain: bool,
    rng: &mut dyn RngCore,
) -> Result<LearningWorkflowSelection> {
    let base = request.base;
    let Some(candidates) = draw_novel_pool(base, count, rng)? else {
        return Ok(empty_scheduled_selection(request));
    };
    let prediction = base
        .model
        .predict_selected(candidates.view(), &[request.target.output])?;
    validate_prediction_width(&prediction, candidates.nrows(), 1)?;
    rank_scheduled_pool(request, &candidates, &prediction, factor, retain)
}

/// One pool shared by every default request of a scheduled round, with its prediction of all outputs.
struct SharedRoundPool {
    /// Novel pool rows, or `None` when the ledger already holds every drawn row.
    candidates: Option<Array2<f64>>,
    prediction: Option<Prediction>,
}

impl SharedRoundPool {
    /// Draw and filter one default pool, then predict all outputs of it in one call.
    /// Inputs are the first default request of the round, a positive pool size, and the round's random stream.
    fn draw(
        request: &ScheduledRegionalRequest<'_, '_>,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self> {
        let base = request.base;
        let Some(candidates) = draw_novel_pool(base, count, rng)? else {
            return Ok(Self {
                candidates: None,
                prediction: None,
            });
        };
        let prediction = base.model.predict(candidates.view())?;
        validate_prediction_width(&prediction, candidates.nrows(), request.limits.lower.len())?;
        Ok(Self {
            candidates: Some(candidates),
            prediction: Some(prediction),
        })
    }

    /// Rank the shared prediction for the output and region of one request, as the per-request pool would be ranked.
    fn select(
        &self,
        request: &ScheduledRegionalRequest<'_, '_>,
        factor: f64,
        retain: bool,
    ) -> Result<LearningWorkflowSelection> {
        let (Some(candidates), Some(prediction)) = (&self.candidates, &self.prediction) else {
            return Ok(empty_scheduled_selection(request));
        };
        let selected = prediction.select(&[request.target.output])?;
        rank_scheduled_pool(request, candidates, &selected, factor, retain)
    }
}

/// Rank one novel pool for one request from its one-output prediction and report regional fallback.
/// Inputs are nonempty finite candidate rows and a validated prediction with one column per candidate row.
/// Limit requests rank the Gaussian straddle margin. Exploration ranks the deviation, or the scaled
/// nearest-training distance when the model has no deviations. Strict greater-than keeps the first tie.
fn rank_scheduled_pool(
    request: &ScheduledRegionalRequest<'_, '_>,
    candidates: &Array2<f64>,
    prediction: &Prediction,
    factor: f64,
    retain: bool,
) -> Result<LearningWorkflowSelection> {
    let base = request.base;
    let scores = match request.mode {
        RegionalSamplingMode::Limit => {
            let limits = ResponseLimits::broadcast(
                request.target.lower.unwrap_or(f64::NEG_INFINITY),
                request.target.upper.unwrap_or(f64::INFINITY),
                1,
            )?;
            gaussian_straddle_acquisition(prediction, &limits, factor)?
        }
        RegionalSamplingMode::Exploration => {
            if let Some(sigma) = &prediction.standard_deviation {
                sigma.column(0).to_owned()
            } else {
                scaled_training_distance(base, candidates)?
            }
        }
    };
    let labels = (request.mode == RegionalSamplingMode::Exploration).then(|| {
        Array1::from_shape_fn(candidates.nrows(), |row| {
            membership(prediction.mean[[row, 0]], request.target, true)
        })
    });
    let regional: Vec<usize> = (0..candidates.nrows())
        .filter(|&row| labels.as_ref().is_none_or(|a| a[row]))
        .collect();
    let fallback = regional.is_empty();
    let eligible: Vec<usize> = if fallback {
        (0..candidates.nrows()).collect()
    } else {
        regional
    };
    // Strict greater-than keeps the first candidate on a score tie.
    let mut best = eligible[0];
    for &row in &eligible[1..] {
        if scores[row] > scores[best] {
            best = row;
        }
    }
    Ok(LearningWorkflowSelection {
        selection: CandidateSelection {
            designs: candidates.select(Axis(0), &[best]),
            acquisition: Some(Array1::from_vec(vec![scores[best]])),
            candidates: retain.then(|| candidates.clone()),
            candidate_acquisition: retain.then_some(scores),
            optimizer_result: None,
            used_region_fallback: labels.as_ref().map(|_| fallback),
        },
        is_in_requested_region: labels.map(|a| Array1::from_vec(vec![a[best]])),
        evidence: None,
    })
}

/// Return exact nearest-training distances after division by positive domain lengths; fixed coordinates use scale one.
/// Check every numerical distance through the core metric. Unrepresentable differences return a numerical error.
/// One difference buffer serves every candidate and training pair. Each pair overwrites all its entries before use.
fn scaled_training_distance(
    base: &CandidateRequest<'_>,
    candidates: &Array2<f64>,
) -> Result<Array1<f64>> {
    let Some(training) = base.model.training_data() else {
        return Ok(Array1::ones(candidates.nrows()));
    };
    if training.samples.nrows() == 0 {
        return Ok(Array1::ones(candidates.nrows()));
    }
    let lengths = base.bounds.lengths();
    if !lengths.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "exploration domain lengths exceed the finite numerical range".into(),
        ));
    }
    let metric = PreparedDistanceMetric::new(DistanceMetric::Euclidean, candidates.ncols())?;
    let origin = Array1::zeros(candidates.ncols());
    let mut difference = Array1::zeros(candidates.ncols());
    let mut result = Array1::zeros(candidates.nrows());
    for row in 0..candidates.nrows() {
        let mut nearest = f64::INFINITY;
        for known in training.samples.rows() {
            for j in 0..candidates.ncols() {
                let scale = if lengths[j] > 0.0 { lengths[j] } else { 1.0 };
                let delta = candidates[[row, j]] - known[j];
                let normalized = if delta.is_finite() {
                    delta / scale
                } else {
                    candidates[[row, j]] / scale - known[j] / scale
                };
                if !normalized.is_finite()
                    || (normalized == 0.0 && candidates[[row, j]] != known[j])
                {
                    return Err(DesignOptError::Numerical(
                        "a domain-scaled exploration difference overflowed or underflowed".into(),
                    ));
                }
                difference[j] = normalized;
            }
            nearest = nearest.min(metric.distance(difference.view(), origin.view())?);
        }
        result[row] = nearest;
    }
    Ok(result)
}
