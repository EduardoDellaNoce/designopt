//! Top-down learning strategy that schedules limit and exploration requests per output: [`ScheduledTopDownStrategy`].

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

/// How a [`ScheduledTopDownStrategy`] requests the limits of each output.
///
/// A combined request targets both limits of one output at once. A split request targets one finite limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum IndividualLimitCadence {
    /// Request no limit.
    Disabled,
    /// Request one combined limit target per output with a finite limit, every iteration.
    CombinedOnly,
    /// Use split requests on iterations that are multiples of `n`, and combined requests otherwise. A split round
    /// requests all finite upper limits first, then all finite lower limits. `n` is positive.
    Every(usize),
}

/// One request of a scheduled round to a [`ScheduledRegionalSelector`].
pub struct ScheduledRegionalRequest<'a, 'b> {
    /// Model, design box, ledger, and repeat policy of the round. Its requested count is `1`.
    pub base: &'a CandidateRequest<'b>,
    /// Output and region to sample. A limit target is the closed interval between the given limits. An exploration
    /// target with both limits is the closed interval; with one limit, it is the strict exterior beyond that limit.
    pub target: &'a SamplingTarget,
    /// All response limits of the strategy.
    pub limits: &'a ResponseLimits,
    /// Limit or exploration request.
    pub mode: RegionalSamplingMode,
    /// Learning iteration.
    pub iteration: usize,
}

/// Selector of one design for a [`ScheduledRegionalRequest`], for example a ray sampler, a pool sampler, or an
/// optimal-acquisition sampler.
///
/// A closure with the signature of [`ScheduledRegionalSelector::select`] implements this trait.
pub trait ScheduledRegionalSelector {
    /// Return the proposed designs, inside the box, with optional evidence.
    ///
    /// # Errors
    ///
    /// The error that stops the learning run.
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
    /// Call the closure with the request and the random stream.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection> {
        self(request, rng)
    }
}

/// Learning strategy that sends one request per output and target, each for one design.
///
/// Top-down learning trains the model where it decides whether a design meets the response limits. Each round
/// builds a list of requests in output order: limit requests (see [`IndividualLimitCadence`]), then, on
/// exploration rounds, one exploration request for the closed limit interval and one for each strict exterior
/// beyond a finite limit. Every request of a round sees the same model and ledger; the workflow runner removes
/// repeated designs and applies the budget after the round. [`crate::TopDownModelType`] gives a matched default
/// model and selector.
///
/// The default selector draws a uniform pool, keeps its novel rows, and picks the best row by a score:
/// [`gaussian_straddle_acquisition`] for a limit request, and the predicted standard deviation for an exploration
/// request. A model without a standard deviation explores by the distance to the nearest training design, with
/// each coordinate divided by its box side length; its limit requests need a custom selector, because the straddle
/// score needs a standard deviation. An exploration request picks among the rows predicted in its
/// region, and falls back to all rows when none is. A tie keeps the first row.
///
/// A custom selector keeps its own settings and state. Its state is not serialized or restored after an error.
pub struct ScheduledTopDownStrategy<'a> {
    /// Response limits, one pair per output.
    pub limits: ResponseLimits,
    /// Limit request schedule. Default: `Every(3)`.
    pub individual_limit_cadence: IndividualLimitCadence,
    /// Exploration rounds: iterations that are multiples of this positive value. Default: `None` (no exploration).
    pub exploration_cadence: Option<usize>,
    /// Selector for limit requests. Default: `None` (the default selector).
    pub limit_selector: Option<&'a mut dyn ScheduledRegionalSelector>,
    /// Selector for exploration requests. Default: `None` (the default selector).
    pub exploration_selector: Option<&'a mut dyn ScheduledRegionalSelector>,
    /// Pool size of the default selector. Default: `None`, which uses
    /// [`default_candidate_count`](crate::default_candidate_count). A larger pool finds a better row and costs more
    /// predictions.
    pub candidate_count: Option<usize>,
    /// Weight of the standard deviation in the default limit score, in `[0, inf]`. Default: `0.5`. A larger value
    /// favors uncertain rows over rows near a limit.
    pub exploration_factor: f64,
    /// Keep the pool and its scores in each selection. Default: `false`.
    pub retain_candidates: bool,
    /// Let all default-selector requests of one round rank one shared pool. Default: `false`.
    ///
    /// `false` draws, filters, and predicts one independent pool per request. `true` draws and filters one pool
    /// per round and predicts all its outputs once; each request ranks that prediction for its own output and
    /// region. This cuts the pool work of a round from one per request to one. Tradeoff: the requests do not see
    /// independent pools, so the search is less thorough. Two requests can select the same row, and the round
    /// then evaluates fewer designs. A seeded run draws fewer random numbers, so it proposes other designs.
    /// Custom selectors are not affected.
    pub share_round_pool: bool,
}

impl ScheduledTopDownStrategy<'_> {
    /// Create a strategy with the given limits and the defaults that the field docs state. The run validates the
    /// fields when it starts.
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
    /// Check the limits, the positive cadences and pool size, and an exploration factor in `[0, inf]`.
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
    /// Return `false` only when no limit request and no exploration request falls on this iteration.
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
    /// Return no state: each selector owns its settings.
    fn snapshot_state(&self) {}
    /// Send the requests of the round in output order. The ledger does not change between the requests.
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
