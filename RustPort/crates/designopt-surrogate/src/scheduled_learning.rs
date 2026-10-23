//! Per-output top-down request scheduling with combined limits, individual limits, and exterior exploration.
//!
//! Every request shares the same pre-round model and ledger. The workflow runner applies joint novelty and budgets afterwards.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::sampling::membership;
use crate::validation::validate_prediction_width;
use crate::{
    CandidateRequest, CandidateSelection, LearningWorkflowSelection, LearningWorkflowStrategy,
    RegionalSamplingMode, ResponseLimits, SamplingTarget, gaussian_misclassification_acquisition,
    novel_rows, uniform_design_box_sampler,
};
use designopt_core::{DesignOptError, DistanceMetric, PreparedDistanceMetric, Result};
use ndarray::{Array1, Array2, Axis};
use rand::RngCore;

/// Limit scheduling. Combined rounds request both limits of each bounded output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum IndividualLimitCadence {
    Disabled,
    CombinedOnly,
    /// Split rounds request all finite upper limits first, then all finite lower limits.
    Every(usize),
}

/// One typed regional request. One-sided exploration means the strict exterior; two-sided exploration means the closed interval.
pub struct ScheduledRegionalRequest<'a, 'b, A> {
    pub base: &'a CandidateRequest<'b>,
    pub target: &'a SamplingTarget,
    pub limits: &'a ResponseLimits,
    pub mode: RegionalSamplingMode,
    pub iteration: usize,
    pub acquisition_state: &'a A,
}

/// Replace a regional selector with ray, pool, optimal-acquisition, or application-specific native sampling.
pub trait ScheduledRegionalSelector<A> {
    /// Return bounded proposals and optional evidence for this target. Callback errors and numerical failures propagate.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_, A>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection>;
}

impl<A, F> ScheduledRegionalSelector<A> for F
where
    F: FnMut(
        &ScheduledRegionalRequest<'_, '_, A>,
        &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection>,
{
    /// Forward a typed regional request to its mutable collaborator.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_, A>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection> {
        self(request, rng)
    }
}

/// Top-down scheduling with the source default split cadence of three and a 1000-row pool per request.
/// State updates occur before iterations two onward, after budget checks, including iterations with no scheduled request.
/// Custom collaborators retain captured settings. Their state is not serialized or rolled back after errors.
pub struct ScheduledTopDownStrategy<'a, A> {
    pub limits: ResponseLimits,
    pub individual_limit_cadence: IndividualLimitCadence,
    pub exploration_cadence: Option<usize>,
    pub acquisition_state: A,
    pub acquisition_updater: Option<&'a mut LearningAcquisitionStateUpdater<'a, A>>,
    pub limit_selector: Option<&'a mut dyn ScheduledRegionalSelector<A>>,
    pub exploration_selector: Option<&'a mut dyn ScheduledRegionalSelector<A>>,
    pub candidate_count: usize,
    pub exploration_factor: f64,
    pub retain_candidates: bool,
}

/// Replace typed acquisition state before an upcoming one-based iteration. Errors leave later workflow actions unperformed.
pub type LearningAcquisitionStateUpdater<'a, A> = dyn FnMut(&A, usize) -> Result<A> + 'a;

impl<A> ScheduledTopDownStrategy<'_, A> {
    /// Construct a scheduler from ordered response limits and typed acquisition state. Validate public option mutations at run entry.
    pub fn new(limits: ResponseLimits, acquisition_state: A) -> Self {
        Self {
            limits,
            individual_limit_cadence: IndividualLimitCadence::Every(3),
            exploration_cadence: None,
            acquisition_state,
            acquisition_updater: None,
            limit_selector: None,
            exploration_selector: None,
            candidate_count: 1000,
            exploration_factor: 0.0,
            retain_candidates: false,
        }
    }
}

impl<A: Clone> LearningWorkflowStrategy for ScheduledTopDownStrategy<'_, A> {
    type RoundState = A;
    /// Validate limits, positive cadences and candidate count, and a nonnegative non-NaN exploration factor.
    fn validate(&self, outputs: usize) -> Result<()> {
        self.limits.validate(outputs)?;
        if self.individual_limit_cadence == IndividualLimitCadence::Every(0)
            || self.exploration_cadence == Some(0)
            || self.candidate_count == 0
            || self.exploration_factor.is_nan()
            || self.exploration_factor < 0.0
        {
            return Err(DesignOptError::InvalidInput("scheduled learning requires positive cadences/candidate count and a nonnegative exploration factor".into()));
        }
        Ok(())
    }
    /// Apply the optional acquisition-state updater before each permitted iteration after the first.
    fn before_iteration(&mut self, iteration: usize) -> Result<()> {
        if iteration > 1
            && let Some(updater) = &mut self.acquisition_updater
        {
            self.acquisition_state = updater(&self.acquisition_state, iteration)?;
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
    /// Clone the typed acquisition state into the round record. Shared mutable state needs a caller-defined independent representation.
    fn snapshot_state(&self) -> A {
        self.acquisition_state.clone()
    }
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
        for (mode, target) in targets {
            let request = ScheduledRegionalRequest {
                base: &one,
                target: &target,
                limits: &self.limits,
                mode,
                iteration,
                acquisition_state: &self.acquisition_state,
            };
            let callback = match mode {
                RegionalSamplingMode::Limit => &mut self.limit_selector,
                RegionalSamplingMode::Exploration => &mut self.exploration_selector,
            };
            let selected = if let Some(selector) = callback {
                selector.select(&request, rng)?
            } else {
                default_scheduled_selection(
                    &request,
                    self.candidate_count,
                    self.exploration_factor,
                    self.retain_candidates,
                    rng,
                )?
            };
            selections.push(selected);
        }
        Ok(selections)
    }
}

/// Draw the full default pool, rank selected-output latent uncertainty or boundary margins, and report regional fallback.
/// A mean-only model uses domain-scaled nearest-training distance for exploration. Default limit acquisition requires uncertainty.
fn default_scheduled_selection<A>(
    request: &ScheduledRegionalRequest<'_, '_, A>,
    count: usize,
    factor: f64,
    retain: bool,
    rng: &mut dyn RngCore,
) -> Result<LearningWorkflowSelection> {
    let base = request.base;
    let pool = uniform_design_box_sampler(base.bounds, count, rng)?;
    let novel = novel_rows(
        pool.view(),
        base.evaluation_ledger,
        base.allow_repeated_evaluations,
    )?;
    let candidates = pool.select(Axis(0), &novel);
    if candidates.nrows() == 0 {
        return Ok(crate::sampling::empty_selection(
            base.bounds.dimension(),
            request.mode == RegionalSamplingMode::Exploration,
        )
        .into());
    }
    let prediction = base.model.predict(candidates.view())?;
    validate_prediction_width(&prediction, candidates.nrows(), request.limits.lower.len())?;
    let output = request.target.output;
    let scores = match request.mode {
        RegionalSamplingMode::Limit => {
            let limits = ResponseLimits::broadcast(
                request.target.lower.unwrap_or(f64::NEG_INFINITY),
                request.target.upper.unwrap_or(f64::INFINITY),
                1,
            )?;
            gaussian_misclassification_acquisition(&prediction.select(&[output])?, &limits, factor)?
        }
        RegionalSamplingMode::Exploration => {
            if let Some(sigma) = &prediction.standard_deviation {
                sigma.column(output).to_owned()
            } else {
                scaled_training_distance(base, &candidates)?
            }
        }
    };
    let labels = (request.mode == RegionalSamplingMode::Exploration).then(|| {
        Array1::from_shape_fn(candidates.nrows(), |row| {
            membership(prediction.mean[[row, output]], request.target, true)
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
            candidates: retain.then_some(candidates),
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
    let mut result = Array1::zeros(candidates.nrows());
    for row in 0..candidates.nrows() {
        let mut nearest = f64::INFINITY;
        for known in training.samples.rows() {
            let mut difference = Array1::zeros(candidates.ncols());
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
