//! Copy retained model projections whose sampling box did not change after a box-bound edit.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::projection::{CopiedPairs, serial_projections};
use crate::{
    JobControl, ProjectionResult, ProjectionSampler, Result, XRayConfig, XRayDomain, XRayError,
    XRayEvaluator,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Evidence that a projection result copies some pairs from earlier model runs.
///
/// A copied pair keeps the samples, the model output, and the labels of the run that drew it.
/// The other pairs of the result were drawn and evaluated by the run of the result, with its seed.
/// `sampling`, `evaluation_batches`, and `work_plan.evaluation_count` of the result count only
/// these evaluated pairs. A pair that copies its transposed pair (see
/// [`XRayConfig::sample_sources`]) follows its source pair, as in every run, so it is not listed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReuseRecord {
    /// One entry per earlier model run that drew copied pairs, in the order of their first pair.
    pub sources: Vec<ReuseSource>,
}

/// The copied pairs that one earlier model run drew.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReuseSource {
    /// The indices of the copied pairs in [`ProjectionResult::projections`], in ascending order.
    pub pairs: Vec<usize>,
    /// The seed of the model run that drew these pairs.
    pub seed: u64,
    /// The result-affecting configuration of that run, as [`XRayConfig::numerical_configuration`].
    #[serde(with = "crate::wire::shared_text")]
    pub numerical_configuration: Arc<str>,
}

impl ReuseRecord {
    /// Return the number of copied pairs.
    pub fn copied_pairs(&self) -> usize {
        self.sources.iter().map(|source| source.pairs.len()).sum()
    }

    /// Return the run that drew pair `pair`, or `None` when the pair is not copied.
    fn source_of(&self, pair: usize) -> Option<&ReuseSource> {
        self.sources
            .iter()
            .find(|source| source.pairs.contains(&pair))
    }
}

/// Return, for each pair of [`XRayConfig::projection_pairs`], whether [`compute_projections_reusing`]
/// copies its projection from `previous`.
///
/// Input: retained model projections of this domain. Output: true for each pair that draws its
/// own samples (it does not copy its transposed pair) and shows every variable whose box bounds
/// changed. Such a pair samples its two shown variables over the design space and every other
/// variable over the solution box, so its sampling box did not change, and the retained draw is a
/// valid draw for the current inputs. All entries are false when more than two variables changed.
///
/// The call cannot check the model. Copying a pair is valid only when the model responses do not
/// depend on the box bounds. The evaluator receives the whole configuration, so a model could read
/// them. [`XRayConfig::reuse_unchanged_projections`] declares that the model does not.
///
/// # Errors
///
/// `InvalidInput` that names the reason that no pair can be copied:
/// `reuse_unchanged_projections` is false, stored observations, another domain, a relabeled
/// result, changed declared evaluator or sampler inputs, a changed batch size or
/// `batch_across_pairs`, an edit of any input other than the box bounds, or no box-bound edit at
/// all. The errors of the input observers.
pub fn reusable_pairs(domain: &XRayDomain, previous: &ProjectionResult) -> Result<Vec<bool>> {
    let config = domain.config();
    let retained = &previous.configuration;
    if !config.reuse_unchanged_projections {
        return Err(invalid(
            "reuse_unchanged_projections is off; Update Plot draws new samples",
        ));
    }
    if config.sample_data.is_some() || retained.sample_data.is_some() {
        return Err(invalid(
            "stored projections evaluate no model; Update Plot selects the stored rows again",
        ));
    }
    if previous.producing_configuration.domain_identity != domain.identity() {
        return Err(invalid("the retained projections belong to another domain"));
    }
    // A relabeled result describes two runs: the model run and the relabel. Its pairs are not
    // copied, so a copied pair always names the one run that drew and labeled it.
    if previous.relabel.is_some() {
        return Err(invalid(
            "relabeled projections are not reused; Update Plot draws new samples",
        ));
    }
    if previous.producing_configuration.evaluator_inputs != domain.evaluator_input_snapshot()?
        || previous.producing_configuration.sampler_inputs != domain.sampler_input_snapshot()?
    {
        return Err(invalid(
            "the declared evaluator or sampler inputs changed since the samples were drawn",
        ));
    }
    if retained.batch_size != config.batch_size
        || retained.batch_across_pairs != config.batch_across_pairs
    {
        return Err(invalid(
            "the evaluation batches changed since the samples were drawn",
        ));
    }
    if without_box(retained, None)? != without_box(config, None)? {
        return Err(invalid(
            "inputs other than the box bounds changed since the samples were drawn",
        ));
    }
    let changed: Vec<usize> = retained
        .variables
        .iter()
        .zip(&config.variables)
        .enumerate()
        .filter(|(_, (old, new))| {
            old.box_lower.to_bits() != new.box_lower.to_bits()
                || old.box_upper.to_bits() != new.box_upper.to_bits()
        })
        .map(|(index, _)| index)
        .collect();
    if changed.is_empty() {
        return Err(invalid(
            "no box bound changed since the retained projections; Update Plot draws new samples",
        ));
    }
    let pairs = config.projection_pairs();
    if previous.projections.len() != pairs.len() {
        return Err(invalid(
            "the retained projections do not hold one projection per pair",
        ));
    }
    Ok(pairs
        .iter()
        .zip(config.sample_sources())
        .map(|(pair, source)| source.is_none() && changed.iter().all(|k| pair.contains(k)))
        .collect())
}

/// Compute projections as [`compute_projections_with_sampler`](crate::compute_projections_with_sampler) does,
/// but copy the retained projection of each pair that [`reusable_pairs`] admits, instead of drawing and
/// evaluating it.
///
/// Inputs: the domain, the model, the sampler, the retained model projections `previous` of this
/// domain, the seed of the new draws, and the job control. Output: a complete result. The copied
/// pairs share every array with `previous`. The other pairs draw from `seed` in pair order and
/// call the sampler and the model as in a plain run. [`ProjectionResult::reused`] names the copied
/// pairs and the runs that drew them. When no pair can be copied, the result is that of a plain run,
/// with no record.
///
/// Tradeoff: a copied pair calls neither the sampler nor the model, and it draws no
/// value from the seeded stream. So the later pairs take other values of the stream than in a full
/// run, and a seeded result differs from a full recomputation with the same seed. The result then
/// holds the draws of several seeds; `reused` records them. A stateful custom sampler gets fewer
/// calls, one per evaluated pair. The run is serial: the worker count of
/// [`XRayWorker::set_workers`](crate::XRayWorker::set_workers) does not apply.
///
/// Requirement: the model responses must not depend on the box bounds. The call cannot check
/// this, because the evaluator receives the whole configuration.
/// [`XRayConfig::reuse_unchanged_projections`] declares it, and without it no pair is copied.
/// With the Worst marker criterion, the copied labels equal those that the same draw gives for
/// the current inputs, because every other input of the labels is unchanged.
///
/// # Errors
///
/// The errors of [`reusable_pairs`], model and sampler errors, [`XRayError::Cancelled`],
/// [`XRayError::DeadlineExceeded`], and [`XRayError::StaleResult`] when the inputs change during the run.
/// No partial result is returned.
pub fn compute_projections_reusing<E: XRayEvaluator + ?Sized, S: ProjectionSampler + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    sampler: &mut S,
    previous: &ProjectionResult,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    let copied = reusable_pairs(domain, previous)?;
    if !copied.contains(&true) {
        // Nothing is copied, so the run is the plain serial loop with its own counts.
        return serial_projections(domain, evaluator, sampler, seed, control, None);
    }
    let pairs = CopiedPairs {
        previous,
        copied: &copied,
    };
    let mut result = serial_projections(domain, evaluator, sampler, seed, control, Some(&pairs))?;
    result.reused = Some(reuse_record(previous, &copied));
    Ok(result)
}

/// Build the record of the pairs that a reusing run copies from `previous`.
///
/// A pair that `previous` drew names `previous`. A pair that `previous` copied itself keeps the
/// run that drew it, so a chain of box edits still names the run of every copied draw. Pairs of
/// one run form one source.
fn reuse_record(previous: &ProjectionResult, copied: &[bool]) -> ReuseRecord {
    let mut sources: Vec<ReuseSource> = Vec::new();
    for pair in (0..copied.len()).filter(|&pair| copied[pair]) {
        let (seed, numerical_configuration) = match previous
            .reused
            .as_ref()
            .and_then(|record| record.source_of(pair))
        {
            Some(source) => (source.seed, Arc::clone(&source.numerical_configuration)),
            None => (
                previous.seed,
                Arc::clone(&previous.producing_configuration.numerical_configuration),
            ),
        };
        match sources.iter_mut().find(|source| {
            source.seed == seed && *source.numerical_configuration == *numerical_configuration
        }) {
            Some(source) => source.pairs.push(pair),
            None => sources.push(ReuseSource {
                pairs: vec![pair],
                seed,
                numerical_configuration,
            }),
        }
    }
    ReuseRecord { sources }
}

/// Check a reuse record against its result and return, for each pair, whether it is copied.
///
/// Each copied pair must be a pair that draws its own samples, listed once. Its run must be a model
/// run whose configuration differs from the configuration of the result at most in the box bounds
/// of the two shown variables, so the pair had the same sampling box. A result with a relabel
/// record copies no pair. `validate_projections` calls this check, so an imported session cannot
/// claim copies of other draws.
pub(crate) fn check_reuse_record(
    record: &ReuseRecord,
    result: &ProjectionResult,
    sources: &[Option<usize>],
) -> Result<Vec<bool>> {
    let config = &result.configuration;
    let disagrees =
        || invalid("projection reuse record disagrees with its producing configuration");
    if config.sample_data.is_some() || result.relabel.is_some() {
        return Err(disagrees());
    }
    let pairs = config.projection_pairs();
    let mut listed = vec![false; sources.len()];
    for source in &record.sources {
        let origin: XRayConfig = serde_json::from_str(&source.numerical_configuration)
            .map_err(|error| invalid(&format!("invalid reuse source configuration: {error}")))?;
        if source.pairs.is_empty() || origin.sample_data.is_some() {
            return Err(disagrees());
        }
        for &pair in &source.pairs {
            if pair >= sources.len() || listed[pair] || sources[pair].is_some() {
                return Err(disagrees());
            }
            listed[pair] = true;
            if without_box(&origin, Some(pairs[pair]))? != without_box(config, Some(pairs[pair]))? {
                return Err(disagrees());
            }
        }
    }
    Ok(listed)
}

/// Return the numerical configuration text of `config` with the box bounds of some variables set
/// to their design bounds: those of `shown`, or of every variable when `shown` is `None`.
/// Two configurations with equal texts differ at most in these box bounds.
fn without_box(config: &XRayConfig, shown: Option<[usize; 2]>) -> Result<String> {
    let mut fixed = config.clone();
    for (index, variable) in fixed.variables.iter_mut().enumerate() {
        if shown.is_none_or(|pair| pair.contains(&index)) {
            variable.box_lower = variable.lower;
            variable.box_upper = variable.upper;
        }
    }
    fixed.numerical_configuration()
}

/// Create an input error that names why no pair is reused.
fn invalid(message: &str) -> XRayError {
    XRayError::InvalidInput(message.into())
}
