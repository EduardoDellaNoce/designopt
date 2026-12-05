//! Relabel retained model samples after an edit of activation, labels, or limits, without a model call.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::convert;
use crate::projection::{label_panel, marker_stream};
use crate::{
    JobControl, MarkerCriterion, PanelArrays, PanelRows, Projection, ProjectionResult, Result,
    XRayConfig, XRayDomain, XRayError,
};
use designopt_sso::RequirementSpace;
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Instant};

/// The configuration edits that [`relabel_projections`] may apply to retained model samples.
///
/// A relabel keeps the samples and the raw evaluator output of an earlier model run and computes
/// the labels again for the current configuration. It calls neither the sampler nor the model.
/// The edits are measured from the configuration of the retained result. A relabel of a relabeled
/// result therefore accepts the same edits again, and its record keeps the widest scope used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RelabelScope {
    /// Performance activation, the requirement space, the marker criterion, and the optimization
    /// options may differ. The retained raw deficits stay valid, because the engine applies
    /// activation after the model call (see [`Projection`]).
    Labels,
    /// As `Labels`, and the lower and upper limits of every quantity may also differ. The
    /// deficits of a group whose limits changed are converted again from the retained raw
    /// measures, with the limit conversion of [`MeasuresEvaluator`](crate::MeasuresEvaluator).
    ///
    /// Use this scope only for an evaluator whose raw measures do not depend on the limits and
    /// whose deficits equal that conversion of its raw measures. `MeasuresEvaluator` meets both
    /// conditions. A closure that reads the limits from the configuration can violate them.
    /// [`EvaluatorRegistry::declare_limit_independent_measures`](crate::EvaluatorRegistry::declare_limit_independent_measures)
    /// records this property for a registered model.
    LabelsAndLimits,
}

/// Evidence that a projection result holds labels computed again from an earlier model run.
///
/// The samples, the raw evaluator output, the work plan, the seed, the sampling diagnostics, and
/// `evaluation_batches` of the result describe that model run. The labels, the scores, the markers,
/// and the deficits of reconverted groups describe the current configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelabelRecord {
    /// The widest edit class that the relabel applied.
    pub scope: RelabelScope,
    /// The seed of the relabel. Only the `Random` marker criterion draws from it.
    pub seed: u64,
    /// The result-affecting configuration of the model run that drew the samples,
    /// as [`XRayConfig::numerical_configuration`].
    #[serde(with = "crate::wire::shared_text")]
    pub model_numerical_configuration: Arc<str>,
    /// The elapsed seconds of that model run. `elapsed_seconds` of the result is the relabel time.
    pub model_elapsed_seconds: f64,
}

/// Return the narrowest scope that turns `previous` into evidence for the current inputs of `domain`.
///
/// Input: retained model projections of this domain. `allow_limits` permits the scope
/// `LabelsAndLimits`; pass it only for an evaluator that meets the conditions of that scope.
/// Output: `Labels` when only activation, the requirement space, the marker criterion, or the
/// optimization options changed. `LabelsAndLimits` when quantity limits changed as well, the
/// scope is allowed, and every projection retains its raw measures.
///
/// # Errors
///
/// `InvalidInput` that names the reason that no relabel applies: stored observations, another
/// domain, copied pairs of a reusing run (see
/// [`compute_projections_reusing`](crate::compute_projections_reusing)), changed declared
/// evaluator or sampler inputs, a changed batch size or `batch_across_pairs`, missing raw measures, or a change of any
/// other result-affecting input, such as a bound, a pair, or a parameter. The errors of the input
/// observers.
pub fn relabel_scope(
    domain: &XRayDomain,
    previous: &ProjectionResult,
    allow_limits: bool,
) -> Result<RelabelScope> {
    let config = domain.config();
    if config.sample_data.is_some() || previous.configuration.sample_data.is_some() {
        return Err(invalid(
            "stored projections need no relabel; Update Plot labels the stored rows without a model",
        ));
    }
    if previous.producing_configuration.domain_identity != domain.identity() {
        return Err(invalid("the retained projections belong to another domain"));
    }
    // A relabeled result keeps the counts of one model run. Copied pairs come from other runs,
    // so a relabel of them would need a second kind of provenance.
    if previous.reused.is_some() {
        return Err(invalid(
            "the retained projections copy pairs of earlier runs; Update Plot draws new samples",
        ));
    }
    if previous.producing_configuration.evaluator_inputs != domain.evaluator_input_snapshot()?
        || previous.producing_configuration.sampler_inputs != domain.sampler_input_snapshot()?
    {
        return Err(invalid(
            "the declared evaluator or sampler inputs changed since the samples were drawn",
        ));
    }
    // The retained batch records belong to the batch settings of their run.
    if previous.configuration.batch_size != config.batch_size
        || previous.configuration.batch_across_pairs != config.batch_across_pairs
    {
        return Err(invalid(
            "the evaluation batch size or batch_across_pairs changed since the samples were drawn",
        ));
    }
    // The retained deficits belong to the configuration of `previous`, so the edits are
    // measured from it. A relabeled `previous` already holds deficits for its own limits.
    let retained = &previous.configuration;
    if fixed_inputs(retained, RelabelScope::Labels)? == fixed_inputs(config, RelabelScope::Labels)?
    {
        return Ok(RelabelScope::Labels);
    }
    let limits_match = fixed_inputs(retained, RelabelScope::LabelsAndLimits)?
        == fixed_inputs(config, RelabelScope::LabelsAndLimits)?;
    if !limits_match || !allow_limits {
        let edits = if allow_limits {
            "activation, limits, the requirement space, the marker criterion, and the optimization options"
        } else {
            "activation, the requirement space, the marker criterion, and the optimization options"
        };
        return Err(invalid(&format!(
            "inputs other than {edits} changed since the samples were drawn"
        )));
    }
    if previous
        .projections
        .iter()
        .any(|p| !p.has_performance_measure() || !p.has_physical_measure())
    {
        return Err(invalid(
            "a limit relabel needs the retained raw measures of every projection",
        ));
    }
    Ok(RelabelScope::LabelsAndLimits)
}

/// Compute retained model projections again for the current inputs, without a sampler or model call.
///
/// Input: projections of this domain that the current inputs admit within `scope` (see
/// [`relabel_scope`]), the seed of the Random marker criterion, and the job control.
/// Output: a complete result whose projections share the samples, raw measures, numeric channels,
/// and batch metadata with `previous`, and hold new labels, scores, and markers. A group whose
/// limits changed holds deficits converted again from its raw measures.
/// [`ProjectionResult::relabel`] records the model run.
///
/// The engine keeps the raw deficits before activation, and it computes the labels and
/// markers from them with the steps of [`compute_projections`](crate::compute_projections). With
/// the same raw deficits and the Worst marker criterion, the relabeled labels equal those of a model run that draws the same
/// samples. The Random criterion draws its markers from the marker stream of `seed` (stream 1 of
/// its ChaCha8 generator), in panel order, as a model run does. So a relabel with the seed of the
/// model run and unchanged effective deficits gives the markers of that run when the run copied no
/// pair. The relabel costs one pass over the retained rows and no model row.
///
/// # Errors
///
/// The errors of [`relabel_scope`], [`XRayError::Cancelled`], [`XRayError::DeadlineExceeded`], and
/// [`XRayError::StaleResult`] when the inputs change during the relabel. No partial result is returned.
pub fn relabel_projections(
    domain: &XRayDomain,
    previous: &ProjectionResult,
    scope: RelabelScope,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    control.check()?;
    let start = Instant::now();
    let admitted = relabel_scope(domain, previous, scope == RelabelScope::LabelsAndLimits)?;
    let producing_configuration = domain.stamp_checked(control)?;
    let config = domain.config();
    let retained = &previous.configuration;
    // A group is converted again only when one of its limits changed, bit for bit.
    let limits_changed = |old: &[crate::QuantityOfInterest], new: &[crate::QuantityOfInterest]| {
        admitted == RelabelScope::LabelsAndLimits
            && old.iter().zip(new).any(|(old, new)| {
                old.lower.to_bits() != new.lower.to_bits()
                    || old.upper.to_bits() != new.upper.to_bits()
            })
    };
    let convert_performance = limits_changed(&retained.quantities, &config.quantities);
    let convert_physical =
        limits_changed(&retained.physical_quantities, &config.physical_quantities);
    let mut markers = marker_stream(seed);
    let sources = config.sample_sources();
    let mut projections: Vec<Projection> = Vec::with_capacity(previous.projections.len());
    for (panel, old) in previous.projections.iter().enumerate() {
        control.check()?;
        // A pair that shares the samples of its transposed pair also shares its new labels.
        if let Some(source) = sources.get(panel).copied().flatten() {
            let mut shared = projections[source].clone();
            shared.pair = old.pair;
            projections.push(shared);
            control.advance(0, 1, 0)?;
            continue;
        }
        // `relabel_scope` admitted only model projections, which own their arrays.
        let PanelRows::Sampled(old_arrays) = &old.rows else {
            return Err(invalid("stored projections need no relabel"));
        };
        // A relabel admits no change of the conversion options (see `fixed_inputs`), so the options of the
        // current configuration are those of the retained deficits.
        let deficits = |convert_group: bool,
                        retained: &Arc<ndarray::Array2<f64>>,
                        measure: &Option<Arc<ndarray::Array2<f64>>>,
                        quantities: &[crate::QuantityOfInterest],
                        options: &crate::MeasureDeficitOptions|
         -> Result<Arc<ndarray::Array2<f64>>> {
            match measure {
                Some(measure) if convert_group => {
                    Ok(Arc::new(convert(measure.view(), quantities, options)?))
                }
                _ => Ok(Arc::clone(retained)),
            }
        };
        let performance_deficit = deficits(
            convert_performance,
            &old_arrays.performance_deficit,
            &old_arrays.performance_measure,
            &config.quantities,
            &config.performance_deficit_options,
        )?;
        let physical_deficit = deficits(
            convert_physical,
            &old_arrays.physical_deficit,
            &old_arrays.physical_measure,
            &config.physical_quantities,
            &config.physical_deficit_options,
        )?;
        let labels = label_panel(
            &performance_deficit,
            &physical_deficit,
            config,
            &mut markers,
        )?;
        projections.push(Projection {
            pair: old.pair,
            performance_active: config
                .quantities
                .iter()
                .map(|quantity| quantity.active)
                .collect(),
            rows: PanelRows::Sampled(PanelArrays {
                samples: Arc::clone(&old_arrays.samples),
                performance_deficit,
                physical_deficit,
                numeric_channels: Arc::clone(&old_arrays.numeric_channels),
                chunk_lengths: old_arrays.chunk_lengths.clone(),
                batch_metadata: Arc::clone(&old_arrays.batch_metadata),
                performance_measure: old_arrays.performance_measure.clone(),
                physical_measure: old_arrays.physical_measure.clone(),
                score: labels.score,
                is_good_performance: labels.is_good_performance,
                is_physically_feasible: labels.is_physically_feasible,
                is_acceptable: labels.is_acceptable,
                is_useful: labels.is_useful,
                model_rejected: labels.model_rejected,
                violated_requirement: labels.violated_requirement,
            }),
        });
        control.advance(0, 1, 0)?;
    }
    // A relabel of a relabeled result still names the model run that drew the samples.
    let (model_numerical_configuration, model_elapsed_seconds) = match &previous.relabel {
        Some(record) => (
            Arc::clone(&record.model_numerical_configuration),
            record.model_elapsed_seconds,
        ),
        None => (
            Arc::clone(&previous.producing_configuration.numerical_configuration),
            previous.elapsed_seconds,
        ),
    };
    // A result that relies on a limit conversion once keeps relying on it.
    let scope = if previous
        .relabel
        .as_ref()
        .is_some_and(|record| record.scope == RelabelScope::LabelsAndLimits)
    {
        RelabelScope::LabelsAndLimits
    } else {
        admitted
    };
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: previous.work_plan.clone(),
        seed: previous.seed,
        random_algorithm: previous.random_algorithm.clone(),
        evaluation_batches: previous.evaluation_batches,
        sampling: previous.sampling.clone(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: Some(RelabelRecord {
            scope,
            seed,
            model_numerical_configuration,
            model_elapsed_seconds,
        }),
        reused: None,
    })
}

/// Check that a relabel record agrees with the configuration of its result.
///
/// The model run must differ from the configuration only in the inputs that the recorded scope
/// may change, and its elapsed time must be finite and nonnegative. `validate_projections` calls
/// this check, so an imported session cannot claim a relabel of other samples.
pub(crate) fn check_relabel_record(record: &RelabelRecord, config: &XRayConfig) -> Result<()> {
    let model = parse_numerical(&record.model_numerical_configuration)?;
    if config.sample_data.is_some()
        || !record.model_elapsed_seconds.is_finite()
        || record.model_elapsed_seconds < 0.0
        || fixed_inputs(&model, record.scope)? != fixed_inputs(config, record.scope)?
    {
        return Err(invalid(
            "projection relabel record disagrees with its producing configuration",
        ));
    }
    Ok(())
}

/// Read a numerical configuration text back into a configuration record.
fn parse_numerical(text: &str) -> Result<XRayConfig> {
    serde_json::from_str(text)
        .map_err(|error| invalid(&format!("invalid relabel model configuration: {error}")))
}

/// Return the numerical configuration text of `config` with every input that `scope` may change
/// set to a fixed value. Two configurations with equal texts differ at most in these inputs.
fn fixed_inputs(config: &XRayConfig, scope: RelabelScope) -> Result<String> {
    let mut fixed = config.clone();
    fixed.requirement_space = RequirementSpace::default();
    fixed.marker_criterion = Some(MarkerCriterion::Worst);
    fixed.optimization_options = None;
    for quantity in fixed
        .quantities
        .iter_mut()
        .chain(&mut fixed.physical_quantities)
    {
        // A physical quantity is always required, so its flag changes no result.
        quantity.active = true;
        if scope == RelabelScope::LabelsAndLimits {
            quantity.lower = f64::NEG_INFINITY;
            quantity.upper = f64::INFINITY;
        }
    }
    fixed.numerical_configuration()
}

/// Create an input error that names why no relabel applies.
fn invalid(message: &str) -> XRayError {
    XRayError::InvalidInput(message.into())
}
