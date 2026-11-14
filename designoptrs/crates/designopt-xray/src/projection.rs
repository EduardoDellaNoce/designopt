//! Inspect two-coordinate sections and preserve aligned labels, source rows, and numerical channels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{masked_deficits, validate_batch};
use crate::sampling::validate_projection_samples;
use crate::{
    BuiltinProjectionSampler, ConfigurationStamp, EvaluatorMetadata, JobControl, MarkerCriterion,
    NumericChannel, NumericChannelLayout, ProjectionSampler, Result, SamplingDiagnostics,
    XRayConfig, XRayDomain, XRayError, XRayEvaluator, XRayWorkPlan,
};
use designopt_core::DesignBox;
use designopt_sso::label_evaluation;
use ndarray::{Array2, ArrayView1, Axis, Slice};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc, time::Instant};

/// One aligned two-variable projection. Primary deficits retain the raw normalized model output.
/// Only labels, scores, and markers use performance activation. Every physical deficit remains mandatory.
///
/// Every row-aligned array is a shared, read-only value (`Arc`). A clone of a projection copies
/// pointers, not rows. So a pair that reuses the samples of its transposed pair, stored panels
/// with the same eligible rows, and a relabeled result share one copy of each unchanged array.
/// `Arc::ptr_eq` tells whether two projections share an array. `Arc::make_mut` gives a private
/// copy to change. The serialized form holds the values, so sharing never changes a written record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Projection {
    pub pair: [usize; 2],
    #[serde(with = "crate::wire::shared_matrix")]
    pub samples: Arc<Array2<f64>>,
    #[serde(with = "crate::wire::shared_matrix")]
    pub performance_deficit: Arc<Array2<f64>>,
    #[serde(with = "crate::wire::shared_matrix")]
    pub physical_deficit: Arc<Array2<f64>>,
    pub performance_active: Vec<bool>,
    #[serde(with = "crate::wire::shared")]
    pub numeric_channels: Arc<BTreeMap<String, NumericChannel>>,
    pub chunk_lengths: Vec<usize>,
    #[serde(with = "crate::wire::shared")]
    pub batch_metadata: Arc<Vec<EvaluatorMetadata>>,
    #[serde(with = "crate::wire::shared_optional_matrix")]
    pub performance_measure: Option<Arc<Array2<f64>>>,
    #[serde(with = "crate::wire::shared_optional_matrix")]
    pub physical_measure: Option<Arc<Array2<f64>>>,
    #[serde(with = "crate::wire::shared_vector")]
    pub score: Arc<Vec<f64>>,
    #[serde(with = "crate::wire::shared")]
    pub is_good_performance: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub is_physically_feasible: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub is_acceptable: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub is_useful: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub model_rejected: Arc<Vec<bool>>,
    /// Zero-based violated performance column. None means no ordinary violation or model rejection.
    #[serde(with = "crate::wire::shared")]
    pub violated_requirement: Arc<Vec<Option<usize>>>,
    /// Original stored row indices, or None for newly sampled model rows.
    /// A record without this field reads as None, as for a plain optional field.
    #[serde(default, with = "crate::wire::shared_optional")]
    pub source_indices: Option<Arc<Vec<usize>>>,
}

/// Complete projections with declared producing inputs, resolved work, native seed, timing, and exact call count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectionResult {
    pub projections: Vec<Projection>,
    pub producing_configuration: ConfigurationStamp,
    pub configuration: XRayConfig,
    pub work_plan: XRayWorkPlan,
    pub seed: u64,
    pub random_algorithm: String,
    pub evaluation_batches: usize,
    pub sampling: SamplingDiagnostics,
    pub elapsed_seconds: f64,
    /// None for a model run or a stored selection. Some for labels that `relabel_projections`
    /// computed again from an earlier model run: the record names that run. A record without
    /// this field reads as None, and None is not written, so other records keep their form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relabel: Option<crate::RelabelRecord>,
}

/// Compute every configured pair using uniform sampling and bounded evaluator batches.
/// Projected coordinates span the design space. All other coordinates remain inside the selected solution box.
/// Return complete copied evidence only. Cancellation, deadline, or model errors return no partial result.
/// Native ChaCha8 seeds replay native draws; they do not reproduce NumPy's generator sequence.
/// Stored domains select existing observations instead and invoke neither supplied evaluator nor sampler.
pub fn compute_projections<E: XRayEvaluator + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    if domain.config().sample_data.is_some() {
        return crate::compute_stored_projections(domain, seed, control);
    }
    compute_projections_with_sampler(
        domain,
        evaluator,
        &mut BuiltinProjectionSampler,
        seed,
        control,
    )
}

/// Compute projections with an explicitly supplied native sampling policy and copied declared options.
/// The mixed box uses outer bounds for displayed coordinates and selected solution bounds for every hidden coordinate.
/// The pairs come from `XRayConfig::projection_pairs`. With `reuse_samples_of_equivalent_pairs`, a pair
/// whose two variables an earlier pair already holds in the swapped axis order shares the samples and
/// evaluations of that pair and only swaps its axes; it calls neither the sampler nor the model.
/// Both pairs have the same sampling box, so the shared draw is valid for both. The pair copies
/// pointers to the shared arrays, not their rows.
/// Validate the complete returned sample shape, finite coordinates, and membership before the first model call for each pair.
/// Record actual sampler calls and optional reported predictor work. Unknown predictor work remains unavailable.
/// Stored domains invoke neither collaborator and use their source-aware projection path.
pub fn compute_projections_with_sampler<
    E: XRayEvaluator + ?Sized,
    S: ProjectionSampler + ?Sized,
>(
    domain: &XRayDomain,
    evaluator: &mut E,
    sampler: &mut S,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    if domain.config().sample_data.is_some() {
        return crate::compute_stored_projections(domain, seed, control);
    }
    let config = domain.config();
    config.validate()?;
    let mut plan = config.plan_workload()?;
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let pairs = config.projection_pairs();
    let sources = config.sample_sources();
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    let mut batches = 0;
    let mut sampling = SamplingDiagnostics::default();
    let solution = config.solution_box()?;
    let design = config.design_space()?;
    let mut expected_schema = None;
    for (&pair, source) in pairs.iter().zip(&sources) {
        control.check()?;
        if let Some(&source) = source.as_ref() {
            // A clone shares every row-aligned array of the source pair.
            let mut copy = projections[source].clone();
            copy.pair = pair;
            projections.push(copy);
            control.advance(0, 1, 0)?;
            continue;
        }
        let mut lower = solution.lower().clone();
        let mut upper = solution.upper().clone();
        for &i in &pair {
            lower[i] = design.lower()[i];
            upper[i] = design.upper()[i];
        }
        let bounds = DesignBox::new(lower, upper)?;
        let outcome = sampler.sample(
            &bounds,
            config.samples_per_pair,
            &mut rng,
            &config.projection_sampling,
            control,
        )?;
        sampling.record(&outcome)?;
        control.record_sampling(&outcome)?;
        control.check()?;
        validate_projection_samples(&outcome.samples, &bounds, config.samples_per_pair)?;
        if !domain.stamp_matches_checked(&producing_configuration, control)? {
            return Err(XRayError::StaleResult);
        }
        let samples = outcome.samples;
        let n = samples.nrows();
        let qp = config.quantities.len();
        let qf = config.physical_quantities.len();
        let mut raw_p = Array2::zeros((n, qp));
        let mut raw_f = Array2::zeros((n, qf));
        let mut measure_p = None;
        let mut measure_f = None;
        let mut numeric_channels = BTreeMap::<String, NumericChannel>::new();
        let mut chunk_lengths = Vec::new();
        let mut batch_metadata = Vec::new();
        for offset in (0..n).step_by(config.batch_size) {
            control.check()?;
            if !domain.stamp_matches_checked(&producing_configuration, control)? {
                return Err(XRayError::StaleResult);
            }
            let end = (offset + config.batch_size.min(n - offset)).min(n);
            let output = evaluator.evaluate(
                samples.slice_axis(Axis(0), Slice::from(offset..end)),
                config,
            )?;
            control.advance(end - offset, 0, 0)?;
            control.check()?;
            validate_batch(&output, end - offset, config)?;
            let schema = numeric_layout(
                qp,
                qf,
                output.performance_measure.as_ref().map(Array2::ncols),
                output.physical_measure.as_ref().map(Array2::ncols),
                &output.numeric_channels,
            )?;
            if expected_schema
                .as_ref()
                .is_some_and(|expected| expected != &schema)
            {
                return Err(XRayError::InvalidInput(
                    "numeric channel schema changed between evaluator batches or projection pairs"
                        .into(),
                ));
            }
            if expected_schema.is_none() {
                plan.numeric_channel_layout = numeric_layout(
                    qp,
                    qf,
                    output
                        .performance_measure
                        .as_ref()
                        .filter(|_| config.retain_raw_measures)
                        .map(Array2::ncols),
                    output
                        .physical_measure
                        .as_ref()
                        .filter(|_| config.retain_raw_measures)
                        .map(Array2::ncols),
                    &output.numeric_channels,
                )?;
                plan.retained_numeric_bytes =
                    retained_numeric_bytes(&plan.numeric_channel_layout, plan.sample_count)?;
                expected_schema = Some(schema);
            }
            chunk_lengths.push(end - offset);
            batch_metadata.push(output.metadata);
            for (name, channel) in output.numeric_channels {
                let aggregate = numeric_channels
                    .entry(name)
                    .or_insert_with(|| NumericChannel {
                        rows: 0,
                        columns: channel.columns,
                        dtype: channel.dtype.clone(),
                        bytes: Vec::new(),
                    });
                aggregate.rows = aggregate.rows.checked_add(channel.rows).ok_or_else(|| {
                    XRayError::InvalidInput("numeric channel row count overflows".into())
                })?;
                aggregate.bytes.extend_from_slice(&channel.bytes);
            }
            raw_p
                .slice_axis_mut(Axis(0), Slice::from(offset..end))
                .assign(output.evaluation.performance_deficit());
            raw_f
                .slice_axis_mut(Axis(0), Slice::from(offset..end))
                .assign(output.evaluation.physical_feasibility_deficit());
            if config.retain_raw_measures {
                if let Some(data) = output.performance_measure {
                    measure_p
                        .get_or_insert_with(|| Array2::zeros((n, qp)))
                        .slice_axis_mut(Axis(0), Slice::from(offset..end))
                        .assign(&data);
                }
                if let Some(data) = output.physical_measure {
                    measure_f
                        .get_or_insert_with(|| Array2::zeros((n, qf)))
                        .slice_axis_mut(Axis(0), Slice::from(offset..end))
                        .assign(&data);
                }
            }
            batches += 1;
        }
        // The raw deficits come from evaluations, which reject NaN, so a separate NaN check of
        // the raw matrices could never fail.
        let labels = label_panel(&raw_p, &raw_f, config, &mut rng)?;
        projections.push(Projection {
            pair,
            samples: Arc::new(samples),
            performance_deficit: Arc::new(raw_p),
            physical_deficit: Arc::new(raw_f),
            performance_active: config
                .quantities
                .iter()
                .map(|quantity| quantity.active)
                .collect(),
            numeric_channels: Arc::new(numeric_channels),
            chunk_lengths,
            batch_metadata: Arc::new(batch_metadata),
            performance_measure: measure_p.map(Arc::new),
            physical_measure: measure_f.map(Arc::new),
            score: labels.score,
            is_good_performance: labels.is_good_performance,
            is_physically_feasible: labels.is_physically_feasible,
            is_acceptable: labels.is_acceptable,
            is_useful: labels.is_useful,
            model_rejected: labels.model_rejected,
            violated_requirement: labels.violated_requirement,
            source_indices: None,
        });
        control.advance(0, 1, 0)?;
    }
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluation_batches: batches,
        sampling,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: None,
    })
}

/// The labels, scores, rejection flags, and markers of one model panel.
pub(crate) struct PanelLabels {
    pub(crate) score: Arc<Vec<f64>>,
    pub(crate) is_good_performance: Arc<Vec<bool>>,
    pub(crate) is_physically_feasible: Arc<Vec<bool>>,
    pub(crate) is_acceptable: Arc<Vec<bool>>,
    pub(crate) is_useful: Arc<Vec<bool>>,
    pub(crate) model_rejected: Arc<Vec<bool>>,
    pub(crate) violated_requirement: Arc<Vec<Option<usize>>>,
}

/// Label the rows of one model panel from its raw deficits and the current configuration.
///
/// Input: aligned raw performance and physical deficits without NaN, and the generator of the
/// Random marker criterion. Output: the labels of `label_evaluation` on the effective deficits
/// (inactive finite performance deficits masked to negative infinity), the rejection flag of each
/// row (some raw deficit is positive infinity), and the marker of each bad row that is not rejected.
/// The Random criterion draws one value per marked row, in row order. Worst draws nothing.
/// `compute_projections` and `relabel_projections` both use this function, so a relabel computes
/// the labels with the same steps as a model run.
pub(crate) fn label_panel(
    raw_p: &Array2<f64>,
    raw_f: &Array2<f64>,
    config: &XRayConfig,
    rng: &mut impl Rng,
) -> Result<PanelLabels> {
    let n = raw_p.nrows();
    // The labels need an owned evaluation, and the projection keeps the raw deficits, so this
    // makes one copy of each deficit matrix.
    let effective = masked_deficits(raw_p, raw_f, config)?;
    let labels = label_evaluation(&effective, config.requirement_space)?;
    let rejected: Vec<bool> = (0..n)
        .map(|r| {
            raw_p
                .row(r)
                .iter()
                .chain(raw_f.row(r).iter())
                .any(|&x| x == f64::INFINITY)
        })
        .collect();
    let violated = (0..n)
        .map(|r| {
            if rejected[r] || labels.is_good_performance[r] {
                return None;
            }
            marked_requirement(
                effective.performance_deficit().row(r),
                config.marker_criterion,
                rng,
            )
        })
        .collect();
    Ok(PanelLabels {
        score: Arc::new(labels.score.to_vec()),
        is_good_performance: Arc::new(labels.is_good_performance.to_vec()),
        is_physically_feasible: Arc::new(labels.is_physically_feasible.to_vec()),
        is_acceptable: Arc::new(labels.is_acceptable.to_vec()),
        is_useful: Arc::new(labels.is_useful.to_vec()),
        model_rejected: Arc::new(rejected),
        violated_requirement: Arc::new(violated),
    })
}

/// Return the performance requirement that marks one bad sample, or `None` when no deficit is positive.
///
/// Input: the effective performance deficits of one row that is not rejected, without NaN.
/// Inactive quantities hold negative infinity there, so they are never marked.
/// `Worst` returns the first column with the largest positive deficit: a later column replaces the
/// kept one only when its deficit is strictly larger. `Random` draws one positive column uniformly
/// with one call `rng.random_range(0..count)`, where `count` is the number of positive columns.
/// So both criteria need no list of the violated columns, and the random stream is one draw per
/// row with a violation, in row order.
pub(crate) fn marked_requirement(
    deficits: ArrayView1<'_, f64>,
    criterion: MarkerCriterion,
    rng: &mut impl Rng,
) -> Option<usize> {
    match criterion {
        MarkerCriterion::Worst => {
            let mut worst: Option<(usize, f64)> = None;
            for (column, &deficit) in deficits.iter().enumerate() {
                if deficit > 0.0 && worst.is_none_or(|(_, largest)| deficit > largest) {
                    worst = Some((column, deficit));
                }
            }
            worst.map(|(column, _)| column)
        }
        MarkerCriterion::Random => {
            let count = deficits.iter().filter(|&&deficit| deficit > 0.0).count();
            if count == 0 {
                return None;
            }
            let ordinal = rng.random_range(0..count);
            deficits
                .iter()
                .enumerate()
                .filter(|&(_, &deficit)| deficit > 0.0)
                .nth(ordinal)
                .map(|(column, _)| column)
        }
    }
}

/// Describe retained evaluator arrays without counting samples, labels, or arbitrary metadata.
/// Every extra channel keeps its exact dtype. Deficits and native raw measures use little-endian f64.
pub(crate) fn numeric_layout(
    performance_columns: usize,
    physical_columns: usize,
    performance_measure_columns: Option<usize>,
    physical_measure_columns: Option<usize>,
    extra: &BTreeMap<String, NumericChannel>,
) -> Result<Vec<NumericChannelLayout>> {
    let mut layout = Vec::new();
    for (name, columns) in [
        ("performance_deficit", Some(performance_columns)),
        ("physical_deficit", Some(physical_columns)),
        ("performance_measure", performance_measure_columns),
        ("physical_measure", physical_measure_columns),
    ] {
        if let Some(columns) = columns {
            layout.push(NumericChannelLayout {
                name: name.into(),
                columns,
                element_bytes: 8,
                dtype: "<f8".into(),
            });
        }
    }
    for (name, channel) in extra {
        if matches!(
            name.as_str(),
            "performance_deficit"
                | "physical_deficit"
                | "physical_feasibility_deficit"
                | "performance_measure"
                | "physical_measure"
        ) {
            return Err(XRayError::InvalidInput(
                "extra numeric channels must not duplicate primary channel names".into(),
            ));
        }
        channel.validate()?;
        layout.push(NumericChannelLayout {
            name: name.clone(),
            columns: channel.columns,
            element_bytes: channel.element_bytes()?,
            dtype: channel.dtype.clone(),
        });
    }
    Ok(layout)
}

/// Count the bytes of the declared retained numeric channels with checked integer arithmetic.
/// The count is rows times bytes per row. It counts each panel row, also where panels share one
/// array, so it can exceed the memory that the shared arrays use.
pub(crate) fn retained_numeric_bytes(
    layout: &[NumericChannelLayout],
    rows: usize,
) -> Result<usize> {
    let bytes_per_row = layout.iter().try_fold(0usize, |total, channel| {
        channel
            .columns
            .checked_mul(channel.element_bytes)
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| XRayError::InvalidInput("numeric channel byte count overflows".into()))
    })?;
    bytes_per_row
        .checked_mul(rows)
        .ok_or_else(|| XRayError::InvalidInput("retained numeric byte count overflows".into()))
}
