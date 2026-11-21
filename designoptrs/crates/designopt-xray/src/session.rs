//! Commit complete results only when their declared producing inputs still match the live domain.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{effective_evaluation, masked_deficits, masked_evaluation, validate_batch};
use crate::{
    ConfigurationStamp, ConfigurationStatus, JobControl, PanelArrays, PanelRows, ProjectionResult,
    Result, RowLabels, StoredEvaluation, XRayConfig, XRayDomain, XRayError, XRayEvaluator,
};
use designopt_core::{DesignBox, DesignEvaluation, DesignOptError};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, IterationTimings,
    OptimizationPhase, SsoTerminationReason, label_evaluation, optimize_box_with,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

/// Optional iteration diagnostics suitable for portable JSON export.
/// Full optional numerical arrays remain in `OptimizationResult::diagnostics` during the native session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationIteration {
    pub iteration: usize,
    pub phase: OptimizationPhase,
    pub number_samples: usize,
    pub number_acceptable: usize,
    pub number_useful: usize,
    pub number_joint: usize,
    pub purity: f64,
    pub growth_rate: Option<f64>,
    pub rolled_back: bool,
    pub measure_before: f64,
    pub measure_after: f64,
    pub timings: IterationTimings,
}

/// Complete native SSO result with copied inputs, native seed, geometry, termination, and actual work.
/// Portable JSON retains iteration metrics and omits detailed arrays. Export retained arrays with `export_diagnostics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationResult {
    pub producing_configuration: ConfigurationStamp,
    pub configuration: XRayConfig,
    pub candidate_lower: Vec<f64>,
    pub candidate_upper: Vec<f64>,
    pub options: BoxSsoOptions,
    pub seed: u64,
    pub random_algorithm: String,
    pub evaluated_rows: usize,
    pub evaluation_batches: usize,
    pub n_iterations: usize,
    pub termination_reason: SsoTerminationReason,
    pub final_measure: f64,
    pub elapsed_seconds: f64,
    pub iteration_history: Vec<OptimizationIteration>,
    #[serde(skip)]
    pub diagnostics: Option<BoxOptimizationResult>,
}

impl OptimizationResult {
    /// Reconstruct finite candidate geometry from the retained coordinate vectors.
    pub fn candidate_box(&self) -> Result<DesignBox> {
        Ok(DesignBox::new(
            Array1::from(self.candidate_lower.clone()),
            Array1::from(self.candidate_upper.clone()),
        )?)
    }
}

/// Scheduled iteration limits, a capped row upper bound, and the largest scheduled batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationWorkPlan {
    pub exploration_iterations: usize,
    pub consolidation_iterations: usize,
    pub evaluation_count: usize,
    pub largest_batch_size: usize,
}

/// Plan the native SSO schedule without iterating its repeated tail or allocating sample matrices.
/// Evaluation caps bound planned rows, not iteration limits. Whole-batch admission can use fewer rows. No X-Ray memory cap rejects work.
pub fn plan_optimization(config: &XRayConfig) -> Result<OptimizationWorkPlan> {
    config.validate()?;
    if config.sample_data.is_some() {
        return Err(XRayError::InvalidInput(
            "stored observations use trim_stored_box, not model optimization".into(),
        ));
    }
    let options = &config.effective_optimization_options();
    let (exploration, consolidation) = options.phase_iterations()?;
    let schedule_rows = |schedule: &[usize], count: usize| -> Result<(usize, usize)> {
        if count == 0 {
            return Ok((0, 0));
        }
        if schedule.is_empty() {
            return Ok((
                crate::domain::checked_mul(count, options.number_samples)?,
                options.number_samples,
            ));
        }
        let explicit = count.min(schedule.len());
        let sum = schedule[..explicit].iter().try_fold(0usize, |a, &b| {
            a.checked_add(b)
                .ok_or_else(|| XRayError::InvalidInput("optimization row count overflows".into()))
        })?;
        let tail = crate::domain::checked_mul(
            count - explicit,
            *schedule.last().expect("nonempty schedule"),
        )?;
        Ok((
            sum.checked_add(tail).ok_or_else(|| {
                XRayError::InvalidInput("optimization row count overflows".into())
            })?,
            *schedule[..explicit].iter().max().expect("positive count"),
        ))
    };
    let (mut exploration_rows, ma) = schedule_rows(&options.exploration_samples, exploration)?;
    let (mut consolidation_rows, mb) =
        schedule_rows(&options.consolidation_samples, consolidation)?;
    if let Some(cap) = options.maximum_exploration_evaluations {
        exploration_rows = exploration_rows.min(cap);
    }
    if let Some(cap) = options.maximum_consolidation_evaluations {
        consolidation_rows = consolidation_rows.min(cap);
    }
    if let Some(cap) = options.maximum_function_evaluations {
        exploration_rows = exploration_rows.min(cap);
        consolidation_rows = consolidation_rows.min(cap - exploration_rows);
    }
    let rows = exploration_rows
        .checked_add(consolidation_rows)
        .ok_or_else(|| XRayError::InvalidInput("optimization row count overflows".into()))?;
    Ok(OptimizationWorkPlan {
        exploration_iterations: exploration,
        consolidation_iterations: consolidation,
        evaluation_count: rows,
        largest_batch_size: ma.max(mb),
    })
}

/// Compute native box SSO against copied inputs, without changing the live solution box.
/// The native solver checks cancellation through its evaluator and per-iteration callback.
/// Cancellation and deadlines discard the candidate; neither mechanism can interrupt a running model call.
pub fn compute_optimization<E: XRayEvaluator + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    seed: u64,
    control: &JobControl,
) -> Result<OptimizationResult> {
    let config = domain.config();
    let _plan = plan_optimization(config)?;
    control.check()?;
    let producing_configuration = domain.stamp_checked(control)?;
    let mut adapter = |samples: ArrayView2<'_, f64>| -> designopt_core::Result<DesignEvaluation> {
        let mut calculate = || -> Result<DesignEvaluation> {
            control.check()?;
            if producing_configuration != domain.stamp_checked(control)? {
                return Err(XRayError::StaleResult);
            }
            let output = evaluator.evaluate(samples, config)?;
            control.advance(samples.nrows(), 0, 0)?;
            control.check()?;
            validate_batch(&output, samples.nrows(), config)?;
            masked_evaluation(&output.evaluation, config)
        };
        calculate().map_err(|error| DesignOptError::Evaluation(error.to_string()))
    };
    let mut progress = |_record: &BoxIterationRecord| -> bool {
        let _ = control.advance(0, 0, 1);
        control.check().is_err()
    };
    let mut callbacks = BoxSsoCallbacks {
        progress: Some(&mut progress),
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let options = config.effective_optimization_options();
    let result = optimize_box_with(
        &mut adapter,
        &config.solution_box()?,
        &config.design_space()?,
        &options,
        &mut rng,
        &mut callbacks,
    );
    control.check()?;
    if producing_configuration != domain.stamp_checked(control)? {
        return Err(XRayError::StaleResult);
    }
    let result = result?;
    let history = result
        .iterations
        .iter()
        .map(|x| OptimizationIteration {
            iteration: x.iteration,
            phase: x.phase,
            number_samples: x.number_samples,
            number_acceptable: x.number_acceptable,
            number_useful: x.number_useful,
            number_joint: x.number_joint,
            purity: x.purity,
            growth_rate: x.growth_rate,
            rolled_back: x.rolled_back,
            measure_before: x.measure_before,
            measure_after: x.measure_after,
            timings: x.timings.clone(),
        })
        .collect();
    Ok(OptimizationResult {
        producing_configuration,
        configuration: config.clone(),
        candidate_lower: result.candidate_box.lower().to_vec(),
        candidate_upper: result.candidate_box.upper().to_vec(),
        options,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluated_rows: result.evaluated_rows,
        evaluation_batches: result.evaluation_batches,
        n_iterations: result.n_iterations,
        termination_reason: result.termination_reason,
        final_measure: result.final_measure,
        elapsed_seconds: result.elapsed_seconds,
        iteration_history: history,
        diagnostics: Some(result),
    })
}

/// A cached sample selection. It copies the full design and channels and never calls the evaluator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectedSample {
    pub projection_index: usize,
    pub sample_index: usize,
    pub values: Vec<f64>,
    #[serde(with = "crate::wire::vector")]
    pub performance_deficit: Vec<f64>,
    #[serde(with = "crate::wire::vector")]
    pub physical_deficit: Vec<f64>,
    #[serde(with = "crate::wire::vector")]
    pub performance_measure: Vec<f64>,
    #[serde(with = "crate::wire::vector")]
    pub physical_measure: Vec<f64>,
}

impl SelectedSample {
    /// Describe the response and physical feasibility of the selected row in one line.
    ///
    /// The response is `rejected` when any deficit is positive infinity, otherwise `available`.
    /// Physical feasibility is `unavailable` for a rejected response, `not required` without physical
    /// requirements, and otherwise `feasible` when every physical deficit is nonpositive.
    /// `stored` selects the word `Stored` instead of `Model` for the response, as Python does.
    pub fn response_summary(&self, stored: bool) -> String {
        let (response, physical) = self.response_states();
        format!(
            "{} response: {response}; Physical feasibility: {physical}",
            if stored { "Stored" } else { "Model" },
        )
    }

    /// Return the response state and the physical feasibility state of the selected row.
    /// `response_summary` documents their meanings.
    pub fn response_states(&self) -> (&'static str, &'static str) {
        let rejected = self
            .performance_deficit
            .iter()
            .chain(&self.physical_deficit)
            .any(|value| *value == f64::INFINITY);
        let physical = if rejected {
            "unavailable"
        } else if self.physical_deficit.is_empty() {
            "not required"
        } else if self.physical_deficit.iter().all(|value| *value <= 0.0) {
            "feasible"
        } else {
            "infeasible"
        };
        (if rejected { "rejected" } else { "available" }, physical)
    }
}

/// Retained evidence and selection for one mutable domain. Historical evidence stays inspectable after edits.
pub struct XRaySession {
    pub domain: XRayDomain,
    pub(crate) projection_result: Option<ProjectionResult>,
    pub(crate) optimization_result: Option<OptimizationResult>,
    pub(crate) optimization_configuration: Option<ConfigurationStamp>,
    pub(crate) selected: Option<SelectedSample>,
}

impl XRaySession {
    /// Create an empty session for an already validated domain. No evaluator is called.
    pub fn new(domain: XRayDomain) -> Self {
        Self {
            domain,
            projection_result: None,
            optimization_result: None,
            optimization_configuration: None,
            selected: None,
        }
    }
    /// Return retained projections, including historical evidence. Check `projections_current` before selection or export.
    pub fn projection_result(&self) -> Option<&ProjectionResult> {
        self.projection_result.as_ref()
    }
    /// Return retained optimization, including historical evidence.
    pub fn optimization_result(&self) -> Option<&OptimizationResult> {
        self.optimization_result.as_ref()
    }
    /// Return the cached selected sample. It becomes historical whenever the configuration changes.
    pub fn selected(&self) -> Option<&SelectedSample> {
        self.selected.as_ref()
    }
    /// Compare projection-producing inputs to live declared values. Missing declarations remain explicitly unverifiable.
    pub fn projections_configuration_status(&self) -> Result<ConfigurationStatus> {
        self.domain.configuration_status(
            self.projection_result
                .as_ref()
                .map(|result| &result.producing_configuration),
        )
    }
    /// Compare accepted optimization inputs to live declarations after installation of its selected box.
    pub fn optimization_configuration_status(&self) -> Result<ConfigurationStatus> {
        self.domain
            .configuration_status(self.optimization_configuration.as_ref())
    }
    /// Report whether retained projections match every declared current input.
    pub fn projections_current(&self) -> bool {
        self.projection_result.as_ref().is_some_and(|x| {
            self.domain
                .stamp_matches(&x.producing_configuration)
                .unwrap_or(false)
        })
    }
    /// Report whether optimization evidence matches the configuration after its candidate box was installed.
    pub fn optimization_current(&self) -> bool {
        self.optimization_result.is_some()
            && self
                .optimization_configuration
                .as_ref()
                .is_some_and(|x| self.domain.stamp_matches(x).unwrap_or(false))
    }
    /// Commit complete current projection evidence atomically. A rejected result leaves all retained evidence unchanged.
    /// The result must match the live domain, and `check_projection_record` must accept it.
    pub fn commit_projections(&mut self, result: ProjectionResult) -> Result<()> {
        if !self.domain.stamp_matches(&result.producing_configuration)? {
            return Err(XRayError::StaleResult);
        }
        check_projection_record(&result)?;
        self.projection_result = Some(result);
        self.selected = None;
        Ok(())
    }
    /// Commit a projection result that a worker started with `XRayWorker::start_with_checked_records`
    /// produced. That worker ran `check_projection_record` on the result in its own thread, so this
    /// commit only checks that the result still matches the live domain.
    ///
    /// The checks of the record depend only on the record, so running them in the worker gives the
    /// same answer as running them here. A record that fails them arrives as a job error with the
    /// same text. The window thread then does no pass over the samples or stored rows.
    #[cfg(feature = "gui")]
    pub(crate) fn commit_checked_projections(&mut self, result: ProjectionResult) -> Result<()> {
        if !self.domain.stamp_matches(&result.producing_configuration)? {
            return Err(XRayError::StaleResult);
        }
        self.projection_result = Some(result);
        self.selected = None;
        Ok(())
    }
    /// Install a complete current optimization candidate and its evidence. Earlier projection evidence becomes historical.
    pub fn commit_optimization(&mut self, result: OptimizationResult) -> Result<()> {
        if !self.domain.stamp_matches(&result.producing_configuration)? {
            return Err(XRayError::StaleResult);
        }
        if *result.configuration.numerical_configuration()?
            != *result.producing_configuration.numerical_configuration
            || *result.configuration.stamp_configuration()?
                != *result.producing_configuration.configuration
        {
            return Err(XRayError::InvalidInput(
                "optimization inputs differ from their producing declaration".into(),
            ));
        }
        let bounds = result.candidate_box()?;
        let mut domain = self.domain.clone();
        domain.set_solution_box(&bounds)?;
        let accepted_configuration = domain.stamp()?;
        self.domain = domain;
        self.optimization_configuration = Some(accepted_configuration);
        self.optimization_result = Some(result);
        self.selected = None;
        Ok(())
    }
    /// Install the box of a stored trim whose producing configuration still matches.
    /// A stored trim has no iteration evidence. Earlier projection evidence becomes historical.
    pub fn commit_stored_trim(&mut self, trim: crate::StoredTrimResult) -> Result<()> {
        if !self.domain.stamp_matches(&trim.producing_configuration)? {
            return Err(XRayError::StaleResult);
        }
        self.domain.set_solution_box(&trim.result.candidate_box)?;
        self.selected = None;
        Ok(())
    }
    /// Discard obsolete optimization evidence while preserving edited bounds and projection evidence.
    pub fn discard_optimization(&mut self) {
        self.optimization_result = None;
        self.optimization_configuration = None;
    }
    /// Select the nearest cached sample in design-length-normalized pair coordinates.
    /// Require finite click coordinates and current evidence. This copies full design values and cached quantities.
    pub fn select_nearest(
        &mut self,
        projection_index: usize,
        x: f64,
        y: f64,
    ) -> Result<SelectedSample> {
        if !self.projections_current() {
            return Err(XRayError::StaleResult);
        }
        if !x.is_finite() || !y.is_finite() {
            return Err(XRayError::InvalidInput(
                "selection coordinates must be finite".into(),
            ));
        }
        let result = self
            .projection_result
            .as_ref()
            .expect("current evidence exists");
        let p = result.projections.get(projection_index).ok_or_else(|| {
            XRayError::InvalidInput("projection index is outside retained evidence".into())
        })?;
        let variables = &result.configuration.variables;
        let [a, b] = p.pair;
        let dx = variables[a].upper - variables[a].lower;
        let dy = variables[b].upper - variables[b].lower;
        if x < variables[a].lower
            || x > variables[a].upper
            || y < variables[b].lower
            || y > variables[b].upper
        {
            return Err(XRayError::InvalidInput(
                "selection coordinates must lie inside the displayed design intervals".into(),
            ));
        }
        let target_x = (x - variables[a].lower) / dx;
        let target_y = (y - variables[b].lower) / dy;
        let index = (0..p.len())
            .min_by(|&i, &j| {
                let distance = |row: usize| {
                    ((p.coordinate(row, a) - variables[a].lower) / dx - target_x)
                        .hypot((p.coordinate(row, b) - variables[b].lower) / dy - target_y)
                };
                distance(i).total_cmp(&distance(j))
            })
            .ok_or_else(|| XRayError::InvalidInput("projection has no samples".into()))?;
        let selected = SelectedSample {
            projection_index,
            sample_index: index,
            values: p.sample_row(index).to_vec(),
            performance_deficit: p.performance_deficit_row(index).to_vec(),
            physical_deficit: p.physical_deficit_row(index).to_vec(),
            performance_measure: p
                .performance_measure_row(index)
                .map_or_else(Vec::new, |row| row.to_vec()),
            physical_measure: p
                .physical_measure_row(index)
                .map_or_else(Vec::new, |row| row.to_vec()),
        };
        self.selected = Some(selected.clone());
        Ok(selected)
    }
}

/// Check a projection record before a commit: `validate_projections`, and then that its configuration
/// gives the configuration text of its producing stamp (`XRayConfig::stamp_configuration`).
/// The checks read only the record, so any thread can run them. Errors name the first failed check.
pub(crate) fn check_projection_record(result: &ProjectionResult) -> Result<()> {
    validate_projections(result)?;
    if *result.configuration.stamp_configuration()? != *result.producing_configuration.configuration
    {
        return Err(XRayError::InvalidInput(
            "projection configuration differs from its producing declaration".into(),
        ));
    }
    Ok(())
}

/// Validate imported or externally supplied projection structure, dimensions, declared work, and finite samples.
///
/// Model results: every panel owns its arrays (`PanelRows::Sampled`). A panel that shares every
/// row-aligned array with an earlier checked panel (see `PanelArrays`) skips the checks that read
/// only these arrays: the value scans, the labels, and the markers. These checks give the same
/// answer for the same arrays. The checks that depend on the pair or its sampling box always run.
/// A record read from a file shares no array, so every panel of it is checked completely.
/// A result with a `reused` record (see `compute_projections_reusing`) counts only its evaluated
/// pairs for the sampler calls, the batches, and the evaluation count.
///
/// Stored results: every panel holds source indices into one shared `StoredEvaluation`. Its
/// deficits and labels are checked once, against the stored observations of the configuration.
/// Each panel must list exactly the eligible rows of its pair. Eligible rows meet the bounds of
/// their pair by definition, so no per-row bound check is needed. The stored values are scanned
/// once, by `XRayConfig::validate`.
pub(crate) fn validate_projections(result: &ProjectionResult) -> Result<()> {
    result.configuration.validate()?;
    let config = &result.configuration;
    let stored_data = config.sample_data.as_ref();
    let (mut expected_plan, pair_rows) = match stored_data {
        Some(data) => config.stored_work_plan(crate::stored::rows_of_pairs(data, config)?)?,
        None => (config.plan_workload()?, Vec::new()),
    };
    let qp = config.quantities.len();
    let qf = config.physical_quantities.len();
    if let Some(projection) = result.projections.first() {
        let no_channels = BTreeMap::new();
        let (measure_p, measure_f, channels) = match &projection.rows {
            PanelRows::Sampled(arrays) => (
                arrays.performance_measure.as_deref().map(Array2::ncols),
                arrays.physical_measure.as_deref().map(Array2::ncols),
                arrays.numeric_channels.as_ref(),
            ),
            PanelRows::Stored(rows) => (
                rows.source.retain_raw_measures.then_some(qp),
                rows.source.retain_raw_measures.then_some(qf),
                &no_channels,
            ),
        };
        expected_plan.numeric_channel_layout =
            crate::projection::numeric_layout(qp, qf, measure_p, measure_f, channels)?;
        expected_plan.retained_numeric_bytes = crate::projection::retained_numeric_bytes(
            &expected_plan.numeric_channel_layout,
            expected_plan.sample_count,
        )?;
    }
    let stored = config.sample_data.is_some();
    let pairs = config.projection_pairs();
    let sources = config.sample_sources();
    // A pair that reuses the samples of an equivalent pair adds no sampler call and no batch.
    // A pair that a reusing run copied from an earlier run adds none either.
    let drawn = sources.iter().filter(|source| source.is_none()).count();
    let copied = match &result.reused {
        Some(record) => crate::reuse::check_reuse_record(record, result, &sources)?,
        None => 0,
    };
    let evaluated = drawn - copied;
    if !stored {
        expected_plan.evaluation_count =
            crate::domain::checked_mul(evaluated, config.samples_per_pair)?;
    }
    let expected_sampling_calls = if stored { 0 } else { evaluated };
    let expected_sampling_rows = if stored {
        0
    } else {
        result.work_plan.evaluation_count
    };
    let expected_batches = if stored {
        0
    } else {
        evaluated * config.samples_per_pair.div_ceil(config.batch_size)
    };
    if *config.numerical_configuration()? != *result.producing_configuration.numerical_configuration
        || result.sampling.calls != expected_sampling_calls
        || result.sampling.returned_rows != expected_sampling_rows
        || (stored && result.sampling.prediction_work.is_some())
        || result
            .sampling
            .prediction_work
            .is_some_and(|work| work.rows > 0 && work.batches == 0)
        || result.work_plan != expected_plan
        || result.projections.len() != pairs.len()
        || result.evaluation_batches != expected_batches
        || !result.elapsed_seconds.is_finite()
        || result.elapsed_seconds < 0.0
    {
        return Err(XRayError::InvalidInput(
            "projection record has inconsistent plan, count, or elapsed time".into(),
        ));
    }
    // A relabeled record keeps the counts of its model run, which drew the same samples.
    if let Some(record) = &result.relabel {
        crate::relabel::check_relabel_record(record, config)?;
    }
    let active: Vec<bool> = config
        .quantities
        .iter()
        .map(|quantity| quantity.active)
        .collect();
    match stored_data {
        Some(data) => validate_stored_panels(result, data, &pairs, &pair_rows, &active),
        None => validate_model_panels(result, &pairs, &sources, &expected_plan, &active),
    }
}

/// Check the panels of a stored result: one shared evaluation that describes the stored
/// observations, and in each panel the pair, the activation, and the eligible rows of the pair.
fn validate_stored_panels(
    result: &ProjectionResult,
    data: &crate::XRaySampleData,
    pairs: &[[usize; 2]],
    pair_rows: &[Vec<usize>],
    active: &[bool],
) -> Result<()> {
    let differs = || {
        XRayError::InvalidInput(
            "stored projection differs from its named source observations".into(),
        )
    };
    let mut shared: Option<&Arc<StoredEvaluation>> = None;
    for ((p, &pair), rows) in result.projections.iter().zip(pairs).zip(pair_rows) {
        let PanelRows::Stored(panel) = &p.rows else {
            return Err(differs());
        };
        let source = shared.get_or_insert(&panel.source);
        if !Arc::ptr_eq(source, &panel.source) {
            return Err(XRayError::InvalidInput(
                "stored panels must share one stored evaluation".into(),
            ));
        }
        if p.pair != pair {
            return Err(XRayError::InvalidInput(
                "projection record has invalid sample or channel alignment".into(),
            ));
        }
        if p.performance_active != active {
            return Err(XRayError::InvalidInput("projection activation, batches, or numeric layout disagrees with its producing inputs".into()));
        }
        if *panel.source_indices != *rows {
            return Err(differs());
        }
    }
    match shared {
        Some(source) => check_stored_evaluation(source, data, &result.configuration),
        None => Ok(()),
    }
}

/// Check that `source` holds the deficits and labels of every stored row of `data` under `config`.
///
/// The observations must be those of the configuration. The raw deficits must equal the
/// conversion of the stored measures. The labels must equal `label_evaluation` of the effective
/// deficits. The rejection flag and the marker of each row must agree with its deficits, as in a
/// model panel. The Random criterion is checked for a violated column, not for the drawn one.
fn check_stored_evaluation(
    source: &StoredEvaluation,
    data: &crate::XRaySampleData,
    config: &XRayConfig,
) -> Result<()> {
    let n = data.number_rows();
    let (qp, qf) = (config.quantities.len(), config.physical_quantities.len());
    if source.observations != *data || source.retain_raw_measures != config.retain_raw_measures {
        return Err(XRayError::InvalidInput(
            "stored projection differs from its named source observations".into(),
        ));
    }
    if source.performance_deficit.dim() != (n, qp)
        || source.physical_deficit.dim() != (n, qf)
        || [
            &source.is_good_performance,
            &source.is_physically_feasible,
            &source.is_acceptable,
            &source.is_useful,
            &source.model_rejected,
        ]
        .iter()
        .any(|flags| flags.len() != n)
        || source.score.len() != n
        || source.score.iter().any(|x| x.is_nan())
        || source.violated_requirement.len() != n
        || source
            .violated_requirement
            .iter()
            .flatten()
            .any(|&i| i >= qp)
    {
        return Err(XRayError::InvalidInput(
            "projection record has invalid sample or channel alignment".into(),
        ));
    }
    let deficits = crate::stored::stored_deficits(data, config)?;
    if source.performance_deficit != *deficits.performance_deficit()
        || source.physical_deficit != *deficits.physical_feasibility_deficit()
    {
        return Err(XRayError::InvalidInput(
            "stored projection differs from its named source observations".into(),
        ));
    }
    let effective = effective_evaluation(&deficits, config)?;
    let labels = label_evaluation(&effective, config.requirement_space)?;
    if source.score != labels.score.to_vec()
        || source.is_good_performance != labels.is_good_performance.to_vec()
        || source.is_physically_feasible != labels.is_physically_feasible.to_vec()
        || source.is_acceptable != labels.is_acceptable.to_vec()
        || source.is_useful != labels.is_useful.to_vec()
    {
        return Err(XRayError::InvalidInput(
            "projection labels or effective deficits disagree with raw numerical evidence".into(),
        ));
    }
    for row in 0..n {
        check_row_marker(
            deficits.performance_deficit().row(row),
            deficits.physical_feasibility_deficit().row(row),
            effective.performance_deficit().row(row),
            source.row_labels(row),
            config,
        )?;
    }
    Ok(())
}

/// Check the panels of a model result. `expected_plan` holds the expected numeric channel layout.
fn validate_model_panels(
    result: &ProjectionResult,
    pairs: &[[usize; 2]],
    sources: &[Option<usize>],
    expected_plan: &crate::XRayWorkPlan,
    active: &[bool],
) -> Result<()> {
    let config = &result.configuration;
    let qp = config.quantities.len();
    let qf = config.physical_quantities.len();
    let n = config.samples_per_pair;
    // The array identities of the panels whose array checks passed. A later panel that shares
    // every row-aligned array with one of them gives the same answers, so it skips these checks.
    let mut checked_arrays: Vec<ArrayIdentity> = Vec::new();
    for (panel, (p, &pair)) in result.projections.iter().zip(pairs).enumerate() {
        let a = model_arrays(p)?;
        // A reused projection holds the rows of its source, with its own axis order: the same
        // samples, deficits, raw measures, and retained numeric channels.
        if let Some(source) = sources[panel] {
            let original = model_arrays(&result.projections[source])?;
            if p.pair != pair
                || !shared_or_equal(&a.samples, &original.samples)
                || !shared_or_equal(&a.performance_deficit, &original.performance_deficit)
                || !shared_or_equal(&a.physical_deficit, &original.physical_deficit)
                || !optional_shared_or_equal(&a.performance_measure, &original.performance_measure)
                || !optional_shared_or_equal(&a.physical_measure, &original.physical_measure)
                || !shared_or_equal(&a.numeric_channels, &original.numeric_channels)
                || !shared_or_equal(&a.violated_requirement, &original.violated_requirement)
            {
                return Err(XRayError::InvalidInput(
                    "a projection that reuses samples differs from its equivalent pair".into(),
                ));
            }
        }
        let identity = ArrayIdentity::of(a);
        // Every array check below reads only the arrays and the configuration.
        let arrays_checked = checked_arrays.contains(&identity);
        if p.pair != pair
            || a.samples.dim() != (n, config.variables.len())
            || (!arrays_checked && a.samples.iter().any(|x| !x.is_finite()))
            || a.performance_deficit.dim() != (n, qp)
            || (!arrays_checked && a.performance_deficit.iter().any(|x| x.is_nan()))
            || a.physical_deficit.dim() != (n, qf)
            || (!arrays_checked && a.physical_deficit.iter().any(|x| x.is_nan()))
            || [
                &a.is_good_performance,
                &a.is_physically_feasible,
                &a.is_acceptable,
                &a.is_useful,
                &a.model_rejected,
            ]
            .iter()
            .any(|v| v.len() != n)
            || a.score.len() != n
            || (!arrays_checked && a.score.iter().any(|x| x.is_nan()))
            || a.violated_requirement.len() != n
            || (!arrays_checked && a.violated_requirement.iter().flatten().any(|&i| i >= qp))
        {
            return Err(XRayError::InvalidInput(
                "projection record has invalid sample or channel alignment".into(),
            ));
        }
        let layout = crate::projection::numeric_layout(
            qp,
            qf,
            a.performance_measure.as_deref().map(Array2::ncols),
            a.physical_measure.as_deref().map(Array2::ncols),
            &a.numeric_channels,
        )?;
        let chunks: Vec<usize> = (0..n)
            .step_by(config.batch_size)
            .map(|offset| config.batch_size.min(n - offset))
            .collect();
        if layout != expected_plan.numeric_channel_layout
            || a.numeric_channels.values().any(|channel| channel.rows != n)
            || a.chunk_lengths != chunks
            || a.batch_metadata.len() != chunks.len()
            || p.performance_active != active
        {
            return Err(XRayError::InvalidInput("projection activation, batches, or numeric layout disagrees with its producing inputs".into()));
        }
        for (channel, width) in [(&a.performance_measure, qp), (&a.physical_measure, qf)] {
            if let Some(m) = channel
                && (m.dim() != (n, width) || (!arrays_checked && m.iter().any(|x| x.is_nan())))
            {
                return Err(XRayError::InvalidInput(
                    "projection raw channel alignment is invalid".into(),
                ));
            }
        }
        // The effective deficits and the labels depend only on the arrays and the configuration.
        // The shape and NaN checks above passed, so one copy of each deficit matrix suffices.
        let effective = if arrays_checked {
            None
        } else {
            let effective = masked_deficits(&a.performance_deficit, &a.physical_deficit, config)?;
            let labels = label_evaluation(&effective, config.requirement_space)?;
            if *a.score != labels.score.to_vec()
                || *a.is_good_performance != labels.is_good_performance.to_vec()
                || *a.is_physically_feasible != labels.is_physically_feasible.to_vec()
                || *a.is_acceptable != labels.is_acceptable.to_vec()
                || *a.is_useful != labels.is_useful.to_vec()
            {
                return Err(XRayError::InvalidInput(
                    "projection labels or effective deficits disagree with raw numerical evidence"
                        .into(),
                ));
            }
            Some(effective)
        };
        for row in 0..n {
            for (column, variable) in config.variables.iter().enumerate() {
                let (lower, upper) = if pair.contains(&column) {
                    (variable.lower, variable.upper)
                } else {
                    (variable.box_lower, variable.box_upper)
                };
                let value = a.samples[(row, column)];
                if value < lower || value > upper {
                    return Err(XRayError::InvalidInput(
                        "stored sample lies outside its producing projection bounds".into(),
                    ));
                }
            }
            // The bounds depend on the pair. The checks that follow read only the arrays.
            let Some(effective) = &effective else {
                continue;
            };
            check_row_marker(
                a.performance_deficit.row(row),
                a.physical_deficit.row(row),
                effective.performance_deficit().row(row),
                p.row_labels(row),
                config,
            )?;
        }
        if !arrays_checked {
            checked_arrays.push(identity);
        }
    }
    Ok(())
}

/// Return the arrays of a model panel, or an error for a stored panel in a model result.
fn model_arrays(p: &crate::Projection) -> Result<&PanelArrays> {
    match &p.rows {
        PanelRows::Sampled(arrays) => Ok(arrays),
        PanelRows::Stored(_) => Err(XRayError::InvalidInput(
            "model projections cannot claim stored source row indices".into(),
        )),
    }
}

/// Check the rejection flag and the violation marker of one row against its deficits.
///
/// Inputs: the raw performance and physical deficits of the row, its effective performance
/// deficits, its labels, and the configuration. A row is rejected exactly when a raw deficit is
/// positive infinity. A rejected or good row has no marker. A bad row has a marker on a column
/// with a positive effective deficit; with the Worst criterion, it is the first largest one.
fn check_row_marker(
    raw_performance: ArrayView1<'_, f64>,
    raw_physical: ArrayView1<'_, f64>,
    effective_performance: ArrayView1<'_, f64>,
    labels: RowLabels,
    config: &XRayConfig,
) -> Result<()> {
    let rejected = raw_performance
        .iter()
        .chain(raw_physical.iter())
        .any(|&x| x == f64::INFINITY);
    if rejected != labels.model_rejected {
        return Err(XRayError::InvalidInput(
            "model rejection label disagrees with explicit infinite deficits".into(),
        ));
    }
    if rejected || labels.is_good_performance {
        if labels.violated_requirement.is_some() {
            return Err(XRayError::InvalidInput(
                "rejected or good sample cannot carry an ordinary violation marker".into(),
            ));
        }
        return Ok(());
    }
    let Some(marked) = labels.violated_requirement else {
        return Err(XRayError::InvalidInput(
            "bad sample requires an active violated requirement marker".into(),
        ));
    };
    if effective_performance[marked] <= 0.0 {
        return Err(XRayError::InvalidInput(
            "requirement marker does not identify a violation".into(),
        ));
    }
    if config.marker_criterion.unwrap_or_default() == crate::MarkerCriterion::Worst {
        let worst = (0..effective_performance.len()).reduce(|a, b| {
            if effective_performance[b] > effective_performance[a] {
                b
            } else {
                a
            }
        });
        if Some(marked) != worst {
            return Err(XRayError::InvalidInput(
                "worst requirement marker disagrees with deficit ordering".into(),
            ));
        }
    }
    Ok(())
}

/// The identity of every row-aligned array of one model panel, by the address of its shared value.
/// Two panels with equal identities share every row-aligned array, so they hold equal values.
/// The addresses stay valid while the record that holds the projections exists.
#[derive(PartialEq, Eq)]
struct ArrayIdentity([*const (); 13]);

impl ArrayIdentity {
    /// Return the addresses of the shared arrays of `p`. A missing optional array has a null address.
    fn of(p: &PanelArrays) -> Self {
        fn shared<T>(value: &Arc<T>) -> *const () {
            Arc::as_ptr(value).cast()
        }
        fn optional<T>(value: &Option<Arc<T>>) -> *const () {
            value.as_ref().map_or(std::ptr::null(), shared)
        }
        Self([
            shared(&p.samples),
            shared(&p.performance_deficit),
            shared(&p.physical_deficit),
            optional(&p.performance_measure),
            optional(&p.physical_measure),
            shared(&p.numeric_channels),
            shared(&p.score),
            shared(&p.is_good_performance),
            shared(&p.is_physically_feasible),
            shared(&p.is_acceptable),
            shared(&p.is_useful),
            shared(&p.model_rejected),
            shared(&p.violated_requirement),
        ])
    }
}

/// Return whether two shared values are the same value or hold equal values.
/// The address comparison makes a shared array cost nothing to compare.
fn shared_or_equal<T: PartialEq>(left: &Arc<T>, right: &Arc<T>) -> bool {
    Arc::ptr_eq(left, right) || left == right
}

/// Return whether two optional shared values are both missing, or are shared or equal.
fn optional_shared_or_equal<T: PartialEq>(left: &Option<Arc<T>>, right: &Option<Arc<T>>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => shared_or_equal(left, right),
        (None, None) => true,
        _ => false,
    }
}
