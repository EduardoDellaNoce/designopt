//! Commit complete results only when their declared producing inputs still match the live domain.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{masked_evaluation, validate_batch};
use crate::{
    ConfigurationStamp, ConfigurationStatus, JobControl, ProjectionResult, Result, XRayConfig,
    XRayDomain, XRayError, XRayEvaluator,
};
use designopt_core::{DesignBox, DesignEvaluation, DesignOptError};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, IterationTimings,
    OptimizationPhase, SsoTerminationReason, label_evaluation, optimize_box_with,
};
use ndarray::{Array1, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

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

/// Maximum admitted optimization rows, batch size, and estimated library array memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationWorkPlan {
    pub exploration_iterations: usize,
    pub consolidation_iterations: usize,
    pub evaluation_count: usize,
    pub largest_batch_size: usize,
    pub memory_estimate_bytes: usize,
    pub hard_deadline_enforced: bool,
}

/// Plan the native SSO schedule without iterating its repeated tail or allocating sample matrices.
/// Declared evaluator rows bound work, but evaluator-internal memory and time remain outside this estimate.
pub fn plan_optimization(config: &XRayConfig) -> Result<OptimizationWorkPlan> {
    config.validate()?;
    let options = &config.optimization_options;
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
    let (a, ma) = schedule_rows(&options.exploration_samples, exploration)?;
    let (b, mb) = schedule_rows(&options.consolidation_samples, consolidation)?;
    let rows = a
        .checked_add(b)
        .ok_or_else(|| XRayError::InvalidInput("optimization row count overflows".into()))?;
    let largest = ma.max(mb);
    let channels = config.variables.len()
        + 2 * (config.quantities.len() + config.physical_quantities.len())
        + 12;
    // Retention can keep every iteration array. Otherwise only one working sample batch remains live.
    let retained = if options.retain_history
        && (options.save_evaluated_samples || options.save_evaluation || options.save_labels)
    {
        rows
    } else {
        0
    };
    let arrays = crate::domain::checked_mul(
        crate::domain::checked_mul(
            largest
                .checked_mul(3)
                .and_then(|x| x.checked_add(retained))
                .ok_or_else(|| {
                    XRayError::InvalidInput("optimization allocation count overflows".into())
                })?,
            channels,
        )?,
        8,
    )?;
    let records = crate::domain::checked_mul(
        if options.retain_history {
            exploration
                .checked_add(consolidation)
                .ok_or_else(|| XRayError::InvalidInput("iteration count overflows".into()))?
        } else {
            0
        },
        1024 + config.variables.len() * 32,
    )?;
    let memory = arrays
        .checked_add(records)
        .ok_or_else(|| XRayError::InvalidInput("optimization memory estimate overflows".into()))?;
    if rows > config.limits.maximum_total_evaluations || memory > config.limits.maximum_memory_bytes
    {
        return Err(XRayError::InvalidInput(
            "optimization exceeds configured evaluator-row or memory limits".into(),
        ));
    }
    Ok(OptimizationWorkPlan {
        exploration_iterations: exploration,
        consolidation_iterations: consolidation,
        evaluation_count: rows,
        largest_batch_size: largest,
        memory_estimate_bytes: memory,
        hard_deadline_enforced: false,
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
    let mut options = config.optimization_options.clone();
    options.requirement_space = config.requirement_space;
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
                .stamp()
                .is_ok_and(|stamp| stamp == x.producing_configuration)
        })
    }
    /// Report whether optimization evidence matches the configuration after its candidate box was installed.
    pub fn optimization_current(&self) -> bool {
        self.optimization_result.is_some()
            && self
                .optimization_configuration
                .as_ref()
                .is_some_and(|x| self.domain.stamp().is_ok_and(|stamp| stamp == *x))
    }
    /// Commit complete current projection evidence atomically. A rejected result leaves all retained evidence unchanged.
    pub fn commit_projections(&mut self, result: ProjectionResult) -> Result<()> {
        if result.producing_configuration != self.domain.stamp()? {
            return Err(XRayError::StaleResult);
        }
        validate_projections(&result)?;
        if serde_json::to_string(&result.configuration)
            .map_err(|e| XRayError::InvalidInput(e.to_string()))?
            != result.producing_configuration.configuration
        {
            return Err(XRayError::InvalidInput(
                "projection configuration differs from its producing declaration".into(),
            ));
        }
        self.projection_result = Some(result);
        self.selected = None;
        Ok(())
    }
    /// Install a complete current optimization candidate and its evidence. Earlier projection evidence becomes historical.
    pub fn commit_optimization(&mut self, result: OptimizationResult) -> Result<()> {
        if result.producing_configuration != self.domain.stamp()? {
            return Err(XRayError::StaleResult);
        }
        if result.configuration.numerical_configuration()?
            != result.producing_configuration.numerical_configuration
            || serde_json::to_string(&result.configuration)
                .map_err(|error| XRayError::InvalidInput(error.to_string()))?
                != result.producing_configuration.configuration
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
        let index = (0..p.samples.nrows())
            .min_by(|&i, &j| {
                let distance = |row: usize| {
                    ((p.samples[(row, a)] - variables[a].lower) / dx - target_x)
                        .hypot((p.samples[(row, b)] - variables[b].lower) / dy - target_y)
                };
                distance(i).total_cmp(&distance(j))
            })
            .ok_or_else(|| XRayError::InvalidInput("projection has no samples".into()))?;
        let selected = SelectedSample {
            projection_index,
            sample_index: index,
            values: p.samples.row(index).to_vec(),
            performance_deficit: p.performance_deficit.row(index).to_vec(),
            physical_deficit: p.physical_deficit.row(index).to_vec(),
            performance_measure: p
                .performance_measure
                .as_ref()
                .map_or_else(Vec::new, |m| m.row(index).to_vec()),
            physical_measure: p
                .physical_measure
                .as_ref()
                .map_or_else(Vec::new, |m| m.row(index).to_vec()),
        };
        self.selected = Some(selected.clone());
        Ok(selected)
    }
}

/// Validate imported or externally supplied projection structure, dimensions, declared work, and finite samples.
pub(crate) fn validate_projections(result: &ProjectionResult) -> Result<()> {
    result.configuration.validate()?;
    let config = &result.configuration;
    if config.numerical_configuration()? != result.producing_configuration.numerical_configuration
        || result.sampling.calls != config.desired_pairs.len()
        || result.sampling.returned_rows != result.work_plan.sample_count
        || result
            .sampling
            .prediction_work
            .is_some_and(|work| work.rows > 0 && work.batches == 0)
        || result.work_plan != config.plan_workload()?
        || result.projections.len() != config.desired_pairs.len()
        || result.evaluation_batches
            != config.desired_pairs.len() * config.samples_per_pair.div_ceil(config.batch_size)
        || !result.elapsed_seconds.is_finite()
        || result.elapsed_seconds < 0.0
    {
        return Err(XRayError::InvalidInput(
            "projection record has inconsistent plan, count, or elapsed time".into(),
        ));
    }
    for (p, &pair) in result.projections.iter().zip(&config.desired_pairs) {
        let n = config.samples_per_pair;
        let qp = config.quantities.len();
        let qf = config.physical_quantities.len();
        if p.pair != pair
            || p.samples.dim() != (n, config.variables.len())
            || p.samples.iter().any(|x| !x.is_finite())
            || [&p.performance_deficit, &p.raw_performance_deficit]
                .iter()
                .any(|m| m.dim() != (n, qp) || m.iter().any(|x| x.is_nan()))
            || [&p.physical_deficit, &p.raw_physical_deficit]
                .iter()
                .any(|m| m.dim() != (n, qf) || m.iter().any(|x| x.is_nan()))
            || [
                &p.is_good_performance,
                &p.is_physically_feasible,
                &p.is_acceptable,
                &p.is_useful,
                &p.model_rejected,
            ]
            .iter()
            .any(|v| v.len() != n)
            || p.score.len() != n
            || p.score.iter().any(|x| x.is_nan())
            || p.violated_requirement.len() != n
            || p.violated_requirement.iter().flatten().any(|&i| i >= qp)
        {
            return Err(XRayError::InvalidInput(
                "projection record has invalid sample or channel alignment".into(),
            ));
        }
        for (channel, width) in [(&p.performance_measure, qp), (&p.physical_measure, qf)] {
            if let Some(m) = channel
                && (m.dim() != (n, width) || m.iter().any(|x| x.is_nan()))
            {
                return Err(XRayError::InvalidInput(
                    "projection raw channel alignment is invalid".into(),
                ));
            }
        }
        let raw = DesignEvaluation::new(
            p.raw_performance_deficit.clone(),
            p.raw_physical_deficit.clone(),
        )?;
        let effective = masked_evaluation(&raw, config)?;
        let labels = label_evaluation(&effective, config.requirement_space)?;
        if p.performance_deficit != *effective.performance_deficit()
            || p.physical_deficit != *effective.physical_feasibility_deficit()
            || p.score != labels.score.to_vec()
            || p.is_good_performance != labels.is_good_performance.to_vec()
            || p.is_physically_feasible != labels.is_physically_feasible.to_vec()
            || p.is_acceptable != labels.is_acceptable.to_vec()
            || p.is_useful != labels.is_useful.to_vec()
        {
            return Err(XRayError::InvalidInput(
                "projection labels or effective deficits disagree with raw numerical evidence"
                    .into(),
            ));
        }
        for row in 0..n {
            for (column, variable) in config.variables.iter().enumerate() {
                let (lower, upper) = if pair.contains(&column) {
                    (variable.lower, variable.upper)
                } else {
                    (variable.box_lower, variable.box_upper)
                };
                let value = p.samples[(row, column)];
                if value < lower || value > upper {
                    return Err(XRayError::InvalidInput(
                        "stored sample lies outside its producing projection bounds".into(),
                    ));
                }
            }
            let rejected = p
                .raw_performance_deficit
                .row(row)
                .iter()
                .chain(p.raw_physical_deficit.row(row).iter())
                .any(|&x| x == f64::INFINITY);
            if rejected != p.model_rejected[row] {
                return Err(XRayError::InvalidInput(
                    "model rejection label disagrees with explicit infinite deficits".into(),
                ));
            }
            if rejected || p.is_good_performance[row] {
                if p.violated_requirement[row].is_some() {
                    return Err(XRayError::InvalidInput(
                        "rejected or good sample cannot carry an ordinary violation marker".into(),
                    ));
                }
            } else {
                let Some(marked) = p.violated_requirement[row] else {
                    return Err(XRayError::InvalidInput(
                        "bad sample requires an active violated requirement marker".into(),
                    ));
                };
                if p.performance_deficit[(row, marked)] <= 0.0 {
                    return Err(XRayError::InvalidInput(
                        "requirement marker does not identify a violation".into(),
                    ));
                }
                if config.marker_criterion == crate::MarkerCriterion::Worst {
                    let worst = (0..qp).reduce(|a, b| {
                        if p.performance_deficit[(row, b)] > p.performance_deficit[(row, a)] {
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
            }
        }
    }
    Ok(())
}
