//! Per-output Bayesian uncertainty proposals with bounded sampler and batch-optimizer collaborators.
//!
//! Each output selects one eligible refined maximum. The shared learning runner applies joint novelty and scientific budgets.
//!
//! Behavior: for every response output, the strategy draws a start batch (default ten starts, core uniform
//! sampler or a custom `BoxSamplingFunction`) and passes it to a `BayesianBatchOptimizer`, which returns one
//! refined design per start. The default optimizer runs independent bounded coordinate pattern searches.
//! The selector recomputes the latent standard deviation at every returned design and keeps the largest
//! eligible one. If every refinement is already known, that output proposes nothing; the selector never
//! substitutes the sampled start. Coordinate-only results (`BayesianOptimizationBatch::coordinates`) keep
//! unreported convergence and work as `None`.
//!
//! Theory: the selector trusts only values it recomputes, so a collaborator's report cannot change the
//! choice. The local searches do not certify a global maximum of the uncertainty. The start count is
//! optimization work and is separate from the number of expensive physical evaluations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::learning::validate_designs;
use crate::validation::validate_prediction_width;
use crate::{
    AcquisitionOptimizerOptions, BoxSamplingFunction, CandidateRequest, CandidateSelection,
    LearningBatchPolicy, LearningFitPolicy, LearningWorkflowOptions, LearningWorkflowSelection,
    LearningWorkflowStrategy, SamplingAcquisitionProblem, SamplingNonconvergence,
    SamplingOptimizationTrial, SamplingScalarFunction, native_internal_acquisition_optimizer,
    novel_rows, uniform_design_box_sampler,
};
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::RngCore;
use std::time::Instant;

/// Resolve a sampling region, grow each face by a fraction of the domain length, and clip to the domain.
/// Bounds must have equal dimensions. Growth must be finite and nonnegative. An expanded region without intersection fails.
/// An omitted region uses the full domain. This helper exposes the same core growth used by Bayesian initialization.
pub fn grown_initial_sampling_region(
    bounds: &DesignBox,
    initial_region: Option<&DesignBox>,
    growth: f64,
) -> Result<DesignBox> {
    if !growth.is_finite() || growth < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "initial region growth must be finite and nonnegative".into(),
        ));
    }
    if let Some(region) = initial_region {
        region.grow(bounds, growth)
    } else {
        Ok(bounds.clone())
    }
}

/// A mutable full-batch optimizer problem. Maximize one finite acquisition value per bounded sample row.
pub struct BayesianOptimizationProblem<'a> {
    pub bounds: &'a DesignBox,
    pub starts: ArrayView2<'a, f64>,
    pub acquisition: &'a mut dyn SamplingScalarFunction,
    pub options: &'a AcquisitionOptimizerOptions,
}

/// Refined coordinates with optional reported work. Objective values, when supplied, are negative acquisition values.
/// Coordinate-only results retain unknown evidence. Ranking always recomputes uncertainty at the returned coordinates.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BayesianOptimizationBatch {
    pub designs: Array2<f64>,
    pub objective: Option<Array1<f64>>,
    pub converged: Option<bool>,
    pub reported_query_rows: Option<usize>,
    pub iterations: Option<usize>,
    pub status_codes: Vec<i32>,
    pub trials: Option<Vec<SamplingOptimizationTrial>>,
}

impl BayesianOptimizationBatch {
    /// Construct coordinate-only callback output. Unreported convergence and work stay unavailable.
    pub fn coordinates(designs: Array2<f64>) -> Self {
        Self {
            designs,
            objective: None,
            converged: None,
            reported_query_rows: None,
            iterations: None,
            status_codes: Vec::new(),
            trials: None,
        }
    }
}

/// Replace the native local search without changing per-output start batches or final uncertainty ranking.
pub trait BayesianBatchOptimizer {
    /// Return exactly one finite in-box refined row per start. Report failure or unknown convergence truthfully.
    fn optimize(
        &mut self,
        problem: &mut BayesianOptimizationProblem<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<BayesianOptimizationBatch>;
}

impl<F> BayesianBatchOptimizer for F
where
    F: FnMut(
        &mut BayesianOptimizationProblem<'_>,
        &mut dyn RngCore,
    ) -> Result<BayesianOptimizationBatch>,
{
    /// Forward the full start batch and acquisition callback to the mutable optimizer.
    fn optimize(
        &mut self,
        problem: &mut BayesianOptimizationProblem<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<BayesianOptimizationBatch> {
        self(problem, rng)
    }
}

/// Run an independent native coordinate pattern search from every start and retain its real trial evidence.
/// This bounded local-search backend differs from SciPy L-BFGS-B. It cannot certify a global uncertainty maximum.
///
/// With `options.refined_starts = Some(k)`, one acquisition call first scores every start. Only the `k` best
/// starts are searched (largest score first; on a tie the first start wins). Every other row keeps its start,
/// its start score as negative objective, and a trial with termination `not_refined`, no convergence claim,
/// zero iterations, and zero query rows. The batch query rows add the rows of the start-scoring call, and the
/// batch `converged` describes the refined trials only.
pub fn native_bayesian_batch_optimizer(
    problem: &mut BayesianOptimizationProblem<'_>,
    rng: &mut dyn RngCore,
) -> Result<BayesianOptimizationBatch> {
    validate_designs(problem.starts, problem.bounds)?;
    if problem.starts.nrows() == 0 {
        return Err(DesignOptError::InvalidInput(
            "Bayesian optimization requires at least one start".into(),
        ));
    }
    problem.options.validate_refined_starts()?;
    // Optional start ranking: score every start in one call, then refine only the best starts.
    let start_scores = match problem.options.refined_starts {
        Some(_) => {
            let scores = problem.acquisition.evaluate(problem.starts)?;
            if scores.len() != problem.starts.nrows() || !scores.iter().all(|v| v.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "acquisition must return one finite gain per optimizer query".into(),
                ));
            }
            Some(scores)
        }
        None => None,
    };
    let refined = match &start_scores {
        Some(scores) => problem.options.refined_start_mask(scores.view()),
        None => vec![true; problem.starts.nrows()],
    };
    let mut trials = Vec::with_capacity(problem.starts.nrows());
    let mut designs = Array2::zeros(problem.starts.dim());
    let mut objective = Array1::zeros(problem.starts.nrows());
    for (row, start) in problem.starts.rows().into_iter().enumerate() {
        if let Some(scores) = start_scores.as_ref().filter(|_| !refined[row]) {
            // An unrefined start keeps its coordinates and its start score. No search ran from it.
            let trial = SamplingOptimizationTrial {
                design: start.to_owned(),
                objective: -scores[row],
                converged: None,
                termination: Some("not_refined".into()),
                reported_query_rows: Some(0),
                iterations: Some(0),
                status_codes: Vec::new(),
                history: None,
            };
            designs.row_mut(row).assign(&trial.design);
            objective[row] = trial.objective;
            trials.push(trial);
            continue;
        }
        let mut local = SamplingAcquisitionProblem {
            bounds: problem.bounds,
            start,
            acquisition: &mut *problem.acquisition,
            constraint: None,
            options: problem.options,
        };
        let trial = native_internal_acquisition_optimizer(&mut local, rng)?;
        designs.row_mut(row).assign(&trial.design);
        objective[row] = trial.objective;
        trials.push(trial);
    }
    // Convergence describes the searches that ran; an unrefined start makes no convergence claim.
    let searched = || {
        trials
            .iter()
            .zip(&refined)
            .filter(|(_, refined)| **refined)
            .map(|(trial, _)| trial)
    };
    let converged = if searched().any(|trial| trial.converged == Some(false)) {
        Some(false)
    } else if searched().all(|trial| trial.converged == Some(true)) {
        Some(true)
    } else {
        None
    };
    let ranking_rows = start_scores.as_ref().map_or(0, |scores| scores.len());
    let reported_query_rows =
        sum_optional_counts(trials.iter().map(|trial| trial.reported_query_rows))?
            .map(|rows| rows.checked_add(ranking_rows))
            .map(|rows| {
                rows.ok_or_else(|| {
                    DesignOptError::Numerical("Bayesian reported work count overflow".into())
                })
            })
            .transpose()?;
    let iterations = sum_optional_counts(trials.iter().map(|trial| trial.iterations))?;
    let status_codes = trials
        .iter()
        .flat_map(|trial| trial.status_codes.iter().copied())
        .collect();
    Ok(BayesianOptimizationBatch {
        designs,
        objective: Some(objective),
        converged,
        reported_query_rows,
        iterations,
        status_codes,
        trials: Some(trials),
    })
}

/// Bayesian workflow controls. Ten starts per output is the source default; this is separate from a physical batch cap.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BayesianWorkflowOptions {
    pub starts_per_output: usize,
    pub optimizer: AcquisitionOptimizerOptions,
    pub nonconvergence: SamplingNonconvergence,
    /// Keep full per-output starts, optimizer reports, and recomputed uncertainty values in round state.
    pub retain_diagnostics: bool,
}

impl Default for BayesianWorkflowOptions {
    /// Keep ten independent starts, full per-output evidence, and usable bounded nonconverged candidates.
    fn default() -> Self {
        Self {
            starts_per_output: 10,
            optimizer: AcquisitionOptimizerOptions::default(),
            nonconvergence: SamplingNonconvergence::UseCandidate,
            retain_diagnostics: true,
        }
    }
}

impl BayesianWorkflowOptions {
    /// Return source Bayesian run policies: append updates, one proposal per output, all proposals within budget, and requested-round records.
    /// The configured start count stays separate from physical work. Callers can adjust the returned scientific budgets independently.
    pub fn learning_options(&self) -> LearningWorkflowOptions {
        LearningWorkflowOptions {
            fit_policy: LearningFitPolicy::AppendUpdate,
            batch_policy: LearningBatchPolicy::AllProposals,
            retain_empty_rounds: true,
            retain_accepted_training_rows: true,
            ..Default::default()
        }
    }
}

/// One output's selection evidence. Sampler and optimizer calls count actual collaborator invocations.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BayesianOutputSelection {
    pub output: usize,
    pub effective_options: BayesianWorkflowOptions,
    pub starts: Option<Array2<f64>>,
    pub optimization: Option<BayesianOptimizationBatch>,
    pub acquisition: Option<Array1<f64>>,
    pub selected_designs: Array2<f64>,
    pub sampler_calls: usize,
    pub optimizer_calls: usize,
    pub eligible_refinements: usize,
    pub elapsed_seconds: f64,
}

/// Per-output native uncertainty learning with borrowed mutable collaborators and no thread-safety requirement.
/// Callback errors propagate. Captured callback state is not serialized or rolled back.
pub struct BayesianWorkflowStrategy<'a> {
    pub options: BayesianWorkflowOptions,
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    pub optimizer: Option<&'a mut dyn BayesianBatchOptimizer>,
    pub last_selections: Vec<BayesianOutputSelection>,
}

impl Default for BayesianWorkflowStrategy<'_> {
    /// Use the core uniform sampler and independent native bounded local searches.
    fn default() -> Self {
        Self {
            options: BayesianWorkflowOptions::default(),
            sampler: None,
            optimizer: None,
            last_selections: Vec::new(),
        }
    }
}

impl LearningWorkflowStrategy for BayesianWorkflowStrategy<'_> {
    type RoundState = Vec<BayesianOutputSelection>;
    /// Reject empty start batches before proposal work. The optimizer validates its own numerical controls.
    fn validate(&self, outputs: usize) -> Result<()> {
        if outputs == 0 || self.options.starts_per_output == 0 {
            return Err(DesignOptError::InvalidInput(
                "Bayesian workflow requires positive output and start counts".into(),
            ));
        }
        Ok(())
    }
    /// Copy bounded numerical diagnostic records into the immutable workflow round. No model is cloned.
    fn snapshot_state(&self) -> Self::RoundState {
        self.last_selections.clone()
    }
    /// Refine one full start batch per output, then select its largest eligible latent deviation.
    /// If every refinement is known, return an empty selection. Do not silently replace refinements with their starts.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        _iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        let outputs = request
            .model
            .training_data()
            .ok_or_else(crate::protocol::unfitted)?
            .measures
            .ncols();
        self.validate(outputs)?;
        let mut selections = Vec::with_capacity(outputs);
        let mut evidence = Vec::with_capacity(outputs);
        for output in 0..outputs {
            let started = Instant::now();
            let starts = if let Some(sampler) = &mut self.sampler {
                sampler.sample(request.bounds, self.options.starts_per_output, rng)?
            } else {
                uniform_design_box_sampler(request.bounds, self.options.starts_per_output, rng)?
            };
            crate::regional_pool::validate_sampled_pool(
                starts.view(),
                request.bounds,
                self.options.starts_per_output,
            )?;
            let mut acquisition = |queries: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
                validate_designs(queries, request.bounds)?;
                // Only this output's latent deviation is read, so only this output is predicted.
                let prediction = request.model.predict_latent_selected(queries, &[output])?;
                validate_prediction_width(&prediction, queries.nrows(), 1)?;
                prediction
                    .standard_deviation
                    .map(|sigma| sigma.column(0).to_owned())
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "Bayesian uncertainty requires model deviations".into(),
                        )
                    })
            };
            let mut problem = BayesianOptimizationProblem {
                bounds: request.bounds,
                starts: starts.view(),
                acquisition: &mut acquisition,
                options: &self.options.optimizer,
            };
            let optimized = if let Some(optimizer) = &mut self.optimizer {
                optimizer.optimize(&mut problem, rng)?
            } else {
                native_bayesian_batch_optimizer(&mut problem, rng)?
            };
            crate::regional_pool::validate_sampled_pool(
                optimized.designs.view(),
                request.bounds,
                starts.nrows(),
            )?;
            if optimized.objective.as_ref().is_some_and(|values| {
                values.len() != starts.nrows() || !values.iter().all(|v| v.is_finite())
            }) {
                return Err(DesignOptError::Numerical(
                    "Bayesian optimizer objectives must be finite and align with refinements"
                        .into(),
                ));
            }
            if optimized.converged == Some(false)
                && self.options.nonconvergence == SamplingNonconvergence::Error
            {
                return Err(DesignOptError::Numerical(
                    "Bayesian optimizer reported nonconvergence".into(),
                ));
            }
            let scores = acquisition(optimized.designs.view())?;
            let eligible = novel_rows(
                optimized.designs.view(),
                request.evaluation_ledger,
                request.allow_repeated_evaluations,
            )?;
            let mut best = eligible.first().copied();
            for &row in eligible.iter().skip(1) {
                if best.is_some_and(|old| scores[row] > scores[old]) {
                    best = Some(row);
                }
            }
            let selected: Vec<usize> = best.into_iter().collect();
            let designs = optimized.designs.select(Axis(0), &selected);
            let selection = CandidateSelection {
                designs: designs.clone(),
                acquisition: Some(scores.select(Axis(0), &selected)),
                candidates: None,
                candidate_acquisition: None,
                optimizer_result: None,
                used_region_fallback: None,
            };
            selections.push(selection.into());
            evidence.push(BayesianOutputSelection {
                output,
                effective_options: self.options.clone(),
                starts: self.options.retain_diagnostics.then_some(starts),
                optimization: self.options.retain_diagnostics.then_some(optimized),
                acquisition: self.options.retain_diagnostics.then_some(scores),
                selected_designs: designs,
                sampler_calls: 1,
                optimizer_calls: 1,
                eligible_refinements: eligible.len(),
                elapsed_seconds: started.elapsed().as_secs_f64(),
            });
        }
        self.last_selections = evidence;
        Ok(selections)
    }
}

/// Sum reported work only when every component reports it. Reject integer wraparound rather than inventing a count.
fn sum_optional_counts(values: impl Iterator<Item = Option<usize>>) -> Result<Option<usize>> {
    let mut total = 0_usize;
    let mut complete = true;
    for value in values {
        if let Some(value) = value {
            total = total.checked_add(value).ok_or_else(|| {
                DesignOptError::Numerical("Bayesian reported work count overflow".into())
            })?;
        } else {
            complete = false;
        }
    }
    Ok(complete.then_some(total))
}
