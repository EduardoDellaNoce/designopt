//! Bayesian uncertainty learning strategy: [`BayesianWorkflowStrategy`].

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

/// Grow `initial_region` on each face by `growth` times the side length of `bounds`, then clip it to `bounds`.
///
/// `None` returns `bounds` unchanged. `growth` is a fraction in `[0, inf)`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `growth` is negative or not finite. The errors of [`DesignBox::grow`]:
/// the boxes differ in dimension, or the grown region does not intersect `bounds`.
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

/// Problem that a [`BayesianBatchOptimizer`] solves: maximize `acquisition` from every start inside `bounds`.
pub struct BayesianOptimizationProblem<'a> {
    /// Design box. Every refined row must stay inside it.
    pub bounds: &'a DesignBox,
    /// Start designs, one per row.
    pub starts: ArrayView2<'a, f64>,
    /// Acquisition to maximize: the predicted standard deviation of one output. It returns one finite value per row.
    pub acquisition: &'a mut dyn SamplingScalarFunction,
    /// Search options of the strategy.
    pub options: &'a AcquisitionOptimizerOptions,
}

/// Refined designs from a [`BayesianBatchOptimizer`], with the work it reports.
///
/// `None` means that the optimizer did not report a value. The strategy ranks the designs by the uncertainty that
/// it recomputes, so a reported value cannot change the selection.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BayesianOptimizationBatch {
    /// One refined design per start, in start order.
    pub designs: Array2<f64>,
    /// Negative acquisition value of each design.
    pub objective: Option<Array1<f64>>,
    /// `Some(false)` if a search did not converge; `Some(true)` if every search converged.
    pub converged: Option<bool>,
    /// Number of rows that the optimizer sent to the acquisition.
    pub reported_query_rows: Option<usize>,
    /// Total search iterations.
    pub iterations: Option<usize>,
    /// Status codes that the optimizer reports. Their meaning belongs to the optimizer.
    pub status_codes: Vec<i32>,
    /// One record per start, in start order.
    pub trials: Option<Vec<SamplingOptimizationTrial>>,
}

impl BayesianOptimizationBatch {
    /// Create a batch that holds only designs. Every reported value is `None`.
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

/// Optimizer that refines the start batch of one output in [`BayesianWorkflowStrategy`].
///
/// A closure with the signature of [`BayesianBatchOptimizer::optimize`] implements this trait.
/// The strategy keeps its start batches and its uncertainty ranking with any optimizer.
pub trait BayesianBatchOptimizer {
    /// Return one finite refined row inside the box per start.
    ///
    /// Report `converged` as `None` when it is unknown.
    ///
    /// # Errors
    ///
    /// The strategy returns any error unchanged.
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
    /// Call the closure with the problem and the random stream.
    fn optimize(
        &mut self,
        problem: &mut BayesianOptimizationProblem<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<BayesianOptimizationBatch> {
        self(problem, rng)
    }
}

/// Default [`BayesianBatchOptimizer`]: an independent [`native_internal_acquisition_optimizer`] search from every
/// start.
///
/// The searches are local and cannot prove a global maximum of the uncertainty.
/// With [`AcquisitionOptimizerOptions::refined_starts`] `= Some(k)`, one acquisition call first scores every
/// start, and only the `k` best starts are searched. Every other row keeps its start, its start score as the
/// negative objective, and a trial with termination `not_refined`, `converged: None`, zero iterations, and zero
/// query rows. The batch query rows add the rows of the start-scoring call. The batch `converged` covers the
/// refined starts only.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `starts` is empty, holds a nonfinite value or a row outside the box, or if
/// `refined_starts = Some(0)`. [`DesignOptError::Numerical`] if a start score is not finite or a work count
/// overflows. Errors of the acquisition and of each search are returned unchanged.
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

/// Options of [`BayesianWorkflowStrategy`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct BayesianWorkflowOptions {
    /// Number of search starts per output, at least 1. Default: `10`.
    ///
    /// Starts are optimization work on the surrogate, not expensive evaluations. More starts make it more
    /// likely to find the largest uncertainty, at a higher prediction cost.
    pub starts_per_output: usize,
    /// Options of the search from each start. Default: [`AcquisitionOptimizerOptions::default`].
    pub optimizer: AcquisitionOptimizerOptions,
    /// Action when the optimizer reports `converged: Some(false)`.
    /// Default: [`SamplingNonconvergence::UseCandidate`].
    pub nonconvergence: SamplingNonconvergence,
    /// Keep the starts, the optimizer batch, and the recomputed deviations of each output in
    /// [`BayesianOutputSelection`]. Default: `true`.
    pub retain_diagnostics: bool,
}

impl Default for BayesianWorkflowOptions {
    /// Return the defaults that the field docs state.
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
    /// Return the learning loop options for this strategy, with default budgets.
    ///
    /// The options append each new row and update the model ([`LearningFitPolicy::AppendUpdate`]), accept every
    /// proposal within the budget ([`LearningBatchPolicy::AllProposals`]), keep empty rounds, and keep the
    /// accepted training rows. Set the evaluation budgets on the returned value.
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

/// Diagnostics of the selection for one output in one round.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BayesianOutputSelection {
    /// Output column.
    pub output: usize,
    /// Options in force for this selection.
    pub effective_options: BayesianWorkflowOptions,
    /// Start designs. `None` unless [`BayesianWorkflowOptions::retain_diagnostics`] is set.
    pub starts: Option<Array2<f64>>,
    /// Optimizer batch. `None` unless `retain_diagnostics` is set.
    pub optimization: Option<BayesianOptimizationBatch>,
    /// Recomputed standard deviation at each refined design. `None` unless `retain_diagnostics` is set.
    pub acquisition: Option<Array1<f64>>,
    /// Selected design: one row, or zero rows if every refined design was already evaluated.
    pub selected_designs: Array2<f64>,
    /// Number of sampler calls (actual invocations).
    pub sampler_calls: usize,
    /// Number of optimizer calls (actual invocations).
    pub optimizer_calls: usize,
    /// Number of refined designs that are new: not yet evaluated, or repeats that the request allows.
    pub eligible_refinements: usize,
    /// Wall-clock time of this selection, in seconds.
    pub elapsed_seconds: f64,
}

/// Learning strategy that proposes, for each output, the design with the largest predicted standard deviation.
///
/// This is uncertainty sampling, a Bayesian active learning method: a new evaluation where the surrogate is least
/// certain reduces the model uncertainty the most. For every output in each round, the strategy draws a batch of
/// start designs from `sampler`, refines them with `optimizer` to local maxima of the predicted latent standard
/// deviation, and recomputes the deviation at each refined design. It proposes the refined design with the
/// largest deviation among those not yet evaluated. If every refined design was already evaluated, the output
/// proposes nothing; the strategy never substitutes a start. The learning loop then applies novelty across
/// outputs and the evaluation budgets.
///
/// The strategy trusts only the values that it recomputes, so an optimizer report cannot change the choice.
/// The local searches do not prove a global maximum of the uncertainty. The model must predict a standard
/// deviation.
///
/// The sampler and optimizer are borrowed mutable callbacks without a thread-safety requirement. Their errors are
/// returned unchanged. Their captured state is not serialized or rolled back.
pub struct BayesianWorkflowStrategy<'a> {
    /// Options. Default: [`BayesianWorkflowOptions::default`].
    pub options: BayesianWorkflowOptions,
    /// Start sampler. `None` selects [`uniform_design_box_sampler`].
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    /// Start optimizer. `None` selects [`native_bayesian_batch_optimizer`].
    pub optimizer: Option<&'a mut dyn BayesianBatchOptimizer>,
    /// Diagnostics of the last round, one record per output.
    pub last_selections: Vec<BayesianOutputSelection>,
}

impl Default for BayesianWorkflowStrategy<'_> {
    /// Use the default options, the uniform sampler, and the built-in optimizer.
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
    /// Reject zero outputs and zero starts before any proposal work. The optimizer checks its own options.
    fn validate(&self, outputs: usize) -> Result<()> {
        if outputs == 0 || self.options.starts_per_output == 0 {
            return Err(DesignOptError::InvalidInput(
                "Bayesian workflow requires positive output and start counts".into(),
            ));
        }
        Ok(())
    }
    /// Copy the diagnostics of the last round into the round record. No model is cloned.
    fn snapshot_state(&self) -> Self::RoundState {
        self.last_selections.clone()
    }
    /// Propose at most one design per output, as [`BayesianWorkflowStrategy`] describes.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if the model is not fitted, if the options are invalid, or if a sampled
    /// or refined row is invalid. [`DesignOptError::Numerical`] if the optimizer objectives are not finite or do
    /// not align with the starts, or if the optimizer reports nonconvergence and `nonconvergence` is
    /// [`SamplingNonconvergence::Error`].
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

/// Sum reported counts only when every component reports one. Reject integer overflow.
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
