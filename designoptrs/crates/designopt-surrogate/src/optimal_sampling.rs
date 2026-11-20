//! Multistart limit-acquisition and constrained regional-uncertainty sampling.

use crate::regional_pool::{validate_regional_request, validate_sampled_pool};
use crate::sampling::{empty_selection, predicted_means, region_margin};
use crate::{
    AcquisitionOptimizerOptions, BoxSamplingFunction, CandidateRequest, CandidateSelection,
    CandidateStrategy, Prediction, RegionalSamplingMode, ResponseLimits,
    SamplingAcquisitionOptimizer, SamplingAcquisitionProblem, SamplingOptimizationTrial,
    SamplingTarget, gaussian_straddle_acquisition, native_internal_acquisition_optimizer,
    novel_rows, uniform_design_box_sampler,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::RngCore;
use std::cell::{Cell, RefCell};
use std::time::Instant;

/// Policy for an optimizer that explicitly reports nonconvergence. Unknown convergence remains unknown and is accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SamplingNonconvergence {
    UseCandidate,
    Error,
}

/// Native multistart settings. Every trial is optimized; reducing the trial count reduces the search coverage.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OptimalSamplingOptions {
    pub trial_count: usize,
    /// Weight of predictive deviation in limit sampling. `None` selects the default 0.5, as in DesignOptPy.
    /// Regional exploration always requests pure uncertainty (positive infinity), so it rejects `Some`.
    pub exploration_factor: Option<f64>,
    pub optimizer: AcquisitionOptimizerOptions,
    pub nonconvergence: SamplingNonconvergence,
    pub retain_candidates: bool,
}

impl Default for OptimalSamplingOptions {
    fn default() -> Self {
        Self {
            trial_count: 10,
            exploration_factor: None,
            optimizer: AcquisitionOptimizerOptions::default(),
            nonconvergence: SamplingNonconvergence::UseCandidate,
            retain_candidates: false,
        }
    }
}

/// Mutable selected-output acquisition callback. Captured typed settings replace untyped keyword-option mappings.
pub trait LimitSamplingAcquisition {
    /// Return one finite gain per prediction row. The prediction has one selected output and latent uncertainty when available.
    fn score(
        &mut self,
        prediction: &Prediction,
        limits: &ResponseLimits,
        exploration_factor: f64,
    ) -> Result<Array1<f64>>;
}

impl<F> LimitSamplingAcquisition for F
where
    F: FnMut(&Prediction, &ResponseLimits, f64) -> Result<Array1<f64>>,
{
    fn score(
        &mut self,
        prediction: &Prediction,
        limits: &ResponseLimits,
        exploration_factor: f64,
    ) -> Result<Array1<f64>> {
        self(prediction, limits, exploration_factor)
    }
}

/// Optional borrowed native collaborators. Omitted collaborators use uniform starts, Gaussian margin acquisition, and native pattern search.
#[derive(Default)]
pub struct OptimalSamplingCallbacks<'a> {
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    pub acquisition: Option<&'a mut dyn LimitSamplingAcquisition>,
    pub optimizer: Option<&'a mut dyn SamplingAcquisitionOptimizer>,
}

/// Actual prediction counts and independently reported local-search evidence from all trial starts.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OptimalSamplingDiagnostics {
    pub target: SamplingTarget,
    pub mode: RegionalSamplingMode,
    pub effective_options: OptimalSamplingOptions,
    /// Model prediction calls and rows. For a model whose `latent_mean_equals_mean` is true, a constraint
    /// request on the batch that the acquisition has just predicted reuses that prediction and adds no model
    /// call. For every other model each constraint request is a model call.
    pub predictor_calls: usize,
    pub predictor_rows: usize,
    /// Acquisition and constraint requests, whether or not a request needed a new model prediction.
    pub acquisition_calls: usize,
    pub constraint_calls: usize,
    pub optimizer_calls: usize,
    pub trial_results: Vec<SamplingOptimizationTrial>,
    pub combined_converged: Option<bool>,
    pub reported_optimizer_rows: Option<usize>,
    pub reported_optimizer_iterations: Option<usize>,
    /// One entry per trial, in trial order. True means that the trial design is the start, not the endpoint.
    ///
    /// The rule decides every entry from the original rows, before any replacement. Trial `i` is replaced when
    /// its endpoint is in the evaluation ledger or equals an earlier endpoint of this call, and its start is
    /// neither in the ledger nor equal to an earlier start. Equality is exact per coordinate, and `0.0` equals
    /// `-0.0`. Every entry is false when repeated evaluations are allowed. `trial_results` keeps the endpoints.
    ///
    /// A start is not compared with the endpoints of other trials. A replaced start that equals a kept earlier
    /// endpoint therefore stays marked, and the novelty filter removes it, so the pool can hold fewer rows than
    /// trials. A start that repeats an earlier start is never a replacement, also when the earlier trial kept
    /// its endpoint. DesignOptPy reports the same rule in `CandidateSelection.used_start_fallback`.
    pub used_start_fallback: Array1<bool>,
    pub novel_candidates: usize,
    pub regional_candidates: usize,
    pub selected_rows: usize,
    pub starts: Option<Array2<f64>>,
    pub candidates: Option<Array2<f64>>,
    pub candidate_acquisition: Option<Array1<f64>>,
    pub candidate_membership: Option<Array1<bool>>,
    pub elapsed_seconds: f64,
}

/// Selected useful coordinates, predicted regional membership, and work/convergence evidence without fabricated optimizer success.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OptimalSamplingResult {
    pub selection: CandidateSelection,
    pub is_in_requested_region: Option<Array1<bool>>,
    pub diagnostics: OptimalSamplingDiagnostics,
}

/// Multistart strategy with replaceable sampling, acquisition, and optimizer collaborators.
pub struct OptimalRegionalStrategy<'a> {
    pub target: SamplingTarget,
    pub mode: RegionalSamplingMode,
    pub options: OptimalSamplingOptions,
    pub callbacks: OptimalSamplingCallbacks<'a>,
    pub last_diagnostics: Option<OptimalSamplingDiagnostics>,
    pub last_membership: Option<Array1<bool>>,
}

impl OptimalRegionalStrategy<'_> {
    /// Construct a limit or constrained-exploration strategy with source-default ten trial starts.
    pub fn new(target: SamplingTarget, mode: RegionalSamplingMode) -> Self {
        Self {
            target,
            mode,
            options: OptimalSamplingOptions::default(),
            callbacks: OptimalSamplingCallbacks::default(),
            last_diagnostics: None,
            last_membership: None,
        }
    }
}

impl CandidateStrategy for OptimalRegionalStrategy<'_> {
    /// Run all configured trials and retain complete successful selection evidence. Each call proposes at most one design.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let result = match self.mode {
            RegionalSamplingMode::Limit => sample_limit_optimal_acquisition(
                request,
                &self.target,
                &self.options,
                Some(&mut self.callbacks),
                rng,
            )?,
            RegionalSamplingMode::Exploration => sample_exploration_optimal_acquisition(
                request,
                &self.target,
                &self.options,
                Some(&mut self.callbacks),
                rng,
            )?,
        };
        self.last_diagnostics = Some(result.diagnostics);
        self.last_membership = result.is_in_requested_region;
        Ok(result.selection)
    }
}

/// Optimize selected-output limit acquisition independently from every sampled start and return the largest eligible gain.
/// When repeated evaluations are disabled, a refinement that repeats a ledger design or an earlier refinement of the
/// same call falls back to its start when that start is neither in the ledger nor a repeat of an earlier start.
/// Its gain is then recomputed. The final novelty filter keeps the first occurrence of each trial design that is not
/// in the ledger. `OptimalSamplingDiagnostics::used_start_fallback` states the rule and marks the replaced trials.
/// Trial evidence retains the original optimizer output.
pub fn sample_limit_optimal_acquisition(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    options: &OptimalSamplingOptions,
    callbacks: Option<&mut OptimalSamplingCallbacks<'_>>,
    rng: &mut dyn RngCore,
) -> Result<OptimalSamplingResult> {
    sample_optimal(
        request,
        target,
        options,
        callbacks,
        rng,
        RegionalSamplingMode::Limit,
    )
}

/// Optimize pure latent uncertainty with a closed constraint, then apply the requested region membership rule.
/// Intervals include boundaries. One-sided exteriors exclude their boundary. Missing regions fail before work.
/// Before the membership rule, and when repeated evaluations are disabled, a refinement that repeats a ledger design
/// or an earlier refinement of the same call falls back to its start when that start is neither in the ledger nor a
/// repeat of an earlier start, with a recomputed gain. The novelty filter then keeps the first occurrence of each
/// trial design that is not in the ledger (see `OptimalSamplingDiagnostics::used_start_fallback`).
/// Trial evidence retains the original optimizer output.
/// If no eligible result belongs, keep the largest gain and explicitly report regional fallback.
/// The constraint reads the predicted target mean. When the model declares equal latent and ordinary means
/// (`PredictionModel::latent_mean_equals_mean`), the constraint on the batch that the acquisition has just
/// scored reuses the mean of that latent prediction instead of a second model call. Otherwise, the default,
/// the constraint predicts its batch with the ordinary mean.
pub fn sample_exploration_optimal_acquisition(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    options: &OptimalSamplingOptions,
    callbacks: Option<&mut OptimalSamplingCallbacks<'_>>,
    rng: &mut dyn RngCore,
) -> Result<OptimalSamplingResult> {
    sample_optimal(
        request,
        target,
        options,
        callbacks,
        rng,
        RegionalSamplingMode::Exploration,
    )
}

/// Keep acquisition, constraints, optimizer convergence, novelty recovery, and final regional ranking as separate decisions.
fn sample_optimal(
    request: &CandidateRequest<'_>,
    target: &SamplingTarget,
    options: &OptimalSamplingOptions,
    callbacks: Option<&mut OptimalSamplingCallbacks<'_>>,
    rng: &mut dyn RngCore,
    mode: RegionalSamplingMode,
) -> Result<OptimalSamplingResult> {
    let started = Instant::now();
    let exploration = mode == RegionalSamplingMode::Exploration;
    if exploration && target.lower.is_none() && target.upper.is_none() {
        return Err(DesignOptError::InvalidInput(
            "exploration needs at least one region limit".into(),
        ));
    }
    validate_regional_request(request, target, exploration, false)?;
    if exploration && options.exploration_factor.is_some() {
        return Err(DesignOptError::InvalidInput(
            "exploration sampling always uses pure uncertainty: leave exploration_factor unset"
                .into(),
        ));
    }
    if options.trial_count == 0
        || options
            .exploration_factor
            .is_some_and(|factor| factor.is_nan() || factor < 0.0)
    {
        return Err(DesignOptError::InvalidInput("optimal sampling needs positive trial count and nonnegative non-NaN exploration factor".into()));
    }
    // Limit sampling ranks trials by constraint feasibility as well as gain, so a gain-only start ranking
    // would be the wrong rule here. Reject the option instead of ignoring it.
    if options.optimizer.refined_starts.is_some() {
        return Err(DesignOptError::InvalidInput(
            "optimal sampling optimizes every trial: leave optimizer.refined_starts unset".into(),
        ));
    }
    let mut diagnostics = OptimalSamplingDiagnostics {
        target: target.clone(),
        mode,
        effective_options: options.clone(),
        predictor_calls: 0,
        predictor_rows: 0,
        acquisition_calls: 0,
        constraint_calls: 0,
        optimizer_calls: 0,
        trial_results: Vec::new(),
        combined_converged: None,
        reported_optimizer_rows: None,
        reported_optimizer_iterations: None,
        used_start_fallback: Array1::from_elem(0, false),
        novel_candidates: 0,
        regional_candidates: 0,
        selected_rows: 0,
        starts: None,
        candidates: None,
        candidate_acquisition: None,
        candidate_membership: None,
        elapsed_seconds: 0.0,
    };
    let mut selection = empty_selection(request.bounds.dimension(), exploration);
    selection.acquisition = Some(Array1::zeros(0));
    if request.requested_count == 0 {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(OptimalSamplingResult {
            selection,
            is_in_requested_region: None,
            diagnostics,
        });
    }
    let mut defaults = OptimalSamplingCallbacks::default();
    let callbacks = callbacks.unwrap_or(&mut defaults);
    let starts = match &mut callbacks.sampler {
        Some(sampler) => sampler.sample(request.bounds, options.trial_count, rng)?,
        None => uniform_design_box_sampler(request.bounds, options.trial_count, rng)?,
    };
    validate_sampled_pool(starts.view(), request.bounds, options.trial_count)?;
    let predictor_calls = Cell::new(0);
    let predictor_rows = Cell::new(0);
    let acquisition_calls = Cell::new(0);
    let constraint_calls = Cell::new(0);
    let limits = if exploration {
        ResponseLimits::broadcast(f64::NEG_INFINITY, f64::INFINITY, 1)?
    } else {
        ResponseLimits::broadcast(
            target.lower.unwrap_or(f64::NEG_INFINITY),
            target.upper.unwrap_or(f64::INFINITY),
            1,
        )?
    };
    let factor = if exploration {
        f64::INFINITY
    } else {
        options.exploration_factor.unwrap_or(0.5)
    };
    // The last acquisition batch and its predicted target means. A constraint request on the same batch
    // reuses these means instead of predicting the batch again. The acquisition reads latent means and the
    // constraint reads ordinary means, so the reuse needs a model that declares both means equal.
    let reuse_means = exploration && request.model.latent_mean_equals_mean();
    let last_acquisition: RefCell<Option<(Array2<f64>, Array1<f64>)>> = RefCell::new(None);
    let mut acquisition = |designs: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        acquisition_calls.set(acquisition_calls.get() + 1);
        predictor_calls.set(predictor_calls.get() + 1);
        predictor_rows.set(predictor_rows.get() + designs.nrows());
        // Only the target output is scored, so only that output is predicted.
        let prediction = request
            .model
            .predict_latent_selected(designs, &[target.output])?;
        let prediction = checked_selected_prediction(prediction, designs.nrows())?;
        if reuse_means {
            *last_acquisition.borrow_mut() =
                Some((designs.to_owned(), prediction.mean.column(0).to_owned()));
        }
        let scores = match &mut callbacks.acquisition {
            Some(acquisition) => acquisition.score(&prediction, &limits, factor)?,
            None => gaussian_straddle_acquisition(&prediction, &limits, factor)?,
        };
        if scores.len() != designs.nrows() || !scores.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "optimal sampling acquisition must return one finite gain per row".into(),
            ));
        }
        Ok(scores)
    };
    let mut constraint = |designs: ArrayView2<'_, f64>| -> Result<Array1<f64>> {
        constraint_calls.set(constraint_calls.get() + 1);
        // The native optimizer asks for the constraint on the batch it has just scored. Reuse those means.
        // Bitwise equality makes the reuse exact, including the sign of zero coordinates.
        let reused = last_acquisition
            .borrow()
            .as_ref()
            .filter(|(batch, _)| same_bits(batch.view(), designs))
            .map(|(_, means)| means.clone());
        let means = if let Some(means) = reused {
            means
        } else {
            predictor_calls.set(predictor_calls.get() + 1);
            predictor_rows.set(predictor_rows.get() + designs.nrows());
            predicted_means(
                request.model,
                designs,
                target.output,
                SELECTED_SHAPE_MESSAGE,
            )?
        };
        let residual = Array1::from_vec(
            means
                .iter()
                .map(|&value| {
                    if target.lower.is_none() && target.upper.is_none() {
                        Ok(f64::INFINITY)
                    } else {
                        region_margin(value, target).map(|margin| -margin)
                    }
                })
                .collect::<Result<Vec<_>>>()?,
        );
        if residual.iter().any(|v| v.is_nan()) {
            return Err(DesignOptError::Numerical(
                "predicted regional constraint is undefined".into(),
            ));
        }
        Ok(residual)
    };
    let mut optimized = Array2::zeros(starts.dim());
    let mut gains = Array1::zeros(starts.nrows());
    for i in 0..starts.nrows() {
        let mut problem = SamplingAcquisitionProblem {
            bounds: request.bounds,
            start: starts.row(i),
            acquisition: &mut acquisition,
            constraint: if exploration {
                Some(&mut constraint)
            } else {
                None
            },
            options: &options.optimizer,
        };
        diagnostics.optimizer_calls += 1;
        let report = match &mut callbacks.optimizer {
            Some(optimizer) => optimizer.optimize(&mut problem, rng)?,
            None => native_internal_acquisition_optimizer(&mut problem, rng)?,
        };
        if report.design.len() != request.bounds.dimension()
            || !report.design.iter().all(|v| v.is_finite())
            || !report.objective.is_finite()
            || !request
                .bounds
                .contains(report.design.view().insert_axis(Axis(0)))?[0]
        {
            return Err(DesignOptError::InvalidInput("optimizer must return one finite in-box vector and negative-acquisition scalar objective".into()));
        }
        if report.converged == Some(false)
            && options.nonconvergence == SamplingNonconvergence::Error
        {
            return Err(DesignOptError::Numerical(format!(
                "acquisition optimizer reported nonconvergence: {:?}",
                report.termination
            )));
        }
        optimized.row_mut(i).assign(&report.design);
        gains[i] = -report.objective;
        diagnostics.trial_results.push(report);
    }
    diagnostics.combined_converged = if diagnostics
        .trial_results
        .iter()
        .any(|trial| trial.converged == Some(false))
    {
        Some(false)
    } else if diagnostics
        .trial_results
        .iter()
        .all(|trial| trial.converged == Some(true))
    {
        Some(true)
    } else {
        None
    };
    diagnostics.reported_optimizer_rows = diagnostics
        .trial_results
        .iter()
        .try_fold(0usize, |sum, report| {
            sum.checked_add(report.reported_query_rows?)
        });
    diagnostics.reported_optimizer_iterations = diagnostics
        .trial_results
        .iter()
        .try_fold(0usize, |sum, report| sum.checked_add(report.iterations?));
    let mut used_start = Array1::from_elem(starts.nrows(), false);
    if !request.allow_repeated_evaluations {
        // Start replacement. Both novelty masks come from the original rows, before any row changes.
        // A row is novel when it is not in the ledger and repeats no earlier row of its own matrix.
        // Replace a trial whose endpoint is not novel by its start when that start is novel.
        let endpoint_novel = row_mask(
            &novel_rows(optimized.view(), request.evaluation_ledger, false)?,
            starts.nrows(),
        );
        let start_novel = row_mask(
            &novel_rows(starts.view(), request.evaluation_ledger, false)?,
            starts.nrows(),
        );
        for i in 0..starts.nrows() {
            if !endpoint_novel[i] && start_novel[i] {
                optimized.row_mut(i).assign(&starts.row(i));
                used_start[i] = true;
            }
        }
        let fallback: Vec<usize> = used_start
            .iter()
            .enumerate()
            .filter_map(|(i, &used)| used.then_some(i))
            .collect();
        if !fallback.is_empty() {
            let fallback_gain = acquisition(starts.select(Axis(0), &fallback).view())?;
            for (position, &i) in fallback.iter().enumerate() {
                gains[i] = fallback_gain[position];
            }
        }
    }
    diagnostics.used_start_fallback = used_start;
    let novel = novel_rows(
        optimized.view(),
        request.evaluation_ledger,
        request.allow_repeated_evaluations,
    )?;
    let candidates = optimized.select(Axis(0), &novel);
    let candidate_gain = gains.select(Axis(0), &novel);
    diagnostics.novel_candidates = novel.len();
    let mut selected_membership = None;
    if !novel.is_empty() {
        let membership = if exploration {
            predictor_calls.set(predictor_calls.get() + 1);
            predictor_rows.set(predictor_rows.get() + candidates.nrows());
            // Membership reads only the target mean, so no deviation is predicted.
            let means = predicted_means(
                request.model,
                candidates.view(),
                target.output,
                SELECTED_SHAPE_MESSAGE,
            )?;
            Some(means.mapv(|value| crate::sampling::membership(value, target, true)))
        } else {
            None
        };
        let eligible: Vec<usize> = if let Some(membership) = &membership {
            (0..candidates.nrows()).filter(|&i| membership[i]).collect()
        } else {
            (0..candidates.nrows()).collect()
        };
        diagnostics.regional_candidates = if exploration { eligible.len() } else { 0 };
        let fallback = exploration && eligible.is_empty();
        let eligible: Vec<usize> = if fallback {
            (0..candidates.nrows()).collect()
        } else {
            eligible
        };
        let mut best = eligible[0];
        for &i in &eligible[1..] {
            if candidate_gain[i] > candidate_gain[best] {
                best = i;
            }
        }
        selection.designs = candidates.select(Axis(0), &[best]);
        selection.acquisition = Some(candidate_gain.select(Axis(0), &[best]));
        diagnostics.selected_rows = 1;
        if exploration {
            selection.used_region_fallback = Some(fallback);
            selected_membership = Some(Array1::from_vec(vec![!fallback]));
        }
        if options.retain_candidates {
            diagnostics.candidate_membership = membership;
        }
    }
    diagnostics.predictor_calls = predictor_calls.get();
    diagnostics.predictor_rows = predictor_rows.get();
    diagnostics.acquisition_calls = acquisition_calls.get();
    diagnostics.constraint_calls = constraint_calls.get();
    if options.retain_candidates {
        diagnostics.starts = Some(starts);
        diagnostics.candidates = Some(candidates);
        diagnostics.candidate_acquisition = Some(candidate_gain);
    }
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(OptimalSamplingResult {
        selection,
        is_in_requested_region: selected_membership,
        diagnostics,
    })
}

/// Return one flag per row: true at each index of `selected`, false elsewhere.
/// Input `selected` holds row indices below `rows`, such as the output of `novel_rows` for a matrix of `rows` rows.
fn row_mask(selected: &[usize], rows: usize) -> Vec<bool> {
    let mut mask = vec![false; rows];
    for &row in selected {
        mask[row] = true;
    }
    mask
}

/// Error text for a selected-output prediction with the wrong shape.
const SELECTED_SHAPE_MESSAGE: &str =
    "optimized prediction rows or selected output width are invalid";

/// Validate a one-output selected prediction before giving it to acquisition collaborators.
/// Input is the result of a one-index selected request for `rows` query rows. Return it after the check,
/// or a numerical error when its shape is not `rows x 1` or its arrays are not a valid prediction.
fn checked_selected_prediction(prediction: Prediction, rows: usize) -> Result<Prediction> {
    let prediction = Prediction::new(
        prediction.mean,
        prediction.standard_deviation,
        prediction.uncertainty_kind,
    )?;
    if prediction.mean.dim() != (rows, 1) {
        return Err(DesignOptError::Numerical(SELECTED_SHAPE_MESSAGE.into()));
    }
    Ok(prediction)
}

/// Return true when two arrays have the same shape and the same bits in every entry.
/// Bitwise equality separates positive and negative zero, so a reused prediction is that of the same query.
fn same_bits(left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>) -> bool {
    left.dim() == right.dim()
        && left
            .iter()
            .zip(right.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
}
