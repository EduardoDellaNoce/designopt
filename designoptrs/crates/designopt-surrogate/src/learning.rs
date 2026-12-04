//! Sequential response learning with evaluation ledgers, scientific budgets, and optional traces.
//!
//! A ledger records every evaluated design independently of finite training-row filtering.
//! Exact coordinate equality defines a repeated design. Nearby designs remain distinct.

use crate::acquisition::{checked_acquisition, finite_scores};
use crate::protocol::validate_query;
use crate::validation::validate_prediction_width;
use crate::{
    AcquisitionOptimizerOptions, CandidateSelection, ResponseLimits, SurrogateModel,
    gaussian_straddle_acquisition, maximum_uncertainty, optimize_acquisition,
};
use designopt_core::{DesignBox, DesignOptError, Result, format_general, sample_box};
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate};
use rand::RngCore;
use std::time::Instant;

/// Stable termination signals for sequential response learning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningStopReason {
    IterationsCompleted,
    EvaluationBudget,
    NoNovelDesigns,
}

impl LearningStopReason {
    /// Return the stop reason name of records and interfaces:
    /// `"iterations-completed"`, `"evaluation-budget"`, or `"no-novel-designs"`.
    /// The names equal the serialized names and the DesignOptPy `LearningStopReason` values.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IterationsCompleted => "iterations-completed",
            Self::EvaluationBudget => "evaluation-budget",
            Self::NoNovelDesigns => "no-novel-designs",
        }
    }
}

/// Scientific work limits and retained diagnostics for all native learning routes.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningRunOptions {
    pub iterations: usize,
    pub initial_evaluations: usize,
    /// Row cap of one round for pool strategies. A strategy that evaluates all proposals does not read it.
    pub batch_size: usize,
    pub max_evaluations: Option<usize>,
    pub allow_repeated_evaluations: bool,
    pub retain_history: bool,
    /// Retain the model's finite training data before each update. This does not clone model internals.
    pub retain_training_snapshots: bool,
}

impl Default for LearningRunOptions {
    /// Return 30 proposal rounds, 10 initial evaluations, batches of 1 row, no evaluation cap, no repeated
    /// designs (exact coordinate equality), retained history, and no training snapshots.
    fn default() -> Self {
        Self {
            iterations: 30,
            initial_evaluations: 10,
            batch_size: 1,
            max_evaluations: None,
            allow_repeated_evaluations: false,
            retain_history: true,
            retain_training_snapshots: false,
        }
    }
}

/// One completed proposal round, including an empty selection when the candidate pool was exhausted.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningIteration {
    pub iteration: usize,
    pub selection: CandidateSelection,
    pub evaluated_measures: Array2<f64>,
    pub evaluated_rows: usize,
    pub model_fits: usize,
    pub training_samples_before_update: Option<Array2<f64>>,
    pub training_measures_before_update: Option<Array2<f64>>,
    pub elapsed_seconds: f64,
}

/// A fitted model, all observed responses, and independent work/termination evidence.
/// Every successful initialized call returns a fitted model. Invalid required fits return errors.
pub struct ActiveLearningResult<M> {
    pub model: Option<M>,
    pub design_samples: Array2<f64>,
    pub measures: Array2<f64>,
    pub evaluation_ledger: Array2<f64>,
    pub history: Option<Vec<LearningIteration>>,
    pub evaluated_rows: usize,
    pub model_fits: usize,
    pub completed_rounds: usize,
    pub proposal_rounds: usize,
    pub stop_reason: LearningStopReason,
    pub effective_options: LearningRunOptions,
    pub elapsed_seconds: f64,
}

/// A strategy request with the current model, domain, evaluation ledger, and remaining batch allowance.
pub struct CandidateRequest<'a> {
    pub model: &'a dyn SurrogateModel,
    pub bounds: &'a DesignBox,
    pub evaluation_ledger: ArrayView2<'a, f64>,
    pub allow_repeated_evaluations: bool,
    pub requested_count: usize,
}

/// A replaceable native candidate strategy. Return bounded finite rows and truthful optional selection evidence.
pub trait CandidateStrategy {
    /// Continue sampling after an empty proposal only when later rounds can use different top-down routes.
    fn continues_after_empty_round(&self) -> bool {
        false
    }

    /// Keep empty requested-round records for multi-proposal Bayesian and top-down workflows.
    fn retains_empty_rounds(&self) -> bool {
        false
    }

    /// Append accepted new rows to the current model instead of refitting the complete raw history.
    fn uses_append_updates(&self) -> bool {
        false
    }

    /// Evaluate every novel proposal of a round within the evaluation budget, and ignore `batch_size`.
    /// A strategy that proposes one design per output returns this value, because no row cap applies to it.
    fn evaluates_all_proposals(&self) -> bool {
        false
    }

    /// Propose up to `requested_count` rows. Exclude ledger entries before ranking when repeats are disabled.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection>;
}

/// Random candidate-pool ranking with a caller-supplied acquisition callback.
/// The callback receives the current model and finite candidate rows, and returns one finite score per row.
pub struct RandomAcquisitionStrategy<F> {
    pub candidate_count: usize,
    pub retain_candidates: bool,
    pub acquisition: F,
}

impl<F> CandidateStrategy for RandomAcquisitionStrategy<F>
where
    F: FnMut(&dyn SurrogateModel, ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    /// Draw a uniform box pool, filter repeated designs, and retain the largest acquisition values.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        mut rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        if self.candidate_count == 0 {
            return Err(DesignOptError::InvalidInput(
                "candidate_count must be positive".into(),
            ));
        }
        let pool = sample_box(request.bounds, self.candidate_count, &mut rng)?;
        let novel = novel_rows(
            pool.view(),
            request.evaluation_ledger,
            request.allow_repeated_evaluations,
        )?;
        let candidates = retain_novel(pool, &novel);
        if candidates.nrows() == 0 {
            return Ok(empty_selection(request.bounds.dimension()));
        }
        let scores = checked_acquisition(
            &mut |x| (self.acquisition)(request.model, x),
            candidates.view(),
        )?;
        Ok(rank_candidates(
            candidates,
            scores,
            request.requested_count,
            self.retain_candidates,
        ))
    }
}

/// Limit-boundary ranking for a random candidate pool.
#[derive(Debug, Clone)]
pub struct LimitCandidateStrategy {
    pub limits: ResponseLimits,
    pub exploration_factor: f64,
    pub candidate_count: usize,
    pub retain_candidates: bool,
}

impl CandidateStrategy for LimitCandidateStrategy {
    /// Prefer the largest Gaussian boundary-margin score using latent uncertainty when available.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let mut strategy = RandomAcquisitionStrategy {
            candidate_count: self.candidate_count,
            retain_candidates: self.retain_candidates,
            acquisition: |model: &dyn SurrogateModel, x: ArrayView2<'_, f64>| {
                gaussian_straddle_acquisition(
                    &model.predict_latent(x)?,
                    &self.limits,
                    self.exploration_factor,
                )
            },
        };
        strategy.select(request, rng)
    }
}

/// Exploration uses predictive uncertainty or distance from finite training observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplorationMode {
    Uncertainty,
    Distance,
}

/// A requested predicted response region for exploration.
#[derive(Debug, Clone)]
pub struct PredictedRegion {
    pub output: usize,
    pub lower: f64,
    pub upper: f64,
    pub inside: bool,
    /// Permit an explicitly reported outside-region selection when no regional candidate exists.
    pub allow_region_fallback: bool,
}

/// Explore a uniform candidate pool, optionally restricted by one predicted response interval.
#[derive(Debug, Clone)]
pub struct ExplorationCandidateStrategy {
    pub mode: ExplorationMode,
    pub region: Option<PredictedRegion>,
    pub candidate_count: usize,
    pub retain_candidates: bool,
}

impl Default for ExplorationCandidateStrategy {
    fn default() -> Self {
        Self {
            mode: ExplorationMode::Uncertainty,
            region: None,
            candidate_count: 1000,
            retain_candidates: false,
        }
    }
}

impl CandidateStrategy for ExplorationCandidateStrategy {
    /// Rank novel candidates by largest latent deviation or nearest-observation distance.
    /// Apply the region before truncating the ranked pool.
    /// Distance mode without a region reads no prediction, so it does not predict the pool.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        mut rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        if self.candidate_count == 0 {
            return Err(DesignOptError::InvalidInput(
                "candidate_count must be positive".into(),
            ));
        }
        let pool = sample_box(request.bounds, self.candidate_count, &mut rng)?;
        let novel = novel_rows(
            pool.view(),
            request.evaluation_ledger,
            request.allow_repeated_evaluations,
        )?;
        let mut candidates = retain_novel(pool, &novel);
        if candidates.nrows() == 0 {
            return Ok(empty_selection(request.bounds.dimension()));
        }
        // Uncertainty scores and the region filter read the latent prediction. Distance scores do not.
        let prediction = if self.mode == ExplorationMode::Uncertainty || self.region.is_some() {
            let prediction = request.model.predict_latent(candidates.view())?;
            if prediction.mean.nrows() != candidates.nrows() {
                return Err(DesignOptError::Numerical(
                    "exploration prediction row count does not match candidates".into(),
                ));
            }
            Some(prediction)
        } else {
            None
        };
        let mut scores = match (self.mode, &prediction) {
            (ExplorationMode::Uncertainty, Some(prediction)) => maximum_uncertainty(prediction)?,
            (ExplorationMode::Uncertainty, None) => {
                unreachable!("uncertainty exploration always predicts the pool")
            }
            (ExplorationMode::Distance, _) => {
                let known = request
                    .model
                    .training_data()
                    .ok_or_else(crate::protocol::unfitted)?;
                let lengths = request.bounds.lengths();
                if !lengths.iter().all(|v| v.is_finite()) {
                    return Err(DesignOptError::InvalidInput(
                        "distance exploration requires finite representable domain lengths".into(),
                    ));
                }
                finite_scores(Array1::from_shape_fn(candidates.nrows(), |i| {
                    (0..known.samples.nrows())
                        .map(|k| {
                            (0..candidates.ncols()).fold(0.0_f64, |norm, j| {
                                norm.hypot(if lengths[j] == 0.0 {
                                    0.0
                                } else {
                                    (candidates[[i, j]] - known.samples[[k, j]]) / lengths[j]
                                })
                            })
                        })
                        .fold(f64::INFINITY, f64::min)
                }))?
            }
        };
        let mut fallback = false;
        if let (Some(region), Some(prediction)) = (&self.region, &prediction) {
            if region.output >= prediction.mean.ncols()
                || region.lower.is_nan()
                || region.upper.is_nan()
                || region.lower > region.upper
            {
                return Err(DesignOptError::InvalidInput(
                    "predicted region requires a valid output and ordered non-NaN limits".into(),
                ));
            }
            let eligible: Vec<usize> = (0..candidates.nrows())
                .filter(|&i| {
                    let value = prediction.mean[[i, region.output]];
                    (value >= region.lower && value <= region.upper) == region.inside
                })
                .collect();
            if eligible.is_empty() {
                if region.allow_region_fallback {
                    fallback = true;
                } else {
                    return Ok(empty_selection(request.bounds.dimension()));
                }
            } else {
                candidates = candidates.select(Axis(0), &eligible);
                scores = scores.select(Axis(0), &eligible);
            }
        }
        let mut selection = rank_candidates(
            candidates,
            scores,
            request.requested_count,
            self.retain_candidates,
        );
        selection.used_region_fallback = Some(fallback);
        Ok(selection)
    }
}

/// Top-down learning combines limit-boundary proposals with response-region exploration.
pub struct TopDownCandidateStrategy {
    pub limit: LimitCandidateStrategy,
    pub exploration: ExplorationCandidateStrategy,
    /// Number of boundary proposals before exploration fills the rest of the requested batch.
    pub limit_count: usize,
}

impl CandidateStrategy for TopDownCandidateStrategy {
    fn continues_after_empty_round(&self) -> bool {
        true
    }
    fn retains_empty_rounds(&self) -> bool {
        true
    }
    fn uses_append_updates(&self) -> bool {
        true
    }
    /// Run the two defining selection rules in sequence. Exclude first-stage proposals from exploration.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        let boundary_request = CandidateRequest {
            requested_count: request.requested_count.min(self.limit_count),
            ..*request
        };
        let first = if boundary_request.requested_count == 0 {
            empty_selection(request.bounds.dimension())
        } else {
            self.limit.select(&boundary_request, rng)?
        };
        let remaining = request
            .requested_count
            .saturating_sub(first.designs.nrows());
        if remaining == 0 {
            return Ok(first);
        }
        let temporary_ledger = append_rows(request.evaluation_ledger, first.designs.view())?;
        let exploration_request = CandidateRequest {
            requested_count: remaining,
            evaluation_ledger: temporary_ledger.view(),
            ..*request
        };
        let second = self.exploration.select(&exploration_request, rng)?;
        let designs = append_rows(first.designs.view(), second.designs.view())?;
        let acquisition = match (first.acquisition, second.acquisition) {
            (Some(a), Some(b)) => Some(
                concatenate(Axis(0), &[a.view(), b.view()])
                    .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?,
            ),
            _ => None,
        };
        Ok(CandidateSelection {
            designs,
            acquisition,
            candidates: None,
            candidate_acquisition: None,
            optimizer_result: None,
            used_region_fallback: second.used_region_fallback,
        })
    }
}

/// Optimize latent uncertainty separately for each response output using multiple uniform starts.
///
/// Each round proposes the novel refined maximum of each output, in output order.
/// The runner evaluates every proposal within the evaluation budget, so `batch_size` has no effect.
/// The proposals are not ranked across outputs. The outputs can have different units and scales,
/// so a raw deviation of one output is not comparable to a raw deviation of another output.
/// DesignOptPy `train_bayesian_uncertainty` and `train_bayesian_workflow` use the same rule.
#[derive(Debug, Clone)]
pub struct BayesianUncertaintyStrategy {
    pub starts_per_output: usize,
    pub optimizer: AcquisitionOptimizerOptions,
    /// Permit bounded iteration-limited candidates while retaining their nonconvergence evidence.
    pub use_nonconverged_candidates: bool,
}

impl Default for BayesianUncertaintyStrategy {
    fn default() -> Self {
        Self {
            starts_per_output: 10,
            optimizer: AcquisitionOptimizerOptions::default(),
            use_nonconverged_candidates: true,
        }
    }
}

impl CandidateStrategy for BayesianUncertaintyStrategy {
    fn retains_empty_rounds(&self) -> bool {
        true
    }
    fn uses_append_updates(&self) -> bool {
        true
    }
    fn evaluates_all_proposals(&self) -> bool {
        true
    }
    /// Search each output's uncertainty and return the novel maximum of each output, in output order.
    /// An output without a novel refinement, or whose maximum another output already proposed, adds no row.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        mut rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        if self.starts_per_output == 0 {
            return Err(DesignOptError::InvalidInput(
                "Bayesian uncertainty needs at least one start per output".into(),
            ));
        }
        let outputs = request
            .model
            .training_data()
            .ok_or_else(crate::protocol::unfitted)?
            .measures
            .ncols();
        let mut all_designs = Array2::zeros((0, request.bounds.dimension()));
        let mut all_scores = Vec::new();
        let mut evidence = None;
        for output in 0..outputs {
            let starts = sample_box(request.bounds, self.starts_per_output, &mut rng)?;
            let search = optimize_acquisition(
                |x| {
                    // Only this output's latent deviation is read, so only this output is predicted.
                    let p = request.model.predict_latent_selected(x, &[output])?;
                    validate_prediction_width(&p, x.nrows(), 1)?;
                    let deviations = p.standard_deviation.ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "Bayesian uncertainty requires predictive deviations".into(),
                        )
                    })?;
                    Ok(deviations.column(0).to_owned())
                },
                request.bounds,
                starts.view(),
                &self.optimizer,
            )?;
            if !search.converged && !self.use_nonconverged_candidates {
                return Err(DesignOptError::Numerical(
                    "Bayesian uncertainty acquisition search did not converge".into(),
                ));
            }
            let novel = novel_rows(
                search.designs.view(),
                request.evaluation_ledger,
                request.allow_repeated_evaluations,
            )?;
            // The first largest value wins a tie, as `np.argmax` does in DesignOptPy.
            let best = novel.iter().copied().reduce(|best, row| {
                if search.acquisition[row]
                    .total_cmp(&search.acquisition[best])
                    .is_gt()
                {
                    row
                } else {
                    best
                }
            });
            if let Some(best) = best {
                let selected = search.designs.select(Axis(0), &[best]);
                let already = novel_rows(
                    selected.view(),
                    all_designs.view(),
                    request.allow_repeated_evaluations,
                )?;
                if !already.is_empty() {
                    all_designs = append_rows(all_designs.view(), selected.view())?;
                    all_scores.push(search.acquisition[best]);
                }
            }
            // Merge search evidence without presenting a single start's convergence as the whole round's status.
            if let Some(combined) = &mut evidence {
                let combined: &mut crate::AcquisitionOptimizationResult = combined;
                combined.designs = append_rows(combined.designs.view(), search.designs.view())?;
                combined.acquisition = concatenate(
                    Axis(0),
                    &[combined.acquisition.view(), search.acquisition.view()],
                )
                .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?;
                combined.converged &= search.converged;
                combined.terminations.extend(search.terminations);
                combined.predictor_rows += search.predictor_rows;
                combined.optimizer_iterations += search.optimizer_iterations;
                // Output-major order: the records follow the order of the merged design rows.
                combined.trials.extend(search.trials);
                if let (Some(a), Some(b)) =
                    (&mut combined.objective_history, search.objective_history)
                {
                    a.extend(b);
                }
            } else {
                evidence = Some(search);
            }
        }
        Ok(CandidateSelection {
            designs: all_designs,
            acquisition: Some(Array1::from_vec(all_scores)),
            candidates: None,
            candidate_acquisition: None,
            optimizer_result: evidence,
            used_region_fallback: None,
        })
    }
}

/// Learn from already evaluated initial observations using a replaceable candidate strategy.
/// Initial observations count as resumed data, not new evaluations. They are always added to the ledger.
/// Historical observations may lie outside narrowed proposal bounds. Their finite coordinate width must still match.
/// `factory` returns a fresh model for every fit. `evaluate` returns paired sample-major response rows.
/// Optional `trace_sink` receives completed rounds even when history retention is disabled.
/// Progress records: the run writes the records of [`train_active`] (target `designopt_surrogate::learning`).
/// Its initial record reports `new evaluations 0` and evaluation 0, because the observations are not evaluated again.
#[allow(clippy::too_many_arguments)] // Keep data, evaluator, strategy, budgets, random stream, and observer explicit.
pub fn train_from_observations<M, F, E, S, R>(
    mut factory: F,
    mut evaluate: E,
    bounds: &DesignBox,
    initial_samples: ArrayView2<'_, f64>,
    initial_measures: ArrayView2<'_, f64>,
    strategy: &mut S,
    options: &LearningRunOptions,
    rng: &mut R,
    trace_sink: Option<&mut dyn FnMut(&LearningIteration)>,
) -> Result<ActiveLearningResult<M>>
where
    M: SurrogateModel,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    S: CandidateStrategy + ?Sized,
    R: RngCore,
{
    validate_learning_options(options)?;
    validate_query(initial_samples, bounds.dimension())?;
    if initial_samples.nrows() != initial_measures.nrows() || initial_measures.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "initial responses must have one nonempty-width row per initial design".into(),
        ));
    }
    let ledger = Array2::zeros((0, bounds.dimension()));
    let ledger = append_ledger(ledger.view(), initial_samples)?;
    run_learning(
        &mut factory,
        &mut evaluate,
        bounds,
        initial_samples.to_owned(),
        initial_measures.to_owned(),
        ledger,
        0,
        0.0,
        strategy,
        options,
        rng,
        trace_sink,
    )
}

/// Evaluate supplied initial designs, then run sequential acquisition and refitting.
/// Remove repeated initial coordinates before evaluation. The evaluation budget includes this initialization.
/// Initialization requires a positive evaluation allowance and at least one distinct design.
///
/// Progress records: the run writes live records through the `log` facade, with the target
/// `designopt_surrogate::learning`. `K` is the one-based iteration, `N` a count, and `T` a stage time:
/// - `Info` `Initial model fitted: new evaluations N; evaluation T s, fitting T s` after the initial fit.
/// - `Info` `Starting iteration K...` when a round starts, after the budget check.
/// - `Warn` `No new points to evaluate found in iteration K. Stopping.` for a round without a novel design.
///   The text ends `Continuing.` when the strategy keeps empty rounds and continues after them
///   ([`CandidateStrategy::retains_empty_rounds`] and [`CandidateStrategy::continues_after_empty_round`],
///   as [`TopDownCandidateStrategy`] does).
/// - `Info` `Done with iteration K: new evaluations N; proposal T s, evaluation T s, fitting T s` at the end of
///   every round, also of an empty one, after the warning and after the trace sink.
/// - `Info` `Completed N rounds; REASON` once at the end. `N` is `completed_rounds`, the productive rounds, and
///   `REASON` is [`LearningStopReason::as_str`].
///
/// Each `T` is a wall-clock time in seconds ([`Instant`]) with three significant digits in the general format
/// of [`format_general`], the `%.3g` of DesignOptPy. The proposal stage covers the strategy, the novelty filter,
/// and the budget truncation, but not the training-row copies. The evaluation stage covers the evaluator call and
/// its output check. The fitting stage covers the model creation and fit, or the append update. A skipped
/// stage reports 0. The crate installs no logger, so the application selects the records with its backend.
/// The records change no result, count, or random draw. DesignOptPy writes the same texts.
pub fn train_active<M, F, E, S, R>(
    mut factory: F,
    mut evaluate: E,
    bounds: &DesignBox,
    initial_designs: ArrayView2<'_, f64>,
    strategy: &mut S,
    options: &LearningRunOptions,
    rng: &mut R,
) -> Result<ActiveLearningResult<M>>
where
    M: SurrogateModel,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    S: CandidateStrategy + ?Sized,
    R: RngCore,
{
    let started = Instant::now();
    validate_learning_options(options)?;
    validate_designs(initial_designs, bounds)?;
    let mut ledger = Array2::zeros((0, bounds.dimension()));
    if options.max_evaluations == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "initialization requires an evaluation".into(),
        ));
    }
    let mut novel = novel_rows(
        initial_designs,
        ledger.view(),
        options.allow_repeated_evaluations,
    )?;
    if let Some(maximum) = options.max_evaluations {
        novel.truncate(maximum);
    }
    let x = initial_designs.select(Axis(0), &novel);
    if x.nrows() == 0 {
        return Err(DesignOptError::InvalidInput(
            "initial_designs must contain at least one distinct design".into(),
        ));
    }
    let evaluation_started = Instant::now();
    let y = evaluate(x.view())?;
    validate_evaluation(&y, x.nrows(), None)?;
    let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
    ledger = append_ledger(ledger.view(), x.view())?;
    let count = x.nrows();
    let mut result = run_learning(
        &mut factory,
        &mut evaluate,
        bounds,
        x,
        y,
        ledger,
        count,
        evaluation_seconds,
        strategy,
        options,
        rng,
        None,
    )?;
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Sample one distinct initial uniform batch, then perform Bayesian uncertainty learning.
/// A partial distinct initial batch is sufficient. A fixed domain evaluates its single distinct design once.
/// The native local search differs from SciPy's optimizer. Its explicit options and evidence describe that choice.
/// Progress records: the run writes the records of [`train_with_initial_sampling`] (target `designopt_surrogate::learning`).
pub fn train_bayesian_uncertainty<M, F, E, R>(
    factory: F,
    evaluate: E,
    bounds: &DesignBox,
    strategy: &mut BayesianUncertaintyStrategy,
    options: &LearningRunOptions,
    rng: &mut R,
) -> Result<ActiveLearningResult<M>>
where
    M: SurrogateModel,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: RngCore,
{
    train_with_initial_sampling(factory, evaluate, bounds, strategy, options, rng)
}

/// Sample initial uniform observations, then combine boundary and exploration proposals.
/// Progress records: the run writes the records of [`train_with_initial_sampling`] (target `designopt_surrogate::learning`).
/// This basic route fits and updates without observation weights and has no fitter slot. For training weights that
/// are recomputed at every fit, run [`crate::train_learning_workflow`] with a `ScheduledTopDownStrategy` and a
/// [`crate::TrainingWeightFitter`] in the fitter slot.
pub fn train_top_down<M, F, E, R>(
    factory: F,
    evaluate: E,
    bounds: &DesignBox,
    strategy: &mut TopDownCandidateStrategy,
    options: &LearningRunOptions,
    rng: &mut R,
) -> Result<ActiveLearningResult<M>>
where
    M: SurrogateModel,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: RngCore,
{
    train_with_initial_sampling(factory, evaluate, bounds, strategy, options, rng)
}

/// Draw one uniform batch, keep distinct rows unless repeats are enabled, then run the candidate strategy.
/// Initialization respects the physical evaluation budget before any expensive evaluation.
/// Inputs use finite bounded design rows and sample-major evaluator responses. Return the fitted model and independent work evidence.
/// A partial distinct batch is sufficient. Top-down and Bayesian routes use the same single initialization draw.
/// Progress records: the run writes `Info` `Performing initial sampling...` (target `designopt_surrogate::learning`)
/// before it draws the initial batch, then the records of [`train_active`].
pub fn train_with_initial_sampling<M, F, E, S, R>(
    factory: F,
    evaluate: E,
    bounds: &DesignBox,
    strategy: &mut S,
    options: &LearningRunOptions,
    rng: &mut R,
) -> Result<ActiveLearningResult<M>>
where
    M: SurrogateModel,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    S: CandidateStrategy + ?Sized,
    R: RngCore,
{
    validate_learning_options(options)?;
    validate_initial_evaluations(options)?;
    if options.max_evaluations == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "initialization requires an evaluation".into(),
        ));
    }
    let count = options
        .max_evaluations
        .map_or(options.initial_evaluations, |maximum| {
            maximum.min(options.initial_evaluations)
        });
    log::info!("Performing initial sampling...");
    let initial = sample_box(bounds, count, rng)?;
    train_active(
        factory,
        evaluate,
        bounds,
        initial.view(),
        strategy,
        options,
        rng,
    )
}

/// Execute the shared evaluate-and-refit control flow after initialization.
///
/// Inputs: the initial observations `x` and `y`, their ledger, the rows that the initialization evaluated
/// (`evaluated_rows`, 0 for resumed observations), and the wall-clock seconds of that evaluation
/// (`initial_evaluation_seconds`, finite and nonnegative, 0 for resumed observations). The function writes the
/// progress records of [`train_active`]; the initial record reports these two values.
/// Output: the fitted model, the observations, the work counts, and the stop reason.
#[allow(clippy::too_many_arguments)] // The shared loop owns explicit scientific state and callbacks.
fn run_learning<M, F, E, S, R>(
    factory: &mut F,
    evaluate: &mut E,
    bounds: &DesignBox,
    mut x: Array2<f64>,
    mut y: Array2<f64>,
    mut ledger: Array2<f64>,
    mut evaluated_rows: usize,
    initial_evaluation_seconds: f64,
    strategy: &mut S,
    options: &LearningRunOptions,
    rng: &mut R,
    mut trace_sink: Option<&mut dyn FnMut(&LearningIteration)>,
) -> Result<ActiveLearningResult<M>>
where
    M: SurrogateModel,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    S: CandidateStrategy + ?Sized,
    R: RngCore,
{
    let start = Instant::now();
    let mut history = options.retain_history.then(Vec::new);
    let mut completed_rounds = 0;
    let mut stop_reason = LearningStopReason::IterationsCompleted;
    validate_evaluation(&y, x.nrows(), None)?;
    let fitting_started = Instant::now();
    let mut fitted = factory();
    fitted.fit(x.view(), y.view())?;
    log::info!(
        "Initial model fitted: new evaluations {}; evaluation {} s, fitting {} s",
        evaluated_rows,
        format_general(initial_evaluation_seconds, 3),
        format_general(fitting_started.elapsed().as_secs_f64(), 3)
    );
    let mut model = Some(fitted);
    let mut model_fits = 1;
    let mut proposal_rounds = 0;
    if strategy.uses_append_updates() {
        let retained = model
            .as_ref()
            .and_then(SurrogateModel::training_data)
            .ok_or_else(crate::protocol::unfitted)?;
        x = retained.samples.clone();
        y = retained.measures.clone();
    }
    if model.is_some() {
        for iteration in 1..=options.iterations {
            if options
                .max_evaluations
                .is_some_and(|limit| evaluated_rows >= limit)
            {
                stop_reason = LearningStopReason::EvaluationBudget;
                break;
            }
            log::info!("Starting iteration {}...", iteration);
            let proposal_started = Instant::now();
            // The budget always caps the round. `batch_size` caps it only for pool strategies.
            let allowance = if strategy.evaluates_all_proposals() {
                usize::MAX
            } else {
                options.batch_size
            };
            let remaining = options
                .max_evaluations
                .map_or(allowance, |limit| allowance.min(limit - evaluated_rows));
            let current = model.as_ref().ok_or_else(crate::protocol::unfitted)?;
            let request = CandidateRequest {
                model: current,
                bounds,
                evaluation_ledger: ledger.view(),
                allow_repeated_evaluations: options.allow_repeated_evaluations,
                requested_count: remaining,
            };
            proposal_rounds += 1;
            let selection = strategy.select(&request, rng)?;
            validate_selection(&selection, bounds)?;
            let mut novel = novel_rows(
                selection.designs.view(),
                ledger.view(),
                options.allow_repeated_evaluations,
            )?;
            novel.truncate(remaining);
            let selected = selection.designs.select(Axis(0), &novel);
            let mut selection = selection;
            selection.designs = selected;
            selection.acquisition = selection.acquisition.map(|a| a.select(Axis(0), &novel));
            let proposal_seconds = proposal_started.elapsed().as_secs_f64();
            let samples_before = (selection.designs.nrows() > 0
                && options.retain_training_snapshots)
                .then(|| current.training_data().map(|d| d.samples.clone()))
                .flatten();
            let measures_before = (selection.designs.nrows() > 0
                && options.retain_training_snapshots)
                .then(|| current.training_data().map(|d| d.measures.clone()))
                .flatten();
            let mut evaluation_seconds = 0.0;
            let observed = if selection.designs.nrows() == 0 {
                Array2::zeros((0, y.ncols()))
            } else {
                let evaluation_started = Instant::now();
                let observed = evaluate(selection.designs.view())?;
                validate_evaluation(&observed, selection.designs.nrows(), Some(y.ncols()))?;
                evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
                evaluated_rows += selection.designs.nrows();
                ledger = append_ledger(ledger.view(), selection.designs.view())?;
                x = append_rows(x.view(), selection.designs.view())?;
                y = append_rows(y.view(), observed.view())?;
                observed
            };
            let new_evaluations = observed.nrows();
            let productive = new_evaluations > 0;
            if !productive {
                // The loop goes on only when the strategy keeps the empty record and continues after it.
                let continues =
                    strategy.retains_empty_rounds() && strategy.continues_after_empty_round();
                log::warn!(
                    "No new points to evaluate found in iteration {}. {}.",
                    iteration,
                    if continues { "Continuing" } else { "Stopping" }
                );
            }
            if !productive && !strategy.retains_empty_rounds() {
                log::info!(
                    "Done with iteration {}: new evaluations {}; proposal {} s, evaluation {} s, fitting {} s",
                    iteration,
                    0,
                    format_general(proposal_seconds, 3),
                    format_general(0.0, 3),
                    format_general(0.0, 3)
                );
                stop_reason = LearningStopReason::NoNovelDesigns;
                break;
            }
            let mut fitting_seconds = 0.0;
            if productive {
                let fitting_started = Instant::now();
                if strategy.uses_append_updates() {
                    model
                        .as_mut()
                        .ok_or_else(crate::protocol::unfitted)?
                        .update(selection.designs.view(), observed.view())?;
                    fitting_seconds = fitting_started.elapsed().as_secs_f64();
                    let retained = model
                        .as_ref()
                        .and_then(SurrogateModel::training_data)
                        .ok_or_else(crate::protocol::unfitted)?;
                    x = retained.samples.clone();
                    y = retained.measures.clone();
                } else {
                    // A fresh fit filters the full raw history, including prior valid rows after a rejected new observation.
                    // It continues the refit schedule of the current model, so a model with a search interval
                    // can keep its previous hyperparameter selection. Other models ignore the carried state.
                    let mut fitted = factory();
                    if let Some(previous) = model.as_ref() {
                        fitted.carry_selection_from(previous);
                    }
                    fitted.fit(x.view(), y.view())?;
                    fitting_seconds = fitting_started.elapsed().as_secs_f64();
                    model = Some(fitted);
                }
                model_fits += 1;
                completed_rounds += 1;
            }
            let record = LearningIteration {
                iteration,
                selection,
                evaluated_measures: observed,
                evaluated_rows,
                model_fits,
                training_samples_before_update: samples_before,
                training_measures_before_update: measures_before,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            if let Some(sink) = &mut trace_sink {
                sink(&record);
            }
            if let Some(history) = &mut history {
                history.push(record);
            }
            log::info!(
                "Done with iteration {}: new evaluations {}; proposal {} s, evaluation {} s, fitting {} s",
                iteration,
                new_evaluations,
                format_general(proposal_seconds, 3),
                format_general(evaluation_seconds, 3),
                format_general(fitting_seconds, 3)
            );
            if !productive && !strategy.continues_after_empty_round() {
                stop_reason = LearningStopReason::NoNovelDesigns;
                break;
            }
        }
    }
    log::info!(
        "Completed {} rounds; {}",
        completed_rounds,
        stop_reason.as_str()
    );
    Ok(ActiveLearningResult {
        model,
        design_samples: x,
        measures: y,
        evaluation_ledger: ledger,
        history,
        evaluated_rows,
        model_fits,
        completed_rounds,
        proposal_rounds,
        stop_reason,
        effective_options: options.clone(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Return row indices absent from the ledger and earlier accepted rows of this batch.
/// Exact numeric coordinate equality treats positive and negative zero as the same design.
pub fn novel_rows(
    samples: ArrayView2<'_, f64>,
    ledger: ArrayView2<'_, f64>,
    allow_repeated: bool,
) -> Result<Vec<usize>> {
    if samples.ncols() == 0
        || samples.ncols() != ledger.ncols()
        || !samples.iter().chain(ledger.iter()).all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "novelty checks require finite designs and a ledger with the same positive width"
                .into(),
        ));
    }
    if allow_repeated {
        return Ok((0..samples.nrows()).collect());
    }
    // A hash set of coordinate bit patterns makes each row check constant time in the row count.
    // Adding 0.0 maps -0.0 to +0.0, so both zeros give the same key as exact equality requires.
    // One flat buffer holds the keys of all rows in row order. The set stores slices of it, so no row allocates.
    let width = samples.ncols();
    let keys: Vec<u64> = ledger
        .iter()
        .chain(samples.iter())
        .map(|&v| (v + 0.0).to_bits())
        .collect();
    let (ledger_keys, sample_keys) = keys.split_at(ledger.nrows() * width);
    let mut seen: std::collections::HashSet<&[u64]> =
        std::collections::HashSet::with_capacity(ledger.nrows() + samples.nrows());
    seen.extend(ledger_keys.chunks_exact(width));
    let mut selected = Vec::new();
    for (i, key) in sample_keys.chunks_exact(width).enumerate() {
        if seen.insert(key) {
            selected.push(i);
        }
    }
    Ok(selected)
}

/// Keep the rows of `pool` that `novel_rows` selected, in their order.
/// Input `novel` holds the increasing distinct row indices that `novel_rows` returns for this pool.
/// When every row is novel, the indices are the identity, so the pool is returned without a copy.
/// A pool in a nonstandard memory layout is copied, so later predictions see the same layout as a selection.
pub(crate) fn retain_novel(pool: Array2<f64>, novel: &[usize]) -> Array2<f64> {
    if novel.len() == pool.nrows() && pool.is_standard_layout() {
        pool
    } else {
        pool.select(Axis(0), novel)
    }
}

/// Validate the batch size before any physical evaluation or fitting.
pub(crate) fn validate_learning_options(options: &LearningRunOptions) -> Result<()> {
    if options.batch_size == 0 {
        return Err(DesignOptError::InvalidInput(
            "batch_size must be positive".into(),
        ));
    }
    Ok(())
}

/// Validate `initial_evaluations` for entry points that sample the initial batch themselves.
/// Entries that receive evaluated or supplied initial rows never read this option.
pub(crate) fn validate_initial_evaluations(options: &LearningRunOptions) -> Result<()> {
    if options.initial_evaluations == 0 {
        return Err(DesignOptError::InvalidInput(
            "initial_evaluations must be positive".into(),
        ));
    }
    Ok(())
}

/// Check finite sample-major coordinates and inclusive domain membership, including empty batches.
pub(crate) fn validate_designs(samples: ArrayView2<'_, f64>, bounds: &DesignBox) -> Result<()> {
    validate_query(samples, bounds.dimension())?;
    if !bounds.contains(samples)?.iter().all(|&v| v) {
        return Err(DesignOptError::InvalidInput(
            "learning designs must be inside the design box".into(),
        ));
    }
    Ok(())
}

/// Check response shape and reject NaN. Infinite rows remain raw observations but cannot train regression models.
fn validate_evaluation(measures: &Array2<f64>, rows: usize, outputs: Option<usize>) -> Result<()> {
    if measures.nrows() != rows
        || measures.ncols() == 0
        || measures.iter().any(|value| value.is_nan())
        || outputs.is_some_and(|count| count != measures.ncols())
    {
        return Err(DesignOptError::Evaluation(
            "evaluator must return one row per design and a stable positive response width".into(),
        ));
    }
    Ok(())
}

/// Validate candidate coordinates and optional score alignment before an expensive callback.
fn validate_selection(selection: &CandidateSelection, bounds: &DesignBox) -> Result<()> {
    validate_designs(selection.designs.view(), bounds)?;
    if let Some(a) = &selection.acquisition
        && (a.len() != selection.designs.nrows() || !a.iter().all(|v| v.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "selection acquisition must align with finite selected designs".into(),
        ));
    }
    Ok(())
}

/// Append two same-width matrices while converting shape errors to typed input failures.
pub(crate) fn append_rows(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    concatenate(Axis(0), &[a, b]).map_err(|e| DesignOptError::InvalidInput(e.to_string()))
}

/// Append only previously unseen coordinates to an in-run evaluation ledger, including deliberate repeated observations.
pub(crate) fn append_ledger(
    ledger: ArrayView2<'_, f64>,
    rows: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    let indices = novel_rows(rows, ledger, false)?;
    append_rows(ledger, rows.select(Axis(0), &indices).view())
}

/// Rank finite acquisition scores in descending order. Ties retain candidate order.
fn rank_candidates(
    candidates: Array2<f64>,
    scores: Array1<f64>,
    count: usize,
    retain: bool,
) -> CandidateSelection {
    let mut indices: Vec<usize> = (0..candidates.nrows()).collect();
    indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    indices.truncate(count);
    CandidateSelection {
        designs: candidates.select(Axis(0), &indices),
        acquisition: Some(scores.select(Axis(0), &indices)),
        candidates: retain.then_some(candidates),
        candidate_acquisition: retain.then_some(scores),
        optimizer_result: None,
        used_region_fallback: None,
    }
}

/// Construct a shape-correct empty candidate selection without fabricated scores or optimizer evidence.
fn empty_selection(dimensions: usize) -> CandidateSelection {
    CandidateSelection {
        designs: Array2::zeros((0, dimensions)),
        acquisition: None,
        candidates: None,
        candidate_acquisition: None,
        optimizer_result: None,
        used_region_fallback: None,
    }
}
