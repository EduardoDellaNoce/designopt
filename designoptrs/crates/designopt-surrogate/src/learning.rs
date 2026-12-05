//! Active learning of response surrogates: [`train_active`] and its strategies.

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

/// Why a learning run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningStopReason {
    /// The run completed every requested round.
    IterationsCompleted,
    /// The evaluated rows reached `max_evaluations` before a round started.
    EvaluationBudget,
    /// A round found no new design to evaluate, and the strategy does not continue after an empty round.
    NoNovelDesigns,
}

impl LearningStopReason {
    /// Return the name of the reason, which is also its serialized name:
    /// `"iterations-completed"`, `"evaluation-budget"`, or `"no-novel-designs"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IterationsCompleted => "iterations-completed",
            Self::EvaluationBudget => "evaluation-budget",
            Self::NoNovelDesigns => "no-novel-designs",
        }
    }
}

/// Budgets and retained diagnostics of a learning run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningRunOptions {
    /// Largest number of proposal rounds after the initial fit. Default: `30`.
    pub iterations: usize,
    /// Number of uniform initial designs, at least 1, for the runs that draw them. Default: `10`.
    pub initial_evaluations: usize,
    /// Largest number of new rows per round, at least 1. Default: `1`.
    /// A strategy that evaluates all proposals ([`CandidateStrategy::evaluates_all_proposals`]) does not read it.
    pub batch_size: usize,
    /// Largest total number of new evaluations, initialization included. Default: `None`, no limit.
    pub max_evaluations: Option<usize>,
    /// Allow a design that was already evaluated to be evaluated again. Default: `false`.
    /// A repeated design has exactly equal coordinates; nearby designs stay distinct.
    pub allow_repeated_evaluations: bool,
    /// Keep one record per round in the result history. Default: `true`.
    pub retain_history: bool,
    /// Keep the finite training data of the model before each update in the round record. Default: `false`.
    /// The model itself is not copied.
    pub retain_training_snapshots: bool,
}

impl Default for LearningRunOptions {
    /// Return the defaults that the field docs state.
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

/// Record of one proposal round. A round without a new design has an empty selection.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningIteration {
    /// One-based round number.
    pub iteration: usize,
    /// Designs that the round evaluated, with the strategy evidence.
    pub selection: CandidateSelection,
    /// Responses of the selected designs.
    pub evaluated_measures: Array2<f64>,
    /// Total evaluated rows of the run after this round.
    pub evaluated_rows: usize,
    /// Total model fits and updates of the run after this round.
    pub model_fits: usize,
    /// Training designs before the update. `None` unless `retain_training_snapshots` is set.
    pub training_samples_before_update: Option<Array2<f64>>,
    /// Training responses before the update. `None` unless `retain_training_snapshots` is set.
    pub training_measures_before_update: Option<Array2<f64>>,
    /// Wall-clock time from the start of the run to the end of this round, in seconds.
    pub elapsed_seconds: f64,
}

/// Result of a learning run: the final model, all observations, and the work done.
pub struct ActiveLearningResult<M> {
    /// Final model. `Some` for every returned result.
    pub model: Option<M>,
    /// All designs, one per row: initial designs first, then each round in order. With append updates
    /// ([`CandidateStrategy::uses_append_updates`]), the training designs of the model, without nonfinite rows.
    pub design_samples: Array2<f64>,
    /// Responses of `design_samples`. Infinite responses stay here, but the model cannot fit them. With append
    /// updates, the training responses of the model, without nonfinite rows.
    pub measures: Array2<f64>,
    /// Every design that the run evaluated or received, used for the novelty test.
    pub evaluation_ledger: Array2<f64>,
    /// One record per proposal round. `None` unless `retain_history` is set.
    pub history: Option<Vec<LearningIteration>>,
    /// New evaluations, initialization included. Resumed observations do not count.
    pub evaluated_rows: usize,
    /// Model fits and updates, the initial fit included.
    pub model_fits: usize,
    /// Rounds that evaluated designs and updated the model.
    pub completed_rounds: usize,
    /// Rounds that passed the budget check and asked the strategy for designs.
    pub proposal_rounds: usize,
    /// Why the run stopped.
    pub stop_reason: LearningStopReason,
    /// Options in force for the run.
    pub effective_options: LearningRunOptions,
    /// Wall-clock time of the run, in seconds.
    pub elapsed_seconds: f64,
}

/// What a [`CandidateStrategy`] receives in each round.
pub struct CandidateRequest<'a> {
    /// Current model.
    pub model: &'a dyn SurrogateModel,
    /// Design box. Proposed designs must lie inside it.
    pub bounds: &'a DesignBox,
    /// Every design evaluated so far, one per row.
    pub evaluation_ledger: ArrayView2<'a, f64>,
    /// Whether designs in the ledger can be proposed again.
    pub allow_repeated_evaluations: bool,
    /// Largest number of designs to propose.
    pub requested_count: usize,
}

/// Rule that proposes the designs of one learning round.
///
/// A strategy returns finite designs inside the box, and evidence that it really computed. The default methods
/// describe a pool strategy: it stops after an empty round, refits from all data, and respects `batch_size`.
pub trait CandidateStrategy {
    /// Continue after a round without a new design. Default: `false`.
    fn continues_after_empty_round(&self) -> bool {
        false
    }

    /// Keep the record of a round without a new design. Default: `false`.
    fn retains_empty_rounds(&self) -> bool {
        false
    }

    /// Update the current model with the new rows ([`SurrogateModel::update`]) instead of fitting a new model on
    /// all rows. Default: `false`.
    fn uses_append_updates(&self) -> bool {
        false
    }

    /// Evaluate every new proposal of a round within the evaluation budget, and ignore `batch_size`.
    /// Default: `false`. A strategy that proposes one design per output returns `true`.
    fn evaluates_all_proposals(&self) -> bool {
        false
    }

    /// Propose up to `requested_count` designs. Exclude ledger entries before ranking when repeats are not
    /// allowed.
    ///
    /// # Errors
    ///
    /// Any error stops the run and is returned unchanged.
    fn select(
        &mut self,
        request: &CandidateRequest<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<CandidateSelection>;
}

/// Strategy that ranks a uniform candidate pool by a custom acquisition and proposes the best candidates.
pub struct RandomAcquisitionStrategy<F> {
    /// Number of uniform candidates per round, at least 1.
    pub candidate_count: usize,
    /// Keep the new candidates and their scores in the selection.
    pub retain_candidates: bool,
    /// Acquisition: receives the current model and the new candidates, and returns one finite score per
    /// candidate. A larger score is better.
    pub acquisition: F,
}

impl<F> CandidateStrategy for RandomAcquisitionStrategy<F>
where
    F: FnMut(&dyn SurrogateModel, ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    /// Draw a uniform pool, drop the evaluated designs, and propose the candidates with the largest scores.
    /// A tie keeps the candidate order.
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

/// Strategy that proposes the candidates of a uniform pool nearest to a response limit (limit sampling).
///
/// The score is [`gaussian_straddle_acquisition`] of the latent prediction, so the model must predict a
/// standard deviation.
#[derive(Debug, Clone)]
pub struct LimitCandidateStrategy {
    /// Response limits.
    pub limits: ResponseLimits,
    /// Weight of the standard deviation in the score, in `[0, inf]`.
    pub exploration_factor: f64,
    /// Number of uniform candidates per round, at least 1.
    pub candidate_count: usize,
    /// Keep the new candidates and their scores in the selection.
    pub retain_candidates: bool,
}

impl CandidateStrategy for LimitCandidateStrategy {
    /// Propose the candidates with the largest straddle scores.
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

/// Score of an exploration candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplorationMode {
    /// The largest latent standard deviation over the outputs. The model must predict one.
    Uncertainty,
    /// The distance to the nearest training design, with each variable divided by its box side length.
    Distance,
}

/// Interval of one predicted response that restricts exploration candidates.
#[derive(Debug, Clone)]
pub struct PredictedRegion {
    /// Output column of the response.
    pub output: usize,
    /// Inclusive lower limit, not NaN.
    pub lower: f64,
    /// Inclusive upper limit, not NaN, at least `lower`.
    pub upper: f64,
    /// Keep candidates with a predicted mean inside the interval (`true`) or outside it (`false`).
    pub inside: bool,
    /// When no candidate meets the interval, propose from all candidates and report it in
    /// [`CandidateSelection::used_region_fallback`]. Otherwise propose nothing.
    pub allow_region_fallback: bool,
}

/// Strategy that proposes the candidates of a uniform pool with the largest exploration score.
#[derive(Debug, Clone)]
pub struct ExplorationCandidateStrategy {
    /// Score. Default: [`ExplorationMode::Uncertainty`].
    pub mode: ExplorationMode,
    /// Optional interval of a predicted response that candidates must meet. Default: `None`.
    pub region: Option<PredictedRegion>,
    /// Number of uniform candidates per round, at least 1. Default: `1000`.
    pub candidate_count: usize,
    /// Keep the candidates and their scores in the selection. Default: `false`.
    pub retain_candidates: bool,
}

impl Default for ExplorationCandidateStrategy {
    /// Return the defaults that the field docs state.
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
    /// Propose the new candidates with the largest scores. The region filter applies before the truncation.
    /// Distance mode without a region does not predict the pool.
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

/// Strategy that proposes limit-sampling candidates first, then fills the batch with exploration candidates.
///
/// It keeps empty rounds, continues after them, and updates the model with the new rows.
pub struct TopDownCandidateStrategy {
    /// Limit-sampling stage.
    pub limit: LimitCandidateStrategy,
    /// Exploration stage. It never proposes a design of the limit stage.
    pub exploration: ExplorationCandidateStrategy,
    /// Largest number of limit-sampling proposals per round. Exploration fills the rest of the requested batch.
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
    /// Run the limit stage, then the exploration stage on the remaining count.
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

/// Strategy that proposes, for each output, the new design with the largest latent standard deviation.
///
/// For each output, it searches the latent standard deviation with [`optimize_acquisition`] from uniform
/// starts. Each round proposes the best new refined design of each output, in output order. The run evaluates
/// every proposal within the budget, so `batch_size` has no effect. The proposals are not ranked across outputs,
/// because outputs can have different units. The strategy keeps empty rounds and updates the model with the
/// new rows. [`BayesianWorkflowStrategy`](crate::BayesianWorkflowStrategy) is the configurable form.
#[derive(Debug, Clone)]
pub struct BayesianUncertaintyStrategy {
    /// Number of uniform starts per output, at least 1. Default: `10`.
    pub starts_per_output: usize,
    /// Search options. Default: [`AcquisitionOptimizerOptions::default`].
    pub optimizer: AcquisitionOptimizerOptions,
    /// Use the designs of a search that did not converge. `false` makes such a search an error.
    /// Default: `true`.
    pub use_nonconverged_candidates: bool,
}

impl Default for BayesianUncertaintyStrategy {
    /// Return the defaults that the field docs state.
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
    /// Return the best new refined design of each output, in output order. An output without a new refined
    /// design, or whose design another output already proposed, adds no row. A tie keeps the first start.
    /// The merged search result holds the records of every output in output-major order.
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
            // The first largest value wins a tie.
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

/// Run [`train_active`] from already evaluated observations instead of initial designs.
///
/// The observations cost no evaluation and all enter the evaluation ledger. They can lie outside `bounds`, but
/// they must have its width. `trace_sink` receives each completed round, also when `retain_history` is off.
/// The progress records are those of [`train_active`]; the initial record reports `new evaluations 0` and
/// evaluation 0.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid options, for a nonfinite initial design, when the response
/// rows do not match the designs, or when an initial response is NaN. The other errors of [`train_active`].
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
    // Supplied responses are input data; only evaluator output is an evaluation error.
    if initial_measures.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "initial responses must not contain NaN".into(),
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

/// Train a surrogate by active learning: evaluate the initial designs, then repeat proposal, evaluation, and fit.
///
/// Active learning spends expensive evaluations where they improve the surrogate most. Each round asks
/// `strategy` for new designs, evaluates them with `evaluate`, and fits a new model from `factory` on all rows
/// (or updates the model, when [`CandidateStrategy::uses_append_updates`] is true). An evaluation ledger records
/// every evaluated design; a design is new when no ledger row has exactly equal coordinates, so nearby designs
/// stay distinct. Repeated initial designs are evaluated once unless
/// [`LearningRunOptions::allow_repeated_evaluations`] is true. The evaluation budget includes the
/// initialization. `evaluate` returns one response row per design, without NaN; a row with infinity cannot train
/// a model, and it stays in the result unless the strategy uses append updates.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid options, for an initial design that is not finite or outside
/// `bounds`, for `max_evaluations = Some(0)`, or when no distinct initial design exists.
/// [`DesignOptError::Evaluation`] if `evaluate` returns the wrong shape or NaN. Errors of `evaluate`, of each fit,
/// and of the strategy are returned unchanged.
///
/// # Progress records
///
/// The run writes live records through the `log` facade, with the target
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
/// Each `T` is a wall-clock time in seconds ([`Instant`]) with three significant digits ([`format_general`]).
/// The proposal stage covers the strategy, the novelty filter, and the budget truncation. The evaluation stage
/// covers the evaluator call and its output check. The fitting stage covers the model creation and fit, or the
/// append update. The training-row copies lie in no stage. A skipped stage reports 0. The crate installs no logger, so the application selects the
/// records with its backend. The records change no result, count, or random draw.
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

/// Run [`train_with_initial_sampling`] with a [`BayesianUncertaintyStrategy`].
///
/// A box with zero side lengths has one distinct design, which is evaluated once. The errors and the progress
/// records are those of [`train_with_initial_sampling`].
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

/// Run [`train_with_initial_sampling`] with a [`TopDownCandidateStrategy`].
///
/// This run fits without observation weights. For training weights that are recomputed at every fit, run
/// [`crate::train_learning_workflow`] with a [`crate::ScheduledTopDownStrategy`] and a
/// [`crate::TrainingWeightFitter`]. The errors and the progress records are those of
/// [`train_with_initial_sampling`].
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

/// Run [`train_active`] from `initial_evaluations` uniform designs in `bounds`, capped by the budget.
///
/// The run draws one batch and keeps its distinct rows (all rows if repeats are allowed); fewer distinct rows
/// are enough. It writes `Info` `Performing initial sampling...` before the draw, then the progress records of
/// [`train_active`].
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `initial_evaluations = 0`. The errors of [`train_active`].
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

/// Return the indices of the rows of `samples` that are new: absent from `ledger` and from the earlier rows of
/// `samples`. With `allow_repeated = true`, return every index.
///
/// Two designs are equal when every coordinate is numerically equal, so `-0.0` equals `0.0`. The indices are
/// increasing.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `samples` has no column, the widths differ, or a value is not finite.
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

/// Append to the evaluation ledger the rows that it does not hold yet, in row order.
/// An allowed repeated evaluation adds no ledger row, so each ledger row is distinct.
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
