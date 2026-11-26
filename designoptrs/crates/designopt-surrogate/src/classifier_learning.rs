//! Boundary-focused classifier learning with physical evaluation ledgers and an evaluation budget.
//!
//! Decision margins rank proximity to a learned boundary. They are not misclassification probabilities.
//! Native support-vector fitting can start from one observed label and later fit both labels.

use crate::learning::{
    append_ledger, append_rows, validate_designs, validate_initial_evaluations,
    validate_learning_options,
};
use crate::{
    ClassificationPredicate, ClassificationPrediction, ClassifierModel, LearningResponseChoice,
    LearningRunOptions, LearningStopReason, LogisticClassifier, ResponseLimits, SvmClassifier,
    SvmClassifierOptions, SvmSearchValidation, classify_designs, novel_rows,
};
use designopt_core::{DesignBox, DesignOptError, Result, format_general, sample_box};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};
use rand::RngCore;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

/// A classifier that can replace its fitted boundary using Boolean labels and observation weights.
pub trait TrainableClassifier: ClassifierModel {
    /// Fit finite sample-major designs and Boolean labels, with optional nonnegative observation weights.
    /// Return a typed failure for invalid configuration or unsuccessful required numerical fitting.
    fn fit_labels(
        &mut self,
        samples: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()>;
}

impl TrainableClassifier for SvmClassifier {
    /// Fit native two-class or one-class support-vector classification with explicitly supplied weights.
    fn fit_labels(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, bool>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.fit(x, y, w)
    }
}

impl TrainableClassifier for LogisticClassifier {
    /// Fit native weighted logistic classification, including its explicitly reported constant one-label model.
    fn fit_labels(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, bool>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.fit(x, y, w)
    }
}

impl<T: ClassifierModel + ?Sized> ClassifierModel for Box<T> {
    /// Forward finite sample-major classification to the boxed boundary model.
    fn classify(&self, x: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        (**self).classify(x)
    }
}

impl<T: TrainableClassifier + ?Sized> TrainableClassifier for Box<T> {
    /// Forward aligned labels and explicit observation weights without silently dropping fitting metadata.
    fn fit_labels(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, bool>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        (**self).fit_labels(x, y, w)
    }
}

/// Initial physical-design source or already evaluated observations for classifier learning.
#[derive(Clone, Copy)]
pub enum ClassifierInitialization<'a> {
    /// Draw one uniform batch and keep its distinct rows unless repeats are enabled.
    Uniform,
    /// Evaluate novel supplied designs. Their rows consume the new-evaluation budget.
    Designs(ArrayView2<'a, f64>),
    /// Resume paired observations without spending new physical evaluations. Add all supplied designs to the ledger.
    Observations {
        samples: ArrayView2<'a, f64>,
        measures: ArrayView2<'a, f64>,
    },
}

/// Physical evaluation and boundary-pool controls for classifier active learning.
#[derive(Debug, Clone)]
pub struct ClassifierActiveLearningOptions {
    pub run: LearningRunOptions,
    pub candidate_count: usize,
    pub retain_candidates: bool,
}

impl Default for ClassifierActiveLearningOptions {
    fn default() -> Self {
        Self {
            run: LearningRunOptions::default(),
            candidate_count: 1000,
            retain_candidates: false,
        }
    }
}

/// One complete proposal round. An empty selection consumes a proposal round but no physical rows or model fits.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassifierLearningIteration {
    pub iteration: usize,
    pub evaluated_designs: Array2<f64>,
    pub evaluated_measures: Array2<f64>,
    pub evaluated_labels: Array1<bool>,
    /// Signed boundary decisions before the new physical evaluations. Absolute values are selection margins, not probabilities.
    pub decision_before_update: Array1<f64>,
    pub candidates: Option<Array2<f64>>,
    pub candidate_decisions: Option<Array1<f64>>,
    pub candidate_pools: usize,
    pub predictor_rows: usize,
    pub skipped_known_candidates: usize,
    pub evaluated_rows: usize,
    pub model_fits: usize,
    pub training_samples_before_update: Option<Array2<f64>>,
    pub training_labels_before_update: Option<Array1<bool>>,
    pub elapsed_seconds: f64,
}

/// A classifier, accumulated physical labels, and exact work/termination evidence.
pub struct ClassifierActiveLearningResult<M> {
    pub predicate: ClassificationPredicate,
    pub model: Option<M>,
    pub design_samples: Array2<f64>,
    /// Raw physical responses can contain signed infinity. Boolean labels remain valid fitting targets.
    pub measures: Array2<f64>,
    pub labels: Array1<bool>,
    pub evaluation_ledger: Array2<f64>,
    pub history: Option<Vec<ClassifierLearningIteration>>,
    pub evaluated_rows: usize,
    pub model_fits: usize,
    pub completed_rounds: usize,
    /// Loop rounds that requested proposals: every round that passed the evaluation-budget check and drew its
    /// first candidate pool. It counts also the final round without a novel candidate (whose retry pool belongs
    /// to that round) and does not depend on `retain_history`; with a retained history it equals the history
    /// length. A round that the budget check prevents is not counted. `completed_rounds` counts the rounds that
    /// evaluated designs and refitted, so `proposal_rounds - completed_rounds` is 0 or 1. The name and meaning are
    /// those of `ActiveLearningResult::proposal_rounds` and of DesignOptPy `SvmActiveLearningResult.proposal_rounds`.
    pub proposal_rounds: usize,
    /// Candidate pools drawn, retry pools included.
    pub candidate_pools: usize,
    pub predictor_rows: usize,
    pub stop_reason: LearningStopReason,
    pub effective_options: ClassifierActiveLearningOptions,
    pub elapsed_seconds: f64,
}

/// Train a classifier by physically evaluating novel candidates nearest its predicted decision boundary.
/// `factory` creates a fresh classifier for every fit. `evaluate` returns non-NaN responses with one row per design.
/// Inclusive response limits produce Boolean labels, so infinite rejection responses never become numerical fitting targets.
/// Initialization and selected batches respect the physical-row budget. Resumed observations do not consume that budget.
/// Every candidate pool is validated by prediction before exact-coordinate novelty filtering and stable margin ranking.
/// Histories and training snapshots are optional. Work counts and the stop reason remain available independently.
///
/// Progress records: the run writes live records through the `log` facade, with the target
/// `designopt_surrogate::classifier_learning`. `K` is the one-based iteration, `N` a count, and `T` a stage time:
/// - `Info` `Performing initial sampling...` before the `Uniform` initialization draws its designs.
/// - `Info` `Initial model fitted: new evaluations N; evaluation T s, fitting T s` after the initial fit of every
///   initialization. Supplied observations report `new evaluations 0` and evaluation 0.
/// - `Info` `Starting iteration K...` when a round starts, after the budget check.
/// - `Info` `No new unique samples to evaluate in iteration K. Trying a candidate pool of N rows...` before the
///   one retry with the larger pool, when the first pool holds no novel candidate.
/// - `Warn` `No new points to evaluate found in iteration K. Stopping.` when the retry pool also holds no novel candidate.
/// - `Info` `Done with iteration K: new evaluations N; proposal T s, evaluation T s, fitting T s` at the end of
///   every round, also of the empty last round.
/// - `Info` `Completed N rounds; REASON` once at the end. `N` is `completed_rounds`, the productive rounds, and
///   `REASON` is [`LearningStopReason::as_str`].
///
/// Each `T` is a wall-clock time in seconds ([`Instant`]) with three significant digits in the general format
/// of [`format_general`], the `%.3g` of DesignOptPy. The proposal stage covers the candidate pools, their
/// predictions, the novelty filter, the retry, the margin ranking, and the budget truncation, but not the
/// training-row copies. The evaluation stage covers the evaluator call and its output check. The fitting stage
/// covers the classifier creation and fit. The labeling of new responses lies in no stage. A skipped stage
/// reports 0. The crate installs no logger, so the application selects the records with its backend.
/// The records change no result, count, or random draw. DesignOptPy `train_svm_active` writes the same texts.
pub fn train_classifier_active<M, F, E, R>(
    mut factory: F,
    mut evaluate: E,
    bounds: &DesignBox,
    limits: &ResponseLimits,
    initialization: ClassifierInitialization<'_>,
    options: &ClassifierActiveLearningOptions,
    rng: &mut R,
) -> Result<ClassifierActiveLearningResult<M>>
where
    M: TrainableClassifier,
    F: FnMut() -> M,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: RngCore,
{
    let start = Instant::now();
    validate_learning_options(&options.run)?;
    limits.validate(limits.lower.len())?;
    let retry_count = crate::classifier_retry_count(options.candidate_count, bounds.dimension())?;
    let mut ledger = Array2::zeros((0, bounds.dimension()));
    // Validate supplied data even when a zero budget prevents work.
    match initialization {
        ClassifierInitialization::Designs(x) => validate_designs(x, bounds)?,
        ClassifierInitialization::Observations { samples, measures } => {
            crate::protocol::validate_query(samples, bounds.dimension())?;
            validate_classifier_responses(measures, samples.nrows(), limits)?;
        }
        ClassifierInitialization::Uniform => {}
    }
    let mut result = ClassifierActiveLearningResult {
        predicate: ClassificationPredicate::new(
            LearningResponseChoice::Performance,
            limits.lower.clone(),
            limits.upper.clone(),
        )?,
        model: None,
        design_samples: Array2::zeros((0, bounds.dimension())),
        measures: Array2::zeros((0, limits.lower.len())),
        labels: Array1::from_vec(vec![]),
        evaluation_ledger: ledger.clone(),
        history: options.run.retain_history.then(Vec::new),
        evaluated_rows: 0,
        model_fits: 0,
        completed_rounds: 0,
        proposal_rounds: 0,
        candidate_pools: 0,
        predictor_rows: 0,
        stop_reason: LearningStopReason::IterationsCompleted,
        effective_options: options.clone(),
        elapsed_seconds: 0.0,
    };
    // Supplied observations cost no evaluation, so their evaluation time is 0.
    let (mut samples, mut measures, evaluated_rows, evaluation_seconds) = match initialization {
        ClassifierInitialization::Observations { samples, measures } => {
            (samples.to_owned(), measures.to_owned(), 0, 0.0)
        }
        initialization => {
            if options.run.max_evaluations == Some(0) {
                return Err(DesignOptError::InvalidInput(
                    "initialization requires an evaluation".into(),
                ));
            }
            let mut selected = match initialization {
                ClassifierInitialization::Designs(x) => {
                    let novel =
                        novel_rows(x, ledger.view(), options.run.allow_repeated_evaluations)?;
                    x.select(Axis(0), &novel)
                }
                ClassifierInitialization::Uniform => {
                    validate_initial_evaluations(&options.run)?;
                    let count = options
                        .run
                        .max_evaluations
                        .map_or(options.run.initial_evaluations, |maximum| {
                            maximum.min(options.run.initial_evaluations)
                        });
                    log::info!("Performing initial sampling...");
                    let pool = sample_box(bounds, count, rng)?;
                    let novel = novel_rows(
                        pool.view(),
                        ledger.view(),
                        options.run.allow_repeated_evaluations,
                    )?;
                    pool.select(Axis(0), &novel)
                }
                ClassifierInitialization::Observations { .. } => unreachable!(),
            };
            if let Some(budget) = options.run.max_evaluations
                && selected.nrows() > budget
            {
                selected = selected.select(Axis(0), &(0..budget).collect::<Vec<_>>());
            }
            if selected.nrows() == 0 {
                return Err(DesignOptError::InvalidInput(
                    "classifier initialization needs at least one distinct design".into(),
                ));
            }
            let evaluation_started = Instant::now();
            let observed = evaluate(selected.view())?;
            validate_classifier_responses(observed.view(), selected.nrows(), limits)?;
            let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
            let rows = selected.nrows();
            (selected, observed, rows, evaluation_seconds)
        }
    };
    if samples.nrows() == 0 {
        return Err(DesignOptError::InvalidInput(
            "classifier initialization needs nonempty labeled observations".into(),
        ));
    }
    ledger = append_ledger(ledger.view(), samples.view())?;
    let mut labels = classify_designs(measures.view(), limits)?;
    let fitting_started = Instant::now();
    let mut model = factory();
    model.fit_labels(samples.view(), labels.view(), None)?;
    log::info!(
        "Initial model fitted: new evaluations {}; evaluation {} s, fitting {} s",
        evaluated_rows,
        format_general(evaluation_seconds, 3),
        format_general(fitting_started.elapsed().as_secs_f64(), 3)
    );
    result.model_fits = 1;
    result.evaluated_rows = evaluated_rows;
    for iteration in 1..=options.run.iterations {
        if options
            .run
            .max_evaluations
            .is_some_and(|budget| result.evaluated_rows >= budget)
        {
            result.stop_reason = LearningStopReason::EvaluationBudget;
            break;
        }
        log::info!("Starting iteration {}...", iteration);
        // This round passed the budget check, so it requests proposals; its retry pool belongs to it.
        result.proposal_rounds += 1;
        let proposal_started = Instant::now();
        let allowance = options
            .run
            .max_evaluations
            .map_or(options.run.batch_size, |budget| {
                options.run.batch_size.min(budget - result.evaluated_rows)
            });
        let mut candidates = Array2::zeros((0, bounds.dimension()));
        let mut decisions = Array1::zeros(0);
        let mut predicted_rows = 0;
        let mut pools = 0;
        let mut skipped = 0;
        for count in [options.candidate_count, retry_count] {
            if pools == 1 {
                // The first pool held no novel candidate, so this pass is the one retry.
                log::info!(
                    "No new unique samples to evaluate in iteration {}. Trying a candidate pool of {} rows...",
                    iteration,
                    count
                );
            }
            let pool = sample_box(bounds, count, rng)?;
            pools += 1;
            let predicted = model.classify(pool.view())?;
            validate_classifier_prediction(&predicted, pool.nrows())?;
            predicted_rows += pool.nrows();
            let novel = novel_rows(
                pool.view(),
                ledger.view(),
                options.run.allow_repeated_evaluations,
            )?;
            skipped += pool.nrows() - novel.len();
            candidates = pool.select(Axis(0), &novel);
            decisions = predicted.decision.select(Axis(0), &novel);
            if candidates.nrows() > 0 {
                break;
            }
        }
        let mut order: Vec<usize> = (0..candidates.nrows()).collect();
        order.sort_by(|&a, &b| decisions[a].abs().total_cmp(&decisions[b].abs()));
        order.truncate(allowance);
        let selected = candidates.select(Axis(0), &order);
        validate_designs(selected.view(), bounds)?;
        let proposal_seconds = proposal_started.elapsed().as_secs_f64();
        let new_evaluations = selected.nrows();
        if new_evaluations == 0 {
            // The retry pool also held no novel candidate, so the run stops after this round.
            log::warn!(
                "No new points to evaluate found in iteration {}. Stopping.",
                iteration
            );
        }
        let snapshot_x = (selected.nrows() > 0 && options.run.retain_training_snapshots)
            .then(|| samples.clone());
        let snapshot_labels =
            (selected.nrows() > 0 && options.run.retain_training_snapshots).then(|| labels.clone());
        let mut evaluation_seconds = 0.0;
        let mut fitting_seconds = 0.0;
        let observed = if selected.nrows() == 0 {
            Array2::zeros((0, limits.lower.len()))
        } else {
            let evaluation_started = Instant::now();
            let observed = evaluate(selected.view())?;
            validate_classifier_responses(observed.view(), selected.nrows(), limits)?;
            evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
            observed
        };
        let observed_labels = classify_designs(observed.view(), limits)?;
        result.evaluated_rows += selected.nrows();
        result.candidate_pools += pools;
        result.predictor_rows += predicted_rows;
        if selected.nrows() > 0 {
            ledger = append_ledger(ledger.view(), selected.view())?;
            samples = append_rows(samples.view(), selected.view())?;
            measures = append_rows(measures.view(), observed.view())?;
            labels = concatenate(Axis(0), &[labels.view(), observed_labels.view()])
                .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?;
            let fitting_started = Instant::now();
            let mut fitted = factory();
            fitted.fit_labels(samples.view(), labels.view(), None)?;
            fitting_seconds = fitting_started.elapsed().as_secs_f64();
            model = fitted;
            result.model_fits += 1;
            result.completed_rounds += 1;
        }
        if let Some(history) = &mut result.history {
            history.push(ClassifierLearningIteration {
                iteration,
                evaluated_designs: selected,
                evaluated_measures: observed,
                evaluated_labels: observed_labels,
                decision_before_update: decisions.select(Axis(0), &order),
                candidates: options.retain_candidates.then_some(candidates.clone()),
                candidate_decisions: options.retain_candidates.then_some(decisions),
                candidate_pools: pools,
                predictor_rows: predicted_rows,
                skipped_known_candidates: skipped,
                evaluated_rows: result.evaluated_rows,
                model_fits: result.model_fits,
                training_samples_before_update: snapshot_x,
                training_labels_before_update: snapshot_labels,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            });
        }
        log::info!(
            "Done with iteration {}: new evaluations {}; proposal {} s, evaluation {} s, fitting {} s",
            iteration,
            new_evaluations,
            format_general(proposal_seconds, 3),
            format_general(evaluation_seconds, 3),
            format_general(fitting_seconds, 3)
        );
        if order.is_empty() {
            result.stop_reason = LearningStopReason::NoNovelDesigns;
            break;
        }
    }
    log::info!(
        "Completed {} rounds; {}",
        result.completed_rounds,
        result.stop_reason.as_str()
    );
    result.model = Some(model);
    result.design_samples = samples;
    result.measures = measures;
    result.labels = labels;
    result.evaluation_ledger = ledger;
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Native support-vector classifier controls and boundary-focused learning budgets.
#[derive(Debug, Clone, Default)]
pub struct SvmActiveLearningOptions {
    pub classifier: SvmClassifierOptions,
    pub learning: ClassifierActiveLearningOptions,
    /// Fits after each hyperparameter search that reuse its selected `(C, gamma)` pair. The default 0 searches at
    /// every fit. With `k > 0`, a fit that ran a search is followed by `k` fixed fits with that pair, then the next
    /// fit searches again. A fit without search (one class, or a minority below two) leaves the schedule unchanged.
    ///
    /// Tradeoff: a reused fit runs one dual solve in place of the full search (50 trials of up to 5 folds by
    /// default), but it does not test other pairs on the new labels. A pair can become poor after the labels
    /// change, for example after the first two-class round, so the boundary can be less accurate. A reused fit
    /// reports `search_trials = 0`, no `search_score`, `estimator_fits = 1`, and the reused pair in
    /// `box_constraint` and `kernel_scale`. Its classifier options hold that fixed pair.
    pub reuse_search_fits: usize,
}

/// Search schedule shared by the classifiers of one support-vector learning run.
#[derive(Debug, Default)]
struct SearchReuse {
    /// The `(C, gamma)` pair of the last fit that ran a search.
    pair: Option<(f64, f64)>,
    /// Fits that may still reuse `pair` before the next search.
    remaining: usize,
}

/// A support-vector classifier that runs its hyperparameter search only on the schedule of
/// [`SvmActiveLearningOptions::reuse_search_fits`], and fits the last selected pair in between.
struct ScheduledSvm {
    classifier: SvmClassifier,
    reuse_search_fits: usize,
    schedule: Rc<RefCell<SearchReuse>>,
}

impl ClassifierModel for ScheduledSvm {
    /// Classify with the fitted support-vector boundary.
    fn classify(&self, x: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        self.classifier.classify(x)
    }
}

impl TrainableClassifier for ScheduledSvm {
    /// Fit with the reused pair while the schedule allows it. Otherwise fit with the configured search and
    /// remember the pair that the search selected.
    fn fit_labels(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, bool>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let mut schedule = self.schedule.borrow_mut();
        if let Some((c, gamma)) = schedule.pair
            && schedule.remaining > 0
        {
            // A fixed fit needs the search disabled; then C and gamma are explicit.
            self.classifier.options.hyperparameter_trials = None;
            self.classifier.options.c = c;
            self.classifier.options.gamma = Some(gamma);
            self.classifier.fit(x, y, w)?;
            schedule.remaining -= 1;
        } else {
            self.classifier.fit(x, y, w)?;
            if let Some(pair) = self.classifier.searched_pair() {
                schedule.pair = Some(pair);
                schedule.remaining = self.reuse_search_fits;
            }
        }
        Ok(())
    }
}

/// Learn a native support-vector boundary, including a one-class bootstrap when only one Boolean label is available.
/// Physical response limits create labels. Novel candidates nearest the absolute decision margin receive priority.
/// With `options.reuse_search_fits > 0`, fits between hyperparameter searches reuse the last selected pair.
/// Progress records: the run writes the records of [`train_classifier_active`] (target `designopt_surrogate::classifier_learning`).
///
/// Every search uses `options.classifier.search_validation` (k-fold or holdout, with optional repartition).
/// The run checks that option at entry, before any draw or evaluation. A supplied partition returns
/// `InvalidInput("the active SVM route needs k-fold or holdout search validation; a supplied partition fits one
/// training set")`, because each update changes the row count, so the partition would fail at a later search,
/// after expensive evaluations.
pub fn train_svm_active<E, R>(
    evaluate: E,
    bounds: &DesignBox,
    limits: &ResponseLimits,
    initialization: ClassifierInitialization<'_>,
    options: &SvmActiveLearningOptions,
    rng: &mut R,
) -> Result<ClassifierActiveLearningResult<SvmClassifier>>
where
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: RngCore,
{
    // The search validation is checked here, because the classifier options are otherwise checked only in the
    // first fit, after the initial evaluation.
    crate::svm::validate_search_validation(&options.classifier.search_validation)?;
    if matches!(
        options.classifier.search_validation,
        SvmSearchValidation::Partition { .. }
    ) {
        return Err(DesignOptError::InvalidInput(
            "the active SVM route needs k-fold or holdout search validation; a supplied partition fits one training set".into(),
        ));
    }
    if options.reuse_search_fits == 0 {
        return train_classifier_active(
            || SvmClassifier::new(options.classifier.clone()),
            evaluate,
            bounds,
            limits,
            initialization,
            &options.learning,
            rng,
        );
    }
    let schedule = Rc::new(RefCell::new(SearchReuse::default()));
    let result = train_classifier_active(
        || ScheduledSvm {
            classifier: SvmClassifier::new(options.classifier.clone()),
            reuse_search_fits: options.reuse_search_fits,
            schedule: Rc::clone(&schedule),
        },
        evaluate,
        bounds,
        limits,
        initialization,
        &options.learning,
        rng,
    )?;
    Ok(ClassifierActiveLearningResult {
        predicate: result.predicate,
        model: result.model.map(|model| model.classifier),
        design_samples: result.design_samples,
        measures: result.measures,
        labels: result.labels,
        evaluation_ledger: result.evaluation_ledger,
        history: result.history,
        evaluated_rows: result.evaluated_rows,
        model_fits: result.model_fits,
        completed_rounds: result.completed_rounds,
        proposal_rounds: result.proposal_rounds,
        candidate_pools: result.candidate_pools,
        predictor_rows: result.predictor_rows,
        stop_reason: result.stop_reason,
        effective_options: result.effective_options,
        elapsed_seconds: result.elapsed_seconds,
    })
}

/// Validate physical response shape and NaN rejection before converting responses into Boolean labels.
fn validate_classifier_responses(
    measures: ArrayView2<'_, f64>,
    rows: usize,
    limits: &ResponseLimits,
) -> Result<()> {
    if measures.nrows() != rows
        || measures.ncols() == 0
        || (limits.lower.len() != 1 && limits.lower.len() != measures.ncols())
        || measures.iter().any(|v| v.is_nan())
    {
        return Err(DesignOptError::Evaluation(
            "classifier evaluator must return aligned non-NaN response rows with the limit width"
                .into(),
        ));
    }
    Ok(())
}

/// Validate one finite signed decision and optional bounded true-class probability per queried design.
fn validate_classifier_prediction(
    prediction: &ClassificationPrediction,
    rows: usize,
) -> Result<()> {
    if prediction.labels.len() != rows
        || prediction.decision.len() != rows
        || !prediction.decision.iter().all(|v| v.is_finite())
        || prediction.probability_true.as_ref().is_some_and(|p| {
            p.len() != rows || !p.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
        })
    {
        return Err(DesignOptError::Numerical("classifier predictions require aligned finite decisions and optional probabilities in [0,1]".into()));
    }
    Ok(())
}
