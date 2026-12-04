//! Classifier active learning: [`train_classifier_active`] and [`train_svm_active`].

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

/// A classifier that can be fitted to labels and observation weights.
pub trait TrainableClassifier: ClassifierModel {
    /// Fit designs (one per row) and labels, with optional nonnegative observation weights.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for invalid inputs or options; [`DesignOptError::Numerical`] when the
    /// numerical fit fails.
    fn fit_labels(
        &mut self,
        samples: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()>;
}

impl TrainableClassifier for SvmClassifier {
    /// Call [`SvmClassifier::fit`].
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
    /// Call [`LogisticClassifier::fit`].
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
    /// Classify with the boxed classifier.
    fn classify(&self, x: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        (**self).classify(x)
    }
}

impl<T: TrainableClassifier + ?Sized> TrainableClassifier for Box<T> {
    /// Fit the boxed classifier.
    fn fit_labels(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, bool>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        (**self).fit_labels(x, y, w)
    }
}

/// Source of the first training data of a classifier learning run.
#[derive(Clone, Copy)]
pub enum ClassifierInitialization<'a> {
    /// Draw `initial_evaluations` uniform designs (capped by the budget) and evaluate the distinct ones,
    /// or all of them if repeats are allowed.
    Uniform,
    /// Evaluate the supplied designs that are new. They count against the evaluation budget.
    Designs(ArrayView2<'a, f64>),
    /// Start from already evaluated designs. They cost no evaluation and all enter the evaluation ledger.
    Observations {
        /// Evaluated designs, one per row.
        samples: ArrayView2<'a, f64>,
        /// Responses of `samples`, one row per design. NaN is not allowed; infinity is allowed.
        measures: ArrayView2<'a, f64>,
    },
}

/// Options of [`train_classifier_active`].
#[derive(Debug, Clone)]
pub struct ClassifierActiveLearningOptions {
    /// Rounds, budgets, and retained diagnostics. Default: [`LearningRunOptions::default`].
    pub run: LearningRunOptions,
    /// Number of uniform candidates in the first pool of each round, at least 1. Default: `1000`.
    ///
    /// A larger pool finds candidates closer to the boundary, at a higher prediction cost.
    pub candidate_count: usize,
    /// Keep each round's novel candidates and their decision scores in the history. Default: `false`.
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

/// One proposal round of classifier learning. A round without a new candidate evaluates nothing and fits nothing.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassifierLearningIteration {
    /// One-based round number.
    pub iteration: usize,
    /// Designs evaluated in this round, one per row.
    pub evaluated_designs: Array2<f64>,
    /// Responses of the evaluated designs.
    pub evaluated_measures: Array2<f64>,
    /// Labels of the evaluated designs.
    pub evaluated_labels: Array1<bool>,
    /// Decision score of each evaluated design before the refit. The absolute value is the selection margin,
    /// not a probability.
    pub decision_before_update: Array1<f64>,
    /// Novel candidates of the last pool. `None` unless `retain_candidates` is set.
    pub candidates: Option<Array2<f64>>,
    /// Decision scores of `candidates`. `None` unless `retain_candidates` is set.
    pub candidate_decisions: Option<Array1<f64>>,
    /// Candidate pools drawn in this round: 1, or 2 with the retry pool.
    pub candidate_pools: usize,
    /// Rows classified in this round.
    pub predictor_rows: usize,
    /// Candidates dropped because they were already evaluated.
    pub skipped_known_candidates: usize,
    /// Total evaluated rows of the run after this round.
    pub evaluated_rows: usize,
    /// Total model fits of the run after this round.
    pub model_fits: usize,
    /// Training designs before the refit. `None` unless `retain_training_snapshots` is set and the round
    /// evaluated a design.
    pub training_samples_before_update: Option<Array2<f64>>,
    /// Training labels before the refit, under the same condition.
    pub training_labels_before_update: Option<Array1<bool>>,
    /// Wall-clock time from the start of the run to the end of this round, in seconds.
    pub elapsed_seconds: f64,
}

/// Result of [`train_classifier_active`]: the final classifier, all labeled data, and the work done.
pub struct ClassifierActiveLearningResult<M> {
    /// Response channel and limits that produced the labels.
    pub predicate: ClassificationPredicate,
    /// Final classifier. `Some` for every returned result.
    pub model: Option<M>,
    /// All training designs, one per row: initial designs first, then each round in order.
    pub design_samples: Array2<f64>,
    /// Responses of `design_samples`. They can contain infinity; the labels are always valid fit targets.
    pub measures: Array2<f64>,
    /// Labels of `design_samples`.
    pub labels: Array1<bool>,
    /// Every design that the run evaluated or received, used for the novelty test.
    pub evaluation_ledger: Array2<f64>,
    /// One record per proposal round. `None` unless `retain_history` is set.
    pub history: Option<Vec<ClassifierLearningIteration>>,
    /// New evaluations, initialization included. Supplied observations do not count.
    pub evaluated_rows: usize,
    /// Classifier fits, the initial fit included.
    pub model_fits: usize,
    /// Rounds that evaluated designs and refitted.
    pub completed_rounds: usize,
    /// Rounds that passed the budget check and drew a candidate pool, also the last round without a new
    /// candidate. `proposal_rounds - completed_rounds` is 0 or 1. With a kept history, it equals the history
    /// length.
    pub proposal_rounds: usize,
    /// Candidate pools drawn, retry pools included.
    pub candidate_pools: usize,
    /// Rows classified to rank candidates.
    pub predictor_rows: usize,
    /// Why the run stopped.
    pub stop_reason: LearningStopReason,
    /// Options in force for the run.
    pub effective_options: ClassifierActiveLearningOptions,
    /// Wall-clock time of the run, in seconds.
    pub elapsed_seconds: f64,
}

/// Train a classifier by evaluating new designs nearest to its predicted decision boundary.
///
/// This is boundary-focused active learning. A classifier separates good designs from bad ones; its errors lie
/// near its decision boundary, so new labels there improve it the most. Each round draws a uniform candidate
/// pool in `bounds`, drops the candidates already evaluated (exact coordinate equality) unless repeats are
/// allowed, and evaluates those with the smallest absolute decision score, up to the batch size and the budget.
/// The absolute decision score ranks proximity to the boundary; it is not a misclassification probability. If the
/// first pool holds no new candidate, one larger retry pool ([`classifier_retry_count`](crate::classifier_retry_count))
/// follows. `factory` creates a new classifier for each fit, and the run refits it on all labels after each round.
///
/// `evaluate` returns one response row per design, without NaN. `limits` turns responses into labels
/// ([`classify_designs`]): a design is good when every response lies inside its limits. Infinite responses
/// therefore become labels and never numerical fit targets.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid options, limits, or initial data; for a zero budget with an
/// initialization that needs an evaluation; or when initialization yields no distinct design.
/// [`DesignOptError::Evaluation`] if `evaluate` returns, or `Observations` supplies, responses of the wrong
/// shape or with NaN. [`DesignOptError::Numerical`]
/// if a prediction is not finite or misaligned. Errors of `evaluate` and of each fit are returned unchanged.
///
/// # Progress records
///
/// The run writes live records through the `log` facade, with the target
/// `designopt_surrogate::classifier_learning`. `K` is the one-based iteration, `N` a count, and `T` a stage time:
/// - `Info` `Performing initial sampling...` before the `Uniform` initialization draws its designs.
/// - `Info` `Initial model fitted: new evaluations N; evaluation T s, fitting T s` after the initial fit of every
///   initialization. Supplied observations report `new evaluations 0` and evaluation 0.
/// - `Info` `Starting iteration K...` when a round starts, after the budget check.
/// - `Info` `No new unique samples to evaluate in iteration K. Trying a candidate pool of N rows...` before the
///   one retry with the larger pool, when the first pool holds no novel candidate.
/// - `Warn` `No new points to evaluate found in iteration K. Stopping.` when the retry pool also holds no novel
///   candidate.
/// - `Info` `Done with iteration K: new evaluations N; proposal T s, evaluation T s, fitting T s` at the end of
///   every round, also of the empty last round.
/// - `Info` `Completed N rounds; REASON` once at the end. `N` is `completed_rounds`, the productive rounds, and
///   `REASON` is [`LearningStopReason::as_str`].
///
/// Each `T` is a wall-clock time in seconds ([`Instant`]) with three significant digits ([`format_general`]).
/// The proposal stage covers the candidate pools, their predictions, the novelty filter, the retry, the margin
/// ranking, and the budget truncation. The evaluation stage covers the evaluator call and its output check.
/// The fitting stage covers the classifier creation and fit. The training-row copies and the labeling of new
/// responses lie in no stage. A skipped stage reports 0. The crate installs no
/// logger, so the application selects the records with its backend. The records change no result, count, or
/// random draw.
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

/// Options of [`train_svm_active`].
#[derive(Debug, Clone, Default)]
pub struct SvmActiveLearningOptions {
    /// Options of each support vector machine fit. Default: [`SvmClassifierOptions::default`].
    pub classifier: SvmClassifierOptions,
    /// Options of the learning loop. Default: [`ClassifierActiveLearningOptions::default`].
    pub learning: ClassifierActiveLearningOptions,
    /// Fits after each hyperparameter search that reuse its selected `(C, gamma)` pair. Default: `0`, which
    /// searches at every fit. With `k > 0`, a fit that ran a search is followed by `k` fixed fits with that pair,
    /// then the next fit searches again. A fit without a search (one class, or a minority class below two rows)
    /// leaves the schedule unchanged.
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

/// Run [`train_classifier_active`] with an [`SvmClassifier`] (support vector machine).
///
/// With one observed label, the support vector machine fits a one-class boundary; it fits two classes once
/// both labels exist. With `options.reuse_search_fits > 0`, the fits between hyperparameter searches reuse
/// the last selected pair. The run writes the progress records of [`train_classifier_active`].
///
/// # Errors
///
/// The errors of [`train_classifier_active`]. [`DesignOptError::InvalidInput`] at entry, before any draw or
/// evaluation, if `options.classifier.search_validation` is invalid or is
/// [`SvmSearchValidation::Partition`]: each update changes the row count, so a fixed partition would fail at
/// a later search, after expensive evaluations.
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

/// Check the response shape and reject NaN before the responses become labels.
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

/// Check one finite decision score and an optional probability in `[0, 1]` per queried design.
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
