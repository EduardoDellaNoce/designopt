//! Boundary-focused classifier learning with physical evaluation ledgers and independent work budgets.
//!
//! Decision margins rank proximity to a learned boundary. They are not misclassification probabilities.
//! Native support-vector fitting can start from one observed label and later fit both labels.

use crate::learning::{append_rows, initial_ledger, validate_designs, validate_learning_options};
use crate::{
    ClassificationPrediction, ClassifierModel, LearningRunOptions, LearningStopReason,
    LogisticClassifier, ResponseLimits, SvmClassifier, SvmClassifierOptions, classify_designs,
    novel_rows,
};
use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};
use rand::RngCore;
use std::time::Instant;

/// A classifier that can replace its fitted boundary using Boolean labels and observation weights.
pub trait TrainableClassifier: ClassifierModel {
    /// Fit paired finite-width designs and Boolean labels. Filter nonfinite design rows with the same label/weight mask.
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
    /// Draw at most three uniform batches to obtain one nonempty novel batch.
    Uniform,
    /// Evaluate novel supplied designs. Their rows consume the new-evaluation budget.
    Designs(ArrayView2<'a, f64>),
    /// Resume paired observations without spending new physical evaluations. Add all supplied designs to the ledger.
    Observations {
        samples: ArrayView2<'a, f64>,
        measures: ArrayView2<'a, f64>,
    },
}

/// Scientific budgets and boundary-pool controls for classifier active learning.
#[derive(Debug, Clone)]
pub struct ClassifierActiveLearningOptions {
    pub run: LearningRunOptions,
    pub candidate_count: usize,
    /// Draw one enlarged retry pool when a round's first pool contains no novel design.
    pub duplicate_retry_multiplier: usize,
    pub retain_candidates: bool,
}

impl Default for ClassifierActiveLearningOptions {
    fn default() -> Self {
        Self {
            run: LearningRunOptions::default(),
            candidate_count: 1000,
            duplicate_retry_multiplier: 3,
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
/// Exact coordinate equality excludes known designs before prediction and ranking unless repeated evaluations are enabled.
/// Histories and training snapshots are optional. Work counts and the stop reason remain available independently.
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
    let retry_count = options
        .candidate_count
        .checked_mul(options.duplicate_retry_multiplier)
        .ok_or_else(|| {
            DesignOptError::InvalidInput("classifier retry pool count overflows".into())
        })?;
    if options.candidate_count == 0 || options.duplicate_retry_multiplier == 0 {
        return Err(DesignOptError::InvalidInput(
            "classifier candidate count and duplicate retry multiplier must be positive".into(),
        ));
    }
    let mut ledger = initial_ledger(bounds, &options.run)?;
    // Validate supplied data even when a zero budget prevents work.
    match initialization {
        ClassifierInitialization::Designs(x) => validate_designs(x, bounds)?,
        ClassifierInitialization::Observations { samples, measures } => {
            validate_designs(samples, bounds)?;
            validate_classifier_responses(measures, samples.nrows(), limits)?;
        }
        ClassifierInitialization::Uniform => {}
    }
    let mut result = ClassifierActiveLearningResult {
        model: None,
        design_samples: Array2::zeros((0, bounds.dimension())),
        measures: Array2::zeros((0, limits.lower.len())),
        labels: Array1::from_vec(vec![]),
        evaluation_ledger: ledger.clone(),
        history: options.run.retain_history.then(Vec::new),
        evaluated_rows: 0,
        model_fits: 0,
        completed_rounds: 0,
        candidate_pools: 0,
        predictor_rows: 0,
        stop_reason: LearningStopReason::IterationsCompleted,
        effective_options: options.clone(),
        elapsed_seconds: 0.0,
    };
    if options.run.maximum_model_fits == Some(0) {
        if let ClassifierInitialization::Observations { samples, measures } = initialization {
            result.design_samples = samples.to_owned();
            result.measures = measures.to_owned();
            result.labels = classify_designs(measures, limits)?;
            result.evaluation_ledger = append_rows(ledger.view(), samples)?;
        }
        result.stop_reason = LearningStopReason::FitBudget;
        result.elapsed_seconds = start.elapsed().as_secs_f64();
        return Ok(result);
    }
    let (mut samples, mut measures, evaluated_rows) = match initialization {
        ClassifierInitialization::Observations { samples, measures } => {
            (samples.to_owned(), measures.to_owned(), 0)
        }
        initialization => {
            if options.run.max_evaluations == Some(0) {
                result.stop_reason = LearningStopReason::EvaluationBudget;
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            let mut selected = Array2::zeros((0, bounds.dimension()));
            match initialization {
                ClassifierInitialization::Designs(x) => {
                    let novel =
                        novel_rows(x, ledger.view(), options.run.allow_repeated_evaluations)?;
                    selected = x.select(Axis(0), &novel);
                }
                ClassifierInitialization::Uniform => {
                    for _ in 0..3 {
                        let pool = sample_box(bounds, options.run.initial_evaluations, rng)?;
                        let novel = novel_rows(
                            pool.view(),
                            ledger.view(),
                            options.run.allow_repeated_evaluations,
                        )?;
                        selected = pool.select(Axis(0), &novel);
                        if selected.nrows() > 0 {
                            break;
                        }
                    }
                }
                ClassifierInitialization::Observations { .. } => unreachable!(),
            }
            if let Some(budget) = options.run.max_evaluations
                && selected.nrows() > budget
            {
                selected = selected.select(Axis(0), &(0..budget).collect::<Vec<_>>());
            }
            if selected.nrows() == 0 {
                result.stop_reason = LearningStopReason::NoNovelDesigns;
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            let observed = evaluate(selected.view())?;
            validate_classifier_responses(observed.view(), selected.nrows(), limits)?;
            let rows = selected.nrows();
            (selected, observed, rows)
        }
    };
    if samples.nrows() == 0 {
        result.stop_reason = LearningStopReason::NoNovelDesigns;
        result.elapsed_seconds = start.elapsed().as_secs_f64();
        return Ok(result);
    }
    ledger = append_rows(ledger.view(), samples.view())?;
    let mut labels = classify_designs(measures.view(), limits)?;
    let mut model = factory();
    model.fit_labels(samples.view(), labels.view(), None)?;
    result.model_fits = 1;
    result.evaluated_rows = evaluated_rows;
    let mut no_progress = 0;
    for iteration in 0..options.run.iterations {
        if options
            .run
            .max_evaluations
            .is_some_and(|budget| result.evaluated_rows >= budget)
        {
            result.stop_reason = LearningStopReason::EvaluationBudget;
            break;
        }
        if options
            .run
            .maximum_model_fits
            .is_some_and(|budget| result.model_fits >= budget)
        {
            result.stop_reason = LearningStopReason::FitBudget;
            break;
        }
        let allowance = options
            .run
            .max_evaluations
            .map_or(options.run.batch_size, |budget| {
                options.run.batch_size.min(budget - result.evaluated_rows)
            });
        let mut candidates = Array2::zeros((0, bounds.dimension()));
        let mut pools = 0;
        let mut skipped = 0;
        for count in [options.candidate_count, retry_count] {
            let pool = sample_box(bounds, count, rng)?;
            pools += 1;
            let novel = novel_rows(
                pool.view(),
                ledger.view(),
                options.run.allow_repeated_evaluations,
            )?;
            skipped += pool.nrows() - novel.len();
            candidates = pool.select(Axis(0), &novel);
            if candidates.nrows() > 0 {
                break;
            }
        }
        let decisions = if candidates.nrows() == 0 {
            Array1::zeros(0)
        } else {
            let predicted = model.classify(candidates.view())?;
            validate_classifier_prediction(&predicted, candidates.nrows())?;
            predicted.decision
        };
        let mut order: Vec<usize> = (0..candidates.nrows()).collect();
        order.sort_by(|&a, &b| decisions[a].abs().total_cmp(&decisions[b].abs()));
        order.truncate(allowance);
        let selected = candidates.select(Axis(0), &order);
        validate_designs(selected.view(), bounds)?;
        let snapshot_x = options
            .run
            .retain_training_snapshots
            .then(|| samples.clone());
        let snapshot_labels = options
            .run
            .retain_training_snapshots
            .then(|| labels.clone());
        let observed = if selected.nrows() == 0 {
            Array2::zeros((0, limits.lower.len()))
        } else {
            let observed = evaluate(selected.view())?;
            validate_classifier_responses(observed.view(), selected.nrows(), limits)?;
            observed
        };
        let observed_labels = classify_designs(observed.view(), limits)?;
        result.evaluated_rows += selected.nrows();
        result.candidate_pools += pools;
        result.predictor_rows += candidates.nrows();
        result.completed_rounds += 1;
        if selected.nrows() > 0 {
            ledger = append_rows(ledger.view(), selected.view())?;
            samples = append_rows(samples.view(), selected.view())?;
            measures = append_rows(measures.view(), observed.view())?;
            labels = concatenate(Axis(0), &[labels.view(), observed_labels.view()])
                .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?;
            let mut fitted = factory();
            fitted.fit_labels(samples.view(), labels.view(), None)?;
            model = fitted;
            result.model_fits += 1;
            no_progress = 0;
        } else {
            no_progress += 1;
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
                predictor_rows: candidates.nrows(),
                skipped_known_candidates: skipped,
                evaluated_rows: result.evaluated_rows,
                model_fits: result.model_fits,
                training_samples_before_update: snapshot_x,
                training_labels_before_update: snapshot_labels,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            });
        }
        if no_progress >= options.run.maximum_no_progress_rounds {
            result.stop_reason = LearningStopReason::NoNovelDesigns;
            break;
        }
    }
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
}

/// Learn a native support-vector boundary, including a one-class bootstrap when only one Boolean label is available.
/// Physical response limits create labels. Novel candidates nearest the absolute decision margin receive priority.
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
    train_classifier_active(
        || SvmClassifier::new(options.classifier.clone()),
        evaluate,
        bounds,
        limits,
        initialization,
        &options.learning,
        rng,
    )
}

/// Validate physical response shape and NaN rejection before converting responses into Boolean labels.
fn validate_classifier_responses(
    measures: ArrayView2<'_, f64>,
    rows: usize,
    limits: &ResponseLimits,
) -> Result<()> {
    if measures.dim() != (rows, limits.lower.len()) || measures.iter().any(|v| v.is_nan()) {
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
