//! Held-out prediction and model selection with observation-aligned scoring.

use crate::protocol::validate_weights;
use crate::{
    Prediction, RegressionMetrics, SurrogateModel, TrainableModel, TrainingData, regression_metrics,
};
use designopt_core::parallel::{WorkerCount, map_ordered, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::borrow::Cow;
use std::time::Instant;

/// Settings of [`cross_validate`] and of the folds of [`select_model`].
///
/// Weights and group labels address raw input rows, before the finite-row filter.
#[derive(Debug, Clone)]
pub struct CrossValidationOptions {
    /// Number of folds, from 2 to the accepted row count. Default: `5`. Ignored when `partition` is set.
    pub folds: usize,
    /// Group label of each raw row. Each group is one fold, withheld complete. At least two groups must
    /// remain after the filter. Default: `None`, which deals the rows to `folds` folds.
    pub partition: Option<Vec<usize>>,
    /// Shuffle the accepted rows with a seeded ChaCha8 stream before they are dealt to the folds in turn.
    /// With `false`, row `i` goes to fold `i % folds`. Default: `true`. Ignored when `partition` is set.
    pub shuffle: bool,
    /// Seed of the shuffle. Default: `0`.
    pub seed: u64,
    /// Fitting weights: an observation vector or a quadratic matrix. Default: `None`, fits without weights.
    pub training_weights: Option<ValidationTrainingWeights>,
    /// Nonnegative scoring weight of each raw row for the fold and overall metrics. Default: `None`, equal weights.
    /// Model selection scores with these weights too, unless a custom loss owns the weighting.
    pub diagnostic_weights: Option<Array1<f64>>,
    /// Keep the row sets, predictions, metrics, and model of every fold in
    /// [`CrossValidationResult::folds`]. Default: `true`.
    pub retain_folds: bool,
    /// Fit one final model on all accepted rows after the folds. Default: `true`.
    /// With `false`, `cross_validate` skips that fit and saves its cost. The predictions and metrics keep their
    /// values, except the adjusted R-squared (see [`CrossValidationResult::metrics`]).
    pub refit_all_rows: bool,
    /// Threads for the model fits. Default: one, every fit on the calling thread in the serial order.
    ///
    /// `cross_validate` calls `FnMut` factories, which only the calling thread can call. It rejects more than one
    /// worker with an input error. `cross_validate_parallel` takes `Fn + Sync` factories and fits on `workers`
    /// threads. Its results, counts, and first errors do not depend on the worker count. The same holds for
    /// `select_model` and `select_model_parallel`. Each running fit holds its own model and fold arrays.
    pub workers: WorkerCount,
}

impl Default for CrossValidationOptions {
    fn default() -> Self {
        Self {
            folds: 5,
            partition: None,
            shuffle: true,
            seed: 0,
            training_weights: None,
            diagnostic_weights: None,
            retain_folds: true,
            refit_all_rows: true,
            workers: WorkerCount::ONE,
        }
    }
}

/// Fitting weights, aligned with raw observation rows before finite-row filtering.
///
/// Fitting weights change the fitted models. They are independent of the scoring weights
/// (`diagnostic_weights`), which change only the comparison.
#[derive(Debug, Clone)]
pub enum ValidationTrainingWeights {
    /// Finite, nonnegative observation multipliers with positive mass after filtering.
    /// Each fit receives the entries of its training rows.
    Observation(Array1<f64>),
    /// Finite, symmetric, nonzero `n` by `n` weights `W` of the quadratic residual cost `r^T W r`, for `n` raw rows.
    /// Each fit receives the block of its training rows and calls `TrainableModel::fit_generalized`.
    /// The matrix is never inverted: for observation covariance `Sigma`, pass `Sigma^-1`.
    /// The model checks that the matrix is positive semidefinite. Filtering and each fold copy blocks of the
    /// matrix, so memory grows by a few matrices of its size.
    QuadraticMatrix(Array2<f64>),
}

/// Evidence of one held-out fold. Row indices refer to accepted finite rows.
pub struct CrossValidationFold<M> {
    /// Rows that fitted the fold model, in increasing order.
    pub training_indices: Vec<usize>,
    /// Held-out rows, in increasing order.
    pub validation_indices: Vec<usize>,
    /// Prediction of the held-out rows, in the order of `validation_indices`.
    pub predictions: Prediction,
    /// Metrics of the held-out rows, or `None` when every one has zero scoring weight.
    pub metrics: Option<RegressionMetrics>,
    /// The fold model.
    pub model: M,
}

/// Result of [`cross_validate`]. Row-aligned arrays follow the accepted rows in their original relative order.
pub struct CrossValidationResult<M> {
    /// Out-of-fold mean prediction of each accepted row, accepted rows by outputs.
    pub predictions: Array2<f64>,
    /// Measures of the accepted rows, same shape as `predictions`.
    pub true_measures: Array2<f64>,
    /// Fold of each accepted row. Fold `k` withholds the group label at position `k` of the sorted distinct labels.
    pub fold_index: Vec<usize>,
    /// Raw input row of each accepted row.
    pub accepted_rows: Vec<usize>,
    /// Metrics of the pooled out-of-fold predictions. The adjusted R-squared takes the predictor count of the
    /// all-rows model. Without that model, it needs the same count from every fold model and is otherwise
    /// unavailable.
    pub metrics: RegressionMetrics,
    /// The model fitted on all accepted rows, or `None` when `CrossValidationOptions::refit_all_rows` is false.
    pub model: Option<M>,
    /// Metrics of each fold in fold order; `None` when every held-out row of the fold has zero scoring weight.
    pub fold_metrics: Vec<Option<RegressionMetrics>>,
    /// Evidence of each fold in fold order, or `None` when `CrossValidationOptions::retain_folds` is false.
    pub folds: Option<Vec<CrossValidationFold<M>>>,
    /// Model fits: one per fold, plus the all-rows fit when it runs.
    pub model_fits: usize,
    /// Wall-clock time of the call, in seconds.
    pub elapsed_seconds: f64,
}

/// Estimate how a model predicts unseen data: fit a fresh model without each fold and predict that fold.
///
/// `factory` must return an independent unfitted model on each call. Paired rows with a nonfinite value are
/// removed once, before partitioning, so groups and weights stay aligned. Each fold model predicts its held-out
/// rows, and the predictions return to their accepted-row positions, so fold order never reorders the result.
/// A final fit on all accepted rows follows unless `options.refit_all_rows` is false. The fits run on the
/// calling thread in fold order; [`cross_validate_parallel`] runs them on several threads.
///
/// # Theory
///
/// A held-out prediction estimates how a model predicts data that it has not seen, because the model never saw
/// the row that it predicts. Fitting weights change the fitted models, and scoring weights change only the
/// metrics. Rows that are close to a held-out row, for example correlated neighbors, still leak information into
/// its prediction; an explicit [`ValidationPlan`] of [`select_model`] can leave them out of the training set.
/// No score proves model validity outside the observed data.
///
/// # Progress
///
/// Before each fold fit, the function writes the `Info` record `Training cross-validation fold K/N` through the
/// `log` facade (target `designopt_surrogate::validation`), and before the final fit
/// `Training the final model on all R rows`. The records change no result.
///
/// # Errors
///
/// - `InvalidInput` for more than one worker, invalid rows, an invalid fold count or partition, fewer than two
///   nonempty groups, or invalid weights.
/// - `Numerical` for a prediction of another shape.
/// - Model errors propagate, for example from a model that does not support the requested weights.
pub fn cross_validate<M, F>(
    mut factory: F,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &CrossValidationOptions,
) -> Result<CrossValidationResult<M>>
where
    M: TrainableModel,
    F: FnMut() -> M,
{
    require_one_worker(options.workers, "cross_validate", "cross_validate_parallel")?;
    run_cross_validation(samples, measures, options, |setup, fits| {
        fits.iter().map(|&fit| setup.fit(fit, factory())).collect()
    })
}

/// Run [`cross_validate`] with a factory that several threads can call, on `options.workers` threads.
///
/// Inputs, outputs, progress records, and errors are those of [`cross_validate`], without the worker-count error.
/// The models must be able to move to the calling thread (`Send`). Every fit uses fixed row sets and a fresh
/// model, so the fits are independent. The result keeps the fold order, and the first error in fold order is
/// returned, so results, counts, and errors do not depend on the worker count. After an error, fits that already
/// started finish, and their results are dropped. Each record appears when its fit starts, so with more than one
/// worker the record order can differ from the fold order.
pub fn cross_validate_parallel<M, F>(
    factory: F,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &CrossValidationOptions,
) -> Result<CrossValidationResult<M>>
where
    M: TrainableModel + Send,
    F: Fn() -> M + Sync,
{
    run_cross_validation(samples, measures, options, |setup, fits| {
        try_map_ordered(options.workers, fits, |_, &fit| setup.fit(fit, factory()))
    })
}

/// Return an input error when a serial validation entry receives more than one worker.
/// Inputs: the worker count, the name of the serial function, and the name of its parallel form.
fn require_one_worker(workers: WorkerCount, serial: &str, parallel: &str) -> Result<()> {
    if workers.is_serial() {
        return Ok(());
    }
    Err(DesignOptError::InvalidInput(format!(
        "{serial} calls its FnMut factories on the calling thread: use {parallel} with Fn + Sync factories for more than one worker"
    )))
}

/// One model fit of a cross-validation: a held-out fold, or the final fit on all accepted rows.
#[derive(Debug, Clone, Copy)]
enum ValidationFit {
    /// The index of a fold in the sorted group labels.
    Fold(usize),
    AllRows,
}

/// The outcome of one cross-validation fit.
enum FittedValidation<M> {
    /// The held-out evidence of a fold, and its model when the folds are retained.
    /// The evidence is boxed because its arrays make it much larger than a model handle.
    Fold {
        fold: usize,
        evidence: Box<HeldOutFold>,
        model: Option<M>,
    },
    /// The model fitted on all accepted rows.
    AllRows(M),
}

/// Held-out evidence of one fold fit. Row indices refer to accepted finite rows.
struct HeldOutFold {
    training: Vec<usize>,
    validation: Vec<usize>,
    prediction: Prediction,
    metrics: Option<RegressionMetrics>,
    /// Predictor count of the fold model, for the overall metrics when no all-rows model is fitted.
    predictors: Option<usize>,
}

/// Accepted rows, their group labels, and the fitting weights that every fit of one cross-validation shares.
struct CrossValidationSetup {
    data: TrainingData,
    /// Group label of every accepted row.
    groups: Vec<usize>,
    /// Sorted distinct group labels. Fold `k` withholds the rows of label `labels[k]`.
    labels: Vec<usize>,
    training_weights: Option<ValidationTrainingWeights>,
    /// Keep the fold models in the result. Otherwise each fold model is dropped right after its fold.
    retain_folds: bool,
}

impl CrossValidationSetup {
    /// Fit `model` for one validation fit and return its outcome.
    ///
    /// Inputs: the fit and a fresh unfitted model. Output: the outcome, or the first error of the fit, the
    /// prediction, its shape check, or the fold metrics. A fold fit withholds the rows of its group label and
    /// predicts them. Its metrics are unavailable when every validation row has zero diagnostic weight.
    /// The all-rows fit uses every accepted row and the complete fitting weights.
    ///
    /// Before the fit starts, the function writes one `Info` record through the `log` facade:
    /// `Training cross-validation fold K/N` (one-based fold, fold count) or
    /// `Training the final model on all R rows` (accepted rows). The record changes no result.
    fn fit<M: TrainableModel>(
        &self,
        fit: ValidationFit,
        mut model: M,
    ) -> Result<FittedValidation<M>> {
        match fit {
            ValidationFit::Fold(fold) => log::info!(
                "Training cross-validation fold {}/{}",
                fold + 1,
                self.labels.len()
            ),
            ValidationFit::AllRows => log::info!(
                "Training the final model on all {} rows",
                self.data.samples.nrows()
            ),
        }
        let data = &self.data;
        let ValidationFit::Fold(fold) = fit else {
            fit_validation_model(
                &mut model,
                data.samples.view(),
                data.measures.view(),
                self.training_weights.as_ref(),
            )?;
            return Ok(FittedValidation::AllRows(model));
        };
        let label = self.labels[fold];
        let groups = &self.groups;
        let training: Vec<usize> = (0..groups.len()).filter(|&i| groups[i] != label).collect();
        let validation: Vec<usize> = (0..groups.len()).filter(|&i| groups[i] == label).collect();
        let x_train = data.samples.select(Axis(0), &training);
        let y_train = data.measures.select(Axis(0), &training);
        let x_test = data.samples.select(Axis(0), &validation);
        let y_test = data.measures.select(Axis(0), &validation);
        let train_weight = subset_training_weights(self.training_weights.as_ref(), &training);
        let test_weight = data
            .sample_weights
            .as_ref()
            .map(|w| w.select(Axis(0), &validation));
        fit_validation_model(
            &mut model,
            x_train.view(),
            y_train.view(),
            train_weight.as_ref(),
        )?;
        let prediction = model.predict(x_test.view())?;
        validate_prediction_width(&prediction, validation.len(), data.measures.ncols())?;
        let metrics = if test_weight
            .as_ref()
            .is_some_and(|w| !w.iter().any(|&v| v > 0.0))
        {
            None
        } else {
            Some(regression_metrics(
                y_test.view(),
                prediction.mean.view(),
                test_weight.as_ref().map(|w| w.view()),
                model.n_predictors(),
            )?)
        };
        Ok(FittedValidation::Fold {
            fold,
            evidence: Box::new(HeldOutFold {
                training,
                validation,
                prediction,
                metrics,
                predictors: model.n_predictors(),
            }),
            model: self.retain_folds.then_some(model),
        })
    }
}

/// Prepare a cross-validation, run its fits with `run_fits`, and assemble the result in fold order.
///
/// Inputs: the paired arrays, the options, and `run_fits`, which receives the setup and the ordered fits (every
/// fold, then the optional all-rows fit) and returns one fitted model per fit in the same order, or the first
/// error in that order. Output: the cross-validation result of [`cross_validate`].
fn run_cross_validation<M, R>(
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &CrossValidationOptions,
    run_fits: R,
) -> Result<CrossValidationResult<M>>
where
    M: TrainableModel,
    R: FnOnce(&CrossValidationSetup, &[ValidationFit]) -> Result<Vec<FittedValidation<M>>>,
{
    let start = Instant::now();
    let data = TrainingData::from_arrays(
        samples,
        measures,
        options.diagnostic_weights.as_ref().map(|w| w.view()),
    )?;
    let groups = validation_groups(
        &data,
        samples.nrows(),
        options.partition.as_deref(),
        options.folds,
        options.shuffle.then_some(options.seed),
    )?;
    let mut labels = groups.clone();
    labels.sort_unstable();
    labels.dedup();
    let training_weights =
        prepare_training_weights(&data, samples.nrows(), options.training_weights.as_ref())?;
    let setup = CrossValidationSetup {
        data,
        groups,
        labels,
        training_weights,
        retain_folds: options.retain_folds,
    };
    // The final all-rows fit is optional. Its only use in the metrics is the adjusted R-squared predictor count.
    let mut fits: Vec<ValidationFit> = (0..setup.labels.len()).map(ValidationFit::Fold).collect();
    if options.refit_all_rows {
        fits.push(ValidationFit::AllRows);
    }
    let fitted = run_fits(&setup, &fits)?;
    let data = setup.data;
    let mut predictions = Array2::zeros(data.measures.dim());
    let mut fold_metrics = Vec::with_capacity(setup.labels.len());
    let mut records = options.retain_folds.then(Vec::new);
    let mut fold_index = vec![0; data.samples.nrows()];
    // Predictor count of every fold model, for the overall metrics when no all-rows model is fitted.
    let mut fold_predictors = Vec::with_capacity(setup.labels.len());
    let mut model = None;
    for outcome in fitted {
        let (fold, evidence, fold_model) = match outcome {
            FittedValidation::AllRows(fitted) => {
                model = Some(fitted);
                continue;
            }
            FittedValidation::Fold {
                fold,
                evidence,
                model,
            } => (fold, evidence, model),
        };
        for (i, &original) in evidence.validation.iter().enumerate() {
            predictions
                .row_mut(original)
                .assign(&evidence.prediction.mean.row(i));
            fold_index[original] = fold;
        }
        fold_metrics.push(evidence.metrics.clone());
        fold_predictors.push(evidence.predictors);
        if let (Some(records), Some(fold_model)) = (&mut records, fold_model) {
            records.push(CrossValidationFold {
                training_indices: evidence.training,
                validation_indices: evidence.validation,
                predictions: evidence.prediction,
                metrics: evidence.metrics,
                model: fold_model,
            });
        }
    }
    let n_predictors = match &model {
        Some(model) => model.n_predictors(),
        None => common_predictor_count(&fold_predictors),
    };
    let metrics = regression_metrics(
        data.measures.view(),
        predictions.view(),
        data.sample_weights.as_ref().map(|w| w.view()),
        n_predictors,
    )?;
    Ok(CrossValidationResult {
        predictions,
        true_measures: data.measures,
        fold_index,
        accepted_rows: data.accepted_rows,
        metrics,
        model,
        fold_metrics,
        folds: records,
        model_fits: fits.len(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Return the predictor count that every fold model reports, or None when a count is missing or the counts differ.
/// Input: one optional count per fold model. Without an all-rows model, this count is the only defensible
/// predictor count for the adjusted R-squared of the pooled out-of-fold predictions.
fn common_predictor_count(counts: &[Option<usize>]) -> Option<usize> {
    let first = counts.first().copied().flatten()?;
    counts
        .iter()
        .all(|&count| count == Some(first))
        .then_some(first)
}

/// A named fresh-model factory for [`select_model`].
pub struct ModelCandidate {
    /// Name of the candidate in [`ModelSelectionScore::name`].
    pub name: String,
    /// Returns an independent unfitted model on each call.
    pub factory: Box<dyn FnMut() -> Box<dyn SurrogateModel>>,
}

impl ModelCandidate {
    /// Name a factory that returns an independent unfitted model on each call.
    pub fn new(
        name: impl Into<String>,
        factory: impl FnMut() -> Box<dyn SurrogateModel> + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            factory: Box::new(factory),
        }
    }
}

/// A named fresh-model factory that several threads can call, for [`select_model_parallel`].
///
/// Each call must return an independent unfitted model. A validation fit creates, fits, and drops its model on one
/// worker thread, so the model itself need not move between threads.
pub struct ParallelModelCandidate {
    /// Name of the candidate in [`ModelSelectionScore::name`].
    pub name: String,
    /// Returns an independent unfitted model on each call.
    pub factory: Box<dyn Fn() -> Box<dyn SurrogateModel> + Sync>,
}

impl ParallelModelCandidate {
    /// Name a factory that several threads can call and that returns an independent unfitted model on each call.
    pub fn new(
        name: impl Into<String>,
        factory: impl Fn() -> Box<dyn SurrogateModel> + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            factory: Box::new(factory),
        }
    }
}

/// Settings of [`select_model`] and [`select_model_parallel`].
#[derive(Debug, Clone)]
pub struct ModelSelectionOptions {
    /// Folds, weights, and workers. Default: [`ModelSelectionValidation::default`].
    pub validation: ModelSelectionValidation,
    /// Nonnegative weight of each response output in the mean squared error (MSE), with positive finite total.
    /// Default: `None`, equal weights. A custom loss owns its output weighting, so setting both is an input error.
    pub output_weights: Option<Array1<f64>>,
    /// Explicit fold plan over the accepted finite rows; it excludes `validation.partition`.
    /// Default: `None`, the folds of `validation`, each trained on all other rows.
    pub plan: Option<ValidationPlan>,
}

impl Default for ModelSelectionOptions {
    fn default() -> Self {
        Self {
            validation: ModelSelectionValidation::default(),
            output_weights: None,
            plan: None,
        }
    }
}

/// Folds, weights, and workers of [`select_model`].
///
/// Each field has the meaning of the field of the same name in [`CrossValidationOptions`]. Selection keeps no fold
/// evidence and always fits the selected candidate on all rows, so it has no `retain_folds` or `refit_all_rows`.
#[derive(Debug, Clone)]
pub struct ModelSelectionValidation {
    /// Number of folds, from 2 to the accepted row count. Default: `5`. Ignored when `partition` is set.
    pub folds: usize,
    /// Group label of each raw row; each group is one fold. Default: `None`, which deals the rows to `folds` folds.
    pub partition: Option<Vec<usize>>,
    /// Shuffle the accepted rows before they are dealt to the folds. Default: `false`, row `i` goes to fold
    /// `i % folds`. Ignored when `partition` is set.
    pub shuffle: bool,
    /// Seed of the shuffle. Default: `0`.
    pub seed: u64,
    /// Fitting weights: an observation vector or a quadratic matrix. Default: `None`, fits without weights.
    pub training_weights: Option<ValidationTrainingWeights>,
    /// Nonnegative scoring weight of each raw row in the default loss. Default: `None`, equal weights.
    pub diagnostic_weights: Option<Array1<f64>>,
    /// Threads for the model fits. Default: one. [`select_model`] rejects more than one worker, and
    /// [`select_model_parallel`] fits on `workers` threads.
    pub workers: WorkerCount,
}

impl Default for ModelSelectionValidation {
    fn default() -> Self {
        Self {
            folds: 5,
            partition: None,
            shuffle: false,
            seed: 0,
            training_weights: None,
            diagnostic_weights: None,
            workers: WorkerCount::ONE,
        }
    }
}

/// Validation evidence of one model-selection candidate.
///
/// A candidate either has a finite `loss` or a `numerical_failure`, never both. A numerical failure of a fit, a
/// prediction, or the MSE excludes the candidate from selection; it does not become a score.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelSelectionScore {
    /// Name of the candidate.
    pub name: String,
    /// Out-of-fold loss, or `None` after a numerical failure.
    pub loss: Option<f64>,
    /// Message of the first numerical failure, or `None`.
    pub numerical_failure: Option<String>,
}

/// The selected model, fitted on all accepted rows, and the evidence of the selection.
pub struct ModelSelectionResult {
    /// The selected candidate, fitted on all accepted rows.
    pub model: Box<dyn SurrogateModel>,
    /// Index of the selected candidate in the candidate list.
    pub selected_index: usize,
    /// Evidence of each candidate, in candidate order.
    pub scores: Vec<ModelSelectionScore>,
    /// Model fits: the held-out fits that the selection used, plus the final fit.
    pub model_fits: usize,
    /// Wall-clock time of the call, in seconds.
    pub elapsed_seconds: f64,
}

/// Training and validation rows of one fold of a [`ValidationPlan`], in the caller's order.
///
/// Indices address the accepted finite rows after the paired filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationSplit {
    /// Unique, nonempty training rows. These need not include every nonvalidation row.
    pub training_indices: Vec<usize>,
    /// Unique, nonempty held-out rows, disjoint from this split's training rows.
    pub validation_indices: Vec<usize>,
}

/// A checked, immutable fold plan with exactly one held-out prediction per accepted observation.
///
/// Every split has nonempty, disjoint training and validation sets. A training set may omit other rows, for
/// example correlated neighbors of the validation rows, to limit information leakage; that also reduces the
/// fitting data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationPlan {
    observation_count: usize,
    folds: Vec<ValidationSplit>,
}

impl ValidationPlan {
    /// Check explicit row sets for `observation_count` accepted observations.
    ///
    /// # Errors
    ///
    /// `InvalidInput` unless there are at least two observations and from two to `observation_count` folds,
    /// every index is in range, training indices are unique within each fold, every set is nonempty, and the
    /// validation sets cover every observation exactly once and are disjoint from their training sets.
    pub fn new(observation_count: usize, folds: Vec<ValidationSplit>) -> Result<Self> {
        if observation_count < 2 || folds.len() < 2 || folds.len() > observation_count {
            return Err(DesignOptError::InvalidInput(
                "validation plan requires at least two observations and two to observation_count folds".into(),
            ));
        }
        let validation_count = folds.iter().try_fold(0usize, |count, fold| {
            count.checked_add(fold.validation_indices.len())
        });
        if validation_count != Some(observation_count)
            || folds
                .iter()
                .any(|fold| fold.training_indices.len() > observation_count)
        {
            return Err(DesignOptError::InvalidInput(
                "validation plan must provide exactly observation_count held-out indices and bounded training sets".into(),
            ));
        }
        // Require complete supplied coverage before allocating marks from the declared observation count.
        let mut training_marks = vec![0usize; observation_count];
        let mut covered = vec![false; observation_count];
        for (index, split) in folds.iter().enumerate() {
            if split.training_indices.is_empty() || split.validation_indices.is_empty() {
                return Err(DesignOptError::InvalidInput(
                    "validation plan training and validation sets must be nonempty".into(),
                ));
            }
            let mark = index + 1;
            for &row in &split.training_indices {
                if row >= observation_count || training_marks[row] == mark {
                    return Err(DesignOptError::InvalidInput(
                        "validation plan training indices must be unique and in range".into(),
                    ));
                }
                training_marks[row] = mark;
            }
            for &row in &split.validation_indices {
                if row >= observation_count || covered[row] || training_marks[row] == mark {
                    return Err(DesignOptError::InvalidInput(
                        "validation plan validation indices must be in range, covered once, and disjoint from training".into(),
                    ));
                }
                covered[row] = true;
            }
        }
        if covered.iter().any(|covered| !covered) {
            return Err(DesignOptError::InvalidInput(
                "validation plan must cover every accepted observation exactly once".into(),
            ));
        }
        Ok(Self {
            observation_count,
            folds,
        })
    }

    /// Return the accepted observation count that the plan was checked against.
    pub fn observation_count(&self) -> usize {
        self.observation_count
    }

    /// Borrow the checked folds.
    pub fn folds(&self) -> &[ValidationSplit] {
        &self.folds
    }
}

/// Custom loss of [`select_model`]: `loss(truth, predicted)` returns one finite scalar to minimize.
///
/// Both matrices are finite, in original units, accepted rows by outputs, and aligned by row. Capture weights or
/// other settings in the closure; the selection applies no weights to this loss.
pub type ModelSelectionLoss<'a> = dyn for<'truth, 'prediction> FnMut(
        ArrayView2<'truth, f64>,
        ArrayView2<'prediction, f64>,
    ) -> Result<f64>
    + 'a;

/// Select the candidate with the lowest out-of-fold loss, then fit it on all accepted rows.
///
/// Every candidate uses the same folds, fitting weights, and scoring weights; ties keep the first candidate.
/// The folds are `options.plan`, or those of `options.validation`. Fitting weights address raw rows: every fold
/// receives the vector entries or matrix block of its training rows, and the final fit receives all accepted rows.
/// Without `loss`, the loss is the MSE in original units, weighted by `options.validation.diagnostic_weights` over
/// rows and `options.output_weights` over outputs. A custom `loss` owns its weighting, and it is first called on
/// `(truth, truth)` before any fit. The work is at most `candidates * folds + 1` fits. The fits run on the
/// calling thread in candidate and fold order; [`select_model_parallel`] runs them on several threads.
///
/// # Theory
///
/// Candidates scored on the same held-out rows are ranked by predictive quality, not by their fit to the training
/// data ([`cross_validate`] explains held-out prediction). The loss decides the winner: for truth `[0, 0, 0, 0]`,
/// predictions `[0, 0, 0, 4]` have MSE 4 and mean absolute error 1, while `[1.5, 1.5, 1.5, 1.5]` have MSE 2.25 and
/// mean absolute error 1.5.
///
/// # Errors
///
/// - `InvalidInput`, before any fit, for no candidate, a custom loss together with `output_weights` or `diagnostic_weights`, a plan together with `validation.partition`, a plan
///   for another row count, invalid rows, folds, or weights, or more than one worker. Also when the loss callback
///   returns a nonfinite value.
/// - `Numerical` when every candidate fails numerically ([`ModelSelectionScore`] describes a failure).
/// - Other model errors and loss-callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_surrogate::{
///     LinearSurrogate, ModelCandidate, ModelSelectionOptions, ModelSelectionValidation,
///     PolynomialSurrogate, Result, select_model,
/// };
/// use ndarray::{ArrayView2, array};
///
/// let samples = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
/// let measures = samples.mapv(|x| x * x);
/// let mut candidates = vec![
///     ModelCandidate::new("linear", || Box::new(LinearSurrogate::default())),
///     ModelCandidate::new("quadratic", || Box::new(PolynomialSurrogate::default())),
/// ];
/// let options = ModelSelectionOptions {
///     validation: ModelSelectionValidation { folds: 2, ..Default::default() },
///     ..Default::default()
/// };
/// // A custom loss owns its weighting. It is first checked on (truth, truth) before any fit.
/// let mut mean_absolute_error = |truth: ArrayView2<'_, f64>, predicted: ArrayView2<'_, f64>| -> Result<f64> {
///     Ok(truth.iter().zip(predicted.iter())
///         .map(|(actual, estimated)| (actual - estimated).abs()).sum::<f64>() / truth.len() as f64)
/// };
/// let selected = select_model(
///     &mut candidates, samples.view(), measures.view(), &options,
///     Some(&mut mean_absolute_error),
/// )?;
/// assert_eq!(selected.selected_index, 1);
/// # Ok::<(), designopt_surrogate::DesignOptError>(())
/// ```
pub fn select_model(
    candidates: &mut [ModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
    mut loss: Option<&mut ModelSelectionLoss<'_>>,
) -> Result<ModelSelectionResult> {
    let start = Instant::now();
    require_one_worker(
        options.validation.workers,
        "select_model",
        "select_model_parallel",
    )?;
    let setup = SelectionSetup::new(candidates.len(), samples, measures, options, &mut loss)?;
    let (names, mut factories): (Vec<&str>, Vec<_>) = candidates
        .iter_mut()
        .map(|candidate| (candidate.name.as_str(), &mut candidate.factory))
        .unzip();
    // Fit each fold of a candidate when the selection reaches it, in candidate and fold order.
    let plan = setup.plan.as_ref();
    let ranking = setup.rank(&names, options, loss, |candidate, fold| {
        let mut model = (factories[candidate])();
        setup.held_out(&plan.folds()[fold], &mut model)
    })?;
    let model = setup.final_fit((factories[ranking.selected_index])())?;
    Ok(ranking.finish(model, start))
}

/// Run [`select_model`] with factories that several threads can call, on `options.validation.workers` threads.
///
/// Inputs, outputs, and errors are those of [`select_model`], without the worker-count error. Every candidate and
/// fold uses fixed row sets and a fresh model, so all `candidates * folds` held-out fits are independent and run
/// first. The selection then applies them in candidate and fold order on the calling thread, as the serial
/// selection does: it stops a candidate at its first numerical failure, returns the first other error, and calls
/// the custom `loss` once per complete candidate.
/// The scores, the selection, `model_fits`, and the errors therefore do not depend on the worker count.
///
/// Tradeoff: a fit after the stop of a candidate or after an error also runs. Its result is dropped and not counted
/// in `model_fits`. The loss callback runs after all held-out fits, not between candidates.
pub fn select_model_parallel(
    candidates: &[ParallelModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
    mut loss: Option<&mut ModelSelectionLoss<'_>>,
) -> Result<ModelSelectionResult> {
    let start = Instant::now();
    let setup = SelectionSetup::new(candidates.len(), samples, measures, options, &mut loss)?;
    let names: Vec<&str> = candidates
        .iter()
        .map(|candidate| candidate.name.as_str())
        .collect();
    let plan = setup.plan.as_ref();
    let folds = plan.folds().len();
    let pairs: Vec<(usize, usize)> = (0..candidates.len())
        .flat_map(|candidate| (0..folds).map(move |fold| (candidate, fold)))
        .collect();
    // Each (candidate, fold) fit uses its own fresh model and fixed rows, so the fits are independent.
    let mut held_out: Vec<Option<Result<Prediction>>> = map_ordered(
        options.validation.workers,
        &pairs,
        |_, &(candidate, fold)| {
            let mut model = (candidates[candidate].factory)();
            Some(setup.held_out(&plan.folds()[fold], &mut model))
        },
    );
    let ranking = setup.rank(&names, options, loss, |candidate, fold| {
        held_out[candidate * folds + fold]
            .take()
            .expect("the selection reads each held-out fit once")
    })?;
    let model = setup.final_fit((candidates[ranking.selected_index].factory)())?;
    Ok(ranking.finish(model, start))
}

/// Accepted rows, the fold plan, and the fitting weights that every candidate of one selection shares.
struct SelectionSetup<'a> {
    data: TrainingData,
    /// The explicit plan of the options, or the default plan of their validation groups.
    plan: Cow<'a, ValidationPlan>,
    training_weights: Option<ValidationTrainingWeights>,
}

/// Candidate scores, the selected candidate, and the fit count of a selection before its final fit.
struct SelectionRanking {
    scores: Vec<ModelSelectionScore>,
    selected_index: usize,
    model_fits: usize,
}

impl SelectionRanking {
    /// Add the final fit to the count and return the selection result with its elapsed time since `start`.
    fn finish(self, model: Box<dyn SurrogateModel>, start: Instant) -> ModelSelectionResult {
        ModelSelectionResult {
            model,
            selected_index: self.selected_index,
            scores: self.scores,
            model_fits: self.model_fits + 1,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        }
    }
}

impl<'a> SelectionSetup<'a> {
    /// Check the selection inputs, filter the rows, build the plan and the fitting weights, and preflight `loss`.
    ///
    /// Inputs: the candidate count, the paired arrays, the options, and the optional custom loss. Output: the setup,
    /// or the first input error in the documented order of [`select_model`]. No model is fitted.
    fn new(
        candidates: usize,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        options: &'a ModelSelectionOptions,
        loss: &mut Option<&mut ModelSelectionLoss<'_>>,
    ) -> Result<Self> {
        if candidates == 0 {
            return Err(DesignOptError::InvalidInput(
                "model selection requires at least one candidate".into(),
            ));
        }
        if loss.is_some()
            && (options.output_weights.is_some() || options.validation.diagnostic_weights.is_some())
        {
            return Err(DesignOptError::InvalidInput(
                "a custom selection loss owns its weighting: unset output_weights and diagnostic_weights"
                    .into(),
            ));
        }
        let data = TrainingData::from_arrays(
            samples,
            measures,
            options
                .validation
                .diagnostic_weights
                .as_ref()
                .map(|w| w.view()),
        )?;
        if let Some(plan) = &options.plan {
            if options.validation.partition.is_some() {
                return Err(DesignOptError::InvalidInput(
                    "explicit validation plan and validation.partition are mutually exclusive"
                        .into(),
                ));
            }
            if plan.observation_count() != data.samples.nrows() {
                return Err(DesignOptError::InvalidInput(
                    "validation plan observation count must match accepted finite rows".into(),
                ));
            }
        }
        if let Some(w) = &options.output_weights {
            validate_weights(w.view(), data.measures.ncols())?;
        }
        let plan = match &options.plan {
            Some(plan) => Cow::Borrowed(plan),
            None => {
                let validation = &options.validation;
                let groups = validation_groups(
                    &data,
                    samples.nrows(),
                    validation.partition.as_deref(),
                    validation.folds,
                    validation.shuffle.then_some(validation.seed),
                )?;
                let mut labels = groups.clone();
                labels.sort_unstable();
                labels.dedup();
                Cow::Owned(ValidationPlan::new(
                    data.samples.nrows(),
                    labels
                        .iter()
                        .map(|label| ValidationSplit {
                            training_indices: (0..groups.len())
                                .filter(|&row| groups[row] != *label)
                                .collect(),
                            validation_indices: (0..groups.len())
                                .filter(|&row| groups[row] == *label)
                                .collect(),
                        })
                        .collect(),
                )?)
            }
        };
        let training_weights = prepare_training_weights(
            &data,
            samples.nrows(),
            options.validation.training_weights.as_ref(),
        )?;
        if let Some(scorer) = loss.as_mut() {
            finite_selection_loss(scorer(data.measures.view(), data.measures.view())?)?;
        }
        Ok(Self {
            data,
            plan,
            training_weights,
        })
    }

    /// Fit `model` on the training rows of one split and predict its validation rows.
    ///
    /// Inputs: one split of the plan and a fresh unfitted model. Output: the held-out prediction, or the first error
    /// of the fit, the prediction, or its shape check. The function reads only the setup, so fits can run at once.
    fn held_out<M: TrainableModel + ?Sized>(
        &self,
        split: &ValidationSplit,
        model: &mut M,
    ) -> Result<Prediction> {
        let data = &self.data;
        let train = &split.training_indices;
        let test = &split.validation_indices;
        let x = data.samples.select(Axis(0), train);
        let y = data.measures.select(Axis(0), train);
        let weights = subset_training_weights(self.training_weights.as_ref(), train);
        fit_validation_model(model, x.view(), y.view(), weights.as_ref())?;
        let prediction = model.predict(data.samples.select(Axis(0), test).view())?;
        validate_prediction_width(&prediction, test.len(), data.measures.ncols())?;
        Ok(prediction)
    }

    /// Score every candidate in candidate order and select the first lowest loss.
    ///
    /// Inputs: the candidate names, the options, the optional custom loss, and `held_out`, which returns the held-out
    /// prediction of a (candidate, fold) pair. Output: the scores, the selected index, and the validation fit count,
    /// or the first error in candidate and fold order. A numerical failure stops the folds of its candidate and
    /// becomes failure evidence. Other errors and every loss-callback error propagate. All candidates failing
    /// numerically is a numerical error.
    fn rank(
        &self,
        names: &[&str],
        options: &ModelSelectionOptions,
        mut loss: Option<&mut ModelSelectionLoss<'_>>,
        mut held_out: impl FnMut(usize, usize) -> Result<Prediction>,
    ) -> Result<SelectionRanking> {
        let data = &self.data;
        let mut scores = Vec::with_capacity(names.len());
        let mut best: Option<(usize, f64)> = None;
        let mut model_fits = 0;
        for (index, name) in names.iter().enumerate() {
            let mut predicted = Array2::from_elem(data.measures.dim(), f64::NAN);
            let mut failure = None;
            for (fold, split) in self.plan.folds().iter().enumerate() {
                model_fits += 1;
                match held_out(index, fold) {
                    Ok(p) => {
                        for (i, &row) in split.validation_indices.iter().enumerate() {
                            predicted.row_mut(row).assign(&p.mean.row(i));
                        }
                    }
                    Err(error @ DesignOptError::Numerical(_)) => {
                        failure = Some(error.to_string());
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }
            let loss = if failure.is_none() {
                if let Some(scorer) = loss.as_mut() {
                    // Callback failures describe the scoring collaborator, so never exclude them as a bad model.
                    Some(finite_selection_loss(scorer(
                        data.measures.view(),
                        predicted.view(),
                    )?)?)
                } else {
                    match weighted_mse(
                        data.measures.view(),
                        predicted.view(),
                        data.sample_weights.as_ref().map(|w| w.view()),
                        options.output_weights.as_ref().map(|w| w.view()),
                    ) {
                        Ok(loss) => Some(loss),
                        Err(error @ DesignOptError::Numerical(_)) => {
                            failure = Some(error.to_string());
                            None
                        }
                        Err(error) => return Err(error),
                    }
                }
            } else {
                None
            };
            if let Some(loss) = loss
                && best.is_none_or(|(_, previous)| loss < previous)
            {
                best = Some((index, loss));
            }
            scores.push(ModelSelectionScore {
                name: (*name).to_owned(),
                loss,
                numerical_failure: failure,
            });
        }
        let (selected_index, _) = best.ok_or_else(|| {
            DesignOptError::Numerical(format!(
                "all model-selection candidates failed: {:?}",
                scores
            ))
        })?;
        Ok(SelectionRanking {
            scores,
            selected_index,
            model_fits,
        })
    }

    /// Fit the fresh `model` of the selected candidate on every accepted row with the complete fitting weights.
    /// Output: the fitted model, or its fit error.
    fn final_fit(&self, mut model: Box<dyn SurrogateModel>) -> Result<Box<dyn SurrogateModel>> {
        fit_validation_model(
            &mut model,
            self.data.samples.view(),
            self.data.measures.view(),
            self.training_weights.as_ref(),
        )?;
        Ok(model)
    }
}

/// Reject a nonfinite callback result before treating it as candidate-selection evidence.
fn finite_selection_loss(value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "model-selection loss callback must return one finite scalar".into(),
        ));
    }
    Ok(value)
}

/// Filter fitting weights independently of diagnostics, preserving quadratic entries on both axes.
/// Structural matrix checks run here. The fitted model owns positive-semidefinite numerical validation.
fn prepare_training_weights(
    data: &TrainingData,
    raw_rows: usize,
    training_weights: Option<&ValidationTrainingWeights>,
) -> Result<Option<ValidationTrainingWeights>> {
    match training_weights {
        None => Ok(None),
        Some(ValidationTrainingWeights::Observation(source)) => {
            validate_weights(source.view(), raw_rows)?;
            let accepted = source.select(Axis(0), &data.accepted_rows);
            validate_weights(accepted.view(), data.accepted_rows.len())?;
            Ok(Some(ValidationTrainingWeights::Observation(accepted)))
        }
        Some(ValidationTrainingWeights::QuadraticMatrix(source)) => {
            if source.dim() != (raw_rows, raw_rows) || !source.iter().all(|value| value.is_finite())
            {
                return Err(DesignOptError::InvalidInput(
                    "validation quadratic weights require a finite square raw-row matrix".into(),
                ));
            }
            let accepted = source
                .select(Axis(0), &data.accepted_rows)
                .select(Axis(1), &data.accepted_rows);
            let magnitude = accepted
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            if magnitude == 0.0 {
                return Err(DesignOptError::InvalidInput(
                    "validation quadratic weights must remain nonzero after filtering".into(),
                ));
            }
            for row in 0..accepted.nrows() {
                for column in 0..row {
                    let a = accepted[[row, column]] / magnitude;
                    let b = accepted[[column, row]] / magnitude;
                    if (a - b).abs() > 1e-14 + 1e-12 * a.abs().max(b.abs()) {
                        return Err(DesignOptError::InvalidInput(
                            "validation quadratic weights must be symmetric after filtering".into(),
                        ));
                    }
                }
            }
            Ok(Some(ValidationTrainingWeights::QuadraticMatrix(accepted)))
        }
    }
}

/// Select a fitting vector or a principal quadratic block in the exact supplied training-row order.
fn subset_training_weights(
    weights: Option<&ValidationTrainingWeights>,
    rows: &[usize],
) -> Option<ValidationTrainingWeights> {
    weights.map(|weights| match weights {
        ValidationTrainingWeights::Observation(weights) => {
            ValidationTrainingWeights::Observation(weights.select(Axis(0), rows))
        }
        ValidationTrainingWeights::QuadraticMatrix(weights) => {
            ValidationTrainingWeights::QuadraticMatrix(
                weights.select(Axis(0), rows).select(Axis(1), rows),
            )
        }
    })
}

/// Dispatch native vector or matrix fitting explicitly. Unsupported capabilities return their model error.
fn fit_validation_model<M: TrainableModel + ?Sized>(
    model: &mut M,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    weights: Option<&ValidationTrainingWeights>,
) -> Result<()> {
    match weights {
        None => model.fit_weighted(samples, measures, None),
        Some(ValidationTrainingWeights::Observation(weights)) => {
            model.fit_weighted(samples, measures, Some(weights.view()))
        }
        Some(ValidationTrainingWeights::QuadraticMatrix(weights)) => {
            model.fit_generalized(samples, measures, weights.view())
        }
    }
}

/// Return the weighted mean squared error `sum_ij (a_i / sum a)(b_j / sum b)(truth_ij - prediction_ij)^2`.
///
/// `a` holds the row weights and `b` the output weights; `None` gives equal weights.
///
/// # Errors
///
/// - `InvalidInput` for arrays of different or empty shape, a nonfinite entry, or weights that are not finite,
///   nonnegative, and of positive total.
/// - `Numerical` when the sum overflows.
pub fn weighted_mse(
    truth: ArrayView2<'_, f64>,
    prediction: ArrayView2<'_, f64>,
    sample_weights: Option<ArrayView1<'_, f64>>,
    output_weights: Option<ArrayView1<'_, f64>>,
) -> Result<f64> {
    if truth.dim() != prediction.dim()
        || truth.nrows() == 0
        || truth.ncols() == 0
        || !truth.iter().chain(prediction.iter()).all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "weighted MSE requires equal finite nonempty arrays".into(),
        ));
    }
    if let Some(w) = sample_weights {
        validate_weights(w, truth.nrows())?;
    }
    if let Some(w) = output_weights {
        validate_weights(w, truth.ncols())?;
    }
    let sample_total = sample_weights.map_or(truth.nrows() as f64, |w| w.sum());
    let output_total = output_weights.map_or(truth.ncols() as f64, |w| w.sum());
    let mut loss = 0.0;
    for i in 0..truth.nrows() {
        let wi = sample_weights.map_or(1.0, |w| w[i]) / sample_total;
        if wi == 0.0 {
            continue;
        }
        for j in 0..truth.ncols() {
            let wj = output_weights.map_or(1.0, |w| w[j]) / output_total;
            if wj == 0.0 {
                continue;
            }
            loss += wi * wj * (truth[[i, j]] - prediction[[i, j]]).powi(2);
        }
    }
    if !loss.is_finite() {
        return Err(DesignOptError::Numerical(
            "weighted MSE exceeds finite numerical range".into(),
        ));
    }
    Ok(loss)
}

/// Build complete nonoverlapping groups after filtering: the raw-row `partition`, or `folds` dealt folds, after a
/// shuffle with the seed `shuffle_seed` when it is set.
fn validation_groups(
    data: &TrainingData,
    raw_rows: usize,
    partition: Option<&[usize]>,
    folds: usize,
    shuffle_seed: Option<u64>,
) -> Result<Vec<usize>> {
    let groups = if let Some(partition) = partition {
        if partition.len() != raw_rows {
            return Err(DesignOptError::InvalidInput(
                "validation partition must have one label per raw training row".into(),
            ));
        }
        data.accepted_rows
            .iter()
            .map(|&i| partition[i])
            .collect::<Vec<_>>()
    } else {
        if folds < 2 || folds > data.samples.nrows() {
            return Err(DesignOptError::InvalidInput(
                "validation folds must be between two and the accepted observation count".into(),
            ));
        }
        let mut rows: Vec<usize> = (0..data.samples.nrows()).collect();
        if let Some(seed) = shuffle_seed {
            rows.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
        }
        let mut groups = vec![0; rows.len()];
        for (position, &row) in rows.iter().enumerate() {
            groups[row] = position % folds;
        }
        groups
    };
    let mut labels = groups.clone();
    labels.sort_unstable();
    labels.dedup();
    if labels.len() < 2 {
        return Err(DesignOptError::InvalidInput(
            "validation requires at least two nonempty groups".into(),
        ));
    }
    Ok(groups)
}

/// Reject malformed predictions before reconstructing held-out row order.
/// Inputs: a prediction, the requested row count, and the output count. The shape must match exactly.
/// The prediction then passes the checks of `Prediction::new`, in place and without copying its arrays.
pub(crate) fn validate_prediction_width(
    prediction: &Prediction,
    rows: usize,
    outputs: usize,
) -> Result<()> {
    if prediction.mean.dim() != (rows, outputs) {
        return Err(DesignOptError::Numerical(
            "model prediction shape differs from the requested row/output shape".into(),
        ));
    }
    prediction.validate()
}
