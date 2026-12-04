//! Held-out prediction and model selection with observation-aligned scoring.
//!
//! Behavior: [`cross_validate`] and [`select_model`] first remove paired rows with nonfinite values, once, and
//! keep the original relative order of the accepted rows. Each fold fits a fresh model without its validation
//! rows and predicts them; the predictions are placed back at their accepted-row positions before scoring, so
//! fold order never reorders the scoring arrays. Selection scores every candidate on the same folds, keeps the
//! first lowest finite loss, and fits that candidate on all accepted rows. The work is at most
//! `candidates * folds + 1` fits; there is no fit cap. A numerical fit or prediction failure excludes its
//! candidate with evidence; configuration and loss-callback errors propagate.
//!
//! Theory: a held-out prediction estimates how a model predicts data it has not seen, so comparing
//! candidates on the same held-out rows ranks their predictive quality, not their fit to training data.
//! Fitting weights (`training_weights`) and scoring weights (`diagnostic_weights`) are independent: one
//! changes the fitted models, the other only the comparison. A quadratic matrix weight is `W` in `r^T W r`
//! and is never inverted; for observation covariance `Sigma`, the usual choice is `Sigma^-1`, which the caller
//! must supply. An explicit [`ValidationPlan`] may omit rows from a training set, for example correlated
//! neighbors of the validation rows, to limit information leakage; that also reduces fitting data.
//! The loss decides the winner: for truth `[0, 0, 0, 0]`, predictions `[0, 0, 0, 4]` have MSE 4 and mean
//! absolute error 1, while `[1.5, 1.5, 1.5, 1.5]` have MSE 2.25 and mean absolute error 1.5. No score proves
//! model validity outside the observed data.
//!
//! ```
//! use designopt_surrogate::{
//!     CrossValidationOptions, LinearSurrogate, ModelCandidate, ModelSelectionOptions,
//!     PolynomialSurrogate, Result, select_model,
//! };
//! use ndarray::{ArrayView2, array};
//!
//! let samples = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
//! let measures = samples.mapv(|x| x * x);
//! let mut candidates = vec![
//!     ModelCandidate::new("linear", || Box::new(LinearSurrogate::default())),
//!     ModelCandidate::new("quadratic", || Box::new(PolynomialSurrogate::default())),
//! ];
//! let options = ModelSelectionOptions {
//!     validation: CrossValidationOptions { folds: 2, ..Default::default() },
//!     ..Default::default()
//! };
//! // A custom loss owns its weighting. It is first checked on (truth, truth) before any fit.
//! let mut mean_absolute_error = |truth: ArrayView2<'_, f64>, predicted: ArrayView2<'_, f64>| -> Result<f64> {
//!     Ok(truth.iter().zip(predicted.iter())
//!         .map(|(actual, estimated)| (actual - estimated).abs()).sum::<f64>() / truth.len() as f64)
//! };
//! let selected = select_model(
//!     &mut candidates, samples.view(), measures.view(), &options,
//!     Some(&mut mean_absolute_error),
//! )?;
//! assert_eq!(selected.selected_index, 1);
//! # Ok::<(), designopt_surrogate::DesignOptError>(())
//! ```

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

/// Cross-validation controls. One held-out prediction is produced for every accepted finite row.
///
/// Fitting weights and diagnostic weights are independent. Both address raw rows, before the
/// finite-row filter. Leave `training_weights` unset to fit without weights. Leave
/// `diagnostic_weights` unset to score every row equally.
#[derive(Debug, Clone)]
pub struct CrossValidationOptions {
    pub folds: usize,
    /// Optional group label per raw row. Each complete group is withheld together.
    pub partition: Option<Vec<usize>>,
    pub shuffle: bool,
    pub seed: u64,
    /// Optional fitting vector or quadratic matrix, aligned with raw input observations.
    pub training_weights: Option<ValidationTrainingWeights>,
    /// Optional diagnostic vector for fold and overall metrics, aligned with raw input observations.
    /// Model selection scores with these weights too, unless a custom loss owns the weighting.
    pub diagnostic_weights: Option<Array1<f64>>,
    pub retain_folds: bool,
    /// Fit one final model on all accepted rows after the folds. Default: true.
    /// With false, `cross_validate` skips that fit: `model` is None and `model_fits` counts only the folds.
    /// The predictions and the metrics do not use the final model, so they keep their values, with one exception:
    /// the predictor count of the overall adjusted R-squared then comes from the fold models. It is available
    /// only when every fold model reports the same count; otherwise the adjusted R-squared is unavailable.
    /// Model selection always fits the selected candidate on all rows, so it rejects false with an input error.
    pub refit_all_rows: bool,
    /// Threads for the model fits. Default: one, every fit on the calling thread in the serial order.
    ///
    /// `cross_validate` and `select_model` call `FnMut` factories, which only the calling thread can call. They
    /// reject more than one worker with an input error. `cross_validate_parallel` and `select_model_parallel` take
    /// `Fn + Sync` factories and fit on `workers` threads. Their results, counts, and first errors do not depend
    /// on the worker count. Each running fit holds its own model and fold arrays.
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
#[derive(Debug, Clone)]
pub enum ValidationTrainingWeights {
    /// Nonnegative observation multipliers with positive finite mass after filtering.
    Observation(Array1<f64>),
    /// Symmetric positive-semidefinite, nonzero quadratic residual weights `W` in `r^T W r`.
    /// Despite Python's covariance wording, this matrix is not inverted.
    /// The caller already owns the `n` by `n` matrix. Filtering and fold blocks copy at most a few
    /// more matrices of that size, so Rust sets no entry cap.
    QuadraticMatrix(Array2<f64>),
}

/// Evidence for one held-out fold. Row indices refer to accepted finite rows.
pub struct CrossValidationFold<M> {
    pub training_indices: Vec<usize>,
    pub validation_indices: Vec<usize>,
    pub predictions: Prediction,
    pub metrics: Option<RegressionMetrics>,
    pub model: M,
}

/// Out-of-fold predictions in accepted input order and the final all-data model.
pub struct CrossValidationResult<M> {
    pub predictions: Array2<f64>,
    pub true_measures: Array2<f64>,
    pub fold_index: Vec<usize>,
    pub accepted_rows: Vec<usize>,
    pub metrics: RegressionMetrics,
    /// The model fitted on all accepted rows, or None when `CrossValidationOptions::refit_all_rows` is false.
    pub model: Option<M>,
    /// Per-fold metrics can be unavailable when every validation observation has zero scoring weight.
    pub fold_metrics: Vec<Option<RegressionMetrics>>,
    pub folds: Option<Vec<CrossValidationFold<M>>>,
    pub model_fits: usize,
    pub elapsed_seconds: f64,
}

/// Fit fresh models without their validation folds and reconstruct predictions in original accepted-row order.
/// `factory` must create an independent unfitted model for each call. A final fit uses all accepted rows,
/// unless `options.refit_all_rows` is false; then the result has no model and one fit less.
/// Fitting weights are opt-in through `options.training_weights`. Models without that capability return
/// their own error. A quadratic matrix dispatches through `TrainableModel::fit_generalized`.
/// Scoring always uses `options.diagnostic_weights`. A fold with no positive diagnostic weight has no metrics.
/// Input filtering happens once before partitioning, so paired data, groups, and weights remain aligned.
/// Fit errors propagate. No unsupported matrix is converted into a vector or ignored.
/// The fits run on the calling thread in fold order, so `options.workers` must be one; more workers return an
/// input error. [`cross_validate_parallel`] runs the same validation with a `Fn + Sync` factory on several threads.
///
/// Progress records: before each fold fit the function writes the `Info` record `Training cross-validation fold K/N`
/// through the `log` facade (target `designopt_surrogate::validation`), and before the final fit
/// `Training the final model on all R rows`. The records follow the fold order and change no result.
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
/// Inputs and outputs are those of [`cross_validate`]. The factory must create an independent unfitted model for
/// each call, and the models must be able to move to the calling thread (`Send`). Every fold fit and the final fit
/// use fixed row sets and fresh models, so the fits are independent. The result keeps the fold order, and the first
/// error in fold order is returned, so results, counts, and errors do not depend on the worker count.
/// After an error, fits that already started finish, and their results are dropped.
///
/// Progress records: the function writes the records of [`cross_validate`]. Each record appears when its fit
/// starts, so with more than one worker the record order can differ from the fold order.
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
    let groups = validation_groups(&data, samples.nrows(), options)?;
    let mut labels = groups.clone();
    labels.sort_unstable();
    labels.dedup();
    let training_weights = prepare_training_weights(&data, samples.nrows(), options)?;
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

/// A named fresh-model factory for heterogeneous native model selection.
pub struct ModelCandidate {
    pub name: String,
    pub factory: Box<dyn FnMut() -> Box<dyn SurrogateModel>>,
}

impl ModelCandidate {
    /// Name a factory that returns independent native surrogate instances.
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
    pub name: String,
    pub factory: Box<dyn Fn() -> Box<dyn SurrogateModel> + Sync>,
}

impl ParallelModelCandidate {
    /// Name a factory that several threads can call and that returns independent native surrogate instances.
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

/// Settings for selection by held-out mean squared error (MSE).
#[derive(Debug, Clone)]
pub struct ModelSelectionOptions {
    pub validation: CrossValidationOptions,
    /// Nonnegative weight per response output with positive finite total.
    /// A custom loss owns its own output weighting, so setting both returns an input error.
    pub output_weights: Option<Array1<f64>>,
    /// Explicit fold plan over accepted finite rows. It excludes `validation.partition`.
    /// Without a plan, grouped or default complement folds follow `validation`.
    pub plan: Option<ValidationPlan>,
}

impl Default for ModelSelectionOptions {
    fn default() -> Self {
        Self {
            validation: CrossValidationOptions {
                shuffle: false,
                retain_folds: false,
                ..CrossValidationOptions::default()
            },
            output_weights: None,
            plan: None,
        }
    }
}

/// Candidate validation evidence. Numerical failures remain visible and do not become successful scores.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelSelectionScore {
    pub name: String,
    pub loss: Option<f64>,
    pub numerical_failure: Option<String>,
}

/// The selected all-data model and the finite-sample evidence used to select it.
pub struct ModelSelectionResult {
    pub model: Box<dyn SurrogateModel>,
    pub selected_index: usize,
    pub scores: Vec<ModelSelectionScore>,
    pub model_fits: usize,
    pub elapsed_seconds: f64,
}

/// Training and validation indices for one fit, in the caller's chosen order.
/// Indices address accepted finite rows after paired training-data filtering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationSplit {
    /// Unique, nonempty training rows. These need not include every nonvalidation row.
    pub training_indices: Vec<usize>,
    /// Unique, nonempty held-out rows, disjoint from this split's training rows.
    pub validation_indices: Vec<usize>,
}

/// A validated, immutable plan with exactly one held-out prediction per accepted observation.
/// Every split has nonempty disjoint training/validation sets. Training may omit other rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationPlan {
    observation_count: usize,
    folds: Vec<ValidationSplit>,
}

impl ValidationPlan {
    /// Validate explicit row sets for at least two accepted observations and at least two folds.
    /// Every index must be in range. Training indices must be unique within each fold.
    /// Validation indices must cover all observations exactly once across the complete plan.
    /// Return an input error before fitting for overlap, duplication, empty sets, or missing coverage.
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

    /// Return the accepted finite observation count against which this plan was validated.
    pub fn observation_count(&self) -> usize {
        self.observation_count
    }

    /// Borrow the validated folds without permitting mutation of their row sets.
    pub fn folds(&self) -> &[ValidationSplit] {
        &self.folds
    }
}

/// Mutable original-unit loss callback receiving complete aligned truth and held-out prediction arrays.
/// Both matrices are finite and sample-major. Return one finite scalar, minimized during selection.
/// Capture weights or other settings in the closure. The selector does not apply MSE weights to this loss.
pub type ModelSelectionLoss<'a> = dyn for<'truth, 'prediction> FnMut(
        ArrayView2<'truth, f64>,
        ArrayView2<'prediction, f64>,
    ) -> Result<f64>
    + 'a;

/// Select the lowest out-of-fold loss, then fit that model to all accepted observations.
/// Without `loss`, the loss is the observation- and output-weighted original-unit mean squared error.
/// Observation weights come from `options.validation.diagnostic_weights`.
/// A custom `loss` owns its weighting, so it cannot accompany `output_weights` or `diagnostic_weights`.
/// It is first checked on `(truth, truth)` before any model fit.
/// All candidates use identical folds, fitting weights, and scoring weights. Ties retain the first candidate.
/// `options.plan` addresses accepted finite rows in original relative order, after paired input filtering.
/// One complete plan is reused for every candidate. Training sets are never replaced by complements.
/// Weights address raw input rows. Every fold receives its exact training vector or quadratic matrix block.
/// The final fit receives every accepted row and the complete accepted training-weight block.
/// Numerical failures exclude candidates with evidence; when every candidate fails, selection returns a numerical
/// error. Configuration errors and callback errors propagate.
/// Callback errors and nonfinite scalar losses are input/callback failures, not failed-model scores.
/// `options.validation.refit_all_rows` must stay true, because the result always holds the all-rows model.
/// The fits run on the calling thread in candidate and fold order, so `options.validation.workers` must be one;
/// more workers return an input error. [`select_model_parallel`] runs the same selection on several threads.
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
/// Inputs and outputs are those of [`select_model`]. Every candidate and fold uses fixed row sets and a fresh model,
/// so all `candidates * folds` held-out fits are independent and run first. The selection then applies them in
/// candidate and fold order on the calling thread, as the serial selection does: it stops a candidate at its first
/// numerical failure, returns the first other error, and calls the custom `loss` once per complete candidate.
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
        if !options.validation.refit_all_rows {
            return Err(DesignOptError::InvalidInput(
                "model selection fits the selected candidate on all rows: keep validation.refit_all_rows true"
                    .into(),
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
                let groups = validation_groups(&data, samples.nrows(), &options.validation)?;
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
        let training_weights =
            prepare_training_weights(&data, samples.nrows(), &options.validation)?;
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
    options: &CrossValidationOptions,
) -> Result<Option<ValidationTrainingWeights>> {
    match &options.training_weights {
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

/// Compute original-unit weighted MSE over samples and outputs. Reject nonfinite residual arithmetic.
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

/// Build complete nonoverlapping groups after filtering. Default balanced folds use a deterministic seed.
fn validation_groups(
    data: &TrainingData,
    raw_rows: usize,
    options: &CrossValidationOptions,
) -> Result<Vec<usize>> {
    let groups = if let Some(partition) = &options.partition {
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
        if options.folds < 2 || options.folds > data.samples.nrows() {
            return Err(DesignOptError::InvalidInput(
                "validation folds must be between two and the accepted observation count".into(),
            ));
        }
        let mut rows: Vec<usize> = (0..data.samples.nrows()).collect();
        if options.shuffle {
            rows.shuffle(&mut ChaCha8Rng::seed_from_u64(options.seed));
        }
        let mut groups = vec![0; rows.len()];
        for (position, &row) in rows.iter().enumerate() {
            groups[row] = position % options.folds;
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
