//! Held-out prediction and model selection with observation-aligned scoring.

#![doc = include_str!("../VALIDATION.md")]

use crate::protocol::validate_weights;
use crate::{
    Prediction, RegressionMetrics, SurrogateModel, TrainableModel, TrainingData, regression_metrics,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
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
    let start = Instant::now();
    let data = TrainingData::from_arrays(
        samples,
        measures,
        options.diagnostic_weights.as_ref().map(|w| w.view()),
    )?;
    let groups = validation_groups(&data, samples.nrows(), options)?;
    let mut predictions = Array2::zeros(data.measures.dim());
    let mut fold_metrics = Vec::new();
    let mut records = options.retain_folds.then(Vec::new);
    let mut labels = groups.clone();
    labels.sort_unstable();
    labels.dedup();
    let training_weights = prepare_training_weights(&data, samples.nrows(), options)?;
    let mut fold_index = vec![0; data.samples.nrows()];
    let mut model_fits = 0;
    // Predictor count of every fold model, for the overall metrics when no all-rows model is fitted.
    let mut fold_predictors = Vec::with_capacity(labels.len());
    for (fold, label) in labels.iter().enumerate() {
        let training: Vec<usize> = (0..groups.len()).filter(|&i| groups[i] != *label).collect();
        let validation: Vec<usize> = (0..groups.len()).filter(|&i| groups[i] == *label).collect();
        let x_train = data.samples.select(Axis(0), &training);
        let y_train = data.measures.select(Axis(0), &training);
        let x_test = data.samples.select(Axis(0), &validation);
        let y_test = data.measures.select(Axis(0), &validation);
        let train_weight = subset_training_weights(training_weights.as_ref(), &training);
        let test_weight = data
            .sample_weights
            .as_ref()
            .map(|w| w.select(Axis(0), &validation));
        let mut model = factory();
        model_fits += 1;
        fit_validation_model(
            &mut model,
            x_train.view(),
            y_train.view(),
            train_weight.as_ref(),
        )?;
        let prediction = model.predict(x_test.view())?;
        validate_prediction_width(&prediction, validation.len(), data.measures.ncols())?;
        for (i, &original) in validation.iter().enumerate() {
            predictions
                .row_mut(original)
                .assign(&prediction.mean.row(i));
            fold_index[original] = fold;
        }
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
        fold_metrics.push(metrics.clone());
        fold_predictors.push(model.n_predictors());
        if let Some(records) = &mut records {
            records.push(CrossValidationFold {
                training_indices: training,
                validation_indices: validation,
                predictions: prediction,
                metrics,
                model,
            });
        }
    }
    // The final all-rows fit is optional. Its only use in the metrics is the adjusted R-squared predictor count.
    let model = if options.refit_all_rows {
        let mut model = factory();
        model_fits += 1;
        fit_validation_model(
            &mut model,
            data.samples.view(),
            data.measures.view(),
            training_weights.as_ref(),
        )?;
        Some(model)
    } else {
        None
    };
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
        model_fits,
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
/// Numerical failures exclude candidates with evidence. Configuration errors and callback errors propagate.
/// Callback errors and nonfinite scalar losses are input/callback failures, not failed-model scores.
/// `options.validation.refit_all_rows` must stay true, because the result always holds the all-rows model.
pub fn select_model(
    candidates: &mut [ModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
    mut loss: Option<&mut ModelSelectionLoss<'_>>,
) -> Result<ModelSelectionResult> {
    let start = Instant::now();
    if candidates.is_empty() {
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
    let plan = options.plan.as_ref();
    if let Some(plan) = plan {
        if options.validation.partition.is_some() {
            return Err(DesignOptError::InvalidInput(
                "explicit validation plan and validation.partition are mutually exclusive".into(),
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
    let default_plan = if plan.is_none() {
        let groups = validation_groups(&data, samples.nrows(), &options.validation)?;
        let mut labels = groups.clone();
        labels.sort_unstable();
        labels.dedup();
        Some(ValidationPlan::new(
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
    } else {
        None
    };
    let plan = plan
        .or(default_plan.as_ref())
        .expect("one validated plan exists");
    let training_weights = prepare_training_weights(&data, samples.nrows(), &options.validation)?;
    if let Some(scorer) = loss.as_mut() {
        finite_selection_loss(scorer(data.measures.view(), data.measures.view())?)?;
    }
    let mut scores = Vec::new();
    let mut best: Option<(usize, f64)> = None;
    let mut model_fits = 0;
    for (index, candidate) in candidates.iter_mut().enumerate() {
        let mut predicted = Array2::from_elem(data.measures.dim(), f64::NAN);
        let mut failure = None;
        for split in plan.folds() {
            let train = &split.training_indices;
            let test = &split.validation_indices;
            let x = data.samples.select(Axis(0), train);
            let y = data.measures.select(Axis(0), train);
            let weights = subset_training_weights(training_weights.as_ref(), train);
            let mut model = (candidate.factory)();
            model_fits += 1;
            let attempt = fit_validation_model(&mut model, x.view(), y.view(), weights.as_ref())
                .and_then(|()| model.predict(data.samples.select(Axis(0), test).view()))
                .and_then(|prediction| {
                    validate_prediction_width(&prediction, test.len(), data.measures.ncols())?;
                    Ok(prediction)
                });
            match attempt {
                Ok(p) => {
                    for (i, &row) in test.iter().enumerate() {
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
            name: candidate.name.clone(),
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
    let mut model = (candidates[selected_index].factory)();
    model_fits += 1;
    fit_validation_model(
        &mut model,
        data.samples.view(),
        data.measures.view(),
        training_weights.as_ref(),
    )?;
    Ok(ModelSelectionResult {
        model,
        selected_index,
        scores,
        model_fits,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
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
