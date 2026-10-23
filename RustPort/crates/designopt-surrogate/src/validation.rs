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
#[derive(Debug, Clone)]
pub struct CrossValidationOptions {
    pub folds: usize,
    /// Optional group label per raw row. Each complete group is withheld together.
    pub partition: Option<Vec<usize>>,
    pub shuffle: bool,
    pub seed: u64,
    /// Observation weights used for diagnostics. Set `fit_with_sample_weights` to also weight fitting.
    pub sample_weights: Option<Array1<f64>>,
    pub fit_with_sample_weights: bool,
    pub retain_folds: bool,
}

impl Default for CrossValidationOptions {
    fn default() -> Self {
        Self {
            folds: 5,
            partition: None,
            shuffle: true,
            seed: 0,
            sample_weights: None,
            fit_with_sample_weights: false,
            retain_folds: true,
        }
    }
}

/// Independent fitting weights, aligned with raw observation rows before finite-row filtering.
#[derive(Debug, Clone)]
pub enum ValidationTrainingWeights {
    /// Nonnegative observation multipliers with positive finite mass after filtering.
    Observation(Array1<f64>),
    /// Symmetric positive-semidefinite, nonzero quadratic residual weights `W` in `r^T W r`.
    /// Despite Python's covariance wording, this matrix is not inverted.
    QuadraticMatrix(Array2<f64>),
}

/// Independent fitting/reporting weights and bounds for additive validation workflows.
/// The new entry points reject simultaneous legacy weight options instead of guessing precedence.
#[derive(Debug, Clone)]
pub struct ValidationWeightOptions {
    /// Optional fitting vector or quadratic matrix, aligned with raw input observations.
    pub training_weights: Option<ValidationTrainingWeights>,
    /// Optional independent diagnostic/scoring vector, aligned with raw input observations.
    pub diagnostic_weights: Option<Array1<f64>>,
    /// Maximum supplied quadratic matrix entries.
    /// Checked before quadratic matrix filtering, principal-block allocations, and model/loss calls.
    /// Accepted X/Y copies, predictions, and a default validation plan may already exist.
    pub maximum_matrix_entries: usize,
    /// Preflight bound on fold fits and the final all-data fit.
    /// Selection also enforces `ModelSelectionOptions.maximum_model_fits`.
    pub maximum_model_fits: usize,
}

impl Default for ValidationWeightOptions {
    /// Use independent unweighted fitting/reporting, at most one million matrix entries and 256 fits.
    fn default() -> Self {
        Self {
            training_weights: None,
            diagnostic_weights: None,
            maximum_matrix_entries: 1_000_000,
            maximum_model_fits: 256,
        }
    }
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
    pub model: M,
    /// Per-fold metrics can be unavailable when every validation observation has zero scoring weight.
    pub fold_metrics: Vec<Option<RegressionMetrics>>,
    pub folds: Option<Vec<CrossValidationFold<M>>>,
    pub model_fits: usize,
    pub elapsed_seconds: f64,
}

/// Fit fresh models without their validation folds and reconstruct predictions in original accepted-row order.
/// `factory` must create an independent unfitted model for each call. A final fit uses all accepted rows.
/// Weight fitting is opt-in and rejects models without that capability. Scoring always uses supplied weights.
/// Input filtering happens once before partitioning, so paired data, groups, and weights remain aligned.
pub fn cross_validate<M, F>(
    factory: F,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &CrossValidationOptions,
) -> Result<CrossValidationResult<M>>
where
    M: TrainableModel,
    F: FnMut() -> M,
{
    cross_validate_impl(factory, samples, measures, options, None)
}

/// Fit held-out models with independent training and diagnostic weights, then fit all accepted rows.
/// Weights address raw rows. Filtering and folds select quadratic matrices on both observation axes.
/// Diagnostic weights must have positive mass in every held-out fold, checked before any factory call.
/// `options.sample_weights` and `fit_with_sample_weights` must be unset in this additive route.
/// Matrix fitting dispatches through `TrainableModel::fit_generalized`; unsupported models return an explicit error.
/// Fit errors propagate. No unsupported matrix is converted into a vector or ignored.
pub fn cross_validate_with_weights<M, F>(
    factory: F,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &CrossValidationOptions,
    weights: &ValidationWeightOptions,
) -> Result<CrossValidationResult<M>>
where
    M: TrainableModel,
    F: FnMut() -> M,
{
    cross_validate_impl(factory, samples, measures, options, Some(weights))
}

/// Execute ordinary or independently weighted validation without changing either route's default contract.
fn cross_validate_impl<M, F>(
    mut factory: F,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &CrossValidationOptions,
    weight_options: Option<&ValidationWeightOptions>,
) -> Result<CrossValidationResult<M>>
where
    M: TrainableModel,
    F: FnMut() -> M,
{
    let start = Instant::now();
    if let Some(weights) = weight_options {
        validate_weight_options(options, weights)?;
    }
    let diagnostics = weight_options.map_or(options.sample_weights.as_ref(), |weights| {
        weights.diagnostic_weights.as_ref()
    });
    let data = TrainingData::from_arrays(samples, measures, diagnostics.map(|w| w.view()))?;
    let groups = validation_groups(&data, samples.nrows(), options)?;
    let mut predictions = Array2::zeros(data.measures.dim());
    let mut fold_metrics = Vec::new();
    let mut records = options.retain_folds.then(Vec::new);
    let mut labels = groups.clone();
    labels.sort_unstable();
    labels.dedup();
    if let Some(weights) = weight_options {
        check_fit_budget(1, labels.len(), weights.maximum_model_fits)?;
        for label in &labels {
            validate_diagnostic_fold(
                &data,
                (0..groups.len()).filter(|&row| groups[row] == *label),
            )?;
        }
    }
    let training_weights =
        prepare_training_weights(&data, samples.nrows(), options, weight_options)?;
    let mut fold_index = vec![0; data.samples.nrows()];
    let mut model_fits = 0;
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
    let mut model = factory();
    model_fits += 1;
    fit_validation_model(
        &mut model,
        data.samples.view(),
        data.measures.view(),
        training_weights.as_ref(),
    )?;
    let metrics = regression_metrics(
        data.measures.view(),
        predictions.view(),
        data.sample_weights.as_ref().map(|w| w.view()),
        model.n_predictors(),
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
    pub output_weights: Option<Array1<f64>>,
    /// Preflight upper bound for all candidate validation fits and the selected final fit.
    pub maximum_model_fits: usize,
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
            maximum_model_fits: 256,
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

/// Select the lowest weighted original-unit out-of-fold MSE, then fit that model to all accepted observations.
/// All candidates use identical partitions and scoring weights. Ties retain the first candidate.
/// Numerical failures exclude candidates with evidence. Configuration errors and callback errors propagate immediately.
pub fn select_model(
    candidates: &mut [ModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
) -> Result<ModelSelectionResult> {
    select_model_with_policy(candidates, samples, measures, options, None, None)
}

/// Select models using an optional explicit fold plan and an optional finite scalar loss callback.
/// `plan` addresses accepted finite rows in original relative order, after paired input filtering.
/// It must match the accepted observation count and cannot accompany `validation.partition`.
/// Without a plan, grouped/default complement folds retain existing seed and shuffle behavior.
/// One complete plan is reused for every candidate. Training sets are never replaced by complements.
/// Reconstruct all held-out predictions in accepted input order before calling the loss.
/// Without `loss`, use the existing observation/output-weighted original-unit mean squared error.
/// A custom loss owns its weighting and is first checked on `(truth, truth)` before any model fit.
/// `options.output_weights` is ignored when a custom loss is supplied.
/// Callback errors and nonfinite scalar losses are input/callback failures, not failed-model scores.
/// Fit budgets include every candidate fold and one final all-data fit. Counts include attempted failed fits.
pub fn select_model_with_policy(
    candidates: &mut [ModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
    plan: Option<&ValidationPlan>,
    loss: Option<&mut ModelSelectionLoss<'_>>,
) -> Result<ModelSelectionResult> {
    select_model_impl(candidates, samples, measures, options, plan, loss, None)
}

/// Select models with independent training/scoring weights, an optional explicit plan, and optional scalar loss.
/// The weight policy addresses raw input rows. Explicit plans still address accepted finite rows.
/// Every fold receives its exact training vector or two-axis quadratic matrix block.
/// The final fit receives every accepted row and the complete accepted training-weight block.
/// Custom loss retains its existing preflight/error contract and owns its scoring formula.
/// Native numerical fitting failures retain candidate evidence; custom-loss errors always propagate.
/// New and existing fit-budget bounds both apply. Legacy weight fields must be unset.
pub fn select_model_with_weights(
    candidates: &mut [ModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
    plan: Option<&ValidationPlan>,
    loss: Option<&mut ModelSelectionLoss<'_>>,
    weights: &ValidationWeightOptions,
) -> Result<ModelSelectionResult> {
    select_model_impl(
        candidates,
        samples,
        measures,
        options,
        plan,
        loss,
        Some(weights),
    )
}

/// Execute ordinary or independently weighted selection while keeping one held-out plan and scoring boundary.
fn select_model_impl(
    candidates: &mut [ModelCandidate],
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    options: &ModelSelectionOptions,
    plan: Option<&ValidationPlan>,
    mut loss: Option<&mut ModelSelectionLoss<'_>>,
    weight_options: Option<&ValidationWeightOptions>,
) -> Result<ModelSelectionResult> {
    let start = Instant::now();
    if candidates.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "model selection requires at least one candidate".into(),
        ));
    }
    if let Some(weights) = weight_options {
        validate_weight_options(&options.validation, weights)?;
    }
    let diagnostics = weight_options
        .map_or(options.validation.sample_weights.as_ref(), |weights| {
            weights.diagnostic_weights.as_ref()
        });
    let data = TrainingData::from_arrays(samples, measures, diagnostics.map(|w| w.view()))?;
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
    // Check the fit budget before materializing potentially large complement training sets.
    let default_groups = if plan.is_none() {
        let groups = validation_groups(&data, samples.nrows(), &options.validation)?;
        let mut labels = groups.clone();
        labels.sort_unstable();
        labels.dedup();
        Some((groups, labels))
    } else {
        None
    };
    let fold_count = plan.map_or_else(
        || {
            default_groups
                .as_ref()
                .expect("default groups exist without a plan")
                .1
                .len()
        },
        |plan| plan.folds().len(),
    );
    if loss.is_none()
        && let Some(w) = &options.output_weights
    {
        validate_weights(w.view(), data.measures.ncols())?;
    }
    let maximum_fits = weight_options.map_or(options.maximum_model_fits, |weights| {
        weights.maximum_model_fits.min(options.maximum_model_fits)
    });
    check_fit_budget(candidates.len(), fold_count, maximum_fits)?;
    let default_plan = if let Some((groups, labels)) = default_groups {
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
    if weight_options.is_some() {
        for split in plan.folds() {
            validate_diagnostic_fold(&data, split.validation_indices.iter().copied())?;
        }
    }
    let training_weights =
        prepare_training_weights(&data, samples.nrows(), &options.validation, weight_options)?;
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

/// Reject ambiguous legacy options and malformed bounds before creating any model.
fn validate_weight_options(
    options: &CrossValidationOptions,
    weights: &ValidationWeightOptions,
) -> Result<()> {
    if options.sample_weights.is_some() || options.fit_with_sample_weights {
        return Err(DesignOptError::InvalidInput(
            "independent validation weights cannot accompany sample_weights or fit_with_sample_weights".into(),
        ));
    }
    if weights.maximum_matrix_entries == 0 || weights.maximum_model_fits == 0 {
        return Err(DesignOptError::InvalidInput(
            "validation matrix-entry and model-fit bounds must be positive".into(),
        ));
    }
    Ok(())
}

/// Bound all planned candidate-fold fits and the selected final fit with checked arithmetic.
fn check_fit_budget(candidates: usize, folds: usize, maximum_model_fits: usize) -> Result<()> {
    let planned = candidates
        .checked_mul(folds)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| DesignOptError::InvalidInput("validation fit count overflows".into()))?;
    if planned > maximum_model_fits {
        return Err(DesignOptError::InvalidInput(format!(
            "validation requires at most {planned} fits, exceeding maximum_model_fits={maximum_model_fits}",
        )));
    }
    Ok(())
}

/// Require positive diagnostic mass in a new route's held-out set before any model factory runs.
fn validate_diagnostic_fold(
    data: &TrainingData,
    mut rows: impl Iterator<Item = usize>,
) -> Result<()> {
    if let Some(weights) = &data.sample_weights
        && !rows.any(|row| weights[row] > 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "independent diagnostic weights require positive mass in every validation fold".into(),
        ));
    }
    Ok(())
}

/// Filter fitting weights independently of diagnostics, preserving quadratic entries on both axes.
/// Structural matrix checks run here. The fitted model owns positive-semidefinite numerical validation.
fn prepare_training_weights(
    data: &TrainingData,
    raw_rows: usize,
    options: &CrossValidationOptions,
    weights: Option<&ValidationWeightOptions>,
) -> Result<Option<ValidationTrainingWeights>> {
    let Some(weights) = weights else {
        return Ok(if options.fit_with_sample_weights {
            data.sample_weights
                .as_ref()
                .map(|weights| ValidationTrainingWeights::Observation(weights.clone()))
        } else {
            None
        });
    };
    match &weights.training_weights {
        None => Ok(None),
        Some(ValidationTrainingWeights::Observation(source)) => {
            validate_weights(source.view(), raw_rows)?;
            let accepted = source.select(Axis(0), &data.accepted_rows);
            validate_weights(accepted.view(), data.accepted_rows.len())?;
            Ok(Some(ValidationTrainingWeights::Observation(accepted)))
        }
        Some(ValidationTrainingWeights::QuadraticMatrix(source)) => {
            if source.dim() != (raw_rows, raw_rows)
                || raw_rows
                    .checked_mul(raw_rows)
                    .is_none_or(|count| count > weights.maximum_matrix_entries)
                || !source.iter().all(|value| value.is_finite())
            {
                return Err(DesignOptError::InvalidInput(
                    "validation quadratic weights require a finite square raw-row matrix within maximum_matrix_entries".into(),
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
    Prediction::new(
        prediction.mean.clone(),
        prediction.standard_deviation.clone(),
        prediction.uncertainty_kind,
    )?;
    Ok(())
}
