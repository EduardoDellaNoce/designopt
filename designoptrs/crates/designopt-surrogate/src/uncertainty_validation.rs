//! Finite-sample evidence for surrogate requirement-classification errors.
//!
//! The observed-error threshold bounds checked errors only. No finite validation sample certifies unchecked designs.

use crate::validation::validate_prediction_width;
use crate::{PredictionModel, SurrogateModel};
use designopt_core::{
    DeficitConversionPolicy, DeficitScoringPolicy, DesignBox, DesignOptError, Result,
    measure_normalization_factors, measure_to_deficit, sample_box, score_deficits_with_policy,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::Rng;

/// Whether a finite validation sample contained a classification disagreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum UncertaintyValidationStatus {
    ObservedErrors,
    NoErrorsObserved,
}

/// Checked classification errors and their absolute predicted-score envelope.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UncertaintyThresholdResult {
    /// Largest absolute predicted score among observed errors. `None` means that no error was observed.
    pub threshold: Option<f64>,
    pub predicted_measures: Array2<f64>,
    pub evaluated_score: Array1<f64>,
    pub predicted_score: Array1<f64>,
    pub evaluated_label: Array1<bool>,
    pub predicted_label: Array1<bool>,
    pub is_misclassified: Array1<bool>,
    pub status: UncertaintyValidationStatus,
    pub tested_rows: usize,
    pub error_count: usize,
    pub tested_absolute_score_range: (f64, f64),
    pub frozen_conversion_policy: DeficitConversionPolicy,
    pub scoring_policy: DeficitScoringPolicy,
}

/// Compare model-predicted requirement labels with non-NaN observed response rows.
/// Freeze conversion normalization from this batch's observed responses before scoring both arrays.
/// The frozen policy sets `reject_positive_infinity`, so a positive-infinite observed measure rejects its row,
/// including when all bounds are disabled. The returned policy reproduces every reported score.
/// Return `threshold=None` when checked labels agree. This is absent error evidence, not zero guaranteed error.
pub fn validate_uncertainty_threshold<M: PredictionModel + ?Sized>(
    model: &M,
    samples: ArrayView2<'_, f64>,
    observed: ArrayView2<'_, f64>,
    conversion: &DeficitConversionPolicy,
    scoring: &DeficitScoringPolicy,
) -> Result<UncertaintyThresholdResult> {
    if samples.nrows() == 0
        || observed.nrows() != samples.nrows()
        || observed.ncols() == 0
        || observed.iter().any(|v| v.is_nan())
    {
        return Err(DesignOptError::InvalidInput(
            "uncertainty validation requires nonempty aligned non-NaN response rows".into(),
        ));
    }
    let predicted = model.predict(samples)?;
    validate_prediction_width(&predicted, samples.nrows(), observed.ncols())?;
    let frozen = freeze_conversion(observed, conversion)?;
    threshold_from_responses(predicted.mean, observed, &frozen, scoring)
}

/// Scientific budgets for score-stratified physical validation.
///
/// The defaults match the Python package.
/// With 500 checked ranks, the error envelope rests on five times the evidence of 100 ranks.
/// A smaller `evaluation_budget` gives a weaker `NoErrorsObserved` statement.
#[derive(Debug, Clone)]
pub struct UncertaintyScoreSearchOptions {
    /// Candidate pool size. Default 100000.
    pub candidate_count: usize,
    /// Maximum physical evaluations over the sorted pool. Default 500.
    pub evaluation_budget: usize,
    /// Maximum physical rows per evaluator call. Default 64.
    pub evaluation_batch_size: usize,
    pub retain_history: bool,
}

impl Default for UncertaintyScoreSearchOptions {
    fn default() -> Self {
        Self {
            candidate_count: 100_000,
            evaluation_budget: 500,
            evaluation_batch_size: 64,
            retain_history: true,
        }
    }
}

/// Evidence from one physical validation batch.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UncertaintyValidationIteration {
    pub checked_indices: Vec<usize>,
    pub evaluated_samples: Array2<f64>,
    pub evaluated_measures: Array2<f64>,
    pub predicted_score: Array1<f64>,
    pub evaluated_score: Array1<f64>,
    pub predicted_label: Array1<bool>,
    pub evaluated_label: Array1<bool>,
}

/// Bounded physical observations spread across predicted-score ranks.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UncertaintyScoreSearchResult {
    /// Explicit finite sampling region used for this calibration, including extrapolation regions.
    pub sampling_box: DesignBox,
    pub threshold: Option<f64>,
    pub status: UncertaintyValidationStatus,
    pub candidate_designs: Array2<f64>,
    pub predicted_measures: Array2<f64>,
    pub predicted_score: Array1<f64>,
    pub predicted_label: Array1<bool>,
    /// Unchecked candidate scores remain NaN.
    pub evaluated_score: Array1<f64>,
    /// Unchecked candidate labels remain `None`, independently of their predicted labels.
    pub evaluated_label: Vec<Option<bool>>,
    pub tested_rows: usize,
    pub error_count: usize,
    pub tested_absolute_score_range: (f64, f64),
    pub history: Option<Vec<UncertaintyValidationIteration>>,
    pub frozen_conversion_policy: DeficitConversionPolicy,
}

/// Sample a candidate pool and evaluate rows spread across ordered absolute predicted-score ranks.
/// `evaluate` returns one non-NaN response row per requested design. Work never exceeds the physical-row budget.
/// Freeze normalization from the model's finite retained observations, so evaluation batches share one score scale.
/// Check rounded endpoint ranks, with half-away-from-zero ties. One physical check selects the first rank.
/// The resulting error envelope describes checked candidates only; it does not assume monotonic error with score.
pub fn find_uncertainty_score<M, E, R>(
    model: &M,
    mut evaluate: E,
    bounds: &DesignBox,
    conversion: &DeficitConversionPolicy,
    scoring: &DeficitScoringPolicy,
    options: &UncertaintyScoreSearchOptions,
    rng: &mut R,
) -> Result<UncertaintyScoreSearchResult>
where
    M: SurrogateModel + ?Sized,
    E: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: Rng,
{
    if options.candidate_count == 0
        || options.evaluation_budget == 0
        || options.evaluation_batch_size == 0
    {
        return Err(DesignOptError::InvalidInput("uncertainty validation candidate count, evaluation budget, and batch size must be positive".into()));
    }
    let training = model
        .training_data()
        .ok_or_else(crate::protocol::unfitted)?;
    if bounds.dimension() != training.samples.ncols() {
        return Err(DesignOptError::InvalidInput(
            "validation region dimension must match the training designs".into(),
        ));
    }
    let frozen = freeze_conversion(training.measures.view(), conversion)?;
    let candidates = sample_box(bounds, options.candidate_count, rng)?;
    let prediction = model.predict(candidates.view())?;
    validate_prediction_width(&prediction, candidates.nrows(), training.measures.ncols())?;
    let (labels, scores) = response_scores(prediction.mean.view(), &frozen, scoring)?;
    if !scores.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "predicted validation scores must be finite".into(),
        ));
    }
    let mut order: Vec<usize> = (0..candidates.nrows()).collect();
    order.sort_by(|&a, &b| scores[a].abs().total_cmp(&scores[b].abs()));
    let designs = candidates.select(Axis(0), &order);
    let predicted_measures = prediction.mean.select(Axis(0), &order);
    let predicted_score = scores.select(Axis(0), &order);
    let predicted_label = labels.select(Axis(0), &order);
    let count = options.evaluation_budget.min(candidates.nrows());
    let checked: Vec<usize> = (0..count)
        .map(|k| {
            if count == 1 {
                0
            } else {
                // Round positive one-based linspace ranks half away from zero, then subtract one.
                // Integer arithmetic avoids floating-point tie changes for large candidate pools.
                let numerator = k as u128 * (candidates.nrows() - 1) as u128;
                let denominator = (count - 1) as u128;
                ((2 * numerator + denominator) / (2 * denominator)) as usize
            }
        })
        .collect();
    let mut evaluated_score = Array1::from_elem(candidates.nrows(), f64::NAN);
    let mut evaluated_label = vec![None; candidates.nrows()];
    let mut threshold: Option<f64> = None;
    let mut error_count = 0;
    let mut history = options.retain_history.then(Vec::new);
    for indices in checked.chunks(options.evaluation_batch_size) {
        let selected = designs.select(Axis(0), indices);
        let observed = evaluate(selected.view())?;
        if observed.dim() != (indices.len(), predicted_measures.ncols())
            || observed.iter().any(|v| v.is_nan())
        {
            return Err(DesignOptError::Evaluation(
                "validation evaluator must return aligned non-NaN response rows".into(),
            ));
        }
        let (observed_label, observed_score) = response_scores(observed.view(), &frozen, scoring)?;
        for (local, &row) in indices.iter().enumerate() {
            evaluated_label[row] = Some(observed_label[local]);
            evaluated_score[row] = observed_score[local];
            if observed_label[local] != predicted_label[row] {
                error_count += 1;
                threshold = Some(threshold.unwrap_or(0.0).max(predicted_score[row].abs()));
            }
        }
        if let Some(history) = &mut history {
            history.push(UncertaintyValidationIteration {
                checked_indices: indices.to_vec(),
                evaluated_samples: selected,
                evaluated_measures: observed,
                predicted_score: predicted_score.select(Axis(0), indices),
                evaluated_score: observed_score,
                predicted_label: predicted_label.select(Axis(0), indices),
                evaluated_label: observed_label,
            });
        }
    }
    let minimum = checked
        .iter()
        .map(|&i| predicted_score[i].abs())
        .fold(f64::INFINITY, f64::min);
    let maximum = checked
        .iter()
        .map(|&i| predicted_score[i].abs())
        .fold(0.0_f64, f64::max);
    Ok(UncertaintyScoreSearchResult {
        sampling_box: bounds.clone(),
        threshold,
        status: if error_count > 0 {
            UncertaintyValidationStatus::ObservedErrors
        } else {
            UncertaintyValidationStatus::NoErrorsObserved
        },
        candidate_designs: designs,
        predicted_measures,
        predicted_score,
        predicted_label,
        evaluated_score,
        evaluated_label,
        tested_rows: count,
        error_count,
        tested_absolute_score_range: (minimum, maximum),
        history,
        frozen_conversion_policy: frozen,
    })
}

/// Resolve positive normalization scales once, then disable observed-batch scale changes.
/// Also reject positive infinity inside the conversion, so the returned policy reproduces every score.
fn freeze_conversion(
    reference: ArrayView2<'_, f64>,
    conversion: &DeficitConversionPolicy,
) -> Result<DeficitConversionPolicy> {
    let factors = measure_normalization_factors(reference, conversion)?;
    let mut frozen = conversion.clone();
    frozen.normalization_factor = Some(factors);
    frozen.normalize_with_measure = false;
    frozen.reject_positive_infinity = true;
    Ok(frozen)
}

/// Convert response rows with the frozen policy, then score the deficits.
/// The policy rejects positive-infinite measures, so no row needs a separate overwrite.
fn response_scores(
    response: ArrayView2<'_, f64>,
    conversion: &DeficitConversionPolicy,
    scoring: &DeficitScoringPolicy,
) -> Result<(Array1<bool>, Array1<f64>)> {
    let (deficits, _) = measure_to_deficit(response, conversion)?;
    score_deficits_with_policy(deficits.view(), None, scoring)
}

/// Assemble finite-sample classification error evidence on a fixed response-score scale.
fn threshold_from_responses(
    predicted: Array2<f64>,
    observed: ArrayView2<'_, f64>,
    conversion: &DeficitConversionPolicy,
    scoring: &DeficitScoringPolicy,
) -> Result<UncertaintyThresholdResult> {
    let (predicted_label, predicted_score) =
        response_scores(predicted.view(), conversion, scoring)?;
    let (evaluated_label, evaluated_score) = response_scores(observed, conversion, scoring)?;
    if !predicted_score.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "predicted validation scores must be finite".into(),
        ));
    }
    let errors = Array1::from_shape_fn(predicted.nrows(), |i| {
        evaluated_label[i] != predicted_label[i]
    });
    let error_count = errors.iter().filter(|&&v| v).count();
    let threshold = (0..errors.len())
        .filter(|&i| errors[i])
        .map(|i| predicted_score[i].abs())
        .reduce(f64::max);
    let minimum = predicted_score
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min);
    let maximum = predicted_score
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    Ok(UncertaintyThresholdResult {
        threshold,
        predicted_measures: predicted,
        evaluated_score,
        predicted_score,
        evaluated_label,
        predicted_label,
        is_misclassified: errors,
        status: if error_count > 0 {
            UncertaintyValidationStatus::ObservedErrors
        } else {
            UncertaintyValidationStatus::NoErrorsObserved
        },
        tested_rows: observed.nrows(),
        error_count,
        tested_absolute_score_range: (minimum, maximum),
        frozen_conversion_policy: conversion.clone(),
        scoring_policy: *scoring,
    })
}
