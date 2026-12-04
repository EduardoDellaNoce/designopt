//! Finite-sample evidence for surrogate requirement-classification errors.

use crate::validation::validate_prediction_width;
use crate::{
    LearningEvaluation, LearningMeasureSelector, LearningResponseChoice, PredictionModel,
    SurrogateModel,
};
use designopt_core::{
    DeficitConversionPolicy, DeficitScore, DeficitScoringPolicy, DesignBox, DesignOptError, Result,
    bounding_boxes, label_deficits, measure_normalization_factors, measure_to_deficit, sample_box,
    score_deficits_with_callbacks, score_deficits_with_policy,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::{Rng, RngCore};
use rand_chacha::ChaCha8Rng;

/// Whether the checked rows of a validation contained a classification error.
///
/// An error is a checked row whose evaluated label differs from its predicted label. Both statuses describe the
/// checked rows only; no finite validation sample certifies an unchecked design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum UncertaintyValidationStatus {
    /// At least one checked row was misclassified. The result threshold is the largest absolute predicted score
    /// of an error.
    ObservedErrors,
    /// Every checked row was classified correctly, and the threshold is `None`. This is absent error evidence,
    /// not a guarantee of zero error.
    NoErrorsObserved,
}

/// Classification errors of [`validate_uncertainty_threshold`] and their absolute predicted-score envelope.
///
/// Each array has one entry or row per supplied row, in the supplied order. A label is true for a row that meets
/// every requirement.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UncertaintyThresholdResult {
    /// Largest absolute predicted score among the errors, or `None` without errors.
    pub threshold: Option<f64>,
    /// Predicted mean measures.
    pub predicted_measures: Array2<f64>,
    /// Scores of the observed measures.
    pub evaluated_score: Array1<f64>,
    /// Scores of the predicted measures.
    pub predicted_score: Array1<f64>,
    /// Labels of the observed measures.
    pub evaluated_label: Array1<bool>,
    /// Labels of the predicted measures.
    pub predicted_label: Array1<bool>,
    /// True where the predicted and evaluated labels differ.
    pub is_misclassified: Array1<bool>,
    /// See [`UncertaintyValidationStatus`].
    pub status: UncertaintyValidationStatus,
    /// Number of supplied rows.
    pub tested_rows: usize,
    /// Number of misclassified rows.
    pub error_count: usize,
    /// Smallest and largest absolute predicted score of all rows.
    pub tested_absolute_score_range: (f64, f64),
    /// The conversion policy with the normalization frozen from the observed measures. It reproduces every score.
    pub frozen_conversion_policy: DeficitConversionPolicy,
    /// The scoring policy of every score.
    pub scoring_policy: DeficitScoringPolicy,
}

/// Compare the requirement labels of model predictions with those of observed measures at the same designs.
///
/// The deficit normalization is frozen once from `observed`, and both arrays are scored with it. The frozen policy
/// sets `reject_positive_infinity`, so a positive-infinite observed measure rejects its row, also when all bounds
/// are disabled.
///
/// # Errors
///
/// - `InvalidInput` for empty or misaligned rows, or a NaN observed measure.
/// - The errors of the model prediction, of the deficit conversion, and of the scoring.
/// - `Numerical` for a prediction of another shape or a nonfinite predicted score.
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

/// Budgets and settings of [`find_uncertainty_score_with`].
#[derive(Debug, Clone)]
pub struct UncertaintyScoreSearchOptions {
    /// Candidate pool size, a positive integer. Default 100000.
    pub candidate_count: usize,
    /// Maximum physical evaluations over the sorted pool. Default `Some(500)`.
    /// `None` sets no budget, so every candidate is checked. `Some(0)` is an input error.
    /// Tradeoff: the budget limits cost; it is not a statistical guarantee. With 500 checks, the error envelope
    /// rests on five times the evidence of 100 checks, and a smaller budget gives a weaker `NoErrorsObserved`
    /// statement.
    pub evaluation_budget: Option<usize>,
    /// Maximum physical rows per evaluator call, a positive integer. Default 64.
    pub evaluation_batch_size: usize,
    /// Measure group of each evaluation that the search compares with the predictions. Default `Performance`.
    /// `PhysicalFeasibility` compares the physical feasibility measures. The model must predict that group.
    pub measure_choice: LearningResponseChoice,
    /// Positive finite requirement weights of the scores: one scalar for every requirement, or one value per
    /// requirement. Default `None`, equal weights. Weights change the scores and the sort order, never the labels.
    pub deficit_weight: Option<Array1<f64>>,
    /// Keep one record per evaluation batch in `history`. Default true.
    pub retain_history: bool,
}

impl Default for UncertaintyScoreSearchOptions {
    fn default() -> Self {
        Self {
            candidate_count: 100_000,
            evaluation_budget: Some(500),
            evaluation_batch_size: 64,
            measure_choice: LearningResponseChoice::Performance,
            deficit_weight: None,
            retain_history: true,
        }
    }
}

/// Candidate generator of [`find_uncertainty_score_with`]: the sampling region, the requested row count, and the
/// run generator. It returns one finite candidate per row, inside the region, with the region dimension.
pub type UncertaintyCandidateSampler<'a> =
    dyn FnMut(&DesignBox, usize, &mut dyn RngCore) -> Result<Array2<f64>> + 'a;

/// Optional hooks of [`find_uncertainty_score_with`]. Absent hooks use the built-in behavior.
#[derive(Default)]
pub struct UncertaintyScoreSearchCallbacks<'a> {
    /// Candidate sampler; `None` draws uniformly with `sample_box`.
    /// The search checks the returned shape, finiteness, and containment before any prediction.
    pub sampler: Option<&'a mut UncertaintyCandidateSampler<'a>>,
    /// Custom score of satisfying rows (`designopt_core::DeficitScore`); `None` uses `scoring.good`.
    /// It ranks predicted and evaluated rows. Labels do not depend on it.
    pub score_good: Option<&'a mut dyn DeficitScore>,
    /// Custom score of violating rows; `None` uses `scoring.bad`. Labels do not depend on it.
    pub score_bad: Option<&'a mut dyn DeficitScore>,
}

/// Evidence from one physical validation batch.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UncertaintyValidationIteration<D = ()> {
    /// One-based batch number.
    pub iteration: usize,
    /// Ascending zero-based ranks of the batch rows in the score-sorted candidate pool.
    pub checked_indices: Vec<usize>,
    /// Candidate designs of the batch, one per row.
    pub evaluated_samples: Array2<f64>,
    /// The selected measure group of the batch (see `UncertaintyScoreSearchOptions::measure_choice`).
    pub evaluated_measures: Array2<f64>,
    /// Performance measures of the batch, or `None` when the evaluator did not return them.
    pub performance: Option<Array2<f64>>,
    /// Physical feasibility measures of the batch, or `None` when the evaluator did not return them.
    pub physical_feasibility: Option<Array2<f64>>,
    /// Caller metadata of the batch evaluation, or `None`. Serialization skips it, so `D` needs no `Serialize`.
    #[serde(skip)]
    pub response_metadata: Option<D>,
    /// Predicted deficits of the batch rows under the frozen conversion.
    pub predicted_deficit: Array2<f64>,
    /// Predicted scores of the batch rows.
    pub predicted_score: Array1<f64>,
    /// Evaluated scores of the batch rows.
    pub evaluated_score: Array1<f64>,
    /// Predicted satisfaction labels of the batch rows.
    pub predicted_label: Array1<bool>,
    /// Evaluated satisfaction labels of the batch rows.
    pub evaluated_label: Array1<bool>,
}

/// Physical checks of [`find_uncertainty_score_with`], spread across the predicted-score ranks of a candidate pool.
///
/// A result is evidence, not a proof that the model is reliable. The threshold and the strata describe the
/// checked candidates only. A label is true for a row that meets every requirement.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UncertaintyScoreSearchResult<D = ()> {
    /// Finite sampling region used for this calibration: the explicit region, or the training-derived box.
    pub sampling_box: DesignBox,
    /// Largest absolute predicted score among observed errors. `None` means that no error was observed.
    pub threshold: Option<f64>,
    /// Smallest absolute predicted score among observed errors, so the observed errors lie in
    /// `[nearest_error_score, threshold]`. `None` means that no error was observed.
    pub nearest_error_score: Option<f64>,
    /// See [`UncertaintyValidationStatus`].
    pub status: UncertaintyValidationStatus,
    /// Candidates sorted by increasing absolute predicted score (stable sort).
    pub candidate_designs: Array2<f64>,
    /// Predicted measures of the sorted candidates.
    pub predicted_measures: Array2<f64>,
    /// Predicted scores of the sorted candidates.
    pub predicted_score: Array1<f64>,
    /// Predicted satisfaction labels of the sorted candidates.
    pub predicted_label: Array1<bool>,
    /// Unchecked candidate scores remain NaN.
    pub evaluated_score: Array1<f64>,
    /// Unchecked candidate labels remain `None`, independently of their predicted labels.
    pub evaluated_label: Vec<Option<bool>>,
    /// Ascending zero-based ranks of the checked candidates in the sorted pool.
    /// The checked designs are the rows `checked_indices` of `candidate_designs`.
    pub checked_indices: Vec<usize>,
    /// Smallest and largest absolute predicted score of the rank range that each checked candidate represents,
    /// one row per entry of `checked_indices`, shape `(tested_rows, 2)`. See [`find_uncertainty_score_with`].
    pub score_strata: Array2<f64>,
    /// Checked candidates.
    pub tested_rows: usize,
    /// Misclassified checked candidates.
    pub error_count: usize,
    /// Smallest and largest absolute predicted score among the checked candidates.
    pub tested_absolute_score_range: (f64, f64),
    /// One record per evaluation batch, or `None` when `retain_history` is false.
    #[serde(bound(serialize = ""))]
    pub history: Option<Vec<UncertaintyValidationIteration<D>>>,
    /// The conversion policy with the normalization frozen from the training measures.
    pub frozen_conversion_policy: DeficitConversionPolicy,
    /// The scoring policy used for every score.
    pub scoring_policy: DeficitScoringPolicy,
    /// The requested score weights. `None` means equal weights.
    pub deficit_weight: Option<Array1<f64>>,
    /// True when a custom score of satisfying rows replaced `scoring_policy.good`.
    pub custom_score_good: bool,
    /// True when a custom score of violating rows replaced `scoring_policy.bad`.
    pub custom_score_bad: bool,
    /// The requested candidate pool size.
    pub candidate_count: usize,
    /// The requested physical-row budget. `None` means that the caller set no budget.
    pub evaluation_budget: Option<usize>,
    /// The requested maximum rows per evaluator call.
    pub evaluation_batch_size: usize,
    /// Copy of the run generator after input validation and before the first candidate draw.
    /// `None` when the generator is not a `ChaCha8Rng`, because the search cannot copy an unknown generator type.
    /// The copy holds values, not a reference, so later draws do not change it.
    /// Replay: passing `result.initial_rng_state.clone()` as the generator, with the same inputs, options,
    /// callbacks, a deterministic sampler, and a deterministic evaluator, repeats the search.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Sample a candidate pool and evaluate rows spread across ordered absolute predicted-score ranks.
///
/// This is the matrix-evaluator form of [`find_uncertainty_score_with`]. `evaluate` returns one non-NaN response
/// row per requested design, with the trained width. The search puts that matrix into the measure group that
/// `options.measure_choice` selects and samples `bounds` uniformly. It uses no custom sampler or scorer.
///
/// # Errors
///
/// As for [`find_uncertainty_score_with`].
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
    R: Rng + 'static,
{
    let choice = options.measure_choice;
    find_uncertainty_score_with(
        model,
        |samples: ArrayView2<'_, f64>| {
            let measures = Some(evaluate(samples)?);
            Ok(match choice {
                LearningResponseChoice::Performance => LearningEvaluation {
                    performance: measures,
                    physical_feasibility: None,
                    metadata: None,
                },
                LearningResponseChoice::PhysicalFeasibility => LearningEvaluation {
                    performance: None,
                    physical_feasibility: measures,
                    metadata: None,
                },
            })
        },
        Some(bounds),
        conversion,
        scoring,
        options,
        UncertaintyScoreSearchCallbacks::default(),
        rng,
    )
}

/// Sample a candidate pool, sort it by absolute predicted score, and physically evaluate evenly spaced ranks.
///
/// Behavior: the search freezes the deficit normalization once from the model's retained training measures, so
/// predictions and every evaluation batch share one score scale. The frozen policy rejects a positive-infinite
/// evaluated measure. The sampling region is `region`, or, for `None`, the relaxed bounding box of the training
/// designs labeled good (all training designs when none is good). The sampler draws `candidate_count` candidates.
/// The model predicts them, and the search scores the deficits with `options.deficit_weight` and the custom
/// scorers. It sorts the candidates by increasing absolute predicted score (stable sort). With `n` candidates and
/// `m = min(n, evaluation_budget)` checks (`m = n` without a budget), the checked one-based ranks are
/// `round(linspace(1, n, m))`, rounded half away from zero; `checked_indices` holds them zero-based. The evaluator
/// receives the checked candidates in rank order, in batches of at most `evaluation_batch_size` rows.
/// `threshold` and `nearest_error_score` are the largest and smallest absolute predicted scores of an error
/// (see [`UncertaintyValidationStatus`]).
///
/// Score strata: with the checked ranks `c_0 < ... < c_{m-1}`, the boundaries are `b_0 = 0`,
/// `b_k = floor((c_{k-1} + c_k) / 2) + 1` for `k = 1 .. m-1`, and `b_m = n`. Stratum `k` is the rank range
/// `b_k .. b_{k+1} - 1`: the ranks nearer to `c_k` than to its neighbors, with a tie assigned to the lower check.
/// Its row of `score_strata` is `[a[b_k], a[b_{k+1} - 1]]` of the sorted absolute predicted scores `a`.
/// The strata partition the pool, and each holds exactly one checked candidate.
///
/// Theory: rounding selects the rank nearest each evenly spaced position, so the checks cover small and large
/// absolute scores symmetrically, without an assumption that the error changes monotonically with the score.
/// The threshold is an empirical symmetric score band, not a calibrated probability, and it certifies no unchecked
/// design. A stratum says which scores a check stands for; its unchecked candidates stay unverified.
/// The default region covers the training designs, so the result describes interpolation risk; an explicit region
/// beyond them probes extrapolation risk.
///
/// Inputs: a fitted `model` that retains its finite training rows; `evaluate`, which returns the measure groups
/// and optional metadata of each batch (`LearningEvaluation`, one row per design, no NaN);
/// an optional `region` with the training dimension; the `conversion` and `scoring` policies; `options`;
/// `callbacks` (sampler, good and bad scorers); and the caller-owned generator `rng`.
///
/// Output: the [`UncertaintyScoreSearchResult`]. Its `initial_rng_state` allows a replay of the search.
///
/// # Errors
///
/// - `InvalidInput` for a zero candidate count, batch size, or budget, for invalid weights, an unfitted model,
///   a region of another dimension, or a sampler result with another shape, a nonfinite value, or a row outside
///   the region. The input checks run before any sampling, prediction, or evaluation where the input allows.
/// - `Numerical` for a prediction of another shape or nonfinite predicted scores.
/// - `Evaluation` for a misaligned or NaN evaluation, a missing selected measure group, or a group of another
///   width.
/// - Callback errors propagate.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the evaluator, region, both policies, options, callbacks, and generator explicit."
)]
pub fn find_uncertainty_score_with<M, E, D, R>(
    model: &M,
    mut evaluate: E,
    region: Option<&DesignBox>,
    conversion: &DeficitConversionPolicy,
    scoring: &DeficitScoringPolicy,
    options: &UncertaintyScoreSearchOptions,
    callbacks: UncertaintyScoreSearchCallbacks<'_>,
    rng: &mut R,
) -> Result<UncertaintyScoreSearchResult<D>>
where
    M: SurrogateModel + ?Sized,
    E: FnMut(ArrayView2<'_, f64>) -> Result<LearningEvaluation<D>>,
    R: Rng + 'static,
{
    if options.candidate_count == 0
        || options.evaluation_budget == Some(0)
        || options.evaluation_batch_size == 0
    {
        return Err(DesignOptError::InvalidInput("uncertainty validation candidate count, evaluation budget, and batch size must be positive".into()));
    }
    let training = model
        .training_data()
        .ok_or_else(crate::protocol::unfitted)?;
    let requirements = training.measures.ncols();
    if let Some(weights) = &options.deficit_weight
        && ((weights.len() != 1 && weights.len() != requirements)
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "deficit_weight must hold one positive finite value or one per requirement".into(),
        ));
    }
    if region.is_some_and(|region| region.dimension() != training.samples.ncols()) {
        return Err(DesignOptError::InvalidInput(
            "validation region dimension must match the training designs".into(),
        ));
    }
    let frozen = freeze_conversion(training.measures.view(), conversion)?;
    let sampling_box = match region {
        Some(region) => region.clone(),
        None => {
            // Labels depend only on the deficit signs, so the training rows need no score and no custom scorer.
            let (training_deficit, _) = measure_to_deficit(training.measures.view(), &frozen)?;
            let good = label_deficits(training_deficit.view())?;
            let included = good.iter().any(|&label| label).then(|| good.view());
            bounding_boxes(training.samples.view(), included)?.1
        }
    };
    let UncertaintyScoreSearchCallbacks {
        sampler,
        mut score_good,
        mut score_bad,
    } = callbacks;
    let custom_score_good = score_good.is_some();
    let custom_score_bad = score_bad.is_some();
    let weights = options
        .deficit_weight
        .as_ref()
        .map(|weights| weights.view());
    let mut score = |deficits: ArrayView2<'_, f64>| {
        score_deficits_with_callbacks(
            deficits,
            weights,
            scoring,
            score_good
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
            score_bad
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
        )
    };

    let initial_rng_state = initial_generator_state(rng);
    let count = options.candidate_count;
    let candidates = match sampler {
        Some(sampler) => {
            let candidates = sampler(&sampling_box, count, rng)?;
            if candidates.dim() != (count, sampling_box.dimension())
                || !sampling_box
                    .contains(candidates.view())?
                    .iter()
                    .all(|&inside| inside)
            {
                return Err(DesignOptError::InvalidInput(
                    "uncertainty candidate sampler must return finite rows of the requested count inside the sampling region".into(),
                ));
            }
            candidates
        }
        None => sample_box(&sampling_box, count, rng)?,
    };
    let prediction = model.predict(candidates.view())?;
    validate_prediction_width(&prediction, candidates.nrows(), requirements)?;
    let (deficits, _) = measure_to_deficit(prediction.mean.view(), &frozen)?;
    let (labels, scores) = score(deficits.view())?;
    if !scores.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "predicted validation scores must be finite".into(),
        ));
    }
    let mut order: Vec<usize> = (0..candidates.nrows()).collect();
    order.sort_by(|&a, &b| scores[a].abs().total_cmp(&scores[b].abs()));
    let designs = candidates.select(Axis(0), &order);
    let predicted_measures = prediction.mean.select(Axis(0), &order);
    let predicted_deficit = deficits.select(Axis(0), &order);
    let predicted_score = scores.select(Axis(0), &order);
    let predicted_label = labels.select(Axis(0), &order);
    let n = candidates.nrows();
    let tested_rows = options.evaluation_budget.map_or(n, |budget| budget.min(n));
    let checked: Vec<usize> = (0..tested_rows)
        .map(|k| {
            if tested_rows == 1 {
                0
            } else {
                // Round positive one-based linspace ranks half away from zero, then subtract one.
                // Integer arithmetic avoids floating-point tie changes for large candidate pools.
                let numerator = k as u128 * (n - 1) as u128;
                let denominator = (tested_rows - 1) as u128;
                ((2 * numerator + denominator) / (2 * denominator)) as usize
            }
        })
        .collect();
    let mut evaluated_score = Array1::from_elem(n, f64::NAN);
    let mut evaluated_label = vec![None; n];
    let mut threshold: Option<f64> = None;
    let mut nearest_error_score: Option<f64> = None;
    let mut error_count = 0;
    let mut history = options.retain_history.then(Vec::new);
    let mut choice = options.measure_choice;
    for (batch, indices) in checked.chunks(options.evaluation_batch_size).enumerate() {
        let selected = designs.select(Axis(0), indices);
        let evaluation = evaluate(selected.view())?;
        evaluation.validate(indices.len())?;
        let observed = choice.select(&evaluation)?;
        if observed.ncols() != predicted_measures.ncols() {
            return Err(DesignOptError::Evaluation(
                "validation evaluator must return aligned non-NaN response rows".into(),
            ));
        }
        let (observed_deficit, _) = measure_to_deficit(observed.view(), &frozen)?;
        let (observed_label, observed_score) = score(observed_deficit.view())?;
        for (local, &row) in indices.iter().enumerate() {
            evaluated_label[row] = Some(observed_label[local]);
            evaluated_score[row] = observed_score[local];
            if observed_label[local] != predicted_label[row] {
                let absolute = predicted_score[row].abs();
                error_count += 1;
                threshold = Some(threshold.map_or(absolute, |value| value.max(absolute)));
                nearest_error_score =
                    Some(nearest_error_score.map_or(absolute, |value| value.min(absolute)));
            }
        }
        if let Some(history) = &mut history {
            history.push(UncertaintyValidationIteration {
                iteration: batch + 1,
                checked_indices: indices.to_vec(),
                evaluated_samples: selected,
                evaluated_measures: observed,
                performance: evaluation.performance,
                physical_feasibility: evaluation.physical_feasibility,
                response_metadata: evaluation.metadata,
                predicted_deficit: predicted_deficit.select(Axis(0), indices),
                predicted_score: predicted_score.select(Axis(0), indices),
                evaluated_score: observed_score,
                predicted_label: predicted_label.select(Axis(0), indices),
                evaluated_label: observed_label,
            });
        }
    }
    let absolute_score = predicted_score.mapv(f64::abs);
    let minimum = checked
        .iter()
        .map(|&i| absolute_score[i])
        .fold(f64::INFINITY, f64::min);
    let maximum = checked
        .iter()
        .map(|&i| absolute_score[i])
        .fold(0.0_f64, f64::max);
    // Stratum k holds the ranks nearer to check k than to its neighbors: it starts one rank after the
    // midpoint to the previous check and ends at the midpoint to the next check.
    let mut score_strata = Array2::zeros((checked.len(), 2));
    for (k, &rank) in checked.iter().enumerate() {
        let start = if k == 0 {
            0
        } else {
            (checked[k - 1] + rank) / 2 + 1
        };
        let end = checked.get(k + 1).map_or(n, |&next| (rank + next) / 2 + 1);
        score_strata[[k, 0]] = absolute_score[start];
        score_strata[[k, 1]] = absolute_score[end - 1];
    }
    Ok(UncertaintyScoreSearchResult {
        sampling_box,
        threshold,
        nearest_error_score,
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
        checked_indices: checked,
        score_strata,
        tested_rows,
        error_count,
        tested_absolute_score_range: (minimum, maximum),
        history,
        frozen_conversion_policy: frozen,
        scoring_policy: *scoring,
        deficit_weight: options.deficit_weight.clone(),
        custom_score_good,
        custom_score_bad,
        candidate_count: options.candidate_count,
        evaluation_budget: options.evaluation_budget,
        evaluation_batch_size: options.evaluation_batch_size,
        initial_rng_state,
    })
}

/// Copy the state of a search generator when it is a `ChaCha8Rng`, or return `None` for another generator type.
///
/// Input: the caller-owned generator of a search. Output: an independent copy of its current state.
/// The search calls this after its checks and before its first draw. Type erasure (`std::any::Any`) finds the
/// concrete generator type at run time; it needs a generator type that owns its state (`'static`).
fn initial_generator_state<R: Rng + 'static>(rng: &R) -> Option<ChaCha8Rng> {
    (rng as &dyn std::any::Any)
        .downcast_ref::<ChaCha8Rng>()
        .cloned()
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
