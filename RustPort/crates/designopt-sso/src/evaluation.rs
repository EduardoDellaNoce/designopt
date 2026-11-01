//! Native prediction, multi-fidelity, and compensation evaluation adapters.
//! Nonpositive deficits satisfy requirements. Positive infinity rejects model evidence.
//! Negative infinity disables a requirement. Missing evidence is never a zero deficit.

#![doc = include_str!("../evaluation.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_quadratic_programming,
};
use std::{cell::RefCell, cmp::Ordering, time::Instant};

use crate::LabelScorers;
use designopt_core::{
    DeficitConversionPolicy, DeficitScore, DeficitScoringPolicy, DesignBox, DesignEvaluation,
    DesignEvaluator, DesignOptError, DistanceMetric, PreparedDeficitConversion,
    PreparedDistanceMetric, Result, StatisticalDistance, measure_to_deficit,
    score_deficits_with_callbacks, score_deficits_with_policy,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

use crate::model_work::{
    EvaluationFailure, EvaluationResult, ModelWorkContext, ModelWorkPolicy, ModelWorkSummary,
    PartialEvaluation, WorkChannel, WorkEvaluator, validate_evaluation_rows, validate_samples,
};

/// Physical evidence policy for rows that the uncertainty decision does not select.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysicalFidelityPolicy {
    /// Evaluate every physical row with high fidelity. Only selected performance rows are replaced.
    /// This default spends more detailed-model work to preserve final physical evidence.
    #[default]
    VerifyAll,
    /// Keep low-fidelity physical deficits for unselected rows. Accuracy depends on that explicit trust decision.
    TrustLowFidelity,
}

/// Required callback for choosing performance rows that need detailed-model replacement.
pub trait FidelityDecision {
    /// Return one Boolean per finite input row, using aligned complete low-fidelity deficits.
    /// True requests high-fidelity performance and physical evidence for that row.
    fn select(
        &mut self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
    ) -> Result<Array1<bool>>;
}

impl<F> FidelityDecision for F
where
    F: for<'a> FnMut(ArrayView2<'a, f64>, &DesignEvaluation) -> Result<Array1<bool>>,
{
    /// Invoke the caller's design-aware selection callback without requiring thread safety.
    fn select(
        &mut self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
    ) -> Result<Array1<bool>> {
        self(samples, low)
    }
}

/// Unconditional work counts and optional row evidence from the latest multi-fidelity call.
#[derive(Debug, Clone, Serialize)]
pub struct MultiFidelityDiagnostics {
    /// Actual leaf work inside this call only, including nested adapters.
    pub model_work: ModelWorkSummary,
    /// Duration of the latest attempted evaluation in seconds.
    pub elapsed_seconds: f64,
    /// Whether this call completed its requested physical and performance policy.
    pub completed: bool,
    /// Effective physical evidence policy.
    pub physical_policy: PhysicalFidelityPolicy,
    /// Retained high-fidelity performance selection, including forced low-model rejections.
    pub performance_selected: Option<Array1<bool>>,
    /// Retained rows submitted to high fidelity, including physical verification rows.
    pub high_evaluated: Option<Array1<bool>>,
    /// Retained complete low-fidelity result. `None` means disabled retention or no completed low call.
    pub low_evaluation: Option<DesignEvaluation>,
    /// Retained high-fidelity result in selected input order, or `None` if absent or not retained.
    pub high_evaluation: Option<DesignEvaluation>,
}

/// Combine approximate performance with detailed replacements and an explicit physical evidence policy.
/// Low-model rejection in either deficit group always forces high-fidelity performance replacement.
pub struct MultiFidelityEvaluator<L, H, D> {
    low: L,
    high: H,
    decision: D,
    physical_policy: PhysicalFidelityPolicy,
    model_work: ModelWorkPolicy,
    retain_evaluations: bool,
    diagnostics: Option<MultiFidelityDiagnostics>,
}

impl<L, H, D> MultiFidelityEvaluator<L, H, D> {
    /// Own two contextual evaluators and a design-aware decision callback.
    /// The default verifies all physical rows with high fidelity and sets no per-call work limit.
    pub fn new(low: L, high: H, decision: D) -> Self {
        Self {
            low,
            high,
            decision,
            physical_policy: PhysicalFidelityPolicy::VerifyAll,
            model_work: ModelWorkPolicy::default(),
            retain_evaluations: false,
            diagnostics: None,
        }
    }

    /// Set the physical trust policy. Trusting low fidelity reduces model work but can change physical labels.
    pub fn set_physical_policy(&mut self, policy: PhysicalFidelityPolicy) {
        self.physical_policy = policy;
    }

    /// Set the actual leaf-row limit applied independently to each evaluation call.
    pub fn set_model_work(&mut self, policy: ModelWorkPolicy) {
        self.model_work = policy;
    }

    /// Enable copied low/high results and masks in the latest diagnostics, or disable these copies.
    /// Counts, timing, and failure evidence remain available independently of this flag.
    pub fn set_retain_evaluations(&mut self, enabled: bool) {
        self.retain_evaluations = enabled;
    }

    /// Return diagnostics from the latest attempted call, or `None` before the first call.
    pub fn diagnostics(&self) -> Option<&MultiFidelityDiagnostics> {
        self.diagnostics.as_ref()
    }

    /// Consume this adapter and return its low evaluator, high evaluator, and decision callback.
    pub fn into_parts(self) -> (L, H, D) {
        (self.low, self.high, self.decision)
    }
}

impl<L: WorkEvaluator, H: WorkEvaluator, D: FidelityDecision> WorkEvaluator
    for MultiFidelityEvaluator<L, H, D>
{
    /// Evaluate finite rows with whole-batch preflight against every enclosing actual-model-row cap.
    /// On high-model failure, retain low deficits and identify rows whose required replacement remains incomplete.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        _channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        validate_samples(samples)?;
        let started = Instant::now();
        let mut diagnostics = MultiFidelityDiagnostics {
            model_work: ModelWorkSummary::default(),
            elapsed_seconds: 0.0,
            completed: false,
            physical_policy: self.physical_policy,
            performance_selected: None,
            high_evaluated: None,
            low_evaluation: None,
            high_evaluation: None,
        };
        let operation = context.with_operation(self.model_work, |context| {
            let low = self
                .low
                .evaluate_with_context(samples, context, WorkChannel::Low)?;
            validate_evaluation_rows(&low, samples.nrows())?;
            if self.retain_evaluations {
                diagnostics.low_evaluation = Some(low.clone());
            }
            let mut selected = if samples.nrows() == 0 {
                Array1::from_elem(0, false)
            } else {
                self.decision.select(samples, &low)?
            };
            if selected.len() != samples.nrows() {
                return Err(DesignOptError::InvalidInput(
                    "multi-fidelity decision requires one Boolean per input row".into(),
                )
                .into());
            }
            for (row, selected) in selected.iter_mut().enumerate() {
                *selected |= rejected_row(&low, row);
            }
            let high_rows = Array1::from_iter(selected.iter().map(|&performance| {
                performance
                    || (self.physical_policy == PhysicalFidelityPolicy::VerifyAll
                        && low.physical_feasibility_deficit().ncols() > 0)
            }));
            if self.retain_evaluations {
                diagnostics.performance_selected = Some(selected.clone());
                diagnostics.high_evaluated = Some(high_rows.clone());
            }
            let indices: Vec<usize> = high_rows
                .iter()
                .enumerate()
                .filter_map(|(index, &value)| value.then_some(index))
                .collect();
            if indices.is_empty() {
                return Ok(low);
            }
            let high_samples = samples.select(Axis(0), &indices);
            let high = match self.high.evaluate_with_context(
                high_samples.view(),
                context,
                WorkChannel::High,
            ) {
                Ok(high) => high,
                Err(mut failure) => {
                    failure.partial_evidence.push(PartialEvaluation {
                        adapter: "multi_fidelity".into(),
                        sample_indices: (0..samples.nrows()).collect(),
                        evaluation: low,
                        finalized: high_rows.iter().map(|value| !value).collect(),
                    });
                    return Err(failure);
                }
            };
            validate_evaluation_rows(&high, indices.len())?;
            if requirement_widths(&low) != requirement_widths(&high) {
                return Err(DesignOptError::Evaluation(
                    "high- and low-fidelity deficit groups must have equal widths".into(),
                )
                .into());
            }
            let mut performance = low.performance_deficit().clone();
            let mut physical = low.physical_feasibility_deficit().clone();
            for (high_row, &input_row) in indices.iter().enumerate() {
                if selected[input_row] {
                    performance
                        .row_mut(input_row)
                        .assign(&high.performance_deficit().row(high_row));
                }
                physical
                    .row_mut(input_row)
                    .assign(&high.physical_feasibility_deficit().row(high_row));
            }
            if self.retain_evaluations {
                diagnostics.high_evaluation = Some(high);
            }
            Ok(DesignEvaluation::new(performance, physical)?)
        });
        diagnostics.completed = operation.result.is_ok();
        diagnostics.model_work = operation.model_work;
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        self.diagnostics = Some(diagnostics);
        operation.result
    }
}

impl<L: WorkEvaluator, H: WorkEvaluator, D: FidelityDecision> DesignEvaluator
    for MultiFidelityEvaluator<L, H, D>
{
    /// Evaluate with a fresh unlimited root context and this adapter's own per-call limit.
    /// Use `WorkEvaluator` to retain typed work-limit failures or share an enclosing run limit.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.evaluate_with_context(samples, &mut ModelWorkContext::default(), WorkChannel::Base)
            .map_err(EvaluationFailure::into_core_error)
    }
}

/// Calibration evidence attached to one score band's uncertainty decision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibrationEvidence {
    /// No explicit calibration statement. An absent interval disables this group.
    #[default]
    Unspecified,
    /// Observed classification errors require an explicitly chosen interval.
    ObservedErrors,
    /// No observed errors does not prove accuracy on untested designs. Select every row.
    NoErrorsConservative,
    /// Apply a separately chosen empirical interval despite no observed calibration errors.
    NoErrorsEmpirical,
    /// Calibration is insufficient. Select every row.
    InsufficientEvidence,
}

/// Inclusive uncertainty score band for one deficit group.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScoreThreshold {
    /// Optional inclusive lower and upper aggregate-score bounds. Signed infinities are valid.
    pub interval: Option<(f64, f64)>,
    /// Optional positive finite scalar or per-requirement weights.
    pub weights: Option<Array1<f64>>,
    /// Shared core good-design and bad-design score policies.
    pub scoring: DeficitScoringPolicy,
    /// Explicit calibration evidence and no-error trust choice.
    pub calibration: CalibrationEvidence,
}

impl ScoreThreshold {
    /// Construct a symmetric inclusive score band `[-half_width, half_width]` with default scoring.
    /// The half-width must be nonnegative and not NaN. Positive infinity selects all finite or infinite scores.
    pub fn symmetric(half_width: f64) -> Result<Self> {
        if half_width.is_nan() || half_width < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "score half-width must be nonnegative and not NaN".into(),
            ));
        }
        Ok(Self {
            interval: Some((-half_width, half_width)),
            ..Self::default()
        })
    }

    /// Select rows whose shared core scores lie in this inclusive band.
    /// Conservative evidence selects every row, but still validates intervals, weights, and nonempty requirement width.
    pub fn select(&self, deficits: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
        self.select_with_callbacks(deficits, None, None)
    }

    /// Select score-band rows with mutable shared-core scorers. Labels still come from original deficit signs.
    /// Disabled and conservative bands validate configuration without invoking unused callbacks.
    pub fn select_with_callbacks(
        &self,
        deficits: ArrayView2<'_, f64>,
        good: Option<&mut dyn DeficitScore>,
        bad: Option<&mut dyn DeficitScore>,
    ) -> Result<Array1<bool>> {
        if let Some((lower, upper)) = self.interval
            && (lower.is_nan() || upper.is_nan() || lower > upper)
        {
            return Err(DesignOptError::InvalidInput(
                "uncertainty score interval requires non-NaN ordered bounds".into(),
            ));
        }
        if deficits.iter().any(|value| value.is_nan()) {
            return Err(DesignOptError::InvalidInput(
                "threshold deficits must not contain NaN".into(),
            ));
        }
        // An empty view validates weights without calculating unused, potentially overflowing scores.
        score_deficits_with_policy(
            deficits.slice_axis(Axis(0), Slice::from(0..0)),
            self.weights.as_ref().map(|weights| weights.view()),
            &self.scoring,
        )?;
        let conservative = matches!(
            self.calibration,
            CalibrationEvidence::NoErrorsConservative | CalibrationEvidence::InsufficientEvidence
        );
        if self.interval.is_none()
            && matches!(
                self.calibration,
                CalibrationEvidence::ObservedErrors | CalibrationEvidence::NoErrorsEmpirical
            )
        {
            return Err(DesignOptError::InvalidInput(
                "calibration policy requires an explicit uncertainty score interval".into(),
            ));
        }
        if (self.interval.is_some() || conservative) && deficits.ncols() == 0 {
            return Err(DesignOptError::InvalidInput(
                "uncertainty thresholds require at least one deficit column".into(),
            ));
        }
        if conservative || self.interval.is_none() {
            return Ok(Array1::from_elem(deficits.nrows(), conservative));
        }
        let (_, scores) = score_deficits_with_callbacks(
            deficits,
            self.weights.as_ref().map(|weights| weights.view()),
            &self.scoring,
            good,
            bad,
        )?;
        Ok(Array1::from_iter(scores.iter().map(|&score| {
            conservative
                || self
                    .interval
                    .is_some_and(|(lower, upper)| lower <= score && score <= upper)
        })))
    }
}

/// Independent uncertainty bands for performance and physical requirements.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScoreThresholdDecision {
    /// Performance uncertainty band. An absent ordinary band disables this group.
    pub performance: ScoreThreshold,
    /// Physical uncertainty band. An absent ordinary band disables this group.
    pub physical: ScoreThreshold,
}

impl ScoreThresholdDecision {
    /// Select either group's uncertainty band with mutable core score callbacks and aligned finite design rows.
    /// Positive-infinity rejection bypasses custom scoring. Multi-fidelity still forces its detailed fallback.
    pub fn select_with_scorers(
        &self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
        scorers: &mut LabelScorers<'_>,
    ) -> Result<Array1<bool>> {
        validate_samples(samples)?;
        validate_evaluation_rows(low, samples.nrows())?;
        let performance = self.performance.select_with_callbacks(
            low.performance_deficit().view(),
            scorers
                .performance_good
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
            scorers
                .performance_bad
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
        )?;
        let physical = self.physical.select_with_callbacks(
            low.physical_feasibility_deficit().view(),
            scorers
                .physical_good
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
            scorers
                .physical_bad
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
        )?;
        Ok(Array1::from_iter(
            performance
                .iter()
                .zip(physical.iter())
                .map(|(a, b)| *a || *b),
        ))
    }
}

impl FidelityDecision for ScoreThresholdDecision {
    /// Select a design when either enabled deficit-group score lies inside its uncertainty band.
    fn select(
        &mut self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
    ) -> Result<Array1<bool>> {
        validate_samples(samples)?;
        validate_evaluation_rows(low, samples.nrows())?;
        let performance = self.performance.select(low.performance_deficit().view())?;
        let physical = self
            .physical
            .select(low.physical_feasibility_deficit().view())?;
        Ok(Array1::from_iter(
            performance
                .iter()
                .zip(physical.iter())
                .map(|(a, b)| *a || *b),
        ))
    }
}

/// Policy when no training row satisfies a predicted response group's requirements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmptyPredictionRangePolicy {
    /// Report missing trusted evidence as an input error.
    #[default]
    Error,
    /// Explicitly reject every prediction, so a multi-fidelity adapter can use its detailed model.
    RejectAll,
}

/// Explicit design-domain trust for predictions. A training box is empirical evidence, not an accuracy certificate.
#[derive(Debug, Clone, Serialize)]
pub enum PredictionRange {
    /// Trust predictions at all finite design coordinates. This is an explicit extrapolation policy.
    Unrestricted,
    /// Trust predictions only inside inclusive coordinate ranges of satisfying training rows.
    TrainingBox(DesignBox),
    /// Inclusive explicit bounds. Infinity and reversed empty intervals are valid; NaN is not.
    TrustedBox {
        /// Lower coordinate bounds.
        lower: Array1<f64>,
        /// Upper coordinate bounds.
        upper: Array1<f64>,
    },
    /// Keep the training schema and its satisfying design box, including an explicitly empty trusted subset.
    TrainingData {
        /// Satisfying training-coordinate bounds, or `None` when no training row satisfies every requirement.
        bounds: Option<DesignBox>,
        /// Number of finite design coordinates in the training data.
        design_dimension: usize,
        /// Number of trained response quantities used to determine satisfaction.
        response_width: usize,
    },
    /// Reject all predictions because no trusted training evidence exists.
    RejectAll,
}

impl PredictionRange {
    /// Construct explicit inclusive bounds, allowing infinity and reversed empty intervals.
    /// Inputs have equal positive widths and no NaN. Return a trusted range or an input error.
    pub fn from_bounds(lower: Array1<f64>, upper: Array1<f64>) -> Result<Self> {
        if lower.is_empty()
            || lower.len() != upper.len()
            || lower.iter().chain(upper.iter()).any(|value| value.is_nan())
        {
            return Err(DesignOptError::InvalidInput(
                "trusted prediction bounds need equal positive widths without NaN".into(),
            ));
        }
        Ok(Self::TrustedBox { lower, upper })
    }

    /// Derive an inclusive coordinate box from training designs whose converted measures satisfy every requirement.
    /// Training matrices must have equal positive row counts and finite values. Policies use core conversion.
    /// No satisfying row raises an error unless `RejectAll` was explicitly selected.
    pub fn from_training(
        designs: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        policy: &DeficitConversionPolicy,
        empty_policy: EmptyPredictionRangePolicy,
    ) -> Result<Self> {
        validate_samples(designs)?;
        if designs.nrows() == 0
            || designs.ncols() == 0
            || measures.nrows() != designs.nrows()
            || measures.ncols() == 0
            || measures.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "prediction-range training requires aligned finite nonempty designs and measures"
                    .into(),
            ));
        }
        let deficit = measure_to_deficit(measures, policy)?.0;
        let indices: Vec<usize> = deficit
            .rows()
            .into_iter()
            .enumerate()
            .filter_map(|(index, row)| row.iter().all(|value| *value <= 0.0).then_some(index))
            .collect();
        if indices.is_empty() {
            return match empty_policy {
                EmptyPredictionRangePolicy::Error => Err(DesignOptError::InvalidInput(
                    "prediction range has no satisfying training row".into(),
                )),
                EmptyPredictionRangePolicy::RejectAll => Ok(Self::TrainingData {
                    bounds: None,
                    design_dimension: designs.ncols(),
                    response_width: measures.ncols(),
                }),
            };
        }
        let mut lower = designs.row(indices[0]).to_owned();
        let mut upper = lower.clone();
        for &row in &indices[1..] {
            for column in 0..designs.ncols() {
                lower[column] = lower[column].min(designs[(row, column)]);
                upper[column] = upper[column].max(designs[(row, column)]);
            }
        }
        Ok(Self::TrainingData {
            bounds: Some(DesignBox::new(lower, upper)?),
            design_dimension: designs.ncols(),
            response_width: measures.ncols(),
        })
    }

    /// Return the trained response width, or `None` when trust was specified without response training evidence.
    pub fn response_width(&self) -> Option<usize> {
        if let Self::TrainingData { response_width, .. } = self {
            Some(*response_width)
        } else {
            None
        }
    }

    /// Return one trust mask entry per finite design row, checking dimensions for a training box.
    fn contains(&self, samples: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
        match self {
            Self::Unrestricted => Ok(Array1::from_elem(samples.nrows(), true)),
            Self::TrainingBox(bounds) => bounds.contains(samples),
            Self::TrustedBox { lower, upper } => {
                if lower.is_empty()
                    || lower.len() != upper.len()
                    || samples.ncols() != lower.len()
                    || lower.iter().chain(upper.iter()).any(|value| value.is_nan())
                {
                    return Err(DesignOptError::InvalidInput(
                        "trusted range must have one non-NaN bound pair per design variable".into(),
                    ));
                }
                Ok(Array1::from_iter(samples.rows().into_iter().map(|row| {
                    row.iter()
                        .zip(lower)
                        .zip(upper)
                        .all(|((&value, &lo), &hi)| value >= lo && value <= hi)
                })))
            }
            Self::TrainingData {
                bounds,
                design_dimension,
                response_width,
            } => {
                if *design_dimension == 0
                    || samples.ncols() != *design_dimension
                    || *response_width == 0
                    || bounds
                        .as_ref()
                        .is_some_and(|bounds| bounds.dimension() != *design_dimension)
                {
                    return Err(DesignOptError::InvalidInput("prediction samples and trained response schema must align with the finite training evidence".into()));
                }
                if let Some(bounds) = bounds {
                    bounds.contains(samples)
                } else {
                    Ok(Array1::from_elem(samples.nrows(), false))
                }
            }
            Self::RejectAll => Ok(Array1::from_elem(samples.nrows(), false)),
        }
    }
}

/// Mutable native prediction callback. It accepts finite design rows and returns aligned response measures.
pub type PredictionCallback<'a> =
    dyn for<'s> FnMut(ArrayView2<'s, f64>) -> Result<Array2<f64>> + 'a;

enum PredictionSource<'a> {
    Model(Box<PredictionCallback<'a>>),
    Deficit(Array1<f64>),
}

/// Aligned deficits, predicted measures, and an optional trusted-row mask for one response group.
type PredictionGroupEvidence = (Array2<f64>, Array2<f64>, Option<Array1<bool>>);

/// One predicted response group, its prepared core conversion, and explicit prediction-domain trust.
pub struct PredictionGroup<'a> {
    source: PredictionSource<'a>,
    conversion: PreparedDeficitConversion,
    range: PredictionRange,
}

impl<'a> PredictionGroup<'a> {
    /// Own a mutable measure predictor with explicit conversion and design-domain trust.
    /// Batch-dependent normalization is rejected because stochastic batches must not redefine requirement scales.
    /// Check and own effective conversion settings before prediction. Return an input error for invalid settings.
    pub fn new(
        predictor: impl for<'s> FnMut(ArrayView2<'s, f64>) -> Result<Array2<f64>> + 'a,
        conversion: DeficitConversionPolicy,
        range: PredictionRange,
    ) -> Result<Self> {
        if conversion.normalize_with_measure {
            return Err(DesignOptError::InvalidInput(
                "prediction evaluators require batch-independent normalization".into(),
            ));
        }
        let conversion = PreparedDeficitConversion::new(&conversion)?;
        if let PredictionRange::TrustedBox { lower, upper } = &range {
            PredictionRange::from_bounds(lower.clone(), upper.clone())?;
        }
        Ok(Self {
            source: PredictionSource::Model(Box::new(predictor)),
            conversion,
            range,
        })
    }

    /// Repeat explicit deficit defaults for each design. Empty defaults declare that this group has no requirements.
    /// Deficits must not contain NaN. Signed infinity keeps its rejection or inactive meaning.
    pub fn default_deficit(deficit: Array1<f64>) -> Result<Self> {
        if deficit.iter().any(|value| value.is_nan()) {
            return Err(DesignOptError::InvalidInput(
                "default deficits must not contain NaN".into(),
            ));
        }
        Ok(Self {
            source: PredictionSource::Deficit(deficit),
            conversion: PreparedDeficitConversion::new(&DeficitConversionPolicy::default())?,
            range: PredictionRange::Unrestricted,
        })
    }

    /// Predict only trusted finite rows and return deficits, measures, and an optional trust mask.
    /// Skipped rows receive positive infinity. An all-skipped query still declares the model width.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<PredictionGroupEvidence> {
        match &mut self.source {
            PredictionSource::Deficit(values) => {
                let deficits =
                    Array2::from_shape_fn((samples.nrows(), values.len()), |(_, column)| {
                        values[column]
                    });
                Ok((deficits, Array2::zeros((samples.nrows(), 0)), None))
            }
            PredictionSource::Model(predictor) => {
                let valid = self.range.contains(samples)?;
                let checked = !matches!(self.range, PredictionRange::Unrestricted);
                let indices: Vec<usize> = valid
                    .iter()
                    .enumerate()
                    .filter_map(|(row, &inside)| inside.then_some(row))
                    .collect();
                // Keep the unrestricted path free of a sample copy.
                let filtered;
                let query = if checked {
                    filtered = samples.select(Axis(0), &indices);
                    filtered.view()
                } else {
                    samples
                };
                let predicted = predictor(query)?;
                if predicted.nrows() != query.nrows()
                    || predicted.iter().any(|value| !value.is_finite())
                {
                    return Err(DesignOptError::Evaluation(
                        "prediction model must return aligned finite measure rows".into(),
                    ));
                }
                if self
                    .range
                    .response_width()
                    .is_some_and(|width| width != predicted.ncols())
                {
                    return Err(DesignOptError::Evaluation(
                        "predicted response width differs from training evidence".into(),
                    ));
                }
                let converted = self.conversion.convert(predicted.view())?.0;
                if !checked {
                    return Ok((converted, predicted, None));
                }
                let mut measures =
                    Array2::from_elem((samples.nrows(), predicted.ncols()), f64::INFINITY);
                let mut deficits = measures.clone();
                for (source, &destination) in indices.iter().enumerate() {
                    measures.row_mut(destination).assign(&predicted.row(source));
                    deficits.row_mut(destination).assign(&converted.row(source));
                }
                Ok((deficits, measures, Some(valid)))
            }
        }
    }
}

/// Optional measured predictions and independent trusted-range masks.
#[derive(Debug, Clone, Serialize)]
pub struct FastForwardDiagnostics {
    /// Performance measures; skipped predictions contain positive infinity.
    pub performance_measure: Array2<f64>,
    /// Physical measures; skipped predictions contain positive infinity.
    pub physical_feasibility_measure: Array2<f64>,
    /// Trusted performance rows, or None when no model/range applies.
    pub performance_prediction_range_valid: Option<Array1<bool>>,
    /// Trusted physical rows, or None when no model/range applies.
    pub physical_prediction_range_valid: Option<Array1<bool>>,
    /// Successful prediction and conversion time in seconds.
    pub elapsed_seconds: f64,
}

/// Evaluate separate native predictors or explicit defaults without calling Python.
/// Wrap this ordinary mapping-style evaluator in `LeafEvaluator` when composing work accounting.
pub struct FastForwardEvaluator<'a> {
    performance: PredictionGroup<'a>,
    physical: PredictionGroup<'a>,
    retain_diagnostics: bool,
    diagnostics: Option<FastForwardDiagnostics>,
}

impl<'a> FastForwardEvaluator<'a> {
    /// Own separate performance and physical prediction groups. Retained arrays are disabled initially.
    pub fn new(performance: PredictionGroup<'a>, physical: PredictionGroup<'a>) -> Self {
        Self {
            performance,
            physical,
            retain_diagnostics: false,
            diagnostics: None,
        }
    }

    /// Enable measure and trust-mask retention, or clear retained evidence when disabling it.
    pub fn set_diagnostics(&mut self, enabled: bool) {
        self.retain_diagnostics = enabled;
        if !enabled {
            self.diagnostics = None;
        }
    }

    /// Return retained evidence from the latest successful call, or `None` when unavailable.
    pub fn diagnostics(&self) -> Option<&FastForwardDiagnostics> {
        self.diagnostics.as_ref()
    }
}

impl DesignEvaluator for FastForwardEvaluator<'_> {
    /// Predict finite rows, convert measures with core policies, and replace untrusted deficits with positive infinity.
    /// Both output groups preserve row order. No unavailable quantity is filled with zero deficits.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        validate_samples(samples)?;
        let started = Instant::now();
        let (performance, performance_measure, performance_valid) =
            self.performance.evaluate(samples)?;
        let (physical, physical_measure, physical_valid) = self.physical.evaluate(samples)?;
        let evaluation = DesignEvaluation::new(performance, physical)?;
        self.diagnostics = self.retain_diagnostics.then(|| FastForwardDiagnostics {
            performance_measure,
            physical_feasibility_measure: physical_measure,
            performance_prediction_range_valid: performance_valid,
            physical_prediction_range_valid: physical_valid,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
        Ok(evaluation)
    }
}

/// Partition full designs into caller-fixed A coordinates and controllable B coordinates.
/// Both groups must be nonempty. B-only bounds leave the A domain explicitly unavailable.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSpace {
    a_indices: Vec<usize>,
    b_indices: Vec<usize>,
    b_bounds: DesignBox,
    full_bounds: Option<DesignBox>,
}

impl CompensationSpace {
    /// Construct a partition from a full-coordinate mask and paired finite bounds.
    /// True mask entries select A coordinates. Bounds cover either all coordinates or B coordinates only.
    pub fn new(a_mask: Vec<bool>, lower: Array1<f64>, upper: Array1<f64>) -> Result<Self> {
        let a_indices: Vec<usize> = a_mask
            .iter()
            .enumerate()
            .filter_map(|(index, &a)| a.then_some(index))
            .collect();
        let b_indices: Vec<usize> = a_mask
            .iter()
            .enumerate()
            .filter_map(|(index, &a)| (!a).then_some(index))
            .collect();
        if a_indices.is_empty()
            || b_indices.is_empty()
            || (lower.len() != a_mask.len() && lower.len() != b_indices.len())
        {
            return Err(DesignOptError::InvalidInput(
                "compensation needs nonempty A and B groups and full-space or B-only bounds".into(),
            ));
        }
        let bounds = DesignBox::new(lower, upper)?;
        let (b_bounds, full_bounds) = if bounds.dimension() == a_mask.len() {
            (
                DesignBox::new(
                    bounds.lower().select(Axis(0), &b_indices),
                    bounds.upper().select(Axis(0), &b_indices),
                )?,
                Some(bounds),
            )
        } else {
            (bounds, None)
        };
        Ok(Self {
            a_indices,
            b_indices,
            b_bounds,
            full_bounds,
        })
    }

    /// Return the full-design indices of caller-fixed coordinates in their original order.
    pub fn a_indices(&self) -> &[usize] {
        &self.a_indices
    }

    /// Return the full-design indices of controllable coordinates in their original order.
    pub fn b_indices(&self) -> &[usize] {
        &self.b_indices
    }

    /// Return finite inclusive controllable-variable bounds, including fixed B coordinates.
    pub fn b_bounds(&self) -> &DesignBox {
        &self.b_bounds
    }

    /// Return full-design bounds, or `None` when only B bounds were supplied.
    pub fn full_bounds(&self) -> Option<&DesignBox> {
        self.full_bounds.as_ref()
    }

    /// Return A-coordinate lower bounds, or `None` when only B bounds were supplied.
    pub fn a_lower(&self) -> Option<Array1<f64>> {
        self.full_bounds
            .as_ref()
            .map(|bounds| bounds.lower().select(Axis(0), &self.a_indices))
    }

    /// Return A-coordinate upper bounds, or `None` when only B bounds were supplied.
    pub fn a_upper(&self) -> Option<Array1<f64>> {
        self.full_bounds
            .as_ref()
            .map(|bounds| bounds.upper().select(Axis(0), &self.a_indices))
    }

    /// Map full-coordinate component groups into A coordinates, dropping B columns and emptied groups.
    /// Each supplied group must be nonempty, contain unique indices, and remain inside the full design width.
    pub fn remap_components(&self, components: &[Vec<usize>]) -> Result<Vec<Vec<usize>>> {
        let mut remapped = Vec::new();
        let width = self.a_indices.len() + self.b_indices.len();
        for group in components {
            if group.is_empty()
                || group
                    .iter()
                    .enumerate()
                    .any(|(position, index)| *index >= width || group[..position].contains(index))
            {
                return Err(DesignOptError::InvalidInput("component indices must be nonempty, unique within each group, and inside the full design width".into()));
            }
            let a: Vec<usize> = group
                .iter()
                .filter_map(|index| self.a_indices.iter().position(|a| a == index))
                .collect();
            if !a.is_empty() {
                remapped.push(a);
            }
        }
        Ok(remapped)
    }

    /// Assemble one finite full design from aligned A and bounded B vectors.
    /// A values must satisfy full-design bounds when those bounds are available.
    pub fn full_design(
        &self,
        a: ArrayView1<'_, f64>,
        b: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>> {
        self.validate_a(a)?;
        validate_b(b, &self.b_bounds)?;
        let mut full = Array1::zeros(self.a_indices.len() + self.b_indices.len());
        for (value, &index) in a.iter().zip(self.a_indices.iter()) {
            full[index] = *value;
        }
        for (value, &index) in b.iter().zip(self.b_indices.iter()) {
            full[index] = *value;
        }
        Ok(full)
    }

    /// Check one A vector against its dimension, finite domain, and available full-space bounds.
    fn validate_a(&self, a: ArrayView1<'_, f64>) -> Result<()> {
        if a.len() != self.a_indices.len() || a.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "A design requires finite values and the A-coordinate width".into(),
            ));
        }
        if let Some(bounds) = &self.full_bounds
            && a.iter().zip(self.a_indices.iter()).any(|(&value, &index)| {
                value < bounds.lower()[index] || value > bounds.upper()[index]
            })
        {
            return Err(DesignOptError::InvalidInput(
                "A design lies outside the full-design bounds".into(),
            ));
        }
        Ok(())
    }
}

/// Shared core score policies used for compensation ranking and constrained search.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompensationScoring {
    /// Positive finite performance weights, scalar or one per performance requirement.
    pub performance_weights: Option<Array1<f64>>,
    /// Positive finite physical weights, scalar or one per physical requirement.
    pub physical_weights: Option<Array1<f64>>,
    /// Performance margin and violation scoring policies.
    pub performance_policy: DeficitScoringPolicy,
    /// Physical violation scoring for native feasibility recovery and optional physical-priority candidate selection.
    pub physical_policy: DeficitScoringPolicy,
}

/// One bounded B design with actual model evidence and derived ranking values.
/// Satisfaction uses deficit signs. The score sign never changes satisfaction labels.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationCandidate {
    /// Controllable design coordinates in B order.
    pub design: Array1<f64>,
    /// Actual one-row performance and physical deficits.
    pub evaluation: DesignEvaluation,
    /// Aggregate performance score; positive infinity means rejection in either group.
    pub score: f64,
    /// Aggregate physical score used for feasibility recovery during native polling.
    pub physical_score: f64,
    /// True only when both requirement groups satisfy every nonpositive-deficit test.
    pub satisfying: bool,
    /// True only when all physical deficits are nonpositive and neither group rejects the model.
    pub physically_feasible: bool,
}

/// Check one optimizer observation against its requested finite B point and original deficit signs.
/// Return an error for malformed evidence. Positive-infinity model rejection remains valid numerical evidence.
fn validate_compensation_observation(
    candidate: &CompensationCandidate,
    point: ArrayView1<'_, f64>,
) -> Result<()> {
    validate_evaluation_rows(&candidate.evaluation, 1)?;
    if candidate.design.view() != point || candidate.design.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "compensation objective returned evidence for a different or nonfinite B point".into(),
        ));
    }
    let rejected = rejected_row(&candidate.evaluation, 0);
    let physically_feasible = !rejected
        && candidate
            .evaluation
            .physical_feasibility_deficit()
            .iter()
            .all(|value| *value <= 0.0);
    let satisfying = physically_feasible
        && candidate
            .evaluation
            .performance_deficit()
            .iter()
            .all(|value| *value <= 0.0);
    let scores_valid = if rejected {
        candidate.score == f64::INFINITY && candidate.physical_score == f64::INFINITY
    } else {
        candidate.score.is_finite() && candidate.physical_score.is_finite()
    };
    if candidate.physically_feasible != physically_feasible
        || candidate.satisfying != satisfying
        || !scores_valid
    {
        return Err(DesignOptError::Evaluation(
            "compensation objective returned scores or labels inconsistent with actual deficit evidence"
                .into(),
        ));
    }
    Ok(())
}

impl CompensationScoring {
    /// Derive ranking and satisfaction for one finite B design and one actual evaluation row.
    /// Preserve signed infinity signals. Reject wrong row counts, invalid weights, and score arithmetic failures.
    pub fn candidate(
        &self,
        design: Array1<f64>,
        evaluation: DesignEvaluation,
    ) -> Result<CompensationCandidate> {
        self.candidate_with_scorers(design, evaluation, &mut LabelScorers::default())
    }

    /// Rank one actual evaluation with mutable core score callbacks and positive configured weights.
    /// Any model rejection bypasses custom scorers. Raw deficit signs own satisfaction and physical feasibility.
    pub fn candidate_with_scorers(
        &self,
        design: Array1<f64>,
        evaluation: DesignEvaluation,
        scorers: &mut LabelScorers<'_>,
    ) -> Result<CompensationCandidate> {
        validate_evaluation_rows(&evaluation, 1)?;
        if design.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "compensation candidate coordinates must be finite".into(),
            ));
        }
        let rejected = rejected_row(&evaluation, 0);
        if rejected {
            for (deficits, weights, policy) in [
                (
                    evaluation.performance_deficit().view(),
                    self.performance_weights.as_ref(),
                    &self.performance_policy,
                ),
                (
                    evaluation.physical_feasibility_deficit().view(),
                    self.physical_weights.as_ref(),
                    &self.physical_policy,
                ),
            ] {
                score_deficits_with_policy(
                    deficits.slice_axis(Axis(0), Slice::from(0..0)),
                    weights.map(|values| values.view()),
                    policy,
                )?;
            }
            return Ok(CompensationCandidate {
                design,
                evaluation,
                score: f64::INFINITY,
                physical_score: f64::INFINITY,
                satisfying: false,
                physically_feasible: false,
            });
        }
        let (good, performance_score) = score_deficits_with_callbacks(
            evaluation.performance_deficit().view(),
            self.performance_weights
                .as_ref()
                .map(|weights| weights.view()),
            &self.performance_policy,
            scorers
                .performance_good
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
            scorers
                .performance_bad
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
        )?;
        let (feasible, physical_score) = score_deficits_with_callbacks(
            evaluation.physical_feasibility_deficit().view(),
            self.physical_weights.as_ref().map(|weights| weights.view()),
            &self.physical_policy,
            scorers
                .physical_good
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
            scorers
                .physical_bad
                .as_mut()
                .map(|score| &mut **score as &mut dyn DeficitScore),
        )?;
        Ok(CompensationCandidate {
            design,
            evaluation,
            score: performance_score[0],
            physical_score: physical_score[0],
            satisfying: good[0] && feasible[0],
            physically_feasible: feasible[0],
        })
    }
}

/// Exposed policy for native bounded coordinate polling in normalized B coordinates.
/// More sweeps and smaller tolerance spend more model work and can find better compensation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompensationSearchOptions {
    /// First poll distance as a fraction of each coordinate's bound interval.
    pub initial_step_fraction: f64,
    /// Multiply the poll distance by this number after a sweep without improvement.
    pub contraction: f64,
    /// Stop when the normalized poll distance is at most this positive tolerance.
    pub minimum_step_fraction: f64,
    /// Maximum completed coordinate-poll sweeps per start. Zero returns the evaluated start.
    pub maximum_sweeps: usize,
    /// Stop a solver start when actual evidence satisfies both requirement groups.
    pub stop_when_satisfied: bool,
}

impl Default for CompensationSearchOptions {
    /// Select a native local poll: quarter-range initial steps, halving, tolerance 1e-6, and 200 sweeps.
    fn default() -> Self {
        Self {
            initial_step_fraction: 0.25,
            contraction: 0.5,
            minimum_step_fraction: 1e-6,
            maximum_sweeps: 200,
            stop_when_satisfied: true,
        }
    }
}

impl CompensationSearchOptions {
    /// Require a finite initial fraction in `(0,1]`, contraction in `(0,1)`, and positive finite tolerance.
    fn validate(&self) -> Result<()> {
        if !self.initial_step_fraction.is_finite()
            || self.initial_step_fraction <= 0.0
            || self.initial_step_fraction > 1.0
            || !self.contraction.is_finite()
            || self.contraction <= 0.0
            || self.contraction >= 1.0
            || !self.minimum_step_fraction.is_finite()
            || self.minimum_step_fraction <= 0.0
            || self.minimum_step_fraction > self.initial_step_fraction
        {
            return Err(DesignOptError::InvalidInput("compensation search requires ordered positive step fractions and contraction in (0,1)".into()));
        }
        Ok(())
    }
}

/// Ordinary search stopping signals. None certifies a local or global minimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompensationSearchTermination {
    /// Actual model evidence satisfied both requirement groups.
    Satisfied,
    /// No poll improvement remained before the configured mesh tolerance.
    MeshTolerance,
    /// The configured sweep limit was reached.
    SweepLimit,
    /// Every B coordinate was fixed by equal bounds.
    FixedCoordinates,
    /// A supplied optimizer returned a design. The adapter still verifies that design with owned evidence.
    CustomReturned,
    /// The native constrained solver returned a proposal. Read separate solver evidence and actual selected deficits.
    NativeConstrained,
}

/// Solver-proposed B design. The compensation adapter independently resolves its actual model evidence.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSearchResult {
    /// Finite B coordinates inside the supplied bounds.
    pub design: Array1<f64>,
    /// Ordinary search stopping reason.
    pub termination: CompensationSearchTermination,
    /// Completed native sweeps, or the corresponding count supplied by a custom optimizer.
    pub iterations: usize,
}

/// A mutable one-design callback that owns model accounting, domain checks, and optional deterministic memoization.
pub trait CompensationObjective {
    /// Evaluate one bounded B vector at the current fixed A vector and return actual candidate evidence.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> EvaluationResult<CompensationCandidate>;

    /// Return whether repeat observations can differ, disabling adapter-level exact-point cache reuse.
    fn noisy_repeats(&self) -> bool {
        false
    }

    /// Return optional positive physical residual weights, scalar or physical-requirement width.
    fn physical_weights(&self) -> Option<ArrayView1<'_, f64>> {
        None
    }
}

impl<F> CompensationObjective for F
where
    F: for<'a> FnMut(ArrayView1<'a, f64>) -> EvaluationResult<CompensationCandidate>,
{
    /// Invoke the mutable candidate callback without requiring universal thread safety.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> EvaluationResult<CompensationCandidate> {
        self(point)
    }
}

/// Carry repeat and physical-weight settings with the operation-owned candidate callback.
struct ConfiguredCompensationObjective<F> {
    callback: F,
    noisy: bool,
    physical_weights: Option<Array1<f64>>,
}

impl<F> CompensationObjective for ConfiguredCompensationObjective<F>
where
    F: for<'a> FnMut(ArrayView1<'a, f64>) -> EvaluationResult<CompensationCandidate>,
{
    /// Evaluate one B vector through the operation-owned model evidence and cache policy.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> EvaluationResult<CompensationCandidate> {
        (self.callback)(point)
    }
    /// Report whether every requested observation must reach the underlying model.
    fn noisy_repeats(&self) -> bool {
        self.noisy
    }
    /// Expose physical residual scaling separately from arbitrary performance ranking callbacks.
    fn physical_weights(&self) -> Option<ArrayView1<'_, f64>> {
        self.physical_weights.as_ref().map(|weights| weights.view())
    }
}

/// Structural interface for a bounded native or caller-supplied compensation optimizer.
/// A returned design is a proposal. Claimed external deficits cannot replace owned model evidence.
pub trait CompensationOptimizer {
    /// Search from one bounded initial vector using the supplied candidate callback and explicit search policy.
    /// Return a bounded B proposal or propagate callback failures without hiding model-work termination.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        options: &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult>;

    /// Return native solver evidence from the latest completed start, or `None` when this strategy has none.
    fn solver_evidence(&self) -> Option<CompensationSolverEvidence> {
        None
    }
}

/// Actual native constrained stopping evidence, separate from the compensation adapter's selected actual deficits.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSolverEvidence {
    /// Qualified native result status. It does not certify a global optimum or infeasibility.
    pub status: String,
    /// Original algorithm status before final physical evidence qualification.
    pub solver_status: String,
    /// Whether the native solver's physical first-order checks passed.
    pub converged: bool,
    /// Final physical feasibility verdict under the supplied zero tolerances; None means required evidence is unavailable.
    pub feasible: Option<bool>,
    /// Whether final objective and constraint callbacks were checked. Deterministic leaf evidence can be memoized.
    pub final_checked: bool,
    /// Attempted scalar callback invocations, separate from actual leaf-model rows.
    pub objective_calls: usize,
    /// Attempted residual callback invocations, separate from actual leaf-model rows.
    pub constraint_calls: usize,
    /// Attempted native solver iterations.
    pub iterations: usize,
    /// Final projected Lagrangian stationarity, or `None` when unavailable.
    pub stationarity: Option<f64>,
    /// Final multiplier complementarity, or `None` when unavailable.
    pub complementarity: Option<f64>,
    /// Native solver duration in seconds, independent of optional outer array retention.
    pub elapsed_seconds: f64,
    /// Native numerical explanation of its stopping signal.
    pub message: String,
    /// Actual native solver controls, retained for inspection using the point crate's named Debug fields.
    pub options: String,
}

/// Native sequential quadratic programming adapter for bounded compensation with explicit physical constraints.
/// It minimizes the configured actual performance score. Raw rejection and inactive requirements keep signed infinity.
#[derive(Default)]
pub struct SequentialCompensationOptimizer {
    options: SequentialOptions,
    last_result: Option<ConstrainedOptimizationResult>,
}

impl SequentialCompensationOptimizer {
    /// Own validated native point controls. ModelWorkContext still enforces actual leaf-row limits independently.
    pub fn new(options: SequentialOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            last_result: None,
        })
    }

    /// Return the exact native point-solver configuration without copying it.
    pub fn options(&self) -> &SequentialOptions {
        &self.options
    }

    /// Return full native evidence from the latest completed nonfixed solve, including its optional history.
    /// `None` means no solve completed; fixed coordinates skip the solver.
    pub fn last_result(&self) -> Option<&ConstrainedOptimizationResult> {
        self.last_result.as_ref()
    }
}

/// Share objective and constraint queries at the latest exact deterministic B point, retaining rich callback failures.
struct CompensationSolverCalls<'a> {
    objective: &'a mut dyn CompensationObjective,
    noisy: bool,
    cached: Option<CompensationCandidate>,
    failure: Option<EvaluationFailure>,
    widths: (usize, usize),
}

impl CompensationSolverCalls<'_> {
    /// Resolve actual candidate evidence or return a core transport error while retaining the original typed failure.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<CompensationCandidate> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone().into_core_error());
        }
        if !self.noisy
            && let Some(cached) = &self.cached
            && cached.design.view() == point
        {
            return Ok(cached.clone());
        }
        let observation = self.objective.evaluate(point).and_then(|candidate| {
            validate_compensation_observation(&candidate, point)?;
            if requirement_widths(&candidate.evaluation) != self.widths {
                return Err(DesignOptError::Evaluation(
                    "native compensation solver observed changed requirement widths".into(),
                )
                .into());
            }
            Ok(candidate)
        });
        match observation {
            Ok(candidate) => {
                self.cached = Some(candidate.clone());
                Ok(candidate)
            }
            Err(failure) => {
                let transport = failure.clone().into_core_error();
                self.failure = Some(failure);
                Err(transport)
            }
        }
    }
}

impl CompensationOptimizer for SequentialCompensationOptimizer {
    /// Solve bounded native quadratic models with original physical deficits as inequality residuals.
    /// Preserve work-limit failures exactly. A returned solver proposal still requires the enclosing adapter's actual verification.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        _coordinate_options: &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult> {
        self.last_result = None;
        validate_b(initial, bounds)?;
        self.options.validate()?;
        if bounds.lengths().iter().any(|width| !width.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "native sequential compensation requires finite representable B-bound widths"
                    .into(),
            )
            .into());
        }
        let initial_candidate = objective.evaluate(initial)?;
        validate_compensation_observation(&initial_candidate, initial)?;
        let widths = requirement_widths(&initial_candidate.evaluation);
        let width = initial_candidate
            .evaluation
            .physical_feasibility_deficit()
            .ncols();
        let weights = objective
            .physical_weights()
            .map(|weights| weights.to_owned());
        if let Some(weights) = &weights
            && ((weights.len() != 1 && weights.len() != width)
                || weights
                    .iter()
                    .any(|weight| !weight.is_finite() || *weight <= 0.0))
        {
            return Err(DesignOptError::InvalidInput("physical solver weights must be positive finite scalars or physical-requirement width".into()).into());
        }
        if bounds.lower() == bounds.upper() {
            return Ok(CompensationSearchResult {
                design: initial.to_owned(),
                termination: CompensationSearchTermination::FixedCoordinates,
                iterations: 0,
            });
        }
        let noisy = objective.noisy_repeats();
        let calls = RefCell::new(CompensationSolverCalls {
            objective,
            noisy,
            cached: Some(initial_candidate),
            failure: None,
            widths,
        });
        let solved = {
            let mut scalar = |point: ArrayView1<'_, f64>| {
                calls
                    .borrow_mut()
                    .evaluate(point)
                    .map(|candidate| candidate.score)
            };
            let mut residuals = |point: ArrayView1<'_, f64>| {
                let result = (|| {
                    let candidate = calls.borrow_mut().evaluate(point)?;
                    let mut physical = Array1::zeros(width + 1);
                    for index in 0..width {
                        let raw = candidate.evaluation.physical_feasibility_deficit()[(0, index)];
                        let weight = weights.as_ref().map_or(1.0, |weights| {
                            weights[if weights.len() == 1 { 0 } else { index }]
                        });
                        let weighted = raw * weight;
                        if raw.is_finite()
                            && (!weighted.is_finite() || (raw > 0.0 && weighted == 0.0))
                        {
                            return Err(DesignOptError::Numerical(
                                "weighted finite physical solver residual is unrepresentable"
                                    .into(),
                            ));
                        }
                        physical[index] = weighted;
                    }
                    // An unweighted rejection inequality prevents a model failure in either group from becoming feasible.
                    physical[width] = if rejected_row(&candidate.evaluation, 0) {
                        f64::INFINITY
                    } else {
                        -1.0
                    };
                    ConstraintResiduals::new(physical, Array1::zeros(0))
                })();
                if let Err(error) = &result {
                    calls
                        .borrow_mut()
                        .failure
                        .get_or_insert_with(|| error.clone().into());
                }
                result
            };
            let mut constraints = NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(width + 1, 0, 0.0)?,
            )?;
            sequential_quadratic_programming(
                &mut scalar,
                initial,
                &PointBounds::from(bounds),
                &mut constraints,
                &self.options,
                None,
            )
        };
        if let Some(failure) = calls.into_inner().failure {
            return Err(failure);
        }
        let solved = solved?;
        let output = CompensationSearchResult {
            design: solved.point.clone(),
            termination: CompensationSearchTermination::NativeConstrained,
            iterations: solved.n_iterations,
        };
        self.last_result = Some(solved);
        Ok(output)
    }

    /// Summarize original native stopping evidence without claiming that every compensation search found satisfying performance.
    fn solver_evidence(&self) -> Option<CompensationSolverEvidence> {
        self.last_result
            .as_ref()
            .map(|result| CompensationSolverEvidence {
                status: result.status.as_str().into(),
                solver_status: result.solver_status.as_str().into(),
                converged: result.converged,
                feasible: result.feasible,
                final_checked: result.final_checked,
                objective_calls: result.counts.objective,
                constraint_calls: result.counts.constraints,
                iterations: result.n_iterations,
                stationarity: result.stationarity,
                complementarity: result.complementarity,
                elapsed_seconds: result.elapsed_seconds,
                message: result.message.clone(),
                options: format!("{:?}", self.options),
            })
    }
}

impl<F> CompensationOptimizer for F
where
    F: for<'a> FnMut(
        &mut dyn CompensationObjective,
        ArrayView1<'a, f64>,
        &DesignBox,
        &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult>,
{
    /// Invoke a native solver callback with owned candidate evidence, bounded coordinates, and the explicit search policy.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        options: &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult> {
        self(objective, initial, bounds, options)
    }
}

/// Native bounded coordinate polling. It requires no gradient or Python solver.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoordinateCompensationOptimizer;

impl CompensationOptimizer for CoordinateCompensationOptimizer {
    /// Poll both coordinate directions in normalized B space and shrink the mesh after no improvement.
    /// Prefer satisfaction, then physical feasibility, then smaller physical violation and performance score.
    /// This local derivative-free policy can miss disconnected feasible sets and narrow compensation regions.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        options: &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult> {
        validate_b(initial, bounds)?;
        options.validate()?;
        let mut incumbent = objective.evaluate(initial)?;
        validate_compensation_observation(&incumbent, initial)?;
        if options.stop_when_satisfied && incumbent.satisfying {
            return Ok(CompensationSearchResult {
                design: incumbent.design,
                termination: CompensationSearchTermination::Satisfied,
                iterations: 0,
            });
        }
        if bounds.lower() == bounds.upper() {
            return Ok(CompensationSearchResult {
                design: incumbent.design,
                termination: CompensationSearchTermination::FixedCoordinates,
                iterations: 0,
            });
        }
        let mut step = options.initial_step_fraction;
        for sweep in 0..options.maximum_sweeps {
            let before = incumbent.clone();
            let origin = incumbent.design.clone();
            for coordinate in 0..bounds.dimension() {
                if bounds.lower()[coordinate] == bounds.upper()[coordinate] {
                    continue;
                }
                let unit = unit_coordinate(
                    origin[coordinate],
                    bounds.lower()[coordinate],
                    bounds.upper()[coordinate],
                );
                for direction in [-1.0, 1.0] {
                    let fraction = (unit + direction * step).clamp(0.0, 1.0);
                    let mut trial = origin.clone();
                    trial[coordinate] = interpolate_coordinate(
                        bounds.lower()[coordinate],
                        bounds.upper()[coordinate],
                        fraction,
                    );
                    if trial == origin {
                        continue;
                    }
                    let candidate = objective.evaluate(trial.view())?;
                    validate_compensation_observation(&candidate, trial.view())?;
                    if compare_search_candidates(&candidate, &incumbent) == Ordering::Less {
                        incumbent = candidate;
                    }
                    if options.stop_when_satisfied && incumbent.satisfying {
                        return Ok(CompensationSearchResult {
                            design: incumbent.design,
                            termination: CompensationSearchTermination::Satisfied,
                            iterations: sweep + 1,
                        });
                    }
                }
            }
            if compare_search_candidates(&incumbent, &before) != Ordering::Less {
                step *= options.contraction;
                if step <= options.minimum_step_fraction {
                    return Ok(CompensationSearchResult {
                        design: incumbent.design,
                        termination: CompensationSearchTermination::MeshTolerance,
                        iterations: sweep + 1,
                    });
                }
            }
        }
        Ok(CompensationSearchResult {
            design: incumbent.design,
            termination: CompensationSearchTermination::SweepLimit,
            iterations: options.maximum_sweeps,
        })
    }
}

/// A-space traversal policy. Greedy paths can improve nearby warm starts without proving smooth compensation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CompensationPathPolicy {
    /// Visit rows in their original input order.
    InputOrder,
    /// Try leading starting rows and select the greedy nearest-neighbor path with the smallest maximum segment.
    NearestNeighbor {
        /// Number of leading starting rows; `None` explicitly tries every row.
        starts: Option<usize>,
        /// Reject requests above this hard cap before any model work.
        maximum_starts: usize,
        /// Normalize each nonconstant A dimension to its observed range for path construction.
        normalize: bool,
    },
}

impl Default for CompensationPathPolicy {
    /// Use one normalized Euclidean nearest-neighbor path, starting at input row zero.
    fn default() -> Self {
        Self::NearestNeighbor {
            starts: Some(1),
            maximum_starts: 256,
            normalize: true,
        }
    }
}

/// Independent optional compensation diagnostics. Disabled fields use `None`, including on empty input.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CompensationRetention {
    /// Retain A traversal order and entering-segment distances.
    pub path: bool,
    /// Retain each selected B vector.
    pub designs: bool,
    /// Retain selected performance scores.
    pub scores: bool,
    /// Retain the number of tested initial starts per input row.
    pub initial_counts: bool,
    /// Retain solver stopping reasons and proposed designs.
    pub searches: bool,
    /// Retain selected actual deficit rows separately from the returned evaluation.
    pub evaluations: bool,
    /// Retain the full design and actual deficits after each completed optimizer verification.
    /// This performs no additional model call. Failed or unverified optimizer proposals add no record.
    #[serde(default)]
    pub base_evaluations: bool,
}

/// Select examined compensation evidence after satisfaction and physical-feasibility checks.
/// The default preserves performance ranking among infeasible witnesses. Neither policy proves infeasibility.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompensationSelectionPolicy {
    /// Prefer lower performance scores after satisfaction and physical feasibility, including among infeasible candidates.
    #[default]
    PerformanceScore,
    /// Among physically infeasible candidates, prefer lower physical violation scores before lower performance scores.
    /// This can select worse performance while retaining better evidence of progress toward physical feasibility.
    PhysicalViolationThenPerformance,
}

/// Shared-core distance preparation for path and nearby-start comparisons.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CompensationDistancePolicy {
    /// Use supplied metric parameters without estimating new scales or covariance.
    Supplied(DistanceMetric),
    /// Estimate path statistics from path rows and nearby-start statistics from current witnesses only.
    Pooled {
        /// Standardized Euclidean or Mahalanobis geometry.
        metric: StatisticalDistance,
    },
}

impl Default for CompensationDistancePolicy {
    /// Use Euclidean distances, preserving the native default path and nearby-start geometry.
    fn default() -> Self {
        Self::Supplied(DistanceMetric::Euclidean)
    }
}

/// Compare two finite, equal-width A vectors with a mutable native distance function.
pub trait CompensationDistance {
    /// Return a finite nonnegative distance. Path vectors may be normalized; nearby-start vectors follow normalize_witness_dimensions.
    fn distance(&mut self, first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Result<f64>;
}

impl<F> CompensationDistance for F
where
    F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>) -> Result<f64>,
{
    /// Invoke the mutable custom metric for one vector pair.
    fn distance(&mut self, first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Result<f64> {
        self(first, second)
    }
}

/// Optional mutable scorer and distance callbacks for one compensation operation.
#[derive(Default)]
pub struct CompensationCallbacks<'a> {
    /// Shared-core good and bad callbacks for both deficit groups. Closures can retain their own typed options.
    pub scorers: LabelScorers<'a>,
    /// Override configured supplied or pooled distances with a mutable native metric.
    pub distance: Option<&'a mut dyn CompensationDistance>,
}

/// Explicit compensation work, search, warm-start, selection, and retention choices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompensationOptions {
    /// Optional B start. A full-design start is accepted and reduced at construction.
    pub initial_design: Option<Array1<f64>>,
    /// Additional bounded B starts, in supplied order.
    pub additional_starts: Vec<Array1<f64>>,
    /// Try B coordinates from cached full designs, ordered by the configured normalized A distance.
    pub use_closest: bool,
    /// Normalize witness comparisons in declared A bounds or the initial pooled A box. Default true.
    pub normalize_witness_dimensions: bool,
    /// Try paired B input coordinates when full-space input was explicitly enabled.
    pub use_current: bool,
    /// Try the supplied initial design independently from other sources.
    pub use_given_initial: bool,
    /// Try the finite B-bound midpoint.
    pub use_center: bool,
    /// Try the additional-start source independently from the given start.
    pub use_additional: bool,
    /// Stop testing initial starts when one satisfies performance and physical requirements.
    pub do_not_optimize_if_initial_is_valid: bool,
    /// Solver-start cap per A row. `None` tries every ranked start until satisfying evidence is found.
    pub maximum_optimizations: Option<usize>,
    /// Nearby cached start cap per A row. `None` uses all cached designs.
    pub maximum_closest: Option<usize>,
    /// Persist the updated nearby-start store after a successful call.
    pub append_new_closest: bool,
    /// Permit unsuccessful selected designs in the nearby-start store.
    pub include_invalid_in_closest: bool,
    /// Cap persisted full designs after successful append, removing oldest rows first. None is unbounded; zero empties storage.
    pub maximum_cached_designs: Option<usize>,
    /// Retain repeated starts and disable evaluation memoization. Final selected evidence is evaluated again.
    pub noisy_repeats: bool,
    /// Accept full-design input rows and preserve their paired current B starts.
    pub accept_full_space_samples: bool,
    /// Declared performance and physical widths. Needed for an empty batch before widths have been observed.
    pub requirement_widths: Option<(usize, usize)>,
    /// Independent per-call actual-model-row cap, including initial, solver, and verification work.
    pub model_work: ModelWorkPolicy,
    /// Candidate scoring and physical-feasibility recovery policy.
    pub scoring: CompensationScoring,
    /// Rank initial starts and actual selected evidence after satisfaction and physical feasibility.
    /// The default uses performance scores. Physical-violation priority is an explicit quality tradeoff.
    #[serde(default)]
    pub selection_policy: CompensationSelectionPolicy,
    /// Coordinate-polling controls, also passed to custom optimizers. Native SQP uses its own `SequentialOptions`.
    pub search: CompensationSearchOptions,
    /// A-space traversal policy.
    pub path: CompensationPathPolicy,
    /// Metric for path and nearby-start comparisons. Nearby statistics use current witnesses, excluding the query.
    #[serde(default)]
    pub distance: CompensationDistancePolicy,
    /// Optional full-coordinate component groups, remapped into A coordinates at construction.
    #[serde(default)]
    pub component_index: Option<Vec<Vec<usize>>>,
    /// Optional copied diagnostics, independent of work accounting.
    pub retention: CompensationRetention,
}

impl Default for CompensationOptions {
    /// Use performance ranking, all ranked starts, deterministic memoization, and unbounded nearby-start storage.
    /// The initial satisfying shortcut saves work and can change selected margins compared with searching every start.
    fn default() -> Self {
        Self {
            initial_design: None,
            additional_starts: Vec::new(),
            use_closest: true,
            normalize_witness_dimensions: true,
            use_current: true,
            use_given_initial: true,
            use_center: true,
            use_additional: true,
            do_not_optimize_if_initial_is_valid: true,
            maximum_optimizations: None,
            maximum_closest: None,
            append_new_closest: false,
            include_invalid_in_closest: false,
            maximum_cached_designs: None,
            noisy_repeats: false,
            accept_full_space_samples: false,
            requirement_widths: None,
            model_work: ModelWorkPolicy::default(),
            scoring: CompensationScoring::default(),
            selection_policy: CompensationSelectionPolicy::default(),
            search: CompensationSearchOptions::default(),
            path: CompensationPathPolicy::default(),
            distance: CompensationDistancePolicy::default(),
            component_index: None,
            retention: CompensationRetention::default(),
        }
    }
}

/// State of each requested compensation row, independent of optional copied arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CompensationRowStatus {
    /// The call stopped before trying this A row.
    NotProcessed,
    /// The requested search policy completed. A returned violation still does not prove infeasibility.
    Complete,
    /// Some candidate evidence exists, but required search or final verification stopped early.
    Incomplete,
}

/// Source of selected model evidence. Custom optimizer-supplied deficits are never trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CompensationEvidenceSource {
    /// Owned, actual model evidence, possibly reused at an identical deterministic design within this A row.
    OwnedModelEvaluation,
    /// A fresh final verification because noisy repeats disable memoization.
    FreshFinalVerification,
}

/// One actual verified base-model evaluation after a compensation optimizer proposal.
/// The full design uses declared A/B column positions. Deficit matrices have exactly one row.
/// No host metadata is invented: the native evaluation contract contains only typed deficit groups.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationBaseEvaluationRecord {
    /// Finite full-design coordinates submitted to the owned base evaluator.
    pub design: Array1<f64>,
    /// Actual performance deficits, including truthful model-rejection infinities.
    pub performance_deficit: Array2<f64>,
    /// Actual physical feasibility deficits; zero columns means no physical requirements.
    pub physical_feasibility_deficit: Array2<f64>,
}

/// Counts, status, and independently optional data for one A row in original input order.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSampleDiagnostics {
    /// Actual nested leaf-model rows attributed to this A row, including failed admitted callbacks.
    pub number_of_evaluations: usize,
    /// Whether the requested search policy completed.
    pub status: CompensationRowStatus,
    /// Selected evidence source, or `None` when no candidate evidence exists.
    pub final_evaluation_source: Option<CompensationEvidenceSource>,
    /// Selected B coordinates, or `None` when not requested or unavailable.
    pub b_space_selected: Option<Array1<f64>>,
    /// Selected performance score, or `None` when not requested or unavailable.
    pub performance_score: Option<f64>,
    /// Tested initial-start count, or `None` when retention is disabled.
    pub number_initial_evaluations: Option<usize>,
    /// Completed optimizer proposals, or `None` when retention is disabled.
    pub search_outputs: Option<Vec<CompensationSearchResult>>,
    /// Native constrained stopping data per completed solver proposal, or `None` when retention is disabled.
    /// An inner `None` marks a custom or coordinate solver without native constrained evidence.
    pub solver_evidence: Option<Vec<Option<CompensationSolverEvidence>>>,
    /// Actual selected deficits, or `None` when not requested or unavailable.
    pub selected_evaluation: Option<DesignEvaluation>,
    /// Verified base records in optimizer execution order, or None when retention is disabled.
    /// This can be shorter than search_outputs when a proposal could not receive final verification.
    pub base_evaluation_records_optimization: Option<Vec<CompensationBaseEvaluationRecord>>,
}

/// Latest compensation-call evidence. Counts remain available even when array retention is disabled.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationDiagnostics {
    /// Actual nested leaf-model work of this call, independent of logical A rows.
    pub model_work: ModelWorkSummary,
    /// Latest attempted call duration in seconds.
    pub elapsed_seconds: f64,
    /// Whether all requested A rows completed their configured policy.
    pub completed: bool,
    /// Coordinate-polling controls. Native constrained controls are retained separately in each solver evidence record.
    pub search_policy: CompensationSearchOptions,
    /// Effective initial-start and actual-candidate selection policy, independent of optional array retention.
    pub selection_policy: CompensationSelectionPolicy,
    /// Configured metric preparation policy. Custom distance callbacks explicitly override it.
    pub distance_policy: CompensationDistancePolicy,
    /// Effective path parameters, or `None` for custom metrics or no path comparisons.
    pub path_metric: Option<DistanceMetric>,
    /// Effective nearby-start parameters, fixed from initial cached and input A rows for this call.
    pub closest_metric: Option<DistanceMetric>,
    /// Whether a custom native distance callback replaced configured metric preparation.
    pub custom_distance: bool,
    /// Concrete optimizer implementation type, identifying custom strategies.
    pub optimizer: String,
    /// Always-retained per-input counts and status, with optional copied data.
    pub samples: Vec<CompensationSampleDiagnostics>,
    /// Retained input-row traversal order, or `None` when disabled.
    pub a_space_path_order: Option<Vec<usize>>,
    /// Retained entering path-segment distances, or `None` when disabled.
    pub a_space_path_distance: Option<Vec<f64>>,
}

/// Search controllable B variables for every fixed A row using native model callbacks.
/// Selected evidence is the best examined candidate, not a certified optimum or infeasibility proof.
pub struct CompensationEvaluator<E, O = SequentialCompensationOptimizer> {
    base: E,
    optimizer: O,
    space: CompensationSpace,
    options: CompensationOptions,
    cached_designs: Vec<Array1<f64>>,
    observed_widths: Option<(usize, usize)>,
    diagnostics: Option<CompensationDiagnostics>,
    a_initial: Option<Array1<f64>>,
    a_components: Vec<Vec<usize>>,
}

impl<E> CompensationEvaluator<E, SequentialCompensationOptimizer> {
    /// Construct native sequential quadratic compensation, matching the Python adapter's constrained algorithm family.
    /// Numerical trajectories can differ from SciPy SLSQP. Coordinate polling remains an explicit alternative through `with_optimizer`.
    pub fn new(base: E, space: CompensationSpace, options: CompensationOptions) -> Result<Self> {
        Self::with_optimizer(
            base,
            space,
            options,
            SequentialCompensationOptimizer::default(),
        )
    }
}

impl<E, O> CompensationEvaluator<E, O> {
    /// Own a contextual base evaluator and a caller-supplied optimizer, validating starts before model work.
    /// Every optimizer result is resolved against owned actual-model evidence before selection.
    pub fn with_optimizer(
        base: E,
        space: CompensationSpace,
        mut options: CompensationOptions,
        optimizer: O,
    ) -> Result<Self> {
        options.search.validate()?;
        let a_components = options
            .component_index
            .as_ref()
            .map(|groups| space.remap_components(groups))
            .transpose()?
            .unwrap_or_default();
        let mut a_initial = None;
        if let CompensationPathPolicy::NearestNeighbor {
            starts,
            maximum_starts,
            ..
        } = options.path
            && (starts == Some(0) || maximum_starts == 0)
        {
            return Err(DesignOptError::InvalidInput(
                "nearest-neighbor path start counts must be positive".into(),
            ));
        }
        if let Some(initial) = &mut options.initial_design {
            if initial.len() == space.a_indices.len() + space.b_indices.len() {
                validate_samples(initial.view().insert_axis(Axis(0)))?;
                a_initial = Some(initial.select(Axis(0), &space.a_indices));
                *initial = initial.select(Axis(0), &space.b_indices);
            }
            validate_b(initial.view(), &space.b_bounds)?;
        }
        for start in &options.additional_starts {
            validate_b(start.view(), &space.b_bounds)?;
        }
        Ok(Self {
            base,
            optimizer,
            space,
            options,
            cached_designs: Vec::new(),
            observed_widths: None,
            diagnostics: None,
            a_initial,
            a_components,
        })
    }

    /// Return immutable effective options, including all work-versus-quality choices.
    pub fn options(&self) -> &CompensationOptions {
        &self.options
    }

    /// Return the A/B partition and its finite controllable bounds.
    pub fn space(&self) -> &CompensationSpace {
        &self.space
    }

    /// Return the A part of a supplied full-design initial vector, or `None` for B-only or absent starts.
    pub fn a_space_initial_design(&self) -> Option<&Array1<f64>> {
        self.a_initial.as_ref()
    }

    /// Return validated component groups in A-coordinate order, dropping B-only groups.
    pub fn a_space_component_index(&self) -> &[Vec<usize>] {
        &self.a_components
    }

    /// Seed nearby initial guesses with full finite designs whose B coordinates satisfy the controllable bounds.
    /// These designs provide starts only. Their old deficits are never reused at a changed A design.
    pub fn set_precomputed_designs(&mut self, samples: ArrayView2<'_, f64>) -> Result<()> {
        validate_samples(samples)?;
        if samples.ncols() != self.space.a_indices.len() + self.space.b_indices.len() {
            return Err(DesignOptError::InvalidInput(
                "precomputed compensation designs require the full-design width".into(),
            ));
        }
        let mut cached = Vec::with_capacity(samples.nrows());
        for sample in samples.rows() {
            validate_b(
                sample.select(Axis(0), &self.space.b_indices).view(),
                &self.space.b_bounds,
            )?;
            cached.push(sample.to_owned());
        }
        self.cached_designs = cached;
        Ok(())
    }

    /// Return retained nearby initial guesses in insertion order. These contain no reusable cross-A model evidence.
    pub fn precomputed_designs(&self) -> &[Array1<f64>] {
        &self.cached_designs
    }

    /// Return diagnostics from the latest valid attempted call, or `None` before the first call.
    pub fn diagnostics(&self) -> Option<&CompensationDiagnostics> {
        self.diagnostics.as_ref()
    }

    /// Consume this adapter and return the owned contextual base evaluator and optimizer.
    pub fn into_parts(self) -> (E, O) {
        (self.base, self.optimizer)
    }

    /// Borrow this evaluator with mutable distance and scoring callbacks for use inside another contextual workflow.
    pub fn with_callbacks<'a, 'c>(
        &'a mut self,
        callbacks: CompensationCallbacks<'c>,
    ) -> CompensationCallbackEvaluator<'a, 'c, E, O> {
        CompensationCallbackEvaluator {
            evaluator: self,
            callbacks,
        }
    }
}

impl<E: WorkEvaluator, O: CompensationOptimizer> CompensationEvaluator<E, O> {
    /// Compensate finite A rows, or explicitly enabled full rows, in a bounded native search.
    /// Partial failures retain completed rows and the best actual current-row evidence without inventing missing rows.
    pub fn evaluate_with_callbacks(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        callbacks: &mut CompensationCallbacks<'_>,
    ) -> EvaluationResult<DesignEvaluation> {
        validate_samples(samples)?;
        let started = Instant::now();
        let full_input = samples.ncols() == self.space.a_indices.len() + self.space.b_indices.len();
        let (a_samples, current_b) = if full_input && self.options.accept_full_space_samples {
            (
                samples.select(Axis(1), &self.space.a_indices),
                Some(samples.select(Axis(1), &self.space.b_indices)),
            )
        } else if samples.ncols() == self.space.a_indices.len() {
            (samples.to_owned(), None)
        } else {
            return Err(DesignOptError::InvalidInput(
                "compensation requires A-space rows or explicitly enabled full-space rows".into(),
            )
            .into());
        };
        for a in a_samples.rows() {
            self.space.validate_a(a)?;
        }
        if self.options.use_current
            && let Some(current) = &current_b
        {
            for b in current.rows() {
                validate_b(b, &self.space.b_bounds)?;
            }
        }
        let (path_order, path_distance, path_metric) = compensation_path(
            a_samples.view(),
            &self.options.path,
            &self.options.distance,
            &mut callbacks.distance,
        )?;
        let witness_box = if self.options.normalize_witness_dimensions && a_samples.nrows() > 0 {
            let (lower, upper) =
                if let (Some(lower), Some(upper)) = (self.space.a_lower(), self.space.a_upper()) {
                    (lower, upper)
                } else {
                    let mut lower = a_samples.row(0).to_owned();
                    let mut upper = lower.clone();
                    for row in a_samples.rows() {
                        for column in 0..row.len() {
                            lower[column] = lower[column].min(row[column]);
                            upper[column] = upper[column].max(row[column]);
                        }
                    }
                    for full in &self.cached_designs {
                        for (column, &index) in self.space.a_indices.iter().enumerate() {
                            lower[column] = lower[column].min(full[index]);
                            upper[column] = upper[column].max(full[index]);
                        }
                    }
                    (lower, upper)
                };
            Some(DesignBox::new(lower, upper)?)
        } else {
            None
        };
        let retention = self.options.retention;
        let mut diagnostics = CompensationDiagnostics {
            model_work: ModelWorkSummary::default(),
            elapsed_seconds: 0.0,
            completed: false,
            search_policy: self.options.search.clone(),
            selection_policy: self.options.selection_policy,
            distance_policy: self.options.distance.clone(),
            path_metric: path_metric.as_ref().map(|metric| metric.metric().clone()),
            closest_metric: None,
            custom_distance: callbacks.distance.is_some(),
            optimizer: std::any::type_name::<O>().into(),
            samples: (0..samples.nrows())
                .map(|_| CompensationSampleDiagnostics {
                    number_of_evaluations: 0,
                    status: CompensationRowStatus::NotProcessed,
                    final_evaluation_source: None,
                    b_space_selected: None,
                    performance_score: None,
                    number_initial_evaluations: retention.initial_counts.then_some(0),
                    base_evaluation_records_optimization: retention.base_evaluations.then(Vec::new),
                    search_outputs: retention.searches.then(Vec::new),
                    solver_evidence: retention.searches.then(Vec::new),
                    selected_evaluation: None,
                })
                .collect(),
            a_space_path_order: retention.path.then_some(path_order.clone()),
            a_space_path_distance: retention.path.then_some(path_distance),
        };
        let mut selected: Vec<Option<CompensationCandidate>> = vec![None; samples.nrows()];
        let mut cached = self.cached_designs.clone();
        let operation = context.with_operation(self.options.model_work, |context| {
            if samples.nrows() == 0 {
                let widths = self.options.requirement_widths.or(self.observed_widths).ok_or_else(|| {
                    DesignOptError::InvalidInput("empty compensation evaluation requires declared or previously observed requirement widths".into())
                })?;
                return Ok(DesignEvaluation::new(Array2::zeros((0, widths.0)), Array2::zeros((0, widths.1)))?);
            }
            for &row in &path_order {
                let a = a_samples.row(row);
                let (starts, metric) = compensation_starts(&self.space, &self.options, a, current_b.as_ref().map(|b| b.row(row)), &cached,
                    witness_box.as_ref(), &mut callbacks.distance)?;
                diagnostics.closest_metric = metric;
                let before = context.current_summary().total_rows;
                let mut best: Option<CompensationCandidate> = None;
                let mut initial_count = 0;
                let mut outputs = Vec::new();
                let mut base_records = Vec::new();
                let mut solver_evidence = Vec::new();
                let mut evaluation_cache: Vec<CompensationCandidate> = Vec::new();
                let row_result: EvaluationResult<CompensationCandidate> = (|| {
                    let objective_callback = |b: ArrayView1<'_, f64>| -> EvaluationResult<CompensationCandidate> {
                        validate_b(b, &self.space.b_bounds)?;
                        if !self.options.noisy_repeats
                            && let Some(candidate) = evaluation_cache.iter().find(|candidate| candidate.design.view() == b)
                        {
                            return Ok(candidate.clone());
                        }
                        let full = self.space.full_design(a, b)?;
                        let evaluation = self.base.evaluate_with_context(full.view().insert_axis(Axis(0)), context, WorkChannel::Base)?;
                        validate_evaluation_rows(&evaluation, 1)?;
                        let widths = requirement_widths(&evaluation);
                        if let Some(expected) = self.options.requirement_widths.or(self.observed_widths)
                            && expected != widths
                        {
                            return Err(DesignOptError::Evaluation("compensation model changed declared or observed requirement widths".into()).into());
                        }
                        self.observed_widths = Some(widths);
                        let candidate = self.options.scoring.candidate_with_scorers(b.to_owned(), evaluation, &mut callbacks.scorers)?;
                        if best.as_ref().is_none_or(|old| compare_selected_candidates(&candidate, old, self.options.selection_policy) == Ordering::Less) {
                            best = Some(candidate.clone());
                        }
                        if !self.options.noisy_repeats { evaluation_cache.push(candidate.clone()); }
                        Ok(candidate)
                    };
                    let mut objective = ConfiguredCompensationObjective {
                        callback: objective_callback, noisy: self.options.noisy_repeats,
                        physical_weights: self.options.scoring.physical_weights.clone(),
                    };
                    let mut initial = Vec::new();
                    let mut shortcut = false;
                    for start in starts {
                        let candidate = objective.evaluate(start.view())?;
                        initial_count += 1;
                        shortcut = candidate.satisfying && self.options.do_not_optimize_if_initial_is_valid;
                        initial.push(candidate);
                        if shortcut { break; }
                    }
                    if !shortcut {
                        initial.sort_by(|a, b| compare_selected_candidates(a, b, self.options.selection_policy));
                        let count = self.options.maximum_optimizations.unwrap_or(initial.len()).min(initial.len());
                        for candidate in initial.iter().take(count) {
                            let output = self.optimizer.optimize(&mut objective, candidate.design.view(), &self.space.b_bounds, &self.options.search)?;
                            validate_b(output.design.view(), &self.space.b_bounds)?;
                            // A custom result is only a proposal. Owned callback evidence decides its real deficits.
                            let proposed = output.design.clone();
                            outputs.push(output);
                            solver_evidence.push(self.optimizer.solver_evidence());
                            let verified = objective.evaluate(proposed.view())?;
                            if retention.base_evaluations {
                                base_records.push(CompensationBaseEvaluationRecord {
                                    design: self.space.full_design(a, proposed.view())?,
                                    performance_deficit: verified.evaluation.performance_deficit().clone(),
                                    physical_feasibility_deficit: verified.evaluation.physical_feasibility_deficit().clone(),
                                });
                            }
                            if verified.satisfying { break; }
                        }
                    }
                    // Release the callback's mutable borrow before selecting its best examined evidence.
                    drop(objective);
                    let mut chosen = best.clone().ok_or_else(|| DesignOptError::Evaluation("compensation produced no candidate evidence".into()))?;
                    if self.options.noisy_repeats {
                        let full = self.space.full_design(a, chosen.design.view())?;
                        let evaluation = self.base.evaluate_with_context(full.view().insert_axis(Axis(0)), context, WorkChannel::Base)?;
                        validate_evaluation_rows(&evaluation, 1)?;
                        if requirement_widths(&evaluation) != self.observed_widths.expect("candidate evidence established widths") {
                            return Err(DesignOptError::Evaluation("final compensation verification changed requirement widths".into()).into());
                        }
                        chosen = self.options.scoring.candidate_with_scorers(chosen.design, evaluation, &mut callbacks.scorers)?;
                    }
                    Ok(chosen)
                })();
                let record = &mut diagnostics.samples[row];
                record.number_of_evaluations = context.current_summary().total_rows - before;
                if retention.initial_counts { record.number_initial_evaluations = Some(initial_count); }
                if retention.searches { record.search_outputs = Some(outputs); }
                if retention.searches { record.solver_evidence = Some(solver_evidence); }
                if retention.base_evaluations { record.base_evaluation_records_optimization = Some(base_records); }
                let evidence = match row_result {
                    Ok(candidate) => Some(candidate),
                    Err(failure) => {
                        record.status = CompensationRowStatus::Incomplete;
                        selected[row] = best.clone();
                        if let Some(candidate) = &best { retain_compensation_candidate(record, candidate, retention, false); }
                        return Err(failure);
                    }
                };
                if let Some(candidate) = evidence {
                    record.status = CompensationRowStatus::Complete;
                    retain_compensation_candidate(record, &candidate, retention, self.options.noisy_repeats);
                    if candidate.satisfying || self.options.include_invalid_in_closest {
                        cached.push(self.space.full_design(a, candidate.design.view())?);
                    }
                    selected[row] = Some(candidate);
                }
            }
            combine_compensation_rows(&selected)
        });
        let mut result = operation.result;
        if let Err(failure) = &mut result
            && let Some(partial) = compensation_partial(&selected, &diagnostics.samples)?
        {
            failure.partial_evidence.push(partial);
        }
        diagnostics.model_work = operation.model_work;
        diagnostics.completed = result.is_ok();
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        if diagnostics.completed && self.options.append_new_closest {
            if !self.options.noisy_repeats {
                let mut unique = Vec::with_capacity(cached.len());
                for design in cached {
                    if !unique.contains(&design) {
                        unique.push(design);
                    }
                }
                cached = unique;
            }
            if let Some(maximum) = self.options.maximum_cached_designs {
                let discarded = cached.len().saturating_sub(maximum);
                cached.drain(..discarded);
            }
            self.cached_designs = cached;
        }
        self.diagnostics = Some(diagnostics);
        result
    }
}

impl<E: WorkEvaluator, O: CompensationOptimizer> WorkEvaluator for CompensationEvaluator<E, O> {
    /// Evaluate with configured built-in scores and distances, sharing every enclosing actual-leaf work cap.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        _channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        self.evaluate_with_callbacks(samples, context, &mut CompensationCallbacks::default())
    }
}

/// Borrowed contextual compensation evaluator with mutable custom scores and distance geometry.
pub struct CompensationCallbackEvaluator<'a, 'c, E, O> {
    evaluator: &'a mut CompensationEvaluator<E, O>,
    callbacks: CompensationCallbacks<'c>,
}

impl<E: WorkEvaluator, O: CompensationOptimizer> WorkEvaluator
    for CompensationCallbackEvaluator<'_, '_, E, O>
{
    /// Pass finite rows, shared leaf-work accounting, and the owned callback references into compensation.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        _channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        self.evaluator
            .evaluate_with_callbacks(samples, context, &mut self.callbacks)
    }
}

impl<E: WorkEvaluator, O: CompensationOptimizer> DesignEvaluator
    for CompensationCallbackEvaluator<'_, '_, E, O>
{
    /// Evaluate finite rows with custom callbacks and a fresh root context, preserving this adapter's own work limit.
    /// Use the contextual trait to retain typed work-limit termination and share an enclosing run cap.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.evaluate_with_context(samples, &mut ModelWorkContext::default(), WorkChannel::Base)
            .map_err(EvaluationFailure::into_core_error)
    }
}

impl<E: WorkEvaluator, O: CompensationOptimizer> DesignEvaluator for CompensationEvaluator<E, O> {
    /// Compensate rows with a fresh unlimited root context and this evaluator's per-call actual-model limit.
    /// Use the contextual trait for typed work-limit termination and an enclosing optimizer's persistent cap.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.evaluate_with_context(samples, &mut ModelWorkContext::default(), WorkChannel::Base)
            .map_err(EvaluationFailure::into_core_error)
    }
}

/// Check one finite B vector against its inclusive controllable bounds.
fn validate_b(b: ArrayView1<'_, f64>, bounds: &DesignBox) -> Result<()> {
    if b.len() != bounds.dimension()
        || b.iter().enumerate().any(|(index, value)| {
            !value.is_finite() || *value < bounds.lower()[index] || *value > bounds.upper()[index]
        })
    {
        return Err(DesignOptError::InvalidInput(
            "B design requires finite values inside the controllable bounds".into(),
        ));
    }
    Ok(())
}

/// Rank actual evidence by satisfaction and physical feasibility, then the explicitly chosen infeasible-witness policy.
/// Equal rank preserves earlier evidence. Performance ranking remains the default. Score signs do not own satisfaction.
fn compare_selected_candidates(
    a: &CompensationCandidate,
    b: &CompensationCandidate,
    policy: CompensationSelectionPolicy,
) -> Ordering {
    (!a.satisfying)
        .cmp(&!b.satisfying)
        .then_with(|| (!a.physically_feasible).cmp(&!b.physically_feasible))
        .then_with(|| {
            if policy == CompensationSelectionPolicy::PhysicalViolationThenPerformance
                && !a.physically_feasible
                && !b.physically_feasible
            {
                a.physical_score.total_cmp(&b.physical_score)
            } else {
                Ordering::Equal
            }
        })
        .then_with(|| a.score.total_cmp(&b.score))
}

/// Rank native poll candidates with physical violation reduction before performance when neither is physically feasible.
fn compare_search_candidates(a: &CompensationCandidate, b: &CompensationCandidate) -> Ordering {
    compare_selected_candidates(
        a,
        b,
        CompensationSelectionPolicy::PhysicalViolationThenPerformance,
    )
}

/// Convert a finite bounded coordinate to its unit interval without overflowing opposite-sign bound differences.
fn unit_coordinate(value: f64, lower: f64, upper: f64) -> f64 {
    if lower == upper {
        return 0.0;
    }
    let width = upper - lower;
    if width.is_finite() {
        ((value - lower) / width).clamp(0.0, 1.0)
    } else {
        ((value * 0.5 - lower * 0.5) / (upper * 0.5 - lower * 0.5)).clamp(0.0, 1.0)
    }
}

/// Interpolate finite ordered bounds with a fraction in `[0,1]`, preserving exact endpoints and fixed coordinates.
fn interpolate_coordinate(lower: f64, upper: f64, fraction: f64) -> f64 {
    if lower == upper || fraction == 0.0 {
        lower
    } else if fraction == 1.0 {
        upper
    } else {
        (lower * (1.0 - fraction) + upper * fraction).clamp(lower, upper)
    }
}

/// Construct nearby, current, given, additional, and center starts, removing deterministic duplicates.
/// Return starts and the latest witness-only prepared metric. Fixed normalized coordinates become zero.
fn compensation_starts(
    space: &CompensationSpace,
    options: &CompensationOptions,
    a: ArrayView1<'_, f64>,
    current: Option<ArrayView1<'_, f64>>,
    cached: &[Array1<f64>],
    normalization_box: Option<&DesignBox>,
    custom: &mut Option<&mut dyn CompensationDistance>,
) -> Result<(Vec<Array1<f64>>, Option<DistanceMetric>)> {
    let mut starts = Vec::new();
    let mut observed_metric = None;
    let count = options
        .maximum_closest
        .unwrap_or(cached.len())
        .min(cached.len());
    if options.use_closest && count > 0 {
        let indices = if cached.len() == 1 {
            vec![0]
        } else {
            let mut witnesses = Array2::from_shape_fn((cached.len(), a.len()), |(row, column)| {
                cached[row][space.a_indices[column]]
            });
            let mut query = a.to_owned().insert_axis(Axis(0));
            if let Some(bounds) = normalization_box {
                witnesses = bounds.unit_coordinates(witnesses.view())?;
                query = bounds.unit_coordinates(query.view())?;
                for column in 0..a.len() {
                    if bounds.lower()[column] == bounds.upper()[column] {
                        witnesses.column_mut(column).fill(0.0);
                        query[[0, column]] = 0.0;
                    }
                }
            }
            let metric =
                prepare_compensation_metric(witnesses.view(), &options.distance, custom.is_some())?;
            observed_metric = metric.as_ref().map(|prepared| prepared.metric().clone());
            let mut distances = (0..cached.len())
                .map(|row| {
                    Ok((
                        row,
                        compensation_distance(
                            metric.as_ref(),
                            custom,
                            query.row(0),
                            witnesses.row(row),
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            distances.sort_by(|first, second| first.1.total_cmp(&second.1));
            distances
                .into_iter()
                .take(count)
                .map(|(index, _)| index)
                .collect()
        };
        starts.extend(
            indices
                .into_iter()
                .map(|index| cached[index].select(Axis(0), &space.b_indices)),
        );
    }
    if options.use_current
        && let Some(current) = current
    {
        starts.push(current.to_owned());
    }
    if options.use_given_initial
        && let Some(initial) = &options.initial_design
    {
        starts.push(initial.clone());
    }
    if options.use_additional {
        starts.extend(options.additional_starts.iter().cloned());
    }
    if options.use_center {
        starts.push(Array1::from_iter(
            space
                .b_bounds
                .lower()
                .iter()
                .zip(space.b_bounds.upper())
                .map(|(&lower, &upper)| lower / 2.0 + upper / 2.0),
        ));
    }
    let mut unique = Vec::new();
    for start in starts {
        validate_b(start.view(), &space.b_bounds)?;
        if options.noisy_repeats || !unique.contains(&start) {
            unique.push(start);
        }
    }
    if unique.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "no enabled B-space initial design is available".into(),
        ));
    }
    Ok((unique, observed_metric))
}

/// Prepare shared-core geometry once from the complete comparison population, unless a custom callback overrides it.
fn prepare_compensation_metric(
    samples: ArrayView2<'_, f64>,
    policy: &CompensationDistancePolicy,
    custom: bool,
) -> Result<Option<PreparedDistanceMetric>> {
    if custom || samples.nrows() < 2 {
        return Ok(None);
    }
    Ok(Some(match policy {
        CompensationDistancePolicy::Supplied(metric) => {
            PreparedDistanceMetric::new(metric.clone(), samples.ncols())?
        }
        CompensationDistancePolicy::Pooled { metric } => {
            PreparedDistanceMetric::from_population(samples, *metric)?
        }
    }))
}

/// Compare one finite pair using fixed shared-core parameters or a mutable override, rejecting invalid custom results.
fn compensation_distance(
    metric: Option<&PreparedDistanceMetric>,
    custom: &mut Option<&mut dyn CompensationDistance>,
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
) -> Result<f64> {
    let distance = if let Some(callback) = custom {
        callback.distance(a, b)?
    } else {
        metric
            .expect("a comparison requires a prepared population metric")
            .distance(a, b)?
    };
    if !distance.is_finite() || distance < 0.0 {
        return Err(DesignOptError::Numerical(
            "custom compensation distance must be finite and nonnegative".into(),
        ));
    }
    // Both signs of zero represent the same distance, so stable ordering must preserve earlier evidence.
    Ok(if distance == 0.0 { 0.0 } else { distance })
}

/// Build input-order or configured-metric nearest-neighbor traversal with an explicit starting-row work cap.
/// Path entries index original input rows. Equal distances prefer the first remaining input row.
fn compensation_path(
    samples: ArrayView2<'_, f64>,
    policy: &CompensationPathPolicy,
    metric_policy: &CompensationDistancePolicy,
    custom: &mut Option<&mut dyn CompensationDistance>,
) -> Result<(Vec<usize>, Vec<f64>, Option<PreparedDistanceMetric>)> {
    if samples.nrows() == 0 {
        return Ok((Vec::new(), Vec::new(), None));
    }
    let (starts, normalize) = match policy {
        CompensationPathPolicy::InputOrder => {
            let metric = prepare_compensation_metric(samples, metric_policy, custom.is_some())?;
            let order: Vec<usize> = (0..samples.nrows()).collect();
            let mut distance = vec![0.0];
            for row in 1..samples.nrows() {
                distance.push(compensation_distance(
                    metric.as_ref(),
                    custom,
                    samples.row(row - 1),
                    samples.row(row),
                )?);
            }
            return Ok((order, distance, metric));
        }
        CompensationPathPolicy::NearestNeighbor {
            starts,
            maximum_starts,
            normalize,
        } => {
            let count = starts.unwrap_or(samples.nrows()).min(samples.nrows());
            if count == 0 || count > *maximum_starts {
                return Err(DesignOptError::InvalidInput(
                    "requested A-space path starts exceed the configured positive cap".into(),
                ));
            }
            (count, *normalize)
        }
    };
    let mut coordinates = samples.to_owned();
    if normalize {
        for column in 0..samples.ncols() {
            let lower = samples
                .column(column)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let upper = samples
                .column(column)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            for value in coordinates.column_mut(column) {
                *value = unit_coordinate(*value, lower, upper);
            }
        }
    }
    let metric = prepare_compensation_metric(coordinates.view(), metric_policy, custom.is_some())?;
    let mut best = None;
    let mut best_maximum = f64::INFINITY;
    for initial in 0..starts {
        let mut remaining = vec![true; samples.nrows()];
        remaining[initial] = false;
        let mut order = vec![initial];
        let mut distances = vec![0.0_f64];
        while order.len() < samples.nrows() {
            let current = *order.last().expect("path has a starting row");
            let mut nearest: Option<(usize, f64)> = None;
            for (candidate, &unvisited) in remaining.iter().enumerate() {
                if unvisited {
                    let distance = compensation_distance(
                        metric.as_ref(),
                        custom,
                        coordinates.row(current),
                        coordinates.row(candidate),
                    )?;
                    if nearest.is_none_or(|old| distance < old.1) {
                        nearest = Some((candidate, distance));
                    }
                }
            }
            let (next, distance) = nearest.expect("an unvisited row exists");
            remaining[next] = false;
            order.push(next);
            distances.push(distance);
        }
        let maximum = distances.iter().copied().fold(0.0, f64::max);
        if maximum < best_maximum {
            best_maximum = maximum;
            best = Some((order, distances));
        }
    }
    let (order, distances) = best.expect("at least one finite path was constructed");
    Ok((order, distances, metric))
}

/// Copy independently enabled candidate fields without changing work counters or numerical evidence.
fn retain_compensation_candidate(
    record: &mut CompensationSampleDiagnostics,
    candidate: &CompensationCandidate,
    retention: CompensationRetention,
    fresh: bool,
) {
    record.final_evaluation_source = Some(if fresh {
        CompensationEvidenceSource::FreshFinalVerification
    } else {
        CompensationEvidenceSource::OwnedModelEvaluation
    });
    if retention.designs {
        record.b_space_selected = Some(candidate.design.clone());
    }
    if retention.scores {
        record.performance_score = Some(candidate.score);
    }
    if retention.evaluations {
        record.selected_evaluation = Some(candidate.evaluation.clone());
    }
}

/// Join selected actual deficit rows in input order. Missing rows return an error instead of fabricated deficits.
fn combine_compensation_rows(
    selected: &[Option<CompensationCandidate>],
) -> EvaluationResult<DesignEvaluation> {
    let first = selected
        .iter()
        .flatten()
        .next()
        .ok_or_else(|| DesignOptError::Evaluation("no compensation evidence exists".into()))?;
    let widths = requirement_widths(&first.evaluation);
    let mut performance = Array2::zeros((selected.len(), widths.0));
    let mut physical = Array2::zeros((selected.len(), widths.1));
    for (row, candidate) in selected.iter().enumerate() {
        let candidate = candidate.as_ref().ok_or_else(|| {
            DesignOptError::Evaluation("a compensation input row has no selected evidence".into())
        })?;
        performance
            .row_mut(row)
            .assign(&candidate.evaluation.performance_deficit().row(0));
        physical
            .row_mut(row)
            .assign(&candidate.evaluation.physical_feasibility_deficit().row(0));
    }
    Ok(DesignEvaluation::new(performance, physical)?)
}

/// Retain only observed compensation rows, together with original indices and completed-policy flags.
fn compensation_partial(
    selected: &[Option<CompensationCandidate>],
    records: &[CompensationSampleDiagnostics],
) -> EvaluationResult<Option<PartialEvaluation>> {
    let indices: Vec<usize> = selected
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| candidate.is_some().then_some(index))
        .collect();
    if indices.is_empty() {
        return Ok(None);
    }
    let observed: Vec<Option<CompensationCandidate>> = indices
        .iter()
        .map(|&index| selected[index].clone())
        .collect();
    Ok(Some(PartialEvaluation {
        adapter: "compensation".into(),
        sample_indices: indices.clone(),
        evaluation: combine_compensation_rows(&observed)?,
        finalized: indices
            .iter()
            .map(|&index| records[index].status == CompensationRowStatus::Complete)
            .collect(),
    }))
}

/// Return the performance and physical requirement column counts, including zero widths.
fn requirement_widths(evaluation: &DesignEvaluation) -> (usize, usize) {
    (
        evaluation.performance_deficit().ncols(),
        evaluation.physical_feasibility_deficit().ncols(),
    )
}

/// Test explicit model rejection in either requirement group for one existing row.
fn rejected_row(evaluation: &DesignEvaluation, row: usize) -> bool {
    evaluation
        .performance_deficit()
        .row(row)
        .iter()
        .chain(evaluation.physical_feasibility_deficit().row(row).iter())
        .any(|value| *value == f64::INFINITY)
}
