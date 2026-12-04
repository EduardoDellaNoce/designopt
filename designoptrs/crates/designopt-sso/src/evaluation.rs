//! Native prediction, multi-fidelity, and compensation evaluation adapters.
//! Nonpositive deficits satisfy requirements. Positive infinity rejects model evidence.
//! Negative infinity disables a requirement. Missing evidence is never a zero deficit.
//!
//! Each adapter is a `DesignEvaluator`, so box and component runs use it as an ordinary model.
//! Budgets count logical designs. Each adapter reports its own model rows in its diagnostics,
//! which it also attaches to the returned evaluation as metadata.
//!
//! Prediction. `PredictionGroup` converts predicted response measures to deficits with the shared core
//! `DeficitConversionPolicy`. Conversion scales must not depend on the current random batch, or the
//! requirements of one design would change between batches. Observed-batch normalization is therefore
//! rejected; estimate scales from fixed training data and supply them explicitly. A `PredictionRange`
//! summarizes where training data exists. It does not prove accuracy between observations.
//! A row outside the range gets positive infinity before prediction, which also overrides inactive requirements.
//!
//! Multi-fidelity. The approximate model evaluates every row. A decision callback selects the rows that
//! need the detailed model, and any approximate rejection forces that replacement, because a rejected
//! approximation is no estimate. `PhysicalFidelityPolicy` decides whether unselected rows keep their
//! approximate physical deficits. `ScoreThresholdDecision` selects rows whose score falls in a calibrated band.
//! An absence of observed calibration errors does not establish accuracy on untested designs.
//!
//! Compensation. The A-space holds the early-decision variables and the B-space the late-decision
//! (compensation) variables. For each A-space row, `CompensationEvaluator` searches the B-space:
//!
//! 1. Build the enabled nearby, current, given, additional, and center B-space starts, in that order.
//!    Remove identical deterministic starts.
//! 2. Evaluate the starts at the current A-space design and keep the best as the incumbent.
//!    Old deficits of another A-space design are never reused, because the model changes with the A-space.
//! 3. Unless a valid start ends the row, refine the ranked starts with the optimizer, up to `maximum_optimizations`.
//! 4. Evaluate each returned proposal with the base model. It replaces the incumbent only when it ranks better,
//!    and the first valid proposal ends the row.
//!
//! Only evaluated starts and verified proposals can be selected. A solver trial point cannot, so a solver
//! cannot substitute claimed deficits for real model evidence. Both selection policies rank validity first
//! and physical feasibility second. A greedy nearest-neighbor path through the A-space rows makes earlier
//! selected designs good warm starts for nearby rows. The default native optimizer is sequential quadratic
//! programming with the physical deficits as inequality constraints. A returned violation means that the
//! search found no valid design. It does not prove that compensation is impossible.
//!
//! ```rust
//! use designopt_core::{DesignEvaluation, DesignEvaluator};
//! use designopt_sso::evaluation::*;
//! use ndarray::{Array2, ArrayView2, array};
//!
//! # fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
//! // Performance is good when the B-space value nearly cancels the A-space value.
//! let base = |x: ArrayView2<'_, f64>| {
//!     let performance = Array2::from_shape_fn((x.nrows(), 1), |(row, _)| {
//!         (x[(row, 0)] + x[(row, 1)]).abs() - 0.01
//!     });
//!     DesignEvaluation::new(performance, Array2::zeros((x.nrows(), 0)))
//! };
//! let space = CompensationSpace::new(vec![true, false], array![-2.0], array![2.0])?;
//! let options = CompensationOptions {
//!     retention: CompensationRetention { designs: true, ..CompensationRetention::default() },
//!     ..CompensationOptions::default()
//! };
//! let mut model = CompensationEvaluator::new(base, space, options)?;
//! let evaluation = model.evaluate(array![[1.0]].view())?;
//! assert!(evaluation.performance_deficit()[(0, 0)] <= 0.0);
//! let b: f64 = model.diagnostics().unwrap().samples[0].b_space_selected.as_ref().unwrap()[0];
//! assert!((1.0 + b).abs() <= 0.01);
//! # Ok(())
//! # }
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_quadratic_programming,
};
use designopt_point::{OptimizationStatus, PointBounds};
use std::{
    cell::RefCell,
    cmp::Ordering,
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Instant,
};

use crate::LabelScorers;
use designopt_core::{
    DeficitConversionPolicy, DeficitScore, DeficitScoringPolicy, DesignBox, DesignEvaluation,
    DesignEvaluator, DesignOptError, DistanceMetric, EvaluationMetadata, PreparedDeficitConversion,
    PreparedDistanceMetric, Result, StatisticalDistance, measure_to_deficit,
    score_deficits_with_callbacks, score_deficits_with_policy,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

/// Reject nonfinite design coordinates before model work or decision callbacks.
fn validate_samples(samples: ArrayView2<'_, f64>) -> Result<()> {
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "design samples must be finite".into(),
        ));
    }
    Ok(())
}

/// Return a hash key of one finite vector that matches exactly when the vectors compare equal with `==`.
///
/// Each value contributes its bit pattern, with negative zero mapped to positive zero, because `==`
/// treats both zeros as equal. Finite values with equal bits are equal, and NaN cannot occur here.
/// A key lookup therefore finds the same stored vector as a linear scan with `==`.
fn exact_value_key(values: ArrayView1<'_, f64>) -> Vec<u64> {
    values
        .iter()
        .map(|&value| if value == 0.0 { 0 } else { value.to_bits() })
        .collect()
}

/// Require one returned deficit row per requested input row, without changing deficit signals.
fn validate_evaluation_rows(evaluation: &DesignEvaluation, rows: usize) -> Result<()> {
    if evaluation.n_samples() != rows {
        return Err(DesignOptError::Evaluation(
            "evaluator returned a different sample row count".into(),
        ));
    }
    Ok(())
}

/// Physical evidence policy for rows that the uncertainty decision does not select.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PhysicalFidelityPolicy {
    /// Keep low-fidelity physical deficits for unselected rows. Default.
    /// Only selected rows and rejected rows reach high fidelity, so the low model saves detailed-model rows.
    /// The physical labels of unselected rows then depend on the accuracy of the low model.
    #[default]
    TrustLowFidelity,
    /// Evaluate every row with high fidelity when physical requirements exist. Only selected rows replace performance.
    /// This costs one high-fidelity row per design, and a returned row can mix the two fidelities.
    VerifyAll,
}

/// Decision callback that selects the rows that need the detailed model.
///
/// Closures with the signature of [`FidelityDecision::select`] implement it. [`ScoreThresholdDecision`] is the
/// built-in decision.
pub trait FidelityDecision {
    /// Return one flag per finite input row, from the aligned complete low-fidelity deficits.
    ///
    /// `true` requests high-fidelity performance and physical evidence for that row.
    ///
    /// # Errors
    ///
    /// Any error of the decision. The evaluator returns it unchanged.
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
    /// Call the closure.
    fn select(
        &mut self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
    ) -> Result<Array1<bool>> {
        self(samples, low)
    }
}

/// Row counts and optional row evidence from the latest multi-fidelity call.
#[derive(Debug, Clone, Serialize)]
pub struct MultiFidelityDiagnostics {
    /// Rows submitted to the low-fidelity evaluator in this call.
    pub low_rows: usize,
    /// Rows submitted to the high-fidelity evaluator in this call.
    pub high_rows: usize,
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

/// Evaluator metadata that `MultiFidelityEvaluator` attaches to every returned evaluation.
///
/// The decision callback receives the low-fidelity evaluation with its metadata. The returned evaluation then
/// holds this record as its `EvaluationMetadata`, so a run that retains evaluator metadata keeps the member
/// metadata of both fidelities.
#[derive(Debug, Clone, Serialize)]
pub struct MultiFidelityEvaluationMetadata {
    /// The performance selection, one flag per input row in input order: the decision mask OR the rows with
    /// positive infinity in a low-fidelity deficit group. An empty batch gives an empty mask. With
    /// `PhysicalFidelityPolicy::VerifyAll`, rows that reach high fidelity only for their physical deficits are not
    /// marked; `MultiFidelityDiagnostics::high_evaluated` shows them.
    pub is_uncertain: Array1<bool>,
    /// Metadata of the low-fidelity call, which evaluated every row, or `None` when the low evaluator attached none.
    #[serde(skip)]
    pub low_fidelity_evaluation_metadata: Option<EvaluationMetadata>,
    /// Metadata of the high-fidelity call, or `None` when no high call ran or the high evaluator attached none.
    /// With the default `TrustLowFidelity`, a high call runs exactly when a row is selected. With `VerifyAll` and
    /// physical requirements, it runs for every row of a nonempty batch, also without a selected row.
    #[serde(skip)]
    pub high_fidelity_evaluation_metadata: Option<EvaluationMetadata>,
}

/// Multi-fidelity evaluator: an approximate model with detailed replacements of the selected rows.
///
/// A rejection of the approximate model in either deficit group always forces the detailed replacement.
/// [`PhysicalFidelityPolicy`] decides the physical evidence of unselected rows. Every returned evaluation
/// carries a [`MultiFidelityEvaluationMetadata`] record as its metadata.
pub struct MultiFidelityEvaluator<L, H, D> {
    low: L,
    high: H,
    decision: D,
    physical_policy: PhysicalFidelityPolicy,
    retain_evaluations: bool,
    diagnostics: Option<MultiFidelityDiagnostics>,
}

impl<L, H, D> MultiFidelityEvaluator<L, H, D> {
    /// Own the low-fidelity and high-fidelity evaluators and the decision callback.
    ///
    /// The physical policy starts at `TrustLowFidelity`, and evaluation retention starts disabled.
    pub fn new(low: L, high: H, decision: D) -> Self {
        Self {
            low,
            high,
            decision,
            physical_policy: PhysicalFidelityPolicy::TrustLowFidelity,
            retain_evaluations: false,
            diagnostics: None,
        }
    }

    /// Set the physical evidence policy. `VerifyAll` costs high-fidelity rows and can change physical labels.
    pub fn set_physical_policy(&mut self, policy: PhysicalFidelityPolicy) {
        self.physical_policy = policy;
    }

    /// Enable or disable copies of the low and high results and masks in the latest diagnostics.
    ///
    /// Counts and timing remain available without the copies.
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

impl<L: DesignEvaluator, H: DesignEvaluator, D: FidelityDecision> DesignEvaluator
    for MultiFidelityEvaluator<L, H, D>
{
    /// Evaluate finite rows with the low model, then replace both deficit groups of the rows that need high fidelity.
    ///
    /// Rows with positive infinity in either low group always need it. The output holds one row per input row,
    /// in input order, and its rows mix fidelities by design. The metadata holds the selection mask and the
    /// metadata of both member calls, also for an empty batch and a batch without a high call.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for nonfinite rows and for a decision with another row count. `Evaluation` for model
    /// output with another row count, and for low and high deficit groups of different widths. Every model and
    /// decision error, unchanged; the diagnostics then keep the row counts.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        validate_samples(samples)?;
        let started = Instant::now();
        let mut diagnostics = MultiFidelityDiagnostics {
            low_rows: samples.nrows(),
            high_rows: 0,
            elapsed_seconds: 0.0,
            completed: false,
            physical_policy: self.physical_policy,
            performance_selected: None,
            high_evaluated: None,
            low_evaluation: None,
            high_evaluation: None,
        };
        let result = (|| {
            let low = self.low.evaluate(samples)?;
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
                ));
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
            let low_metadata = low.metadata().cloned();
            if indices.is_empty() {
                let metadata = MultiFidelityEvaluationMetadata {
                    is_uncertain: selected,
                    low_fidelity_evaluation_metadata: low_metadata,
                    high_fidelity_evaluation_metadata: None,
                };
                return Ok(low.with_metadata(Some(EvaluationMetadata::new(metadata))));
            }
            let high_samples = samples.select(Axis(0), &indices);
            diagnostics.high_rows = indices.len();
            let high = self.high.evaluate(high_samples.view())?;
            validate_evaluation_rows(&high, indices.len())?;
            if requirement_widths(&low) != requirement_widths(&high) {
                return Err(DesignOptError::Evaluation(
                    "high- and low-fidelity deficit groups must have equal widths".into(),
                ));
            }
            let high_metadata = high.metadata().cloned();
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
            let metadata = MultiFidelityEvaluationMetadata {
                is_uncertain: selected,
                low_fidelity_evaluation_metadata: low_metadata,
                high_fidelity_evaluation_metadata: high_metadata,
            };
            Ok(DesignEvaluation::new(performance, physical)?
                .with_metadata(Some(EvaluationMetadata::new(metadata))))
        })();
        diagnostics.completed = result.is_ok();
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        self.diagnostics = Some(diagnostics);
        result
    }
}

/// Calibration evidence of the uncertainty band of one deficit group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CalibrationEvidence {
    /// No explicit calibration statement. An absent interval disables this group. Default.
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

/// Inclusive uncertainty score band of one deficit group.
///
/// A row is uncertain when its aggregate score lies inside the band. The default band disables the group.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScoreThreshold {
    /// Inclusive lower and upper aggregate-score bounds. Signed infinities are valid. `None` disables the band,
    /// unless `calibration` selects every row.
    /// Default: `None`.
    pub interval: Option<(f64, f64)>,
    /// Positive finite weights, one scalar or one per requirement. `None` weighs every requirement equally.
    /// Default: `None`.
    pub weights: Option<Array1<f64>>,
    /// Shared core good-design and bad-design score policies. Default: `DeficitScoringPolicy::default()`.
    pub scoring: DeficitScoringPolicy,
    /// Explicit calibration evidence and no-error trust choice. Default: [`CalibrationEvidence::Unspecified`].
    pub calibration: CalibrationEvidence,
}

impl ScoreThreshold {
    /// Construct a symmetric inclusive score band `[-half_width, half_width]` with default scoring.
    ///
    /// Positive infinity selects all finite or infinite scores.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `half_width` is negative or NaN.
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

    /// Select the rows whose scores lie in this inclusive band, one flag per deficit row.
    ///
    /// Conservative calibration evidence selects every row, but still validates the interval, the weights, and a
    /// nonempty requirement width.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid interval or weights, a calibration that needs an interval without one, and
    /// NaN deficits.
    pub fn select(&self, deficits: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
        self.select_with_callbacks(deficits, None, None)
    }

    /// Run [`Self::select`] with custom good and bad scorers. Labels still come from the deficit signs.
    ///
    /// Disabled and conservative bands validate their configuration without calling the scorers.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::select`], and every scorer error.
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

/// Built-in [`FidelityDecision`]: independent uncertainty bands of performance and physical requirements.
///
/// A row is selected when either enabled group score lies inside its band.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScoreThresholdDecision {
    /// Performance uncertainty band. A band without interval and calibration statement disables this group.
    pub performance: ScoreThreshold,
    /// Physical uncertainty band. A band without interval and calibration statement disables this group.
    pub physical: ScoreThreshold,
}

impl ScoreThresholdDecision {
    /// Select the rows of either group band with custom score callbacks and aligned finite design rows.
    ///
    /// A positive-infinity rejection bypasses custom scoring; the multi-fidelity evaluator forces its detailed
    /// model for such rows anyway.
    ///
    /// # Errors
    ///
    /// The errors of [`ScoreThreshold::select_with_callbacks`] for each group.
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

/// Policy when no training row satisfies the requirements of a predicted response group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmptyPredictionRangePolicy {
    /// Report missing trusted evidence as an input error. Default.
    #[default]
    Error,
    /// Explicitly reject every prediction, so a multi-fidelity adapter can use its detailed model.
    RejectAll,
}

/// Design domain in which predictions are trusted.
///
/// A training box is empirical evidence, not an accuracy certificate. A row outside the range is not
/// predicted; its measures and deficits are positive infinity.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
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
    ///
    /// # Errors
    ///
    /// `InvalidInput` for bounds of different or zero width and for NaN.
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

    /// Derive an inclusive coordinate box from the training designs whose converted measures satisfy every
    /// requirement.
    ///
    /// The conversion is the shared core deficit conversion. With `RejectAll`, no satisfying row gives a range
    /// that rejects every prediction.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for training matrices with different or zero row counts or nonfinite values, for invalid
    /// conversion settings, and for no satisfying row under the default policy.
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

/// Prediction callback. It accepts finite design rows and returns one row of response measures per design.
pub type PredictionCallback<'a> =
    dyn for<'s> FnMut(ArrayView2<'s, f64>) -> Result<Array2<f64>> + 'a;

enum PredictionSource<'a> {
    Model(Box<PredictionCallback<'a>>),
    Deficit(Array1<f64>),
}

/// Aligned deficits, predicted measures, and an optional trusted-row mask for one response group.
type PredictionGroupEvidence = (Array2<f64>, Array2<f64>, Option<Array1<bool>>);

/// One predicted response group: a predictor, its deficit conversion, and its trusted prediction range.
pub struct PredictionGroup<'a> {
    source: PredictionSource<'a>,
    conversion: PreparedDeficitConversion,
    range: PredictionRange,
}

impl<'a> PredictionGroup<'a> {
    /// Own a measure predictor with an explicit deficit conversion and trusted range.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid conversion settings, and for batch-dependent normalization, because random
    /// batches must not redefine requirement scales (see the [module documentation](self)).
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

    /// Return the same explicit deficits for every design, without a predictor.
    ///
    /// Empty defaults declare that this group has no requirements. Signed infinity keeps its rejection or
    /// inactive meaning.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `deficit` contains NaN.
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

/// Predicted measures and trusted-range masks of the latest successful call.
#[derive(Debug, Clone, Serialize)]
pub struct FastForwardDiagnostics {
    /// Performance measures; skipped predictions contain positive infinity.
    pub performance_measure: Array2<f64>,
    /// Physical measures; skipped predictions contain positive infinity.
    pub physical_feasibility_measure: Array2<f64>,
    /// Trusted performance rows, or `None` when no model or range applies.
    pub performance_prediction_range_valid: Option<Array1<bool>>,
    /// Trusted physical rows, or `None` when no model or range applies.
    pub physical_prediction_range_valid: Option<Array1<bool>>,
    /// Successful prediction and conversion time in seconds.
    pub elapsed_seconds: f64,
}

/// Prediction evaluator: separate performance and physical prediction groups as one [`DesignEvaluator`].
pub struct FastForwardEvaluator<'a> {
    performance: PredictionGroup<'a>,
    physical: PredictionGroup<'a>,
    retain_diagnostics: bool,
    diagnostics: Option<FastForwardDiagnostics>,
}

impl<'a> FastForwardEvaluator<'a> {
    /// Own the performance and physical prediction groups. Diagnostic retention starts disabled.
    pub fn new(performance: PredictionGroup<'a>, physical: PredictionGroup<'a>) -> Self {
        Self {
            performance,
            physical,
            retain_diagnostics: false,
            diagnostics: None,
        }
    }

    /// Enable retention of the measures and trust masks, or disable it and clear the retained evidence.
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
    /// Predict finite rows, convert the measures to deficits, and give untrusted rows positive infinity.
    ///
    /// Both output groups keep the row order. No unavailable quantity is filled with zero deficits.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for nonfinite rows. `Evaluation` for predictor output with another row count, nonfinite
    /// values, or another width than the training data. Every predictor and conversion error.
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

/// Partition full designs into A-space coordinates, which the caller fixes, and B-space coordinates, which compensate.
/// Both groups must be nonempty. B-space-only bounds leave the A-space domain explicitly unavailable.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSpace {
    a_indices: Vec<usize>,
    b_indices: Vec<usize>,
    b_bounds: DesignBox,
    full_bounds: Option<DesignBox>,
}

impl CompensationSpace {
    /// Construct a partition from a full-coordinate mask and paired finite bounds.
    ///
    /// `true` mask entries select A-space coordinates. The bounds cover either all coordinates or the B-space
    /// coordinates only.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty A-space or B-space, bounds of another width, and bounds that
    /// [`DesignBox::new`] rejects.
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

    /// Return finite inclusive B-space bounds, including fixed B-space coordinates.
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

    /// Map full-coordinate component groups to A-space coordinates, dropping B-space columns and emptied groups.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty group, a repeated index in a group, and an index outside the full design width.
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

    /// Assemble one full design from an A-space vector and a B-space vector.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a vector of the wrong width or with nonfinite values, a B-space vector outside the
    /// B-space bounds, and an A-space vector outside the full-design bounds when those bounds are available.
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

    /// Check one A-space vector against its dimension, finite domain, and available full-space bounds.
    fn validate_a(&self, a: ArrayView1<'_, f64>) -> Result<()> {
        if a.len() != self.a_indices.len() || a.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "A-space design requires finite values and the A-space width".into(),
            ));
        }
        if let Some(bounds) = &self.full_bounds
            && a.iter().zip(self.a_indices.iter()).any(|(&value, &index)| {
                value < bounds.lower()[index] || value > bounds.upper()[index]
            })
        {
            return Err(DesignOptError::InvalidInput(
                "A-space design lies outside the full-design bounds".into(),
            ));
        }
        Ok(())
    }
}

/// Shared core score policies used for compensation ranking and constrained search.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompensationScoring {
    /// Positive finite performance weights, scalar or one per performance requirement. `None` weighs every
    /// requirement equally. Default: `None`.
    pub performance_weights: Option<Array1<f64>>,
    /// Positive finite physical weights, scalar or one per physical requirement. `None` weighs every
    /// requirement equally. Default: `None`.
    pub physical_weights: Option<Array1<f64>>,
    /// Performance margin and violation scoring policies. Default: `DeficitScoringPolicy::default()`.
    pub performance_policy: DeficitScoringPolicy,
    /// Physical violation scoring for native feasibility recovery and optional physical-priority candidate selection.
    /// Default: `DeficitScoringPolicy::default()`.
    pub physical_policy: DeficitScoringPolicy,
}

/// One bounded B-space design with actual model evidence and derived ranking values.
/// Validity uses deficit signs. The score sign never changes the labels.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationCandidate {
    /// Compensation coordinates in B-space order.
    pub design: Array1<f64>,
    /// Actual one-row performance and physical deficits.
    pub evaluation: DesignEvaluation,
    /// Aggregate performance score; positive infinity means rejection in either group.
    pub score: f64,
    /// Aggregate physical score used for feasibility recovery during native polling.
    pub physical_score: f64,
    /// True only for a valid design: every performance and physical deficit is nonpositive.
    pub valid: bool,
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
    let valid = physically_feasible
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
        || candidate.valid != valid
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
    /// Derive the ranking and validity of one finite B-space design from its one-row evaluation.
    ///
    /// Signed infinity keeps its rejection or inactive meaning.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::candidate_with_scorers`].
    pub fn candidate(
        &self,
        design: Array1<f64>,
        evaluation: DesignEvaluation,
    ) -> Result<CompensationCandidate> {
        self.candidate_with_scorers(design, evaluation, &mut LabelScorers::default())
    }

    /// Run [`Self::candidate`] with custom good and bad score callbacks.
    ///
    /// A model rejection bypasses the custom scorers. The deficit signs alone decide validity and physical
    /// feasibility.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an evaluation that does not hold one row, nonfinite coordinates, and invalid weights.
    /// Score arithmetic failures and every scorer error.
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
                valid: false,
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
            valid: good[0] && feasible[0],
            physically_feasible: feasible[0],
        })
    }
}

/// Ordinary search stopping signals. No variant certifies a local or global minimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompensationSearchTermination {
    /// Every B-space coordinate was fixed by equal bounds, so no solver ran.
    FixedCoordinates,
    /// A supplied optimizer returned a design. The adapter still verifies that design with owned evidence.
    CustomReturned,
    /// The native constrained solver returned a proposal. Read separate solver evidence and actual selected deficits.
    NativeConstrained,
}

/// Solver-proposed B-space design. The compensation adapter independently resolves its actual model evidence.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSearchResult {
    /// Finite B-space coordinates inside the supplied bounds.
    pub design: Array1<f64>,
    /// Ordinary search stopping reason.
    pub termination: CompensationSearchTermination,
    /// Completed solver iterations, or the corresponding count supplied by a custom optimizer.
    pub iterations: usize,
}

/// A mutable one-design callback that owns domain checks and optional deterministic memoization.
pub trait CompensationObjective {
    /// Evaluate one bounded B-space vector at the current fixed A-space vector and return actual candidate evidence.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<CompensationCandidate>;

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
    F: for<'a> FnMut(ArrayView1<'a, f64>) -> Result<CompensationCandidate>,
{
    /// Invoke the mutable candidate callback without requiring universal thread safety.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<CompensationCandidate> {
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
    F: for<'a> FnMut(ArrayView1<'a, f64>) -> Result<CompensationCandidate>,
{
    /// Evaluate one B-space vector through the operation-owned model evidence and cache policy.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<CompensationCandidate> {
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
    /// Search from one bounded initial vector using the supplied candidate callback.
    /// Return a bounded B-space proposal or propagate a callback failure.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<CompensationSearchResult>;

    /// Return native solver evidence from the latest completed start, or `None` when this strategy has none.
    fn solver_evidence(&self) -> Option<CompensationSolverEvidence> {
        None
    }
}

/// Write the stable name of a point status. The point crate owns the status type and its names.
fn serialize_optimization_status<S: serde::Serializer>(
    status: &OptimizationStatus,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(status.as_str())
}

/// Actual native constrained stopping evidence, separate from the compensation adapter's selected actual deficits.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSolverEvidence {
    /// Qualified native result status. It does not certify a global optimum or infeasibility.
    #[serde(serialize_with = "serialize_optimization_status")]
    pub status: OptimizationStatus,
    /// Original algorithm status before final physical evidence qualification.
    #[serde(serialize_with = "serialize_optimization_status")]
    pub solver_status: OptimizationStatus,
    /// Whether the native solver's physical first-order checks passed.
    pub converged: bool,
    /// Final physical feasibility verdict under the supplied zero tolerances; None means required evidence is unavailable.
    pub feasible: Option<bool>,
    /// Whether final objective and constraint callbacks were checked. Deterministic evidence can be memoized.
    pub final_checked: bool,
    /// Attempted scalar callback invocations, separate from model rows.
    pub objective_calls: usize,
    /// Attempted residual callback invocations, separate from model rows.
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
}

/// Native sequential quadratic programming adapter for bounded compensation with explicit physical constraints.
/// It minimizes the configured actual performance score. Raw rejection and inactive requirements keep signed infinity.
/// Positive physical weights scale the constraints. One more unweighted inequality excludes a model rejection in
/// either group, so no finite objective placeholder can make rejected evidence feasible.
/// The B-space bound widths must be finite and representable. Rescale the B-space coordinates when finite
/// endpoints have an overflowing difference.
#[derive(Default)]
pub struct SequentialCompensationOptimizer {
    options: SequentialOptions,
    last_result: Option<ConstrainedOptimizationResult>,
}

impl SequentialCompensationOptimizer {
    /// Own the sequential solver options.
    ///
    /// # Errors
    ///
    /// The errors of [`SequentialOptions::validate`].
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

/// Share objective and constraint queries at the latest exact deterministic B-space point, retaining the first failure.
struct CompensationSolverCalls<'a> {
    objective: &'a mut dyn CompensationObjective,
    noisy: bool,
    cached: Option<CompensationCandidate>,
    failure: Option<DesignOptError>,
    widths: (usize, usize),
}

impl CompensationSolverCalls<'_> {
    /// Resolve actual candidate evidence, or return the first failure again without another model call.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<CompensationCandidate> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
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
                ));
            }
            Ok(candidate)
        });
        match observation {
            Ok(candidate) => {
                self.cached = Some(candidate.clone());
                Ok(candidate)
            }
            Err(failure) => {
                self.failure = Some(failure.clone());
                Err(failure)
            }
        }
    }
}

impl CompensationOptimizer for SequentialCompensationOptimizer {
    /// Solve bounded native quadratic models with original physical deficits as inequality residuals.
    /// A returned solver proposal still requires the enclosing adapter's actual verification.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<CompensationSearchResult> {
        self.last_result = None;
        validate_b(initial, bounds)?;
        self.options.validate()?;
        if bounds.lengths().iter().any(|width| !width.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "native sequential compensation requires finite representable B-space bound widths"
                    .into(),
            ));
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
            return Err(DesignOptError::InvalidInput("physical solver weights must be positive finite scalars or physical-requirement width".into()));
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
                        .get_or_insert_with(|| error.clone());
                }
                result
            };
            // The last residual is a rejection inequality, so this adapter selects rejection explicitly.
            let mut constraints = NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(width + 1, 0, 0.0)?,
            )?
            .with_rejection();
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

    /// Summarize original native stopping evidence without claiming that every compensation search found a valid design.
    fn solver_evidence(&self) -> Option<CompensationSolverEvidence> {
        self.last_result
            .as_ref()
            .map(|result| CompensationSolverEvidence {
                status: result.status,
                solver_status: result.solver_status,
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
            })
    }
}

impl<F> CompensationOptimizer for F
where
    F: for<'a> FnMut(
        &mut dyn CompensationObjective,
        ArrayView1<'a, f64>,
        &DesignBox,
    ) -> Result<CompensationSearchResult>,
{
    /// Invoke a native solver callback with owned candidate evidence and bounded coordinates.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<CompensationSearchResult> {
        self(objective, initial, bounds)
    }
}

/// A-space traversal policy. Greedy paths can improve nearby warm starts without proving smooth compensation.
///
/// Default: `NearestNeighbor { starts: Some(1), maximum_starts: 256, normalize: true }`, one normalized
/// path from input row zero. More starts can shorten the longest path segment, at the cost of more distance work.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompensationPathPolicy {
    /// Visit rows in their original input order.
    InputOrder,
    /// Try leading starting rows and select the greedy nearest-neighbor path with the smallest maximum segment.
    NearestNeighbor {
        /// Number of leading starting rows, at least 1. `None` tries every row. A count above the batch size
        /// tries every row.
        starts: Option<usize>,
        /// Hard cap on the number of tried starting rows, at least 1. A larger count, also from `starts` `None`
        /// on a larger batch, is an input error before any model work.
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
///
/// Every flag defaults to `false`. Retention copies data and changes no count, selection, or status.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CompensationRetention {
    /// Retain A traversal order and entering-segment distances.
    pub path: bool,
    /// Retain each selected B-space vector.
    pub designs: bool,
    /// Retain selected performance scores.
    pub scores: bool,
    /// Retain solver stopping reasons and proposed designs.
    pub searches: bool,
    /// Retain selected actual deficit rows separately from the returned evaluation.
    pub evaluations: bool,
    /// Retain the full design and actual deficits after each completed optimizer verification.
    /// This performs no additional model call. Failed or unverified optimizer proposals add no record.
    #[serde(default)]
    pub base_evaluations: bool,
}

/// Select examined compensation evidence after validity and physical-feasibility checks.
/// The default preserves performance ranking among infeasible witnesses. Neither policy proves infeasibility.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompensationSelectionPolicy {
    /// Prefer lower performance scores after validity and physical feasibility, including among infeasible candidates.
    /// Default.
    #[default]
    PerformanceScore,
    /// Among physically infeasible candidates, prefer lower physical violation scores before lower performance scores.
    /// This can select worse performance while retaining better evidence of progress toward physical feasibility.
    PhysicalViolationThenPerformance,
}

/// Shared-core distance preparation for path and nearby-start comparisons.
///
/// Default: `Supplied(DistanceMetric::Euclidean)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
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

/// Compare finite, equal-width A-space vectors with a mutable native distance function.
///
/// The compensation adapter asks for distances in batches: one query vector against a matrix of candidate rows.
/// The nearest-neighbor path makes one batch request per step, from the current row to every remaining row.
/// The nearby-start search makes one batch request per A-space row, from that row to every stored witness.
/// The input-order path makes one single-row request per consecutive pair.
pub trait CompensationDistance {
    /// Return a finite nonnegative distance. Path vectors can be normalized; nearby-start vectors follow
    /// `CompensationOptions::normalize_witness_dimensions`.
    fn distance(&mut self, first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Result<f64>;

    /// Return the distance from `query` to each row of `candidates`, in row order.
    ///
    /// `query` is one finite vector, and `candidates` is a finite matrix with one vector of the same width per row.
    /// The result holds one finite nonnegative distance per candidate row.
    ///
    /// The default calls `distance(query, row)` once per row, in row order. It stops at the first error,
    /// or at the first value that is not finite and nonnegative. It therefore makes the same calls and
    /// reports the same error as one pair comparison per candidate.
    /// Override it to answer a whole request in one call, for example across a language boundary.
    /// A stateful implementation then sees one call per request instead of one call per pair.
    ///
    /// # Errors
    ///
    /// `Numerical` for a distance that is not finite and nonnegative, and every error of `distance`.
    fn distance_batch(
        &mut self,
        query: ArrayView1<'_, f64>,
        candidates: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>> {
        let mut distances = Array1::zeros(candidates.nrows());
        for (candidate, distance) in candidates.rows().into_iter().zip(distances.iter_mut()) {
            *distance = checked_custom_distance(self.distance(query, candidate)?)?;
        }
        Ok(distances)
    }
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

/// Return a custom distance unchanged when it is finite and nonnegative, or a numerical error.
fn checked_custom_distance(distance: f64) -> Result<f64> {
    if !distance.is_finite() || distance < 0.0 {
        return Err(DesignOptError::Numerical(
            "custom compensation distance must be finite and nonnegative".into(),
        ));
    }
    Ok(distance)
}

/// Callback that derives the metadata of one start from the metadata of a batched base-evaluator call.
///
/// The arguments are the call metadata and the zero-based row of the start in that call. The result is the
/// metadata of that start, or `None` for a start without metadata. An error stops the row.
pub type StartBatchRowMetadata<'a> =
    dyn FnMut(&EvaluationMetadata, usize) -> Result<Option<EvaluationMetadata>> + 'a;

/// Optional scorer, distance, and metadata callbacks for one compensation call. The default has none.
#[derive(Default)]
pub struct CompensationCallbacks<'a> {
    /// Good and bad score callbacks for both deficit groups. Closures can keep their own typed options.
    pub scorers: LabelScorers<'a>,
    /// Custom metric that replaces the configured [`CompensationDistancePolicy`]. `None` keeps the policy.
    pub distance: Option<&'a mut dyn CompensationDistance>,
    /// Derive the metadata of each start from the metadata of a batched base call.
    ///
    /// With `CompensationOptions::batch_start_evaluation` (and `do_not_optimize_if_initial_is_valid = false`), one
    /// base call evaluates all starts of an A-space row. The metadata of that call describes the whole batch, not
    /// one start. This callback receives the call metadata and the zero-based row of one start in that call, and
    /// returns the metadata of that start. Each start candidate, and so a selected evaluation that came from a start,
    /// keeps the result. A call without metadata gives `None` without a callback call. Without this callback, a
    /// batched start has no metadata. One-row calls keep their own metadata and never call it.
    /// An error stops the row as a scorer error does. See [`StartBatchRowMetadata`].
    pub start_batch_row_metadata: Option<&'a mut StartBatchRowMetadata<'a>>,
}

/// Compensation work, start sources, search, selection, and retention choices.
///
/// Each field states its default. The default valid-start shortcut saves work, but it can select designs with
/// smaller margins than a search from every start.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompensationOptions {
    /// Given B-space start. A full-design start is reduced to the B-space at construction. Default: `None`.
    pub initial_design: Option<Array1<f64>>,
    /// Additional bounded B-space starts, in supplied order. Default: empty.
    pub additional_starts: Vec<Array1<f64>>,
    /// Try B-space coordinates of cached full designs, nearest A-space coordinates first. Default: `true`.
    pub use_closest: bool,
    /// Normalize nearby-start comparisons by the declared A-space bounds, or by the box of the first pooled
    /// A-space rows. Default: `true`.
    pub normalize_witness_dimensions: bool,
    /// Try the B-space coordinates of each input row when `accept_full_space_samples` is set. Default: `true`.
    pub use_current: bool,
    /// Try `initial_design`. Default: `true`.
    pub use_given_initial: bool,
    /// Try the midpoint of the finite B-space bounds. Default: `true`.
    pub use_center: bool,
    /// Try `additional_starts`. Default: `true`.
    pub use_additional: bool,
    /// Stop testing starts, and skip the solver, when one start is a valid design. Default: `true`.
    pub do_not_optimize_if_initial_is_valid: bool,
    /// Evaluate all starts of one A-space row in one base-evaluator call. Default: `false`.
    /// It applies only when `do_not_optimize_if_initial_is_valid` is false, because then every start is evaluated.
    /// The base evaluator must be row independent: each row of a call must get the deficits of a one-row call.
    /// Then the selected designs and the row counts stay the same, and the base receives one call per row
    /// instead of one call per start. A failing call charges all its rows to `number_of_evaluations`.
    #[serde(default)]
    pub batch_start_evaluation: bool,
    /// Solver-start cap per A-space row. `None` tries every ranked start until a valid design is found.
    /// Default: `None`.
    pub maximum_optimizations: Option<usize>,
    /// Cap of nearby cached starts per A-space row. `None` uses all cached designs. Default: `None`.
    pub maximum_closest: Option<usize>,
    /// Keep the selected designs in the nearby-start store after a successful call. Default: `false`.
    pub append_new_closest: bool,
    /// Also store selected designs that are not valid. Default: `false`.
    pub include_invalid_in_closest: bool,
    /// Cap of stored full designs after an append; the oldest rows go first. `None` is unbounded, and zero
    /// empties the store. Default: `None`.
    pub maximum_cached_designs: Option<usize>,
    /// Retain repeated starts and disable evaluation memoization, for a model whose repeated evaluations differ.
    /// Each refinement result is evaluated again before it competes, so one fresh observation ranks each candidate.
    /// Default: `false`.
    pub noisy_repeats: bool,
    /// Accept full-design input rows, and keep their B-space coordinates as starts. Default: `false`.
    pub accept_full_space_samples: bool,
    /// Declared performance and physical requirement counts. An empty first batch needs them. Default: `None`.
    pub requirement_widths: Option<(usize, usize)>,
    /// Candidate scoring and physical feasibility recovery policy. Default: [`CompensationScoring::default`].
    pub scoring: CompensationScoring,
    /// Rank starts and selected candidates after validity and physical feasibility.
    /// Physical-violation priority is an explicit quality tradeoff.
    /// Default: [`CompensationSelectionPolicy::PerformanceScore`].
    #[serde(default)]
    pub selection_policy: CompensationSelectionPolicy,
    /// Order in which the A-space rows are compensated. Default: [`CompensationPathPolicy::default`].
    pub path: CompensationPathPolicy,
    /// Metric for path and nearby-start comparisons. Nearby statistics use the current stored designs,
    /// excluding the query. Default: [`CompensationDistancePolicy::default`] (Euclidean).
    #[serde(default)]
    pub distance: CompensationDistancePolicy,
    /// Component groups in full-design coordinates, remapped to A-space coordinates at construction.
    /// Default: `None`.
    #[serde(default)]
    pub component_index: Option<Vec<Vec<usize>>>,
    /// Copied diagnostics, independent of the row counts. Default: nothing retained.
    pub retention: CompensationRetention,
}

impl Default for CompensationOptions {
    /// Return the defaults that each field documents.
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
            batch_start_evaluation: false,
            maximum_optimizations: None,
            maximum_closest: None,
            append_new_closest: false,
            include_invalid_in_closest: false,
            maximum_cached_designs: None,
            noisy_repeats: false,
            accept_full_space_samples: false,
            requirement_widths: None,
            scoring: CompensationScoring::default(),
            selection_policy: CompensationSelectionPolicy::default(),
            path: CompensationPathPolicy::default(),
            distance: CompensationDistancePolicy::default(),
            component_index: None,
            retention: CompensationRetention::default(),
        }
    }
}

/// State of each requested compensation row, independent of optional copied arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompensationRowStatus {
    /// The call stopped before trying this A-space row.
    NotProcessed,
    /// The requested search policy completed. A returned violation still does not prove infeasibility.
    Complete,
    /// Some candidate evidence exists, but required search or final verification stopped early.
    Incomplete,
}

/// Reason why the search of one A-space row stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompensationRowTermination {
    /// An evaluated start was a valid design, and `do_not_optimize_if_initial_is_valid` skipped refinement.
    ValidStart,
    /// A valid design remains after the refinement phase.
    ValidRefinement,
    /// No valid design, with fewer refinements than available starts.
    RefinementLimit,
    /// No valid design after one refinement per available start.
    StartsExhausted,
}

/// One actual verified base-model evaluation after a compensation optimizer proposal.
/// The full design uses declared A/B column positions. Deficit matrices have exactly one row.
/// The record keeps the metadata of the verified base evaluation, shared and not copied, or `None` when the base
/// evaluator attached none. No metadata is invented.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationBaseEvaluationRecord {
    /// Finite full-design coordinates submitted to the owned base evaluator.
    pub design: Array1<f64>,
    /// Actual performance deficits, including truthful model-rejection infinities.
    pub performance_deficit: Array2<f64>,
    /// Actual physical feasibility deficits; zero columns means no physical requirements.
    pub physical_feasibility_deficit: Array2<f64>,
    /// Metadata of the verified base evaluation, or `None` when the base evaluator attached none. Not serialized.
    #[serde(skip)]
    pub evaluation_metadata: Option<EvaluationMetadata>,
}

/// Counts, status, and independently optional data for one A-space row in original input order.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationSampleDiagnostics {
    /// Base-evaluator rows of this A-space row, including a failed call. A deterministic repeat reuses its evidence.
    pub number_of_evaluations: usize,
    /// Whether the requested search policy completed.
    pub status: CompensationRowStatus,
    /// Why the search of this row stopped, or `None` when it did not finish.
    pub termination: Option<CompensationRowTermination>,
    /// Starts evaluated for this row.
    pub attempted_starts: usize,
    /// Solver refinements executed for this row.
    pub attempted_refinements: usize,
    /// Available starts that were not evaluated, because an earlier start was valid.
    pub skipped_starts: usize,
    /// Available starts without an executed refinement.
    pub skipped_refinements: usize,
    /// Selected B-space coordinates, or `None` when not requested or unavailable.
    pub b_space_selected: Option<Array1<f64>>,
    /// Selected performance score, or `None` when not requested or unavailable.
    pub performance_score: Option<f64>,
    /// Completed optimizer proposals, or `None` when retention is disabled.
    pub search_outputs: Option<Vec<CompensationSearchResult>>,
    /// Native constrained stopping data per completed solver proposal, or `None` when retention is disabled.
    /// An inner `None` marks a custom solver without native constrained evidence.
    pub solver_evidence: Option<Vec<Option<CompensationSolverEvidence>>>,
    /// Actual selected deficits, or `None` when not requested or unavailable.
    /// The evaluation keeps the base evaluator metadata of the selected candidate, shared and not copied. A batched
    /// start has metadata only through `CompensationCallbacks::start_batch_row_metadata`. `retention.evaluations`
    /// enables this field.
    pub selected_evaluation: Option<DesignEvaluation>,
    /// Verified base records in optimizer execution order, or None when retention is disabled.
    /// This can be shorter than search_outputs when a proposal could not receive final verification.
    pub base_evaluation_records_optimization: Option<Vec<CompensationBaseEvaluationRecord>>,
}

/// Latest compensation-call evidence. Counts remain available even when array retention is disabled.
#[derive(Debug, Clone, Serialize)]
pub struct CompensationDiagnostics {
    /// Base-evaluator rows of this call, summed over all A-space rows.
    pub number_of_evaluations: usize,
    /// Latest attempted call duration in seconds.
    pub elapsed_seconds: f64,
    /// Whether all requested A-space rows completed their configured policy.
    pub completed: bool,
    /// Effective initial-start and actual-candidate selection policy, independent of optional array retention.
    pub selection_policy: CompensationSelectionPolicy,
    /// Configured metric preparation policy. Custom distance callbacks explicitly override it.
    pub distance_policy: CompensationDistancePolicy,
    /// Effective path parameters, or `None` for custom metrics or no path comparisons.
    pub path_metric: Option<DistanceMetric>,
    /// Effective nearby-start parameters, fixed from initial cached and input A-space rows for this call.
    pub closest_metric: Option<DistanceMetric>,
    /// Whether a custom native distance callback replaced configured metric preparation.
    pub custom_distance: bool,
    /// Always-retained per-input counts and status, with optional copied data.
    pub samples: Vec<CompensationSampleDiagnostics>,
    /// Retained input-row traversal order, or `None` when disabled.
    pub a_space_path_order: Option<Vec<usize>>,
    /// Retained entering path-segment distances, or `None` when disabled.
    pub a_space_path_distance: Option<Vec<f64>>,
}

/// Search the B-space variables for every fixed A-space row using native model callbacks.
/// Selected evidence is the best evaluated start or verified refinement result, not a certified optimum or
/// infeasibility proof.
pub struct CompensationEvaluator<E, O = SequentialCompensationOptimizer> {
    base: E,
    optimizer: O,
    space: CompensationSpace,
    options: CompensationOptions,
    cached_designs: Vec<Array1<f64>>,
    observed_widths: Option<(usize, usize)>,
    /// Diagnostics of the latest call, shared with the metadata of the evaluation that the call returned.
    diagnostics: Option<Arc<CompensationDiagnostics>>,
    a_initial: Option<Array1<f64>>,
    a_components: Vec<Vec<usize>>,
}

impl<E> CompensationEvaluator<E, SequentialCompensationOptimizer> {
    /// Construct compensation with the built-in sequential quadratic programming solver.
    ///
    /// Use [`Self::with_optimizer`] for a custom solver.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::with_optimizer`].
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
    /// Own a base evaluator and a custom optimizer.
    ///
    /// The base evaluator verifies every optimizer result before selection.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a nearest-neighbor path with `starts` `Some(0)` or `maximum_starts` 0, starts outside
    /// the B-space bounds or of the wrong width, and the errors of [`CompensationSpace::remap_components`].
    pub fn with_optimizer(
        base: E,
        space: CompensationSpace,
        mut options: CompensationOptions,
        optimizer: O,
    ) -> Result<Self> {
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

    /// Return the A-space part of a supplied full-design initial vector, or `None` for B-space-only or absent starts.
    pub fn a_space_initial_design(&self) -> Option<&Array1<f64>> {
        self.a_initial.as_ref()
    }

    /// Return validated component groups in A-space coordinate order, dropping B-space-only groups.
    pub fn a_space_component_index(&self) -> &[Vec<usize>] {
        &self.a_components
    }

    /// Replace the nearby-start store with full designs.
    ///
    /// These designs provide starts only. Their old deficits are never reused at a changed A-space design.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for nonfinite values, rows of another width than the full design, and B-space coordinates
    /// outside the B-space bounds.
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

    /// Return retained nearby initial guesses in insertion order. These hold no model evidence for another A-space design.
    pub fn precomputed_designs(&self) -> &[Array1<f64>] {
        &self.cached_designs
    }

    /// Return diagnostics from the latest valid attempted call, or `None` before the first call.
    /// The evaluation that a successful call returned shares these diagnostics as its metadata.
    pub fn diagnostics(&self) -> Option<&CompensationDiagnostics> {
        self.diagnostics.as_deref()
    }

    /// Consume this adapter and return the owned base evaluator and optimizer.
    pub fn into_parts(self) -> (E, O) {
        (self.base, self.optimizer)
    }

    /// Borrow this evaluator with mutable distance and scoring callbacks for use inside another workflow.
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

impl<E: DesignEvaluator, O: CompensationOptimizer> CompensationEvaluator<E, O> {
    /// Compensate finite A-space rows, or explicitly enabled full rows, in a bounded native search.
    ///
    /// Return one selected row per input row, in input order. A model failure propagates, and the diagnostics keep its row.
    /// The incumbent of a row changes only for an evaluated start or a verified refinement.
    /// A trial point of a solver cannot become the selected design, so solver scores do not choose it.
    /// In noisy mode each refinement result is a fresh observation, and the selected row is that observation.
    /// The returned evaluation carries the `CompensationDiagnostics` of this call as its metadata, shared with
    /// `diagnostics()`. Retained base records and selected evaluations keep the base evaluator metadata.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for nonfinite rows and rows of another width. Every base model, optimizer, and callback
    /// error, unchanged.
    pub fn evaluate_with_callbacks(
        &mut self,
        samples: ArrayView2<'_, f64>,
        callbacks: &mut CompensationCallbacks<'_>,
    ) -> Result<DesignEvaluation> {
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
            ));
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
        let selection_policy = self.options.selection_policy;
        let mut diagnostics = CompensationDiagnostics {
            number_of_evaluations: 0,
            elapsed_seconds: 0.0,
            completed: false,
            selection_policy,
            distance_policy: self.options.distance.clone(),
            path_metric: path_metric.as_ref().map(|metric| metric.metric().clone()),
            closest_metric: None,
            custom_distance: callbacks.distance.is_some(),
            samples: (0..samples.nrows())
                .map(|_| CompensationSampleDiagnostics {
                    number_of_evaluations: 0,
                    status: CompensationRowStatus::NotProcessed,
                    termination: None,
                    attempted_starts: 0,
                    attempted_refinements: 0,
                    skipped_starts: 0,
                    skipped_refinements: 0,
                    b_space_selected: None,
                    performance_score: None,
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
        let result = (|| {
            if samples.nrows() == 0 {
                let widths = self
                    .options
                    .requirement_widths
                    .or(self.observed_widths)
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "empty compensation evaluation requires declared or previously observed requirement widths"
                                .into(),
                        )
                    })?;
                return DesignEvaluation::new(
                    Array2::zeros((0, widths.0)),
                    Array2::zeros((0, widths.1)),
                );
            }
            for &row in &path_order {
                let a = a_samples.row(row);
                let (starts, metric) = compensation_starts(
                    &self.space,
                    &self.options,
                    a,
                    current_b.as_ref().map(|b| b.row(row)),
                    &cached,
                    witness_box.as_ref(),
                    &mut callbacks.distance,
                )?;
                diagnostics.closest_metric = metric;
                let available_starts = starts.len();
                let mut best: Option<CompensationCandidate> = None;
                let mut attempted_starts = 0;
                let mut outputs = Vec::new();
                let mut base_records = Vec::new();
                let mut solver_evidence = Vec::new();
                // Deterministic evidence of this A-space row, keyed by its B-space values.
                let mut evaluation_cache: HashMap<Vec<u64>, CompensationCandidate> = HashMap::new();
                let mut row_evaluations = 0usize;
                let mut shortcut = false;
                let row_result: Result<()> = (|| {
                    let mut initial = Vec::new();
                    // Option: every start is evaluated, so a row-independent base can answer them in one call.
                    let batched_starts = self.options.batch_start_evaluation
                        && !self.options.do_not_optimize_if_initial_is_valid;
                    if batched_starts {
                        let mut full = Array2::zeros((
                            starts.len(),
                            self.space.a_indices.len() + self.space.b_indices.len(),
                        ));
                        for (row, start) in starts.iter().enumerate() {
                            validate_b(start.view(), &self.space.b_bounds)?;
                            full.row_mut(row)
                                .assign(&self.space.full_design(a, start.view())?);
                        }
                        // A failing call charges all its rows, as one-row calls charge each attempted row.
                        row_evaluations += starts.len();
                        let evaluation = self.base.evaluate(full.view())?;
                        validate_evaluation_rows(&evaluation, starts.len())?;
                        let widths = requirement_widths(&evaluation);
                        if let Some(expected) =
                            self.options.requirement_widths.or(self.observed_widths)
                            && expected != widths
                        {
                            return Err(DesignOptError::Evaluation(
                                "compensation model changed declared or observed requirement widths"
                                    .into(),
                            ));
                        }
                        self.observed_widths = Some(widths);
                        // Score the starts in start order. Each scored start counts and competes at once,
                        // so a later scorer failure keeps the evidence of the earlier starts, as one-row calls do.
                        // The shortcut is disabled here, so every start competes.
                        for (row, start) in starts.iter().enumerate() {
                            let rows = Slice::from(row..row + 1);
                            // The call metadata describes the batch. Only the callback derives one start's metadata.
                            let start_metadata = match (
                                evaluation.metadata(),
                                callbacks.start_batch_row_metadata.as_mut(),
                            ) {
                                (Some(metadata), Some(derive)) => derive(metadata, row)?,
                                _ => None,
                            };
                            let single = DesignEvaluation::new(
                                evaluation
                                    .performance_deficit()
                                    .slice_axis(Axis(0), rows)
                                    .to_owned(),
                                evaluation
                                    .physical_feasibility_deficit()
                                    .slice_axis(Axis(0), rows)
                                    .to_owned(),
                            )?
                            .with_metadata(start_metadata);
                            let candidate = self.options.scoring.candidate_with_scorers(
                                start.clone(),
                                single,
                                &mut callbacks.scorers,
                            )?;
                            if !self.options.noisy_repeats {
                                evaluation_cache
                                    .insert(exact_value_key(start.view()), candidate.clone());
                            }
                            attempted_starts += 1;
                            keep_better_candidate(&mut best, &candidate, selection_policy);
                            initial.push(candidate);
                        }
                    }
                    let objective_callback =
                        |b: ArrayView1<'_, f64>| -> Result<CompensationCandidate> {
                            validate_b(b, &self.space.b_bounds)?;
                            if !self.options.noisy_repeats
                                && let Some(candidate) = evaluation_cache.get(&exact_value_key(b))
                            {
                                return Ok(candidate.clone());
                            }
                            let full = self.space.full_design(a, b)?;
                            row_evaluations += 1;
                            let evaluation =
                                self.base.evaluate(full.view().insert_axis(Axis(0)))?;
                            validate_evaluation_rows(&evaluation, 1)?;
                            let widths = requirement_widths(&evaluation);
                            if let Some(expected) =
                                self.options.requirement_widths.or(self.observed_widths)
                                && expected != widths
                            {
                                return Err(DesignOptError::Evaluation(
                                    "compensation model changed declared or observed requirement widths"
                                        .into(),
                                ));
                            }
                            self.observed_widths = Some(widths);
                            let candidate = self.options.scoring.candidate_with_scorers(
                                b.to_owned(),
                                evaluation,
                                &mut callbacks.scorers,
                            )?;
                            if !self.options.noisy_repeats {
                                evaluation_cache.insert(exact_value_key(b), candidate.clone());
                            }
                            Ok(candidate)
                        };
                    let mut objective = ConfiguredCompensationObjective {
                        callback: objective_callback,
                        noisy: self.options.noisy_repeats,
                        physical_weights: self.options.scoring.physical_weights.clone(),
                    };
                    if !batched_starts {
                        for start in starts {
                            let candidate = objective.evaluate(start.view())?;
                            attempted_starts += 1;
                            keep_better_candidate(&mut best, &candidate, selection_policy);
                            shortcut =
                                candidate.valid && self.options.do_not_optimize_if_initial_is_valid;
                            initial.push(candidate);
                            if shortcut {
                                break;
                            }
                        }
                    }
                    if !shortcut {
                        initial.sort_by(|a, b| compare_selected_candidates(a, b, selection_policy));
                        let count = self
                            .options
                            .maximum_optimizations
                            .unwrap_or(initial.len())
                            .min(initial.len());
                        for candidate in initial.iter().take(count) {
                            let output = self.optimizer.optimize(
                                &mut objective,
                                candidate.design.view(),
                                &self.space.b_bounds,
                            )?;
                            validate_b(output.design.view(), &self.space.b_bounds)?;
                            // A result is only a proposal. Owned model evidence decides its real deficits.
                            let proposed = output.design.clone();
                            outputs.push(output);
                            solver_evidence.push(self.optimizer.solver_evidence());
                            let verified = objective.evaluate(proposed.view())?;
                            keep_better_candidate(&mut best, &verified, selection_policy);
                            if retention.base_evaluations {
                                base_records.push(CompensationBaseEvaluationRecord {
                                    design: self.space.full_design(a, proposed.view())?,
                                    performance_deficit: verified
                                        .evaluation
                                        .performance_deficit()
                                        .clone(),
                                    physical_feasibility_deficit: verified
                                        .evaluation
                                        .physical_feasibility_deficit()
                                        .clone(),
                                    evaluation_metadata: verified.evaluation.metadata().cloned(),
                                });
                            }
                            if verified.valid {
                                break;
                            }
                        }
                    }
                    Ok(())
                })();
                let record = &mut diagnostics.samples[row];
                record.number_of_evaluations = row_evaluations;
                diagnostics.number_of_evaluations += row_evaluations;
                record.attempted_starts = attempted_starts;
                record.attempted_refinements = outputs.len();
                record.skipped_starts = available_starts - attempted_starts;
                record.skipped_refinements = available_starts - outputs.len();
                if retention.searches {
                    record.search_outputs = Some(outputs);
                    record.solver_evidence = Some(solver_evidence);
                }
                if retention.base_evaluations {
                    record.base_evaluation_records_optimization = Some(base_records);
                }
                if let Err(failure) = row_result {
                    record.status = CompensationRowStatus::Incomplete;
                    if let Some(candidate) = &best {
                        retain_compensation_candidate(record, candidate, retention);
                    }
                    return Err(failure);
                }
                let candidate = best.ok_or_else(|| {
                    DesignOptError::Evaluation("compensation produced no candidate evidence".into())
                })?;
                record.status = CompensationRowStatus::Complete;
                record.termination = Some(if shortcut {
                    CompensationRowTermination::ValidStart
                } else if candidate.valid {
                    CompensationRowTermination::ValidRefinement
                } else if record.attempted_refinements < available_starts {
                    CompensationRowTermination::RefinementLimit
                } else {
                    CompensationRowTermination::StartsExhausted
                });
                retain_compensation_candidate(record, &candidate, retention);
                if candidate.valid || self.options.include_invalid_in_closest {
                    cached.push(self.space.full_design(a, candidate.design.view())?);
                }
                selected[row] = Some(candidate);
            }
            combine_compensation_rows(&selected)
        })();
        diagnostics.completed = result.is_ok();
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        if diagnostics.completed && self.options.append_new_closest {
            if !self.options.noisy_repeats {
                // Keep the first occurrence of each design. A key set gives the `==` test in one lookup.
                let mut seen = HashSet::with_capacity(cached.len());
                cached.retain(|design| seen.insert(exact_value_key(design.view())));
            }
            if let Some(maximum) = self.options.maximum_cached_designs {
                let discarded = cached.len().saturating_sub(maximum);
                cached.drain(..discarded);
            }
            self.cached_designs = cached;
        }
        // The returned evaluation and the stored diagnostics share one record, so no retained array is copied.
        let diagnostics = Arc::new(diagnostics);
        self.diagnostics = Some(Arc::clone(&diagnostics));
        result.map(|evaluation| {
            evaluation.with_metadata(Some(EvaluationMetadata::from_arc(diagnostics)))
        })
    }
}

/// Borrowed compensation evaluator with mutable custom scores and distance geometry.
pub struct CompensationCallbackEvaluator<'a, 'c, E, O> {
    evaluator: &'a mut CompensationEvaluator<E, O>,
    callbacks: CompensationCallbacks<'c>,
}

impl<E: DesignEvaluator, O: CompensationOptimizer> DesignEvaluator
    for CompensationCallbackEvaluator<'_, '_, E, O>
{
    /// Evaluate finite rows with the borrowed scores and distance callbacks.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.evaluator
            .evaluate_with_callbacks(samples, &mut self.callbacks)
    }
}

impl<E: DesignEvaluator, O: CompensationOptimizer> DesignEvaluator for CompensationEvaluator<E, O> {
    /// Compensate rows with the configured built-in scores and distances.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.evaluate_with_callbacks(samples, &mut CompensationCallbacks::default())
    }
}

/// Keep a new candidate only when it ranks strictly before the incumbent.
fn keep_better_candidate(
    best: &mut Option<CompensationCandidate>,
    candidate: &CompensationCandidate,
    policy: CompensationSelectionPolicy,
) {
    if best
        .as_ref()
        .is_none_or(|old| compare_selected_candidates(candidate, old, policy) == Ordering::Less)
    {
        *best = Some(candidate.clone());
    }
}

/// Check one finite B-space vector against its inclusive bounds.
fn validate_b(b: ArrayView1<'_, f64>, bounds: &DesignBox) -> Result<()> {
    if b.len() != bounds.dimension()
        || b.iter().enumerate().any(|(index, value)| {
            !value.is_finite() || *value < bounds.lower()[index] || *value > bounds.upper()[index]
        })
    {
        return Err(DesignOptError::InvalidInput(
            "B-space design requires finite values inside the B-space bounds".into(),
        ));
    }
    Ok(())
}

/// Rank actual evidence by validity and physical feasibility, then the explicitly chosen infeasible-witness policy.
/// Equal rank preserves earlier evidence, including scores of opposite zero sign.
/// Scores are finite or positive infinity. Score signs do not own validity.
fn compare_selected_candidates(
    a: &CompensationCandidate,
    b: &CompensationCandidate,
    policy: CompensationSelectionPolicy,
) -> Ordering {
    let by_value = |first: f64, second: f64| first.partial_cmp(&second).unwrap_or(Ordering::Equal);
    (!a.valid)
        .cmp(&!b.valid)
        .then_with(|| (!a.physically_feasible).cmp(&!b.physically_feasible))
        .then_with(|| {
            if policy == CompensationSelectionPolicy::PhysicalViolationThenPerformance
                && !a.physically_feasible
                && !b.physically_feasible
            {
                by_value(a.physical_score, b.physical_score)
            } else {
                Ordering::Equal
            }
        })
        .then_with(|| by_value(a.score, b.score))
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
            // One request gives the distance from this A-space row to every stored witness.
            let mut distances: Vec<(usize, f64)> =
                compensation_distances(metric.as_ref(), custom, query.row(0), witnesses.view())?
                    .into_iter()
                    .enumerate()
                    .collect();
            // Order by distance, then by insertion index, as a stable sort by distance does.
            // A finite cap selects its nearest rows first, so only those rows are sorted.
            let nearer = |first: &(usize, f64), second: &(usize, f64)| {
                first.1.total_cmp(&second.1).then(first.0.cmp(&second.0))
            };
            if count < distances.len() {
                distances.select_nth_unstable_by(count - 1, nearer);
                distances.truncate(count);
            }
            distances.sort_by(nearer);
            distances.into_iter().map(|(index, _)| index).collect()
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
    // Keep the first occurrence of each start. A key set gives the `==` test in one lookup.
    let mut unique = Vec::new();
    let mut seen = HashSet::new();
    for start in starts {
        validate_b(start.view(), &space.b_bounds)?;
        if options.noisy_repeats || seen.insert(exact_value_key(start.view())) {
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

/// Compare one finite query with each finite candidate row, in row order, and return one distance per row.
///
/// The prepared shared-core metric answers with the bits of its pair distance and its first pair error.
/// A custom callback answers through `CompensationDistance::distance_batch`, one call per request.
/// Its result must have one finite nonnegative value per candidate row; otherwise a numerical error returns.
/// Built-in results are finite and nonnegative already.
fn compensation_distances(
    metric: Option<&PreparedDistanceMetric>,
    custom: &mut Option<&mut dyn CompensationDistance>,
    query: ArrayView1<'_, f64>,
    candidates: ArrayView2<'_, f64>,
) -> Result<Array1<f64>> {
    let mut distances = if let Some(callback) = custom {
        let distances = callback.distance_batch(query, candidates)?;
        if distances.len() != candidates.nrows() {
            return Err(DesignOptError::Numerical(
                "custom compensation distances must hold one value per candidate row".into(),
            ));
        }
        for &distance in &distances {
            checked_custom_distance(distance)?;
        }
        distances
    } else {
        metric
            .expect("a comparison requires a prepared population metric")
            .distances_from(query, candidates)?
    };
    // Both signs of zero represent the same distance, so stable ordering must preserve earlier evidence.
    distances.mapv_inplace(|distance| if distance == 0.0 { 0.0 } else { distance });
    Ok(distances)
}

/// Largest pair-distance table of a nearest-neighbor path with several starts: 2^22 cells, 32 MiB.
/// Larger inputs compute each requested distance again, with the same result.
const MAXIMUM_PATH_TABLE_CELLS: usize = 1 << 22;

/// Build input-order or configured-metric nearest-neighbor traversal with an explicit starting-row work cap.
/// Path entries index original input rows. Equal distances prefer the first remaining input row.
/// Each nearest-neighbor step makes one distance request from the current row to all remaining rows.
/// A custom callback therefore receives `rows - 1` requests per path start instead of one call per pair.
/// With several starts and a built-in metric, each ordered pair distance is computed once and reused.
/// Return the order, the entering-segment distances, and the prepared path metric (`None` for a custom callback).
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
                // Each consecutive pair is a single-row request.
                distance.push(
                    compensation_distances(
                        metric.as_ref(),
                        custom,
                        samples.row(row - 1),
                        samples.slice_axis(Axis(0), Slice::from(row..row + 1)),
                    )?[0],
                );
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
    // With several starts, the walks ask for the same ordered pairs again. A built-in metric is a pure
    // function, so one table of the computed distances serves every walk with the same values. NaN
    // marks a pair not yet computed; a distance is never NaN. A step requests only its missing pairs.
    // A custom callback can hold state, so it receives every request as before. The table stays below
    // `MAXIMUM_PATH_TABLE_CELLS`.
    let rows = samples.nrows();
    let use_table = starts > 1
        && custom.is_none()
        && rows
            .checked_mul(rows)
            .is_some_and(|cells| cells <= MAXIMUM_PATH_TABLE_CELLS);
    let mut table = if use_table {
        vec![f64::NAN; rows * rows]
    } else {
        Vec::new()
    };
    let mut best = None;
    let mut best_maximum = f64::INFINITY;
    for initial in 0..starts {
        // Unvisited rows, kept in input order so that ties prefer the earliest remaining input row.
        let mut remaining: Vec<usize> = (0..rows).filter(|&row| row != initial).collect();
        let mut order = vec![initial];
        let mut distances = vec![0.0_f64];
        while !remaining.is_empty() {
            let current = *order.last().expect("path has a starting row");
            // One request gives the distances from the current row to every remaining row.
            let step = if use_table {
                let missing: Vec<usize> = remaining
                    .iter()
                    .copied()
                    .filter(|&candidate| table[current * rows + candidate].is_nan())
                    .collect();
                if !missing.is_empty() {
                    let computed = compensation_distances(
                        metric.as_ref(),
                        custom,
                        coordinates.row(current),
                        coordinates.select(Axis(0), &missing).view(),
                    )?;
                    for (&candidate, &distance) in missing.iter().zip(&computed) {
                        table[current * rows + candidate] = distance;
                    }
                }
                Array1::from_iter(
                    remaining
                        .iter()
                        .map(|&candidate| table[current * rows + candidate]),
                )
            } else {
                compensation_distances(
                    metric.as_ref(),
                    custom,
                    coordinates.row(current),
                    coordinates.select(Axis(0), &remaining).view(),
                )?
            };
            // The nearest row is the first strict minimum, so equal distances keep the earlier row.
            let mut nearest = 0;
            for position in 1..step.len() {
                if step[position] < step[nearest] {
                    nearest = position;
                }
            }
            order.push(remaining.remove(nearest));
            distances.push(step[nearest]);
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

/// Copy independently enabled candidate fields without changing the counts or numerical evidence.
fn retain_compensation_candidate(
    record: &mut CompensationSampleDiagnostics,
    candidate: &CompensationCandidate,
    retention: CompensationRetention,
) {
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
) -> Result<DesignEvaluation> {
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
    DesignEvaluation::new(performance, physical)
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
