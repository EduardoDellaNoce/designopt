//! Binary classification diagnostics preserve undefined ratios instead of inventing zero scores.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{ArrayD, ArrayViewD};
use serde::Serialize;

use crate::{DesignOptError, Result};

/// Finite nonnegative true-positive, true-negative, false-positive, and false-negative counts.
/// Fractional counts can represent externally supplied weighted observations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassificationCounts {
    true_positive: f64,
    true_negative: f64,
    false_positive: f64,
    false_negative: f64,
}

impl ClassificationCounts {
    /// Construct four finite nonnegative classification counts in true-positive, true-negative, false-positive, false-negative order.
    /// Return an input error for negative or nonfinite counts.
    pub fn new(
        true_positive: f64,
        true_negative: f64,
        false_positive: f64,
        false_negative: f64,
    ) -> Result<Self> {
        if [true_positive, true_negative, false_positive, false_negative]
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "classification counts must be finite and nonnegative".into(),
            ));
        }
        Ok(Self {
            true_positive,
            true_negative,
            false_positive,
            false_negative,
        })
    }

    /// Return the true-positive count, including fractional externally weighted counts.
    pub fn true_positive(&self) -> f64 {
        self.true_positive
    }
    /// Return the true-negative count, including fractional externally weighted counts.
    pub fn true_negative(&self) -> f64 {
        self.true_negative
    }
    /// Return the false-positive count, including fractional externally weighted counts.
    pub fn false_positive(&self) -> f64 {
        self.false_positive
    }
    /// Return the false-negative count, including fractional externally weighted counts.
    pub fn false_negative(&self) -> f64 {
        self.false_negative
    }

    /// Calculate accuracy, precision, recall, specificity, F1, error rates, balanced accuracy, and Matthews correlation.
    /// Every metric with a zero denominator is unavailable and returns NaN, following Python.
    /// Balanced accuracy is unavailable when either class recall is unavailable.
    /// Ordinary finite count sums are supported. Unrepresentable count sums return numerical errors.
    ///
    /// Matthews correlation coefficient (MCC): with the marginal roots `pp = sqrt(tp + fp)`, `ap = sqrt(tp + fn)`,
    /// `an = sqrt(tn + fp)`, and `pn = sqrt(tn + fn)`, the MCC is `positive - negative` with
    /// `positive = (sqrt(tp)/pp)*(sqrt(tp)/ap)*(sqrt(tn)/an)*(sqrt(tn)/pn)` and
    /// `negative = (sqrt(fp)/pp)*(sqrt(fn)/ap)*(sqrt(fp)/an)*(sqrt(fn)/pn)`.
    /// The result lies in `[-1, 1]` up to rounding and is not clamped. It is NaN when one marginal sum is zero.
    ///
    /// Theory: in exact arithmetic the factored form equals `(tp*tn - fp*fn) / sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))`.
    /// Each factor lies in `[0, 1]`, because each numerator count is part of its marginal sum. So the products cannot
    /// overflow, and no partial product is smaller than its final term: a tiny count beside a huge count is kept
    /// (`tp = 1e-308` with `tn = f64::MAX / 4` gives 1). A zero marginal sum gives `0/0 = NaN` in each term.
    /// Limits: a term below the smallest subnormal number rounds to zero, and nearly equal terms lose relative
    /// accuracy when they are subtracted, as in the textbook form.
    pub fn metrics(&self) -> Result<ClassificationMetrics> {
        let tp = self.true_positive;
        let tn = self.true_negative;
        let fp = self.false_positive;
        let fn_count = self.false_negative;
        let accuracy = ratio(tp + tn, tp + tn + fp + fn_count, "accuracy")?;
        let precision = ratio(tp, tp + fp, "precision")?;
        let recall = ratio(tp, tp + fn_count, "recall")?;
        let specificity = ratio(tn, tn + fp, "specificity")?;
        let f1_score = ratio(2.0 * tp, 2.0 * tp + fp + fn_count, "F1 score")?;
        let false_positive_rate = ratio(fp, fp + tn, "false positive rate")?;
        let false_negative_rate = ratio(fn_count, fn_count + tp, "false negative rate")?;
        let balanced_accuracy = if recall.is_finite() && specificity.is_finite() {
            (recall + specificity) * 0.5
        } else {
            f64::NAN
        };
        // The accuracy ratio rejected a nonfinite total, and each marginal sum is at most the total,
        // so every marginal root is finite. Plain IEEE division gives NaN for a zero marginal sum.
        let predicted_positive = (tp + fp).sqrt();
        let actual_positive = (tp + fn_count).sqrt();
        let actual_negative = (tn + fp).sqrt();
        let predicted_negative = (tn + fn_count).sqrt();
        let (root_tp, root_tn, root_fp, root_fn) =
            (tp.sqrt(), tn.sqrt(), fp.sqrt(), fn_count.sqrt());
        // Each factor is in [0, 1], so a product of factors neither overflows nor drops a tiny count.
        let positive = (root_tp / predicted_positive)
            * (root_tp / actual_positive)
            * (root_tn / actual_negative)
            * (root_tn / predicted_negative);
        let negative = (root_fp / predicted_positive)
            * (root_fn / actual_positive)
            * (root_fp / actual_negative)
            * (root_fn / predicted_negative);
        let matthews_correlation = positive - negative;
        Ok(ClassificationMetrics {
            accuracy,
            precision,
            recall,
            specificity,
            f1_score,
            balanced_accuracy,
            false_positive_rate,
            false_negative_rate,
            matthews_correlation,
        })
    }
}

/// Binary classification ratios. Undefined participating populations produce NaN rather than zero.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassificationMetrics {
    /// Correct predictions divided by all observations.
    pub accuracy: f64,
    /// Correct positive predictions divided by all positive predictions.
    pub precision: f64,
    /// Detected expected positives divided by all expected positives.
    pub recall: f64,
    /// Correctly rejected expected negatives divided by all expected negatives.
    pub specificity: f64,
    /// Harmonic mean of positive precision and recall, calculated directly from counts.
    pub f1_score: f64,
    /// Average of positive recall and negative specificity.
    pub balanced_accuracy: f64,
    /// Incorrect positive predictions divided by all expected negatives.
    pub false_positive_rate: f64,
    /// Missed positives divided by all expected positives.
    pub false_negative_rate: f64,
    /// Matthews correlation coefficient, from negative one through positive one when defined.
    pub matthews_correlation: f64,
}

/// Mutually exclusive binary classification masks with the original label shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConfusionMatrix {
    /// Expected and predicted positive entries.
    pub true_positive: ArrayD<bool>,
    /// Expected and predicted negative entries.
    pub true_negative: ArrayD<bool>,
    /// Expected negative entries incorrectly predicted positive.
    pub false_positive: ArrayD<bool>,
    /// Expected positive entries incorrectly predicted negative.
    pub false_negative: ArrayD<bool>,
}

impl ConfusionMatrix {
    /// Return the four population counts by summing the corresponding Boolean masks.
    /// Stored masks originate from identically shaped labels and cover every sample exactly once.
    pub fn counts(&self) -> ClassificationCounts {
        ClassificationCounts {
            true_positive: self.true_positive.iter().filter(|value| **value).count() as f64,
            true_negative: self.true_negative.iter().filter(|value| **value).count() as f64,
            false_positive: self.false_positive.iter().filter(|value| **value).count() as f64,
            false_negative: self.false_negative.iter().filter(|value| **value).count() as f64,
        }
    }

    /// Return the total number of compared label entries across all array dimensions.
    pub fn sample_count(&self) -> usize {
        self.true_positive.len()
    }
}

/// Compare equally shaped Boolean label arrays and return four mutually exclusive masks.
/// Each mask retains the input shape. Boolean true is the positive class.
/// Empty arrays are valid. Shape mismatch returns an input error.
pub fn confusion_matrix(
    expected: ArrayViewD<'_, bool>,
    predicted: ArrayViewD<'_, bool>,
) -> Result<ConfusionMatrix> {
    if expected.shape() != predicted.shape() {
        return Err(DesignOptError::InvalidInput(
            "expected and predicted labels must have identical shapes".into(),
        ));
    }
    let mask = |category: usize| -> Result<ArrayD<bool>> {
        let values = expected
            .iter()
            .zip(predicted.iter())
            .map(|(&expected, &predicted)| match category {
                0 => expected && predicted,
                1 => !expected && !predicted,
                2 => !expected && predicted,
                _ => expected && !predicted,
            })
            .collect();
        ArrayD::from_shape_vec(expected.raw_dim(), values)
            .map_err(|error| DesignOptError::Numerical(error.to_string()))
    };
    Ok(ConfusionMatrix {
        true_positive: mask(0)?,
        true_negative: mask(1)?,
        false_positive: mask(2)?,
        false_negative: mask(3)?,
    })
}

/// Calculate binary classification metrics from equally shaped expected and predicted Boolean arrays.
/// All array entries contribute to one aggregate set of metrics. Empty arrays produce undefined NaN ratios.
/// Counts use one pass without allocating four membership masks.
pub fn classification_metrics(
    expected: ArrayViewD<'_, bool>,
    predicted: ArrayViewD<'_, bool>,
) -> Result<ClassificationMetrics> {
    if expected.shape() != predicted.shape() {
        return Err(DesignOptError::InvalidInput(
            "expected and predicted labels must have identical shapes".into(),
        ));
    }
    let mut counts = [0usize; 4];
    for (&expected, &predicted) in expected.iter().zip(predicted.iter()) {
        counts[match (expected, predicted) {
            (true, true) => 0,
            (false, false) => 1,
            (false, true) => 2,
            (true, false) => 3,
        }] += 1;
    }
    ClassificationCounts::new(
        counts[0] as f64,
        counts[1] as f64,
        counts[2] as f64,
        counts[3] as f64,
    )?
    .metrics()
}

/// Calculate classification metrics from finite nonnegative false-positive, false-negative, true-positive, and true-negative counts.
/// Argument order follows the Python count interface. Undefined ratios return NaN.
pub fn classification_evaluation_metrics(
    false_positive: f64,
    false_negative: f64,
    true_positive: f64,
    true_negative: f64,
) -> Result<ClassificationMetrics> {
    ClassificationCounts::new(true_positive, true_negative, false_positive, false_negative)?
        .metrics()
}

/// Divide finite count sums, returning NaN for zero participating population and a numerical error outside finite range.
fn ratio(numerator: f64, denominator: f64, name: &str) -> Result<f64> {
    if !numerator.is_finite() || !denominator.is_finite() {
        return Err(DesignOptError::Numerical(format!(
            "{name} count reduction is not finite"
        )));
    }
    Ok(if denominator == 0.0 {
        f64::NAN
    } else {
        numerator / denominator
    })
}
