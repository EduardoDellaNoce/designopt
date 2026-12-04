//! Binary classification counts, masks, and metrics.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{ArrayD, ArrayViewD};
use serde::Serialize;

use crate::{DesignOptError, Result};

/// Finite nonnegative true-positive, true-negative, false-positive, and false-negative counts.
///
/// Fractional counts are valid; they can represent weighted observations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassificationCounts {
    true_positive: f64,
    true_negative: f64,
    false_positive: f64,
    false_negative: f64,
}

impl ClassificationCounts {
    /// Combine four counts in the order true positive, true negative, false positive, false negative.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a negative or nonfinite count.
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

    /// Return the true-positive count.
    pub fn true_positive(&self) -> f64 {
        self.true_positive
    }
    /// Return the true-negative count.
    pub fn true_negative(&self) -> f64 {
        self.true_negative
    }
    /// Return the false-positive count.
    pub fn false_positive(&self) -> f64 {
        self.false_positive
    }
    /// Return the false-negative count.
    pub fn false_negative(&self) -> f64 {
        self.false_negative
    }

    /// Calculate the nine metrics of [`ClassificationMetrics`].
    ///
    /// A metric with a zero denominator is undefined and is NaN, never zero. Balanced accuracy is NaN when recall
    /// or specificity is NaN.
    ///
    /// The Matthews correlation coefficient (MCC) uses a factored form. With the marginal roots
    /// `pp = sqrt(tp + fp)`, `ap = sqrt(tp + fn)`, `an = sqrt(tn + fp)`, and `pn = sqrt(tn + fn)`, the MCC is
    /// `positive - negative` with
    /// `positive = (sqrt(tp)/pp)*(sqrt(tp)/ap)*(sqrt(tn)/an)*(sqrt(tn)/pn)` and
    /// `negative = (sqrt(fp)/pp)*(sqrt(fn)/ap)*(sqrt(fp)/an)*(sqrt(fn)/pn)`.
    /// In exact arithmetic this equals the textbook form
    /// `(tp*tn - fp*fn) / sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))`. Each factor lies in `[0, 1]`, because each count
    /// is part of its marginal sum. So the products cannot overflow, and a tiny count beside a huge count is kept
    /// (`tp = 1e-308` with `tn = f64::MAX / 4` gives 1). The result lies in `[-1, 1]` up to rounding and is not
    /// clamped. Limits: a term below the smallest subnormal number rounds to zero, and nearly equal terms lose
    /// relative accuracy when they are subtracted, as in the textbook form.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Numerical`] when a count sum is not finite.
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

/// Binary classification ratios. A ratio whose population is empty is NaN, never zero.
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
    /// Harmonic mean of precision and recall, calculated directly from the counts.
    pub f1_score: f64,
    /// Mean of recall and specificity.
    pub balanced_accuracy: f64,
    /// Incorrect positive predictions divided by all expected negatives.
    pub false_positive_rate: f64,
    /// Missed positives divided by all expected positives.
    pub false_negative_rate: f64,
    /// Matthews correlation coefficient in `[-1, 1]`, or NaN when a marginal sum is zero.
    pub matthews_correlation: f64,
}

/// Four mutually exclusive classification masks, each with the shape of the labels.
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
    /// Return the number of true entries of each mask.
    pub fn counts(&self) -> ClassificationCounts {
        ClassificationCounts {
            true_positive: self.true_positive.iter().filter(|value| **value).count() as f64,
            true_negative: self.true_negative.iter().filter(|value| **value).count() as f64,
            false_positive: self.false_positive.iter().filter(|value| **value).count() as f64,
            false_negative: self.false_negative.iter().filter(|value| **value).count() as f64,
        }
    }

    /// Return the number of compared label entries, over all array axes.
    pub fn sample_count(&self) -> usize {
        self.true_positive.len()
    }
}

/// Compare expected and predicted labels and return the four classification masks. True is the positive class.
///
/// Empty arrays are valid.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when the shapes differ.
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

/// Calculate one set of classification metrics over all entries of two label arrays. True is the positive class.
///
/// Empty arrays give NaN ratios. The function counts in one pass and allocates no masks.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when the shapes differ.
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

/// Calculate classification metrics from counts in the order false positive, false negative, true positive,
/// true negative.
///
/// # Errors
///
/// The errors of [`ClassificationCounts::new`] and [`ClassificationCounts::metrics`].
pub fn classification_evaluation_metrics(
    false_positive: f64,
    false_negative: f64,
    true_positive: f64,
    true_negative: f64,
) -> Result<ClassificationMetrics> {
    ClassificationCounts::new(true_positive, true_negative, false_positive, false_negative)?
        .metrics()
}

/// Divide two finite count sums. Return NaN for a zero denominator and a numerical error for a nonfinite sum.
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
