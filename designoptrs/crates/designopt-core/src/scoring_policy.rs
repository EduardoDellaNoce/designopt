//! Built-in and caller-supplied score policies for deficit rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result, score_deficits};

/// Score policy for good rows: rows whose deficits are all nonpositive.
///
/// Default: [`GeometricMean`](Self::GeometricMean).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GoodScorePolicy {
    /// Negative geometric mean, with weights as normalized exponents.
    #[default]
    GeometricMean,
    /// Largest active margin after dividing each nonpositive margin by its ranking weight.
    WorstCase,
}

/// Score policy for bad rows: rows with at least one positive deficit.
///
/// Default: [`EuclideanNorm`](Self::EuclideanNorm).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BadScorePolicy {
    /// Stable Euclidean norm of weighted positive deficits.
    #[default]
    EuclideanNorm,
    /// Largest positive deficit after multiplication by its weight.
    WorstCase,
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
crate::choice_deserialize!(GoodScorePolicy);

impl GoodScorePolicy {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::GeometricMean, Self::WorstCase];

    /// Return the canonical name: `geometric-mean` or `worst-case`. Serialization writes the same name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeometricMean => "geometric-mean",
            Self::WorstCase => "worst-case",
        }
    }

    /// Parse `geometric-mean` or `worst-case` under the rule of [`choice_names`](crate::choice_names), or return
    /// `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match crate::choice!(name, ["geometric-mean", "worst-case"]) {
            Some("geometric-mean") => Some(Self::GeometricMean),
            Some("worst-case") => Some(Self::WorstCase),
            _ => None,
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
crate::choice_deserialize!(BadScorePolicy);

impl BadScorePolicy {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::EuclideanNorm, Self::WorstCase];

    /// Return the canonical name: `euclidean-norm` or `worst-case`. Serialization writes the same name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EuclideanNorm => "euclidean-norm",
            Self::WorstCase => "worst-case",
        }
    }

    /// Parse `euclidean-norm` or `worst-case` under the rule of [`choice_names`](crate::choice_names), or return
    /// `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match crate::choice!(name, ["euclidean-norm", "worst-case"]) {
            Some("euclidean-norm") => Some(Self::EuclideanNorm),
            Some("worst-case") => Some(Self::WorstCase),
            _ => None,
        }
    }
}

/// The score policies of good rows and of bad rows. The default selects the scores of
/// [`score_deficits`](crate::score_deficits).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeficitScoringPolicy {
    /// Policy of good rows. Default: [`GoodScorePolicy::GeometricMean`].
    pub good: GoodScorePolicy,
    /// Policy of bad rows. Default: [`BadScorePolicy::EuclideanNorm`].
    pub bad: BadScorePolicy,
}

/// Label deficit rows and score them with the built-in policies of `policy`.
///
/// Inputs, labels, and the infinity rules are those of [`score_deficits`](crate::score_deficits); the policy
/// changes only the scores. A worst-case score is the largest weighted deficit of the row: positive deficits are
/// multiplied by their weight and nonpositive margins are divided by it. A heavier requirement therefore gives a
/// larger, more restrictive score in both cases. Worst-case scores rank by the tightest requirement instead of an
/// aggregate margin or violation norm. Empty or all-inactive rows score -1.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for NaN deficits, or weights that are not positive and finite with scalar or
///   requirement width.
/// - [`DesignOptError::Numerical`] when a weighted deficit or score is not representable.
pub fn score_deficits_with_policy(
    deficits: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    policy: &DeficitScoringPolicy,
) -> Result<(Array1<bool>, Array1<f64>)> {
    if *policy == DeficitScoringPolicy::default() {
        return score_deficits(deficits, weights);
    }
    if deficits.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "deficits must not contain NaN".into(),
        ));
    }
    if let Some(weights) = weights
        && ((weights.len() != 1 && weights.len() != deficits.ncols())
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "weights require positive finite scalar or requirement width".into(),
        ));
    }
    let mut labels = Array1::from_elem(deficits.nrows(), true);
    let mut scores = Array1::from_elem(deficits.nrows(), -1.0);
    for (row_index, row) in deficits.rows().into_iter().enumerate() {
        let good = row.iter().all(|value| *value <= 0.0);
        labels[row_index] = good;
        if row.iter().any(|value| *value == f64::INFINITY) {
            scores[row_index] = f64::INFINITY;
            continue;
        }
        let use_default = if good {
            policy.good == GoodScorePolicy::GeometricMean
        } else {
            policy.bad == BadScorePolicy::EuclideanNorm
        };
        if use_default {
            scores[row_index] = score_deficits(row.insert_axis(Axis(0)), weights)?.1[0];
            continue;
        }
        let mut worst = f64::NEG_INFINITY;
        for (index, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                continue;
            }
            let weight = weights.map_or(1.0, |values| {
                values[if values.len() == 1 { 0 } else { index }]
            });
            let weighted = if value > 0.0 {
                value * weight
            } else {
                value / weight
            };
            if value > 0.0 && weighted == 0.0 {
                return Err(DesignOptError::Numerical(
                    "weighted worst-case deficit is unrepresentable".into(),
                ));
            }
            worst = worst.max(weighted);
        }
        if worst != f64::NEG_INFINITY {
            if !worst.is_finite() {
                return Err(DesignOptError::Numerical(
                    "weighted worst-case score is unrepresentable".into(),
                ));
            }
            scores[row_index] = worst;
        } else if row.iter().any(|value| value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "weighted worst-case score is unrepresentable".into(),
            ));
        }
    }
    Ok((labels, scores))
}

/// A caller-supplied score function for good rows or bad rows. Scores rank rows; they never change labels.
///
/// Every closure `FnMut(ArrayView2<f64>, ArrayView1<f64>) -> Result<Array1<f64>>` implements it.
pub trait DeficitScore {
    /// Return one finite score per row of `deficits`, with any sign.
    ///
    /// `weights` holds one positive finite weight per requirement. Good rows mark inactive requirements with NaN.
    /// Bad rows hold only nonnegative finite violations. Rows with a positive-infinity deficit never reach a scorer.
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>>;
}

impl<F> DeficitScore for F
where
    F: for<'a, 'b> FnMut(ArrayView2<'a, f64>, ArrayView1<'b, f64>) -> Result<Array1<f64>>,
{
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>> {
        self(deficits, weights)
    }
}

// RBT-11 (Rust Basics Teaching): Select an implementation at runtime.
// &mut dyn DeficitScore lends a scorer through its interface without naming the concrete type.
// A method table selects the implementation at runtime. Rust calls this dynamic dispatch.
// The generic forms in RBT-10 select concrete implementations during compilation.
// This reference borrows the callback; ownership remains with its caller.

/// Label deficit rows and score them with optional caller-supplied scorers.
///
/// Inputs, labels, and the infinity rules are those of [`score_deficits`](crate::score_deficits). A missing
/// scorer uses the matching built-in policy of `policy`. The `good` scorer receives the good rows, with inactive
/// requirements as NaN. The `bad` scorer receives the bad rows, with negative and inactive entries replaced by
/// zero. Both receive one weight per requirement. A row with a positive-infinity deficit reaches no scorer and
/// keeps the score positive infinity.
///
/// # Errors
///
/// - The errors of [`score_deficits_with_policy`].
/// - [`DesignOptError::Evaluation`] when a scorer returns another length or a nonfinite score. Scorer errors
///   propagate.
pub fn score_deficits_with_callbacks(
    deficits: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    policy: &DeficitScoringPolicy,
    good: Option<&mut dyn DeficitScore>,
    bad: Option<&mut dyn DeficitScore>,
) -> Result<(Array1<bool>, Array1<f64>)> {
    if good.is_none() && bad.is_none() {
        return score_deficits_with_policy(deficits, weights, policy);
    }
    if deficits.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "deficits must not contain NaN".into(),
        ));
    }
    if let Some(weights) = weights
        && ((weights.len() != 1 && weights.len() != deficits.ncols())
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "score weights require positive finite scalar or requirement width".into(),
        ));
    }
    let expanded_weights = Array1::from_iter((0..deficits.ncols()).map(|index| {
        weights.map_or(1.0, |values| {
            values[if values.len() == 1 { 0 } else { index }]
        })
    }));
    let labels = Array1::from_iter(
        deficits
            .rows()
            .into_iter()
            .map(|row| row.iter().all(|value| *value <= 0.0)),
    );
    let rejected = Array1::from_iter(
        deficits
            .rows()
            .into_iter()
            .map(|row| row.iter().any(|value| *value == f64::INFINITY)),
    );
    let mut scores = Array1::from_elem(deficits.nrows(), f64::INFINITY);
    let good_indices: Vec<usize> = (0..deficits.nrows())
        .filter(|index| labels[*index] && !rejected[*index])
        .collect();
    let bad_indices: Vec<usize> = (0..deficits.nrows())
        .filter(|index| !labels[*index] && !rejected[*index])
        .collect();
    // Keep callback borrows separate so callers can supply independent mutable lifetimes.
    score_selected_rows(
        deficits,
        expanded_weights.view(),
        policy,
        &mut scores,
        &good_indices,
        true,
        good,
    )?;
    score_selected_rows(
        deficits,
        expanded_weights.view(),
        policy,
        &mut scores,
        &bad_indices,
        false,
        bad,
    )?;
    Ok((labels, scores))
}

/// Score the selected good or bad rows and write each score at its original row index.
fn score_selected_rows(
    deficits: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    policy: &DeficitScoringPolicy,
    scores: &mut Array1<f64>,
    indices: &[usize],
    satisfying: bool,
    callback: Option<&mut dyn DeficitScore>,
) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
    let mut selected = ndarray::Array2::<f64>::zeros((indices.len(), deficits.ncols()));
    for (row, &index) in indices.iter().enumerate() {
        selected.row_mut(row).assign(&deficits.row(index));
    }
    let selected_scores = if let Some(callback) = callback {
        selected.mapv_inplace(|value| {
            if satisfying {
                if value == f64::NEG_INFINITY {
                    f64::NAN
                } else {
                    value
                }
            } else {
                value.max(0.0)
            }
        });
        let custom = callback.score(selected.view(), weights)?;
        if custom.len() != indices.len() || custom.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "custom deficit scorer must return one finite score per selected row".into(),
            ));
        }
        custom
    } else {
        score_deficits_with_policy(selected.view(), Some(weights), policy)?.1
    };
    for (&index, &score) in indices.iter().zip(selected_scores.iter()) {
        scores[index] = score;
    }
    Ok(())
}
