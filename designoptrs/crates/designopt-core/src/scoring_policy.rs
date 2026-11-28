//! Built-in score policies change rankings while preserving deficit-based labels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result, score_deficits};

/// Score policy for rows whose active deficits are all nonpositive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GoodScorePolicy {
    /// Negative geometric mean, with weights as normalized exponents.
    #[default]
    GeometricMean,
    /// Largest active margin after dividing each nonpositive margin by its ranking weight.
    WorstCase,
}

/// Score policy for rows containing at least one positive deficit.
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

    /// Return the hyphenated name that DesignOptPy also uses.
    /// Archive serialization keeps its independent serde representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeometricMean => "geometric-mean",
            Self::WorstCase => "worst-case",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return None for an unsupported name.
    /// Accept `geometric-mean` and `worst-case`.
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

    /// Return the hyphenated name that DesignOptPy also uses.
    /// Archive serialization keeps its independent serde representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EuclideanNorm => "euclidean-norm",
            Self::WorstCase => "worst-case",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return None for an unsupported name.
    /// Accept `euclidean-norm` and `worst-case`.
    pub fn from_name(name: &str) -> Option<Self> {
        match crate::choice!(name, ["euclidean-norm", "worst-case"]) {
            Some("euclidean-norm") => Some(Self::EuclideanNorm),
            Some("worst-case") => Some(Self::WorstCase),
            _ => None,
        }
    }
}

/// Independent good-design and bad-design score policies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeficitScoringPolicy {
    /// Policy applied to satisfying rows.
    pub good: GoodScorePolicy,
    /// Policy applied to violating rows.
    pub bad: BadScorePolicy,
}

/// Label deficit rows and calculate scores with explicit built-in policies.
///
/// Inputs and outputs follow `score_deficits`. Labels depend only on deficit signs.
/// Weights must be finite and positive, with scalar or requirement width.
/// Worst-case scores multiply positive deficits by their weights and divide nonpositive margins by them.
/// A heavier requirement then moves both its violation and its satisfying margin toward larger, more restrictive scores.
/// Empty or all-inactive rows score -1. Positive infinity explicitly rejects a row.
/// Worst-case policies optimize the tightest requirement rather than an aggregate margin or violation norm.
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

/// A mutable score function that ranks selected requirement rows without changing their labels.
pub trait DeficitScore {
    /// Return one finite score per selected row, using the expanded positive finite weight vector.
    /// Good rows mark inactive requirements with NaN. Bad rows contain only nonnegative finite violations.
    /// Explicit model rejection never reaches a custom scorer.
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

/// Label deficit rows and rank them with optional mutable good-design and bad-design callbacks.
///
/// Input validation, signed infinity signals, and labels follow `score_deficits`.
/// An absent callback uses the corresponding built-in `policy` selection.
/// Custom good callbacks receive satisfying rows, with inactive requirements represented by NaN.
/// Custom bad callbacks receive finite violating rows with negative and inactive entries replaced by zero.
/// Both callbacks receive the expanded positive finite weight vector and return one finite score per selected row.
/// Returned scores may have either sign. Labels still depend only on the original deficit signs.
/// Positive-infinity rejection rows bypass both callbacks and keep their positive-infinity scores.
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

/// Score selected good or bad rows and place one validated score at each original row index.
/// Custom callbacks receive prepared inactive or violation entries and positive expanded weights.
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
