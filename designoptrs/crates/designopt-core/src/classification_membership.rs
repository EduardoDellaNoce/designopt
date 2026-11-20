//! Classification membership arrays reduce along their sample axis while retaining every remaining test dimension.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{ArrayD, ArrayViewD, Axis};
use serde::Serialize;

use crate::{DesignOptError, Result, classification_evaluation_metrics};

/// Nine binary classification metrics with the membership arrays' sample axis removed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassificationEvaluationArrays {
    /// Correct positive and negative memberships divided by all memberships.
    pub accuracy: ArrayD<f64>,
    /// True-positive memberships divided by true-positive plus false-positive memberships.
    pub precision: ArrayD<f64>,
    /// True-positive memberships divided by true-positive plus false-negative memberships.
    pub recall: ArrayD<f64>,
    /// True-negative memberships divided by true-negative plus false-positive memberships.
    pub specificity: ArrayD<f64>,
    /// Twice true-positive memberships divided by twice true-positive plus both error memberships.
    pub f1_score: ArrayD<f64>,
    /// Mean positive recall and negative specificity. NaN when either population is unavailable.
    pub balanced_accuracy: ArrayD<f64>,
    /// False-positive memberships divided by all expected-negative memberships.
    pub false_positive_rate: ArrayD<f64>,
    /// False-negative memberships divided by all expected-positive memberships.
    pub false_negative_rate: ArrayD<f64>,
    /// Matthews correlation in [-1,1], or NaN when a marginal population is zero.
    pub matthews_correlation: ArrayD<f64>,
}

/// Reduce four identically shaped Boolean membership arrays along sample axis zero and return nine classification metrics.
///
/// Arrays must have at least one axis. Return the remaining axis shape, including a scalar array for one-dimensional input.
/// Empty sample axes are valid and give NaN wherever a ratio has no participating population.
/// Empty remaining test dimensions remain empty. Inputs need not be mutually exclusive, following Python's membership interface.
/// Each test entry independently uses the usual true-positive, true-negative, false-positive, and false-negative count formulas.
/// Matthews correlation uses the factored form of [`ClassificationCounts::metrics`](crate::ClassificationCounts::metrics):
/// each factor `sqrt(count) / sqrt(marginal sum)` lies in `[0, 1]`, so a product neither overflows nor drops a tiny count.
/// Undefined class ratios remain NaN.
pub fn classification_membership_metrics(
    false_positive: ArrayViewD<'_, bool>,
    false_negative: ArrayViewD<'_, bool>,
    true_positive: ArrayViewD<'_, bool>,
    true_negative: ArrayViewD<'_, bool>,
) -> Result<ClassificationEvaluationArrays> {
    let inputs = [false_positive, false_negative, true_positive, true_negative];
    if inputs[0].ndim() == 0
        || inputs
            .iter()
            .any(|input| input.shape() != inputs[0].shape())
    {
        return Err(DesignOptError::InvalidInput(
            "classification membership arrays need identical shapes and a sample axis".into(),
        ));
    }
    let counts: Vec<ArrayD<f64>> = inputs
        .iter()
        .map(|input| {
            input.map_axis(Axis(0), |values| {
                values.iter().filter(|value| **value).count() as f64
            })
        })
        .collect();
    let mut result = ClassificationEvaluationArrays {
        accuracy: ArrayD::zeros(counts[0].raw_dim()),
        precision: ArrayD::zeros(counts[0].raw_dim()),
        recall: ArrayD::zeros(counts[0].raw_dim()),
        specificity: ArrayD::zeros(counts[0].raw_dim()),
        f1_score: ArrayD::zeros(counts[0].raw_dim()),
        balanced_accuracy: ArrayD::zeros(counts[0].raw_dim()),
        false_positive_rate: ArrayD::zeros(counts[0].raw_dim()),
        false_negative_rate: ArrayD::zeros(counts[0].raw_dim()),
        matthews_correlation: ArrayD::zeros(counts[0].raw_dim()),
    };
    for (index, &fp) in counts[0].indexed_iter() {
        let fn_count = counts[1][index.clone()];
        let tp = counts[2][index.clone()];
        let tn = counts[3][index.clone()];
        let metrics = classification_evaluation_metrics(fp, fn_count, tp, tn)?;
        result.accuracy[index.clone()] = metrics.accuracy;
        result.precision[index.clone()] = metrics.precision;
        result.recall[index.clone()] = metrics.recall;
        result.specificity[index.clone()] = metrics.specificity;
        result.f1_score[index.clone()] = metrics.f1_score;
        result.balanced_accuracy[index.clone()] = metrics.balanced_accuracy;
        result.false_positive_rate[index.clone()] = metrics.false_positive_rate;
        result.false_negative_rate[index.clone()] = metrics.false_negative_rate;
        result.matthews_correlation[index] = metrics.matthews_correlation;
    }
    Ok(result)
}
