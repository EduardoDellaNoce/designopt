//! Classification membership arrays reduce along their sample axis while retaining every remaining test dimension.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{ArrayD, ArrayViewD, Axis};
use serde::Serialize;

use crate::{DesignOptError, Result};

/// Five binary classification ratios with the membership arrays' sample axis removed.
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
}

/// Reduce four identically shaped Boolean membership arrays along sample axis zero and return five classification ratios.
///
/// Arrays must have at least one axis. Return the remaining axis shape, including a scalar array for one-dimensional input.
/// Empty sample axes are valid and give NaN wherever a ratio has no participating population.
/// Empty remaining test dimensions remain empty. Inputs need not be mutually exclusive, following Python's membership interface.
/// Each test entry independently uses the usual true-positive, true-negative, false-positive, and false-negative count formulas.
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
    };
    for (index, &fp) in counts[0].indexed_iter() {
        let fn_count = counts[1][index.clone()];
        let tp = counts[2][index.clone()];
        let tn = counts[3][index.clone()];
        let ratio = |numerator: f64, denominator: f64| {
            if denominator == 0.0 {
                f64::NAN
            } else {
                numerator / denominator
            }
        };
        result.accuracy[index.clone()] = ratio(tp + tn, tp + tn + fp + fn_count);
        result.precision[index.clone()] = ratio(tp, tp + fp);
        result.recall[index.clone()] = ratio(tp, tp + fn_count);
        result.specificity[index.clone()] = ratio(tn, tn + fp);
        result.f1_score[index] = ratio(2.0 * tp, 2.0 * tp + fp + fn_count);
    }
    Ok(result)
}
