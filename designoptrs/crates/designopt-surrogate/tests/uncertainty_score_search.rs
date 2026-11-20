//! Protect the evidence, the measure choice, the weights, and the custom scorers of the uncertainty score search.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DeficitConversionPolicy, DeficitScore, DeficitScoringPolicy, DesignBox, Result,
};
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::path::Path;

/// Return the linear model of the worked example: fitted on `x = [[0], [1]]`, `y = [[0], [1]]`, so it predicts `y = x`.
fn identity_model() -> LinearSurrogate {
    let mut model = LinearSurrogate::default();
    model
        .fit(array![[0.0], [1.0]].view(), array![[0.0], [1.0]].view())
        .unwrap();
    model
}

/// Return the requirement `y <= 2` of the worked example (no lower limit, upper limit 2).
fn upper_limit_two() -> DeficitConversionPolicy {
    DeficitConversionPolicy {
        lower_limit: Some(array![f64::NEG_INFINITY]),
        upper_limit: Some(array![2.0]),
        ..Default::default()
    }
}

/// Return `linspace(lower, upper, count)` as one column. The sampler does not use the generator.
fn linspace_sampler(region: &DesignBox, count: usize, _: &mut dyn RngCore) -> Result<Array2<f64>> {
    Ok(Array1::linspace(region.lower()[0], region.upper()[0], count).insert_axis(ndarray::Axis(1)))
}

/// Return the worked-example measures: `y = x`, except `y = 3` at `x = 0.25` and `x = 0.75`.
fn worked_example_measures(samples: ArrayView2<'_, f64>) -> Array2<f64> {
    samples.mapv(|x| if x == 0.25 || x == 0.75 { 3.0 } else { x })
}

/// Return the worked-example evaluation with the performance group only.
fn worked_example_mapping(samples: ArrayView2<'_, f64>) -> Result<LearningEvaluation> {
    LearningEvaluation::new(Some(worked_example_measures(samples)), None, None)
}

/// Decode a reference number, or `None` for the tag `{"state": "unavailable"}`.
fn optional_number(value: &Value) -> Option<f64> {
    if value
        .get("state")
        .is_some_and(|state| state == "unavailable")
    {
        None
    } else {
        Some(value.as_f64().unwrap())
    }
}

/// Decode a list of reference numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|number| number.as_f64().unwrap())
        .collect()
}

/// Decode a reference matrix given as a list of rows.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value.as_array().unwrap().iter().map(numbers).collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).unwrap()
}

/// Decode a list of zero-based indices or counts.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|index| usize::try_from(index.as_u64().unwrap()).unwrap())
        .collect()
}

/// Assert `|actual - expected| <= rtol * |expected|` for every entry.
fn assert_relative(actual: &[f64], expected: &[f64], rtol: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= rtol * e.abs(),
            "{context}: {a} against {e}"
        );
    }
}

/// The search reports the checked ranks, the error band ends, the score strata, the batch layout, and the
/// generator state before the first draw, with the DesignOptPy values of
/// `tests/data/reference-vectors/G203-score-search-evidence.json` (budget 5 and no budget). The worked example uses a
/// deterministic sampler and the training-derived region. Indices, labels, and counts compare exactly; deficits,
/// scores, the threshold, the nearest error score, and the strata with `rtol = 1e-12`; the predicted measures with
/// the absolute tolerance `1e-12`, because the prediction at `x = 0` is a rounding residue near zero.
/// A replay from `initial_rng_state` with the default uniform sampler draws the same candidates.
///
/// Regression: the search must report the error band ends, the coverage strata, and the random state needed for replay.
#[test]
fn score_search_reports_strata_nearest_error_and_generator_state() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G203-score-search-evidence.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rtol = document["tolerance"]["relative"].as_f64().unwrap();
    assert_eq!(rtol, 1e-12);
    let model = identity_model();
    let conversion = upper_limit_two();
    let scoring = DeficitScoringPolicy::default();
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let expected = &case["expected"];
        let budget = optional_number(&case["evaluation_budget"]).map(|value| value as usize);
        let options = UncertaintyScoreSearchOptions {
            candidate_count: document["candidate_count"].as_u64().unwrap() as usize,
            evaluation_budget: budget,
            evaluation_batch_size: document["evaluation_batch_size"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        rng.next_u64();
        let before = rng.clone();
        let mut sampler = linspace_sampler;
        let result = find_uncertainty_score_with(
            &model,
            worked_example_mapping,
            None,
            &conversion,
            &scoring,
            &options,
            UncertaintyScoreSearchCallbacks {
                sampler: Some(&mut sampler),
                ..Default::default()
            },
            &mut rng,
        )
        .unwrap();
        assert_eq!(result.initial_rng_state, Some(before), "{name}");
        assert_eq!(
            result.frozen_conversion_policy.normalization_factor,
            Some(array![2.0]),
            "{name}"
        );
        let region = &expected["sampling_box"];
        assert_eq!(
            result.sampling_box.lower().to_vec(),
            numbers(&region["lower"])
        );
        assert_eq!(
            result.sampling_box.upper().to_vec(),
            numbers(&region["upper"])
        );
        assert_eq!(
            result.candidate_designs,
            matrix(&expected["candidate_designs"]),
            "{name}"
        );
        let predicted = matrix(&expected["predicted_measures"]);
        assert_eq!(result.predicted_measures.dim(), predicted.dim(), "{name}");
        for (a, e) in result.predicted_measures.iter().zip(&predicted) {
            assert!(
                (a - e).abs() <= 1e-12,
                "{name}: predicted measure {a} against {e}"
            );
        }
        assert_relative(
            result.predicted_score.as_slice().unwrap(),
            &numbers(&expected["predicted_score"]),
            rtol,
            name,
        );
        let predicted_label: Vec<bool> = expected["predicted_label"]
            .as_array()
            .unwrap()
            .iter()
            .map(|label| label.as_bool().unwrap())
            .collect();
        assert_eq!(result.predicted_label.to_vec(), predicted_label, "{name}");
        assert_eq!(
            result.checked_indices,
            indices(&expected["checked_indices"]),
            "{name}"
        );
        let evaluated_label: Vec<Option<bool>> = expected["evaluated_label"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_bool)
            .collect();
        assert_eq!(result.evaluated_label, evaluated_label, "{name}");
        for (actual, reference) in result
            .evaluated_score
            .iter()
            .zip(expected["evaluated_score"].as_array().unwrap())
        {
            match optional_number(reference) {
                Some(value) => assert_relative(&[*actual], &[value], rtol, name),
                None => assert!(actual.is_nan(), "{name}: unchecked score {actual}"),
            }
        }
        assert_relative(
            &[
                result.threshold.unwrap(),
                result.nearest_error_score.unwrap(),
            ],
            &[
                expected["threshold"].as_f64().unwrap(),
                expected["nearest_error_score"].as_f64().unwrap(),
            ],
            rtol,
            name,
        );
        assert_eq!(expected["status"], "ObservedErrors");
        assert_eq!(result.status, UncertaintyValidationStatus::ObservedErrors);
        assert_eq!(
            result.error_count,
            expected["error_count"].as_u64().unwrap() as usize
        );
        assert_eq!(
            result.tested_rows,
            expected["tested_rows"].as_u64().unwrap() as usize
        );
        let range = numbers(&expected["tested_absolute_score_range"]);
        assert_relative(
            &[
                result.tested_absolute_score_range.0,
                result.tested_absolute_score_range.1,
            ],
            &range,
            rtol,
            name,
        );
        let strata = matrix(&expected["score_strata"]);
        assert_eq!(result.score_strata.dim(), strata.dim(), "{name}");
        assert_relative(
            &result.score_strata.iter().copied().collect::<Vec<_>>(),
            &strata.iter().copied().collect::<Vec<_>>(),
            rtol,
            name,
        );
        assert_eq!(result.candidate_count, options.candidate_count);
        assert_eq!(result.evaluation_budget, budget);
        assert_eq!(result.evaluation_batch_size, options.evaluation_batch_size);
        let history = result.history.as_ref().unwrap();
        let batch_sizes: Vec<usize> = history
            .iter()
            .map(|record| record.checked_indices.len())
            .collect();
        assert_eq!(batch_sizes, indices(&expected["batch_sizes"]), "{name}");
        let reference_deficit = matrix(&expected["predicted_deficit"]);
        for (record, reference) in history
            .iter()
            .zip(expected["batch_checked_indices"].as_array().unwrap())
        {
            assert_eq!(record.checked_indices, indices(reference), "{name}");
            let deficit = reference_deficit.select(ndarray::Axis(0), &record.checked_indices);
            assert_relative(
                &record.predicted_deficit.iter().copied().collect::<Vec<_>>(),
                &deficit.iter().copied().collect::<Vec<_>>(),
                rtol,
                name,
            );
        }
        let iterations: Vec<usize> = history.iter().map(|record| record.iteration).collect();
        assert_eq!(
            iterations,
            (1..=history.len()).collect::<Vec<_>>(),
            "{name}"
        );
    }

    let options = UncertaintyScoreSearchOptions {
        candidate_count: 9,
        evaluation_budget: Some(3),
        ..Default::default()
    };
    let run = |rng: &mut ChaCha8Rng| {
        find_uncertainty_score_with(
            &model,
            worked_example_mapping,
            None,
            &conversion,
            &scoring,
            &options,
            UncertaintyScoreSearchCallbacks::default(),
            rng,
        )
        .unwrap()
    };
    let first = run(&mut ChaCha8Rng::seed_from_u64(3));
    let replay = run(&mut first.initial_rng_state.clone().unwrap());
    assert_eq!(replay.candidate_designs, first.candidate_designs);
}

/// A full mapping evaluator returns both measure groups and `u32` metadata. With `measure_choice` set to
/// `PhysicalFeasibility`, each batch record keeps both groups and its metadata, `evaluated_measures` is the physical
/// feasibility group, and the labels follow that group: the performance group violates every requirement, but no
/// error is observed.
///
/// Regression: the search must compare the selected measure group and keep the complete evaluation of each batch.
#[test]
fn full_mapping_search_keeps_both_groups_metadata_and_the_selected_measures() {
    let model = identity_model();
    let mut calls = 0_u32;
    let evaluate = |samples: ArrayView2<'_, f64>| -> Result<LearningEvaluation<u32>> {
        calls += 1;
        LearningEvaluation::new(
            Some(samples.mapv(|x| x + 100.0)),
            Some(samples.to_owned()),
            Some(calls),
        )
    };
    let options = UncertaintyScoreSearchOptions {
        candidate_count: 7,
        evaluation_budget: None,
        evaluation_batch_size: 3,
        measure_choice: LearningResponseChoice::PhysicalFeasibility,
        ..Default::default()
    };
    let result = find_uncertainty_score_with(
        &model,
        evaluate,
        None,
        &upper_limit_two(),
        &DeficitScoringPolicy::default(),
        &options,
        UncertaintyScoreSearchCallbacks::default(),
        &mut ChaCha8Rng::seed_from_u64(5),
    )
    .unwrap();
    assert_eq!(result.tested_rows, 7);
    assert_eq!(result.error_count, 0);
    assert_eq!(result.status, UncertaintyValidationStatus::NoErrorsObserved);
    assert!(result.threshold.is_none() && result.nearest_error_score.is_none());
    assert!(
        result
            .evaluated_label
            .iter()
            .all(|label| *label == Some(true))
    );
    let history = result.history.unwrap();
    assert_eq!(history.len(), 3);
    for (number, record) in history.iter().enumerate() {
        let feasibility = record.physical_feasibility.as_ref().unwrap();
        assert_eq!(record.response_metadata, Some(number as u32 + 1));
        assert_eq!(feasibility, &record.evaluated_samples);
        assert_eq!(&record.evaluated_measures, feasibility);
        assert_eq!(
            record.performance.as_ref().unwrap(),
            &record.evaluated_samples.mapv(|x| x + 100.0)
        );
    }
}

/// A custom good scorer that returns `-10` per row gives every predicted good row the score `-10`, and a score
/// weight of 2 doubles the evaluated score of a violating row. Neither changes a predicted or evaluated label, and
/// the result records the custom scorer and the weight.
///
/// Regression: custom scorers and weights must rank the candidates without changing the requirement labels.
#[test]
fn custom_scorer_and_weights_change_scores_but_not_labels() {
    let model = identity_model();
    let conversion = upper_limit_two();
    let scoring = DeficitScoringPolicy::default();
    let options = UncertaintyScoreSearchOptions {
        candidate_count: 9,
        evaluation_budget: None,
        ..Default::default()
    };
    let search = |options: &UncertaintyScoreSearchOptions,
                  score_good: Option<&mut dyn DeficitScore>| {
        let mut sampler = linspace_sampler;
        find_uncertainty_score_with(
            &model,
            worked_example_mapping,
            None,
            &conversion,
            &scoring,
            options,
            UncertaintyScoreSearchCallbacks {
                sampler: Some(&mut sampler),
                // The cast shortens the scorer borrow to the borrow of the local sampler.
                score_good: score_good.map(|score| score as &mut dyn DeficitScore),
                score_bad: None,
            },
            &mut ChaCha8Rng::seed_from_u64(0),
        )
        .unwrap()
    };
    // Labels by design, so the comparison does not depend on the score order.
    let labels_by_design = |result: &UncertaintyScoreSearchResult| {
        let mut labels: Vec<(f64, bool, Option<bool>)> = (0..result.candidate_designs.nrows())
            .map(|row| {
                (
                    result.candidate_designs[[row, 0]],
                    result.predicted_label[row],
                    result.evaluated_label[row],
                )
            })
            .collect();
        labels.sort_by(|a, b| a.0.total_cmp(&b.0));
        labels
    };
    let evaluated_score_at = |result: &UncertaintyScoreSearchResult, design: f64| {
        let row = (0..result.candidate_designs.nrows())
            .find(|&row| result.candidate_designs[[row, 0]] == design)
            .unwrap();
        result.evaluated_score[row]
    };

    let default = search(&options, None);
    assert!(!default.custom_score_good && !default.custom_score_bad);
    assert_eq!(default.deficit_weight, None);
    let mut minus_ten =
        |deficits: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            Ok(Array1::from_elem(deficits.nrows(), -10.0))
        };
    let custom = search(&options, Some(&mut minus_ten));
    assert!(custom.custom_score_good && !custom.custom_score_bad);
    assert!(custom.predicted_label.iter().all(|&label| label));
    assert!(custom.predicted_score.iter().all(|&score| score == -10.0));
    assert_eq!(labels_by_design(&custom), labels_by_design(&default));
    assert_eq!(custom.error_count, default.error_count);

    let weighted_options = UncertaintyScoreSearchOptions {
        deficit_weight: Some(array![2.0]),
        ..options.clone()
    };
    let weighted = search(&weighted_options, None);
    assert_eq!(weighted.deficit_weight, Some(array![2.0]));
    assert!(!weighted.custom_score_good);
    assert_eq!(labels_by_design(&weighted), labels_by_design(&default));
    assert_eq!(evaluated_score_at(&default, 0.25), 0.5);
    assert_eq!(evaluated_score_at(&weighted, 0.25), 1.0);
}
