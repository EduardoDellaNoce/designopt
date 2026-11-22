//! Protects the figure-free comparison data of batches: the metric series with their masks and
//! statuses, the box measure normalization, and the one-option sensitivity selections, against
//! the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_sso::batch::{
    BatchCase, BatchConfiguration, BatchMetricSeries, BatchOptionValue, BatchSeriesStatus,
    BoxIterationMetrics, BoxMeasureNormalization, BoxMeasureStage, BoxRunMetrics,
    ComponentIterationMetrics, ComponentRunMetrics, OptionValues, SensitivitySelection,
    batch_box_metric_series, batch_component_metric_series, prepare_box_options,
    sensitivity_selections,
};
use designopt_sso::components::ComponentTerminationReason;
use designopt_sso::{BoxSsoOptions, IterationTimings, OptimizationPhase, SsoTerminationReason};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return whether a vector value is the tag `{"state": "unavailable"}`.
fn unavailable(value: &Value) -> bool {
    value.get("state").and_then(Value::as_str) == Some("unavailable")
}

/// Decode one number of a vector: a JSON number, or a `nonfinite` tag.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value.get("value").and_then(Value::as_str) {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        _ => panic!("unexpected vector number {value}"),
    }
}

/// Decode a JSON list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().expect("list").iter().map(number).collect()
}

/// Decode a JSON list of Booleans.
fn flags(value: &Value) -> Vec<bool> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| item.as_bool().expect("Boolean"))
        .collect()
}

/// Decode a JSON list of zero-based indices.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| item.as_u64().expect("index") as usize)
        .collect()
}

/// Compare two values with a relative tolerance; NaN equals NaN.
fn close(actual: f64, expected: f64, relative: f64) -> bool {
    (actual.is_nan() && expected.is_nan())
        || actual == expected
        || (actual - expected).abs() <= relative * expected.abs()
}

/// Build declared batch cases from the vector cases: `id`, `reference_id` (empty for none), and
/// numeric `options`.
fn declared_cases(value: &Value) -> Vec<BatchCase<BatchConfiguration>> {
    value
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| {
            let reference = case["reference_id"].as_str().expect("reference text");
            let options: BatchConfiguration = case["options"]
                .as_object()
                .expect("options")
                .iter()
                .map(|(name, value)| (name.clone(), BatchOptionValue::Number(number(value))))
                .collect();
            BatchCase::new(
                case["id"].as_str().expect("id"),
                (!reference.is_empty()).then(|| reference.to_string()),
                options,
            )
            .expect("valid case")
        })
        .collect()
}

/// Return one box iteration record with the given series values and neutral other fields.
fn box_iteration(cumulative: usize, purity: f64, measure: f64) -> BoxIterationMetrics {
    BoxIterationMetrics {
        phase: OptimizationPhase::Exploration,
        iteration: 1,
        evaluations: 0,
        cumulative_evaluations: cumulative,
        purity_before_trim: purity,
        good_count: 0,
        physically_feasible_count: 0,
        acceptable_count: 0,
        useful_count: 0,
        joint_count: 0,
        growth_rate: None,
        measure_before_trim: measure,
        measure_after_trim: measure,
        normalized_measure_before_trim: None,
        normalized_measure_after_trim: None,
        ratio_measure_change_before_trim: f64::NAN,
        ratio_measure_change_after_trim: f64::NAN,
        interval_size_before_trim: Vec::new(),
        interval_size_after_trim: Vec::new(),
        normalized_interval_size_before_trim: Vec::new(),
        normalized_interval_size_after_trim: Vec::new(),
        ratio_interval_size_change_before_trim: Vec::new(),
        ratio_interval_size_change_after_trim: Vec::new(),
        timings: IterationTimings::default(),
        cumulative_seconds: 0.0,
        rolled_back: false,
    }
}

/// Return box run metrics with the given history and final measure; other totals are neutral.
fn box_metrics(history: Option<Vec<BoxIterationMetrics>>, final_measure: f64) -> BoxRunMetrics {
    BoxRunMetrics {
        iterations: history.as_ref().map_or(0, Vec::len),
        evaluated_rows: 0,
        evaluation_batches: 0,
        termination_reason: SsoTerminationReason::IterationLimit,
        termination_reasons: Vec::new(),
        has_useful_retained_evidence: false,
        final_measure,
        domain_measure: None,
        final_box_volume: None,
        normalized_box_volume: None,
        is_using_requirement_spaces: false,
        exploration_span: None,
        consolidation_span: None,
        elapsed_seconds: 0.0,
        history,
    }
}

/// Build box run metrics from a vector metric record (`cumulative_evaluations`, `purity`,
/// `measure_before_trim`, optional `final_measure`).
fn vector_box_metrics(value: &Value) -> BoxRunMetrics {
    let cumulative = indices(&value["cumulative_evaluations"]);
    let purity = numbers(&value["purity"]);
    let measure = numbers(&value["measure_before_trim"]);
    let history = (0..measure.len())
        .map(|i| box_iteration(cumulative[i], purity[i], measure[i]))
        .collect();
    box_metrics(
        Some(history),
        value.get("final_measure").map_or(f64::NAN, number),
    )
}

/// Build component run metrics from a vector metric record; a NaN measure becomes `None`.
fn vector_component_metrics(value: &Value) -> ComponentRunMetrics {
    let cumulative = indices(&value["cumulative_evaluations"]);
    let purity = numbers(&value["purity"]);
    let measure = numbers(&value["measure_before_trim"]);
    let history = (0..measure.len())
        .map(|i| ComponentIterationMetrics {
            phase: OptimizationPhase::Exploration,
            iteration: 1,
            evaluations: 0,
            cumulative_evaluations: cumulative[i],
            purity_before_trim: purity[i],
            good_count: 0,
            physically_feasible_count: 0,
            acceptable_count: 0,
            useful_count: 0,
            joint_count: 0,
            growth_rate: None,
            measures_before: Vec::new(),
            measures_after: Vec::new(),
            measure_before_trim: (!measure[i].is_nan()).then_some(measure[i]),
            measure_after_trim: None,
            normalized_measure_before_trim: None,
            normalized_measure_after_trim: None,
            ratio_measure_change_before_trim: None,
            ratio_measure_change_after_trim: None,
            normalized_component_measure_before_trim: Vec::new(),
            normalized_component_measure_after_trim: Vec::new(),
            ratio_component_measure_change_before_trim: Vec::new(),
            ratio_component_measure_change_after_trim: Vec::new(),
            generated_padding: 0,
            used_padding: 0,
            padding_ratio: 0.0,
            shape_samples: 0,
            sampler_proposals: 0,
            timings: IterationTimings::default(),
            elapsed_seconds: 0.0,
            cumulative_seconds: 0.0,
            rolled_back: false,
        })
        .collect();
    ComponentRunMetrics {
        iterations: measure.len(),
        evaluated_rows: 0,
        evaluation_batches: 0,
        sampler_proposals: 0,
        termination_reason: ComponentTerminationReason::IterationLimit,
        termination_reasons: Vec::new(),
        has_useful_retained_evidence: false,
        geometry_status: None,
        final_measure: None,
        final_component_measures: Vec::new(),
        is_using_requirement_spaces: false,
        exploration_span: None,
        consolidation_span: None,
        elapsed_seconds: 0.0,
        history: Some(history),
    }
}

/// Assert that one series equals a vector series: values within relative `1e-12` (NaN equals
/// NaN), masks, status, and ID exactly. The vectors hold no `run_status` (precomputed metrics in
/// DesignOptPy), so it is not compared.
fn assert_series(actual: &BatchMetricSeries, expected: &Value, case: &str) {
    assert_eq!(actual.id, expected["id"].as_str().expect("id"), "{case}");
    for (values, key) in [
        (&actual.measure, "measure"),
        (&actual.purity, "purity"),
        (&actual.evaluations, "evaluations"),
    ] {
        let wanted = numbers(&expected[key]);
        assert_eq!(values.len(), wanted.len(), "{case}: {key} length");
        assert!(
            values
                .iter()
                .zip(&wanted)
                .all(|(a, b)| close(*a, *b, 1e-12)),
            "{case}: {key} {values:?} != {wanted:?}"
        );
    }
    let masks = &expected["availability"];
    assert_eq!(
        actual.availability.measure,
        flags(&masks["measure"]),
        "{case}"
    );
    assert_eq!(
        actual.availability.purity,
        flags(&masks["purity"]),
        "{case}"
    );
    assert_eq!(
        actual.availability.evaluations,
        flags(&masks["evaluations"]),
        "{case}"
    );
    assert_eq!(
        Some(actual.status),
        BatchSeriesStatus::from_name(expected["status"].as_str().expect("status")),
        "{case}"
    );
}

/// The series functions reproduce the DesignOptPy vectors: the four box cases `full`, `gap`,
/// `empty`, and `missing` (statuses `available`, `available`, `unavailable`,
/// `processed-unavailable`), the selection `["missing", "full"]` in case order, and the three
/// normalization choices of a component batch (sampled box measure 20, returned box measure 5,
/// given box measure 10), box series included. Values compare with relative tolerance `1e-12`
/// (NaN equals NaN); masks, statuses, IDs, and `normalization` presence compare exactly.
///
/// Regression: series that differ from DesignOptPy, missing evidence read as zero, or a wrong
/// divisor.
#[test]
fn metric_series_match_the_reference_vectors() {
    let vector = reference_vector("G042-box-metric-series.json");
    for case in vector["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let inputs = &case["inputs"];
        let cases = declared_cases(&inputs["cases"]);
        let metrics: Vec<BoxRunMetrics> = inputs["metrics"]
            .as_array()
            .expect("metrics")
            .iter()
            .map(vector_box_metrics)
            .collect();
        let borrowed: Vec<&BoxRunMetrics> = metrics.iter().collect();
        let case_ids: Option<Vec<String>> = (!unavailable(&inputs["case_ids"])).then(|| {
            inputs["case_ids"]
                .as_array()
                .expect("case_ids")
                .iter()
                .map(|id| id.as_str().expect("id").to_string())
                .collect()
        });
        let result = batch_box_metric_series(&cases, &borrowed, case_ids.as_deref())
            .expect("valid box series");
        let expected = case["expected"]["series"].as_array().expect("series");
        assert_eq!(result.series.len(), expected.len(), "{name}");
        for (actual, wanted) in result.series.iter().zip(expected) {
            assert_series(actual, wanted, name);
            assert_eq!(actual.run_status.as_deref(), Some("iteration-limit"));
        }
        assert!(result.box_series.is_none() && result.normalization.is_none());
    }
    let vector = reference_vector("G042-component-metric-series-normalization.json");
    for case in vector["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let inputs = &case["inputs"];
        let cases = declared_cases(&inputs["cases"]);
        let metrics: Vec<ComponentRunMetrics> = inputs["metrics"]
            .as_array()
            .expect("metrics")
            .iter()
            .map(vector_component_metrics)
            .collect();
        let borrowed: Vec<&ComponentRunMetrics> = metrics.iter().collect();
        let box_run = vector_box_metrics(&inputs["box_result"]);
        let normalization = BoxMeasureNormalization {
            stage: BoxMeasureStage::from_name(inputs["box_measure_stage"].as_str().expect("stage"))
                .expect("known stage"),
            comparison: (!unavailable(&inputs["box_measure_comparison"]))
                .then(|| number(&inputs["box_measure_comparison"])),
        };
        let result =
            batch_component_metric_series(&cases, &borrowed, Some(&box_run), &normalization, None)
                .expect("valid component series");
        let expected = &case["expected"];
        for (actual, wanted) in result
            .series
            .iter()
            .zip(expected["series"].as_array().expect("series"))
        {
            assert_series(actual, wanted, name);
        }
        assert_series(
            result.box_series.as_ref().expect("box series"),
            &expected["box_series"],
            name,
        );
        let divisor = result.normalization.expect("normalization");
        assert!(
            close(divisor, number(&expected["normalization"]), 1e-12),
            "{name}"
        );
    }
}

/// A box run without retained history (`history: None`) and one with an empty history are
/// `unavailable` with empty vectors, not series of zeros, and a box measure without history is
/// rejected for the default stage. Fixture: one case `a` with `history: None`, one case `b` with
/// an empty history. Statuses compare exactly.
///
/// Regression: a fabricated zero for an unretained history, or a divisor taken from no evidence.
#[test]
fn unretained_history_is_unavailable_not_zero() {
    let cases = vec![
        BatchCase::new("a", None, ()).expect("case"),
        BatchCase::new("b", None, ()).expect("case"),
    ];
    let unretained = box_metrics(None, 2.0);
    let empty = box_metrics(Some(Vec::new()), 2.0);
    let result = batch_box_metric_series(&cases, &[&unretained, &empty], None).expect("series");
    for series in &result.series {
        assert_eq!(series.status, BatchSeriesStatus::Unavailable);
        assert!(series.measure.is_empty() && series.purity.is_empty());
        assert!(series.evaluations.is_empty() && series.availability.measure.is_empty());
    }
    let component = vector_component_metrics(&serde_json::json!({
        "cumulative_evaluations": [2], "purity": [0.5], "measure_before_trim": [3.0]
    }));
    let error = batch_component_metric_series(
        &cases[..1],
        &[&component],
        Some(&unretained),
        &BoxMeasureNormalization::default(),
        None,
    );
    assert!(matches!(
        error,
        Err(DesignOptError::InvalidInput(message))
            if message == "box_result has no retained measure history; supply box_measure_comparison"
    ));
}

/// Assert that the selections equal the vector selections: indices, IDs, names, and sources
/// exactly; values within relative `1e-12`.
fn assert_selections(actual: &[SensitivitySelection], expected: &Value, case: &str) {
    let expected = expected.as_array().expect("selections");
    assert_eq!(actual.len(), expected.len(), "{case}: {actual:?}");
    for (selection, wanted) in actual.iter().zip(expected) {
        assert_eq!(
            selection.reference_index,
            wanted["reference_index"].as_u64().expect("index") as usize,
            "{case}"
        );
        assert_eq!(
            selection.reference_id,
            wanted["reference_id"].as_str().expect("id")
        );
        assert_eq!(
            selection.option_name,
            wanted["option_name"].as_str().expect("name")
        );
        assert_eq!(
            selection.value_source.as_str(),
            wanted["value_source"].as_str().expect("source"),
            "{case}"
        );
        assert_eq!(
            selection.related_indices,
            indices(&wanted["related_indices"]),
            "{case}"
        );
        assert_eq!(
            selection.individual_indices,
            indices(&wanted["individual_indices"]),
            "{case}"
        );
        for (values, key) in [
            (&selection.related_values, "related_values"),
            (&selection.individual_values, "individual_values"),
        ] {
            let target = numbers(&wanted[key]);
            assert_eq!(values.len(), target.len(), "{case}: {key}");
            assert!(
                values
                    .iter()
                    .zip(&target)
                    .all(|(a, b)| close(*a, *b, 1e-12)),
                "{case}"
            );
        }
    }
}

/// The selections reproduce the DesignOptPy vectors: the declared `gain`/`other` fixture, two
/// reference groups with a tie (`OptionValues::Declared`), and three executed fixtures
/// (`OptionValues::ExecutedBox`): equalized and separated `maximum_iterations`, and a `growth_rate`
/// selection with equalized iterations. Each executed record is `prepare_box_options` of the
/// vector's box batch-table column values over `BoxSsoOptions::default()`. Indices and sources
/// compare exactly; values with relative tolerance `1e-12`.
///
/// Regression: selections that differ from DesignOptPy, or a false option effect that the case
/// limits removed.
#[test]
fn sensitivity_selections_match_the_reference_vectors() {
    let vector = reference_vector("G043-sensitivity-selections-declared.json");
    for case in vector["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let cases = declared_cases(&case["inputs"]["cases"]);
        let selections =
            sensitivity_selections(&cases, OptionValues::Declared).expect("declared selections");
        assert_selections(&selections, &case["expected"]["selections"], name);
    }
    let vector = reference_vector("G043-sensitivity-selections-executed.json");
    for case in vector["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let cases = declared_cases(&case["inputs"]["cases"]);
        let executed: Vec<BoxSsoOptions> = case["inputs"]["executed"]
            .as_array()
            .expect("executed")
            .iter()
            .map(|columns| {
                let configuration: BatchConfiguration = columns
                    .as_object()
                    .expect("columns")
                    .iter()
                    .map(|(column, value)| {
                        (column.clone(), BatchOptionValue::Number(number(value)))
                    })
                    .collect();
                prepare_box_options(&configuration, &BoxSsoOptions::default())
                    .expect("valid executed options")
            })
            .collect();
        let selections = sensitivity_selections(&cases, OptionValues::ExecutedBox(&executed))
            .expect("executed selections");
        assert_selections(&selections, &case["expected"]["selections"], name);
    }
}
