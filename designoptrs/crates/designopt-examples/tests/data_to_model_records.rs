//! Protect the packaged data-to-model workbooks and the model and problem records against the DesignOptPy reference
//! vectors, so both implementations read the same data and each reads the records of the other.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};

use designopt_core::DesignOptError;
use designopt_examples::data_to_model::{
    LinearModelRecord, SURROGATE_EVALUATOR_ID, SURROGATE_EVALUATOR_VERSION, XRayProblemRecord,
};
use designopt_io::model_data::read_workbook_model_data;
use designopt_io::workbook::WorkbookLimits;
use designopt_surrogate::{LinearSurrogate, TrainableModel};
use ndarray::{Array2, Axis};

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return the packaged data file `name` of this crate.
fn packaged(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(name)
}

/// Return a JSON list of numbers as `f64` values.
fn floats(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Return a JSON list of rows as a matrix.
fn matrix(value: &serde_json::Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value.as_array().unwrap().iter().map(floats).collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).unwrap()
}

/// Return a JSON list of texts.
fn texts(value: &serde_json::Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap().to_owned())
        .collect()
}

/// Return true when `actual` equals `expected` within the relative tolerance `tolerance` (exactly for zero).
fn relatively_close(actual: f64, expected: f64, tolerance: f64) -> bool {
    (actual - expected).abs() <= tolerance * expected.abs()
}

/// The packaged data workbook reads to the DesignOptPy data, and its all-rows affine fit to the same coefficients.
///
/// Fixture: `data/NoisyLinearData.xlsx` read with the measure columns `[3, 4]` and a header row, and
/// `G236-noisy-linear-data.json`. Tolerances: shapes, names, and the first and last rows exactly; the column sums
/// within `1e-12` relative (the summation order may differ); the `LinearSurrogate` coefficients (intercept row first)
/// within `1e-9` relative.
///
/// Regression: a packaged file or a workbook reader that changes the data, or a fit that changes the model.
#[test]
fn packaged_noisy_linear_data_matches_the_reference_vector() {
    let vectors = reference_vector("G236-noisy-linear-data.json");
    let case = &vectors["cases"][0];
    let columns: Vec<usize> = case["quantity_columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as usize)
        .collect();
    let data = read_workbook_model_data(
        packaged(case["file"].as_str().unwrap()),
        &columns,
        case["has_header"].as_bool().unwrap(),
        &WorkbookLimits::default(),
    )
    .unwrap();
    let shape = |value: &serde_json::Value| {
        let values = floats(value);
        (values[0] as usize, values[1] as usize)
    };
    assert_eq!(data.design_samples.dim(), shape(&case["design_shape"]));
    assert_eq!(data.measure_samples.dim(), shape(&case["measure_shape"]));
    assert_eq!(
        data.design_variable_names,
        texts(&case["design_variable_names"])
    );
    assert_eq!(data.measure_names, texts(&case["measure_names"]));
    let last = data.design_samples.nrows() - 1;
    for (values, row, key) in [
        (&data.design_samples, 0, "first_design_row"),
        (&data.measure_samples, 0, "first_measure_row"),
        (&data.design_samples, last, "last_design_row"),
        (&data.measure_samples, last, "last_measure_row"),
    ] {
        assert_eq!(values.row(row).to_vec(), floats(&case[key]), "{key}");
    }
    for (values, key) in [
        (&data.design_samples, "design_column_sums"),
        (&data.measure_samples, "measure_column_sums"),
    ] {
        for (actual, expected) in values.sum_axis(Axis(0)).iter().zip(floats(&case[key])) {
            assert!(
                relatively_close(*actual, expected, 1e-12),
                "{key}: {actual} vs {expected}"
            );
        }
    }
    let mut model = LinearSurrogate::default();
    model
        .fit(data.design_samples.view(), data.measure_samples.view())
        .unwrap();
    let expected = matrix(&case["coefficients"]);
    let actual = model.coefficients().unwrap();
    assert_eq!(actual.dim(), expected.dim());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert!(
            relatively_close(*actual, *expected, 1e-9),
            "coefficient {actual} vs {expected}"
        );
    }
}

/// A DesignOptPy model record reads, predicts the DesignOptPy predictions, and writes back the same JSON value.
///
/// Fixture: `G238-linear-model-record.json`, records with and without an intercept, each fitted to rows 0 to 5 of
/// the packaged data, with three probe designs and their predictions. Tolerances: the predictions within `1e-12`
/// relative; `to_json` equals the DesignOptPy record exactly (equal `serde_json::Value`, so equal number kinds), and
/// `from_json` of it gives an equal record.
///
/// Regression: a record format or a prediction rule that differs between the languages.
#[test]
fn linear_model_record_from_the_reference_vector_reproduces_its_predictions() {
    let vectors = reference_vector("G238-linear-model-record.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let record = LinearModelRecord::from_json(&case["record"]).unwrap();
        let predictions = record
            .predict(matrix(&case["probe_designs"]).view())
            .unwrap();
        let expected = matrix(&case["predictions"]);
        assert_eq!(predictions.dim(), expected.dim(), "{name}");
        for (actual, expected) in predictions.iter().zip(&expected) {
            assert!(
                relatively_close(*actual, *expected, 1e-12),
                "{name}: prediction {actual} vs {expected}"
            );
        }
        let written = record.to_json();
        assert_eq!(written, case["record"], "{name}: written record");
        assert_eq!(
            LinearModelRecord::from_json(&written).unwrap(),
            record,
            "{name}"
        );
    }
}

/// The problem record of the packaged X-Ray workbook equals the DesignOptPy record.
///
/// Fixture: `data/XRayInputNoisyLinearData.xlsx` read with `read_xray_workbook`, and `G238-problem-record.json`.
/// Tolerance: exact `serde_json::Value` equality. It holds because both languages write the effective display names
/// (`"x1"`, `"y1"`, ... for the empty workbook cells), lowercase colors, and the same number kinds. `from_json` of the
/// written value gives an equal record.
///
/// Regression: a converted workbook, a workbook reader, or a record writer that differs between the languages.
#[test]
fn problem_record_of_the_packaged_workbook_matches_the_reference_vector() {
    let vectors = reference_vector("G238-problem-record.json");
    let case = &vectors["cases"][0];
    let config = designopt_xray::workbook::read_xray_workbook(
        packaged(case["file"].as_str().unwrap()),
        SURROGATE_EVALUATOR_ID,
        SURROGATE_EVALUATOR_VERSION,
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    let record = XRayProblemRecord::from_config(&config);
    let written = record.to_json();
    assert_eq!(written, case["record"]);
    assert_eq!(XRayProblemRecord::from_json(&written).unwrap(), record);
}

/// The record readers reject an unknown key, a broken row partition, an invalid entry, and a contradictory design space.
///
/// Fixture: the reference records of `G238-linear-model-record.json` and `G238-problem-record.json`, each with one
/// change. Expectation: an input error that names the key. DesignOptPy applies the same checks; its tests do not
/// cover them.
///
/// Regression: a damaged record that a reader accepts and that then rebuilds a wrong model or problem.
#[test]
fn record_readers_reject_unknown_keys_and_inconsistent_contents() {
    let rejects = |result: Result<(), DesignOptError>, key: &str| match result {
        Err(DesignOptError::InvalidInput(message)) => {
            assert!(message.contains(key), "{message} does not name {key}");
        }
        other => panic!("expected an input error that names {key}, got {other:?}"),
    };
    let model = reference_vector("G238-linear-model-record.json")["cases"][0]["record"].clone();
    let mut unknown = model.clone();
    unknown["comment"] = serde_json::Value::from("extra");
    rejects(LinearModelRecord::from_json(&unknown).map(drop), "comment");
    let mut partition = model.clone();
    partition["excluded_rows"] = serde_json::json!([7]);
    rejects(
        LinearModelRecord::from_json(&partition).map(drop),
        "excluded_rows",
    );

    let problem = reference_vector("G238-problem-record.json")["cases"][0]["record"].clone();
    let mut entry = problem.clone();
    entry["design_variables"][0]["box_upper"] = serde_json::Value::from(25.0);
    rejects(
        XRayProblemRecord::from_json(&entry).map(drop),
        "design_variables[0]",
    );
    let mut space = problem.clone();
    space["design_space"]["upper"][0] = serde_json::Value::from(21.0);
    rejects(
        XRayProblemRecord::from_json(&space).map(drop),
        "design_space",
    );
}
