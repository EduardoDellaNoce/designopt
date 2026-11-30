//! Behavior test of the two bundled model-data workbooks of the workbook lesson: the three reads of the lesson give
//! the documented matrices, names, and row diagnostics, the same values as DesignOptPy on the same files.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_io::model_data::read_workbook_model_data;
use designopt_io::workbook::WorkbookLimits;
use ndarray::Array2;

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return one JSON number, or NaN for the tag `{"state": "nonfinite", "value": "nan"}`.
fn number(value: &serde_json::Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown tag {value}");
    assert_eq!(value["value"], "nan", "unknown nonfinite tag {value}");
    f64::NAN
}

/// Return a JSON matrix (a list of rows) as an `Array2`; NaN tags become NaN.
fn matrix(value: &serde_json::Value, columns: usize) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    let values: Vec<f64> = rows
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(number))
        .collect();
    Array2::from_shape_vec((rows.len(), columns), values).unwrap()
}

/// Return a JSON list of nonnegative integers.
fn indices(value: &serde_json::Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| usize::try_from(entry.as_u64().unwrap()).unwrap())
        .collect()
}

/// Return a JSON list of integer lists.
fn index_lists(value: &serde_json::Value) -> Vec<Vec<usize>> {
    value.as_array().unwrap().iter().map(indices).collect()
}

/// Return a JSON list of strings.
fn names(value: &serde_json::Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap().to_owned())
        .collect()
}

/// Return true when two matrices have one shape and equal values, where NaN equals NaN.
fn same_values(actual: &Array2<f64>, expected: &Array2<f64>) -> bool {
    actual.dim() == expected.dim()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| a == e || (a.is_nan() && e.is_nan()))
}

/// The three reads of the workbook lesson give the documented data of the two packaged workbooks.
///
/// Fixture: `G155-model-data-workbook-layouts.json` with the cases of `surrogate_workbook_layouts`: the one-sheet file
/// with a header and the measure columns 3 and 4, the two-sheet file without a header, and the one-sheet file read
/// without a header. Each case is read from `data/` with the inputs of the vector and compared exactly: the matrices
/// value by value (NaN where the vector holds the nonfinite tag), the names, and the five row diagnostics.
///
/// Regression: a packaged workbook or a lesson read that no longer gives the documented data, names, or diagnostics,
/// and a reader difference between DesignOptRs and DesignOptPy on the same files.
#[test]
fn packaged_workbooks_hold_the_documented_model_data() {
    let vectors = reference_vector("G155-model-data-workbook-layouts.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("data")
            .join(case["file"].as_str().unwrap());
        let data = read_workbook_model_data(
            path,
            &indices(&case["quantity_columns"]),
            case["has_header"].as_bool().unwrap(),
            &WorkbookLimits::default(),
        )
        .unwrap();
        let design_names = names(&case["design_variable_names"]);
        let measure_names = names(&case["measure_names"]);
        assert_eq!(
            data.design_variable_names, design_names,
            "{name}: design names"
        );
        assert_eq!(data.measure_names, measure_names, "{name}: measure names");
        let designs = matrix(&case["design_samples"], design_names.len());
        let measures = matrix(&case["measure_samples"], measure_names.len());
        assert!(
            same_values(&data.design_samples, &designs),
            "{name}: design matrix {}",
            data.design_samples
        );
        assert!(
            same_values(&data.measure_samples, &measures),
            "{name}: measure matrix {}",
            data.measure_samples
        );
        assert_eq!(
            data.invalid_design_rows(),
            indices(&case["invalid_design_rows"]),
            "{name}: invalid design rows"
        );
        assert_eq!(
            data.invalid_measure_rows(),
            indices(&case["invalid_measure_rows"]),
            "{name}: invalid measure rows"
        );
        assert_eq!(
            data.complete_rows(),
            indices(&case["complete_rows"]),
            "{name}: complete rows"
        );
        assert_eq!(
            data.invalid_design_rows_by_column(),
            index_lists(&case["invalid_design_rows_by_column"]),
            "{name}: invalid design rows by column"
        );
        assert_eq!(
            data.invalid_measure_rows_by_column(),
            index_lists(&case["invalid_measure_rows_by_column"]),
            "{name}: invalid measure rows by column"
        );
    }
}
