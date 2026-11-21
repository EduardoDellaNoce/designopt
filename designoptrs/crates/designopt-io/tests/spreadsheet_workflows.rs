// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Literal and paired-table behavior, using only test-owned files.

use designopt_io::literals::{
    LiteralLimits, SpreadsheetValue, format_spreadsheet_value, parse_spreadsheet_value,
};
use designopt_io::model_data::{read_workbook_model_data, workbook_model_data};
use designopt_io::workbook::{CellValue as C, Sheet, WorkbookData, WorkbookLimits, write_xlsx};
use ndarray::Array2;
use serde_json::Value;
use std::path::Path;

/// Nested values retain matrix shape, text escapes, and one shared element/depth budget.
#[test]
fn spreadsheet_literals_preserve_types_and_reject_malformed_or_oversized_data() {
    let limits = LiteralLimits::default();
    let value = parse_spreadsheet_value("{true, [1d2 NaN; -Inf .5]; 'it''s, text', {[]}}", &limits)
        .unwrap();
    let SpreadsheetValue::Cells(rows) = value else {
        panic!("expected cell rows")
    };
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][0], SpreadsheetValue::Bool(true));
    let SpreadsheetValue::Matrix(matrix) = &rows[0][1] else {
        panic!("expected matrix")
    };
    assert_eq!(matrix.dim(), (2, 2));
    assert_eq!(matrix[[0, 0]], 100.0);
    assert!(matrix[[0, 1]].is_nan());
    assert_eq!(matrix[[1, 0]], f64::NEG_INFINITY);
    assert_eq!(rows[1][0], SpreadsheetValue::Text("it's, text".into()));
    assert_eq!(
        parse_spreadsheet_value("  ordinary text  ", &limits).unwrap(),
        SpreadsheetValue::Text("  ordinary text  ".into())
    );
    assert_eq!(
        parse_spreadsheet_value("''", &limits).unwrap(),
        SpreadsheetValue::Text(String::new())
    );
    let quoted = SpreadsheetValue::Cells(vec![vec![
        SpreadsheetValue::Text("123'quoted".into()),
        SpreadsheetValue::Number(f64::INFINITY),
    ]]);
    assert_eq!(
        parse_spreadsheet_value(
            &format_spreadsheet_value(&quoted, &limits).unwrap(),
            &limits
        )
        .unwrap(),
        quoted
    );
    for bad in [
        "[1,]",
        "[1;2 3]",
        "{1,,2}",
        "{[1},2]}",
        "{\"unterminated}",
        "[system('run')]",
        "[1+2]",
    ] {
        assert!(parse_spreadsheet_value(bad, &limits).is_err(), "{bad}");
    }
    assert!(
        parse_spreadsheet_value(
            "{1,[2 3]}",
            &LiteralLimits {
                max_elements: 2,
                ..limits.clone()
            }
        )
        .is_err()
    );
    assert!(
        parse_spreadsheet_value(
            "{{1}}",
            &LiteralLimits {
                max_depth: 1,
                ..limits.clone()
            }
        )
        .is_err()
    );
    assert!(
        parse_spreadsheet_value(
            "1234",
            &LiteralLimits {
                max_text_bytes: 3,
                ..limits
            }
        )
        .is_err()
    );
}

/// XLSX training imports preserve selected column order and missing cells without inventing zeroes.
#[test]
fn paired_workbook_import_keeps_names_missing_values_and_pairing() {
    let limits = WorkbookLimits::default();
    let data = WorkbookData {
        sheets: vec![Sheet {
            name: "Samples".into(),
            rows: vec![
                vec![C::Text("x".into()), C::Empty, C::Text("response".into())],
                vec![C::Number(2.0), C::Bool(true), C::Text("inf".into())],
                vec![C::Number(3.0), C::Text("unprocessed".into())],
                vec![C::Empty, C::Empty, C::Empty],
            ],
        }],
    };
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("training.xlsx");
    write_xlsx(&path, &data, &limits).unwrap();
    let parsed = read_workbook_model_data(&path, &[2, 1], true, &limits).unwrap();
    assert_eq!(parsed.design_samples.dim(), (2, 1));
    assert_eq!(parsed.measure_samples.dim(), (2, 2));
    assert_eq!(parsed.design_variable_names, ["x"]);
    assert_eq!(parsed.measure_names, ["response", "Column2"]);
    assert_eq!(parsed.measure_samples[[0, 0]], f64::INFINITY);
    assert_eq!(parsed.measure_samples[[0, 1]], 1.0);
    assert!(parsed.measure_samples[[1, 0]].is_nan());
    assert!(parsed.measure_samples[[1, 1]].is_nan());
    assert!(workbook_model_data(&data, &[1, 1], true, &limits).is_err());
    assert!(workbook_model_data(&data, &[3], true, &limits).is_err());
    let mut two = data.clone();
    two.sheets.push(Sheet {
        name: "Responses".into(),
        rows: vec![vec![C::Number(1.0)]],
    });
    assert!(workbook_model_data(&two, &[], true, &limits).is_err());
    assert!(
        workbook_model_data(
            &data,
            &[],
            true,
            &WorkbookLimits {
                max_cells: 2,
                ..limits
            }
        )
        .is_err()
    );
}

/// Decode one reference value: a JSON number, or the tag `{"state": "nonfinite", "value": NAME}`.
fn reference_value(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Decode one tagged reference cell `{"kind": "number" | "text" | "empty", "value": ...}`.
fn reference_cell(cell: &Value) -> C {
    match cell["kind"].as_str() {
        Some("number") => C::Number(reference_value(&cell["value"])),
        Some("text") => C::Text(cell["value"].as_str().unwrap().into()),
        Some("empty") => C::Empty,
        other => panic!("unknown cell kind {other:?}"),
    }
}

/// Decode a list of zero-based indices.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|index| usize::try_from(index.as_u64().unwrap()).unwrap())
        .collect()
}

/// Decode a list of strings.
fn names(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_owned())
        .collect()
}

/// Assert that `actual` has the rows of `expected`: finite values equal exactly, NaN and infinity by kind.
fn assert_matrix_matches(actual: &Array2<f64>, expected: &Value, context: &str) {
    let rows = expected.as_array().unwrap();
    assert_eq!(actual.nrows(), rows.len(), "{context} rows");
    for (r, row) in rows.iter().enumerate() {
        let row = row.as_array().unwrap();
        assert_eq!(actual.ncols(), row.len(), "{context} columns");
        for (c, value) in row.iter().enumerate() {
            let (actual, expected) = (actual[[r, c]], reference_value(value));
            if expected.is_nan() {
                assert!(
                    actual.is_nan(),
                    "{context} [{r}, {c}]: expected NaN, got {actual}"
                );
            } else {
                assert_eq!(actual, expected, "{context} [{r}, {c}]");
            }
        }
    }
}

/// The import reports the data rows with a NaN or infinite design or measure value, the complete rows, and the
/// nonfinite rows of each column, for every case of `tests/data/reference-vectors/G148-workbook-row-diagnostics.json`
/// (DesignOptPy values). Indices and finite values compare exactly; NaN and infinity compare by kind.
/// The vector has no sheet names, and sheet names must differ, so the test names the sheets `Sheet1`, `Sheet2`, and so on.
///
/// Regression: the import must report the rows that complete-case fitting will drop, with zero-based data-row indices
/// that skip the header row.
#[test]
fn workbook_import_reports_invalid_and_complete_data_rows() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G148-workbook-row-diagnostics.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let limits = WorkbookLimits::default();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let sheets = case["sheets"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(index, sheet)| Sheet {
                name: format!("Sheet{}", index + 1),
                rows: sheet
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| row.as_array().unwrap().iter().map(reference_cell).collect())
                    .collect(),
            })
            .collect();
        let data = workbook_model_data(
            &WorkbookData { sheets },
            &indices(&case["quantity_columns"]),
            case["has_header"].as_bool().unwrap(),
            &limits,
        )
        .unwrap();
        let expected = &case["expected"];
        assert_matrix_matches(&data.design_samples, &expected["design_samples"], name);
        assert_matrix_matches(&data.measure_samples, &expected["measure_samples"], name);
        assert_eq!(
            data.design_variable_names,
            names(&expected["design_variable_names"]),
            "{name}"
        );
        assert_eq!(
            data.measure_names,
            names(&expected["measure_names"]),
            "{name}"
        );
        assert_eq!(
            data.invalid_design_rows(),
            indices(&expected["invalid_design_rows"]),
            "{name}"
        );
        assert_eq!(
            data.invalid_measure_rows(),
            indices(&expected["invalid_measure_rows"]),
            "{name}"
        );
        assert_eq!(
            data.complete_rows(),
            indices(&expected["complete_rows"]),
            "{name}"
        );
        let by_column = |key: &str| -> Vec<Vec<usize>> {
            expected[key]
                .as_array()
                .unwrap()
                .iter()
                .map(indices)
                .collect()
        };
        assert_eq!(
            data.invalid_design_rows_by_column(),
            by_column("invalid_design_rows_by_column"),
            "{name}"
        );
        assert_eq!(
            data.invalid_measure_rows_by_column(),
            by_column("invalid_measure_rows_by_column"),
            "{name}"
        );
    }
}
