// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Literal and paired-table behavior, using only test-owned files.

use designopt_io::literals::{
    LiteralLimits, SpreadsheetValue, format_spreadsheet_value, parse_spreadsheet_value,
};
use designopt_io::model_data::{read_workbook_model_data, workbook_model_data};
use designopt_io::workbook::{CellValue as C, Sheet, WorkbookData, WorkbookLimits, write_xlsx};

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
