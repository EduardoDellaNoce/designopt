//! CSV and XLSX cell behavior with small owned temporary fixtures.

use designopt_io::csv::{CsvOptions, read_csv, read_numeric_csv, write_csv, write_numeric_csv};
use designopt_io::workbook::{
    CellValue, Sheet, SheetSelection, WorkbookData, WorkbookLimits, read_workbook,
    read_workbook_sheet, write_xlsx,
};
use std::io::{Cursor, Read, Write};

/// A one-column table keeps its missing cell through a write and read, even though blank lines are skipped on input.
/// This protects against shifting later rows up when a quoted empty field is mistaken for a blank line.
#[test]
fn one_column_missing_cell_survives_a_round_trip() {
    let options = CsvOptions::default();
    let values = vec![vec![Some(1.0)], vec![None], vec![Some(3.0)]];
    let mut bytes = Vec::new();
    write_numeric_csv(&mut bytes, &values, &options).unwrap();
    assert_eq!(
        read_numeric_csv(bytes.as_slice(), &options).unwrap(),
        values
    );
    assert_eq!(
        read_csv(
            b"1

3
"
            .as_slice(),
            &options
        )
        .unwrap()
        .len(),
        2
    );
}

/// Retain quoted UTF-8 text and distinguish numerical missing cells from NaN and infinity.
#[test]
fn csv_retains_quotes_missing_and_special_numbers() {
    let options = CsvOptions::default();
    let text = vec![vec!["a,b".into(), "line\n\"quoted\"".into(), "µm".into()]];
    let mut bytes = Vec::new();
    write_csv(&mut bytes, &text, &options).unwrap();
    assert_eq!(read_csv(bytes.as_slice(), &options).unwrap(), text);
    let values = vec![vec![
        None,
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        Some(-0.0),
        Some(0.1),
    ]];
    let mut bytes = Vec::new();
    write_numeric_csv(&mut bytes, &values, &options).unwrap();
    let restored = read_numeric_csv(bytes.as_slice(), &options).unwrap();
    assert_eq!(restored[0][0], None);
    assert!(restored[0][1].unwrap().is_nan());
    for index in 2..6 {
        assert_eq!(
            restored[0][index].unwrap().to_bits(),
            values[0][index].unwrap().to_bits()
        );
    }
    let small = CsvOptions {
        max_bytes: 2,
        ..options
    };
    assert!(read_csv(b"123".as_slice(), &small).is_err());
    assert!(read_numeric_csv(b"1,text".as_slice(), &CsvOptions::default()).is_err());
    assert!(read_numeric_csv(b"1e9999".as_slice(), &CsvOptions::default()).is_err());
    assert!(write_numeric_csv(Vec::new(), &[vec![]], &CsvOptions::default()).is_err());
}

/// A ragged numerical table reports its shape error even when an earlier field is not a number.
/// A CSV limit error in a later record takes precedence over both.
/// This regression protects the error priority of the single-pass numerical reader.
#[test]
fn numerical_csv_errors_keep_shape_and_limit_priority() {
    let ragged = CsvOptions {
        rectangular: false,
        ..CsvOptions::default()
    };
    let error = read_numeric_csv(b"x,1\n2\n".as_slice(), &ragged).unwrap_err();
    assert!(error.to_string().contains("rectangular"), "{error}");
    let limited = CsvOptions {
        max_rows: 2,
        ..ragged
    };
    let error = read_numeric_csv(b"x,1\n2\n3\n".as_slice(), &limited).unwrap_err();
    assert!(
        error.to_string().contains("row, column, or field limit"),
        "{error}"
    );
    let error = read_numeric_csv(b"1,x\n2,3\n".as_slice(), &CsvOptions::default()).unwrap_err();
    assert!(error.to_string().contains("\"x\""), "{error}");
}

/// The writer counts one cell for a sheet without written cells, as the reader preflight does.
/// It rejects such a workbook at the cell limit, and a workbook that it accepts reads back.
/// This regression protects agreement of the write-time and read-time cell limits.
#[test]
fn workbook_write_and_read_agree_at_the_cell_limit() {
    let data = WorkbookData {
        sheets: vec![
            Sheet {
                name: "Values".into(),
                rows: vec![vec![CellValue::Number(1.0)]],
            },
            Sheet {
                name: "Empty".into(),
                rows: Vec::new(),
            },
        ],
    };
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("limit.xlsx");
    let at_limit = WorkbookLimits {
        max_cells: 2,
        ..WorkbookLimits::default()
    };
    write_xlsx(&path, &data, &at_limit).unwrap();
    assert_eq!(read_workbook(&path, &at_limit).unwrap().sheets.len(), 2);
    let below = WorkbookLimits {
        max_cells: 1,
        ..WorkbookLimits::default()
    };
    assert!(write_xlsx(folder.path().join("below.xlsx"), &data, &below).is_err());
    assert!(read_workbook(&path, &below).is_err());
}

/// The one-sheet reader decodes only the selected sheet, by position or by exact name.
/// An unused sheet that fails only in the decode stage, here by a long text cell, does not block it.
/// This regression protects the selected-sheet contract that batch tables rely on.
#[test]
fn selected_sheet_reader_ignores_decode_limits_of_other_sheets() {
    let data = WorkbookData {
        sheets: vec![
            Sheet {
                name: "Cases".into(),
                rows: vec![vec![CellValue::Text("id".into()), CellValue::Number(2.0)]],
            },
            Sheet {
                name: "Notes".into(),
                rows: vec![vec![CellValue::Text("x".repeat(64))]],
            },
        ],
    };
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("two_sheets.xlsx");
    write_xlsx(&path, &data, &WorkbookLimits::default()).unwrap();
    let short_text = WorkbookLimits {
        max_text_bytes: 8,
        ..WorkbookLimits::default()
    };
    assert!(read_workbook(&path, &short_text).is_err());
    let first = read_workbook_sheet(&path, &short_text, SheetSelection::First).unwrap();
    assert_eq!(first, Some(data.sheets[0].clone()));
    let named = read_workbook_sheet(&path, &short_text, SheetSelection::Named("Cases")).unwrap();
    assert_eq!(named, Some(data.sheets[0].clone()));
    assert!(read_workbook_sheet(&path, &short_text, SheetSelection::Named("Notes")).is_err());
    let missing = read_workbook_sheet(&path, &short_text, SheetSelection::Named("Other")).unwrap();
    assert_eq!(missing, None);
}

/// Retain typed workbook values and leading blank positions without interpreting formulas as executable text.
#[test]
fn workbook_retains_types_positions_and_escaped_markers() {
    let data = WorkbookData {
        sheets: vec![Sheet {
            name: "DesignVariables".into(),
            rows: vec![
                vec![CellValue::Empty, CellValue::Empty],
                vec![
                    CellValue::Empty,
                    CellValue::Text("__designopt_io_v1__:nan".into()),
                    CellValue::Text("=1+2".into()),
                ],
                vec![
                    CellValue::Number(2.5),
                    CellValue::Bool(true),
                    CellValue::Number(f64::INFINITY),
                ],
                vec![
                    CellValue::Number(f64::NEG_INFINITY),
                    CellValue::Number(f64::NAN),
                    CellValue::Error("#N/A".into()),
                ],
                vec![
                    CellValue::DateTime("2026-10-22".into()),
                    CellValue::Text("µm".into()),
                ],
            ],
        }],
    };
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("cells.xlsx");
    write_xlsx(&path, &data, &WorkbookLimits::default()).unwrap();
    let restored = read_workbook(&path, &WorkbookLimits::default()).unwrap();
    let rows = &restored.sheets[0].rows;
    assert_eq!(rows[0][0], CellValue::Empty);
    assert_eq!(rows[1][1], data.sheets[0].rows[1][1]);
    assert_eq!(rows[1][2], CellValue::Text("=1+2".into()));
    assert_eq!(rows[2], data.sheets[0].rows[2]);
    assert!(matches!(rows[3][1],CellValue::Number(number) if number.is_nan()));
    assert_eq!(rows[4][0], CellValue::DateTime("2026-10-22".into()));
    let limits = WorkbookLimits {
        max_cells: 2,
        ..WorkbookLimits::default()
    };
    assert!(read_workbook(&path, &limits).is_err());
}

/// Replace one ZIP XML entry in a small workbook. The temporary fixture remains owned by its test.
fn replace_entry(path: &std::path::Path, name: &str, data: &[u8]) {
    let bytes = std::fs::read(path).unwrap();
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    let mut output = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).unwrap();
        let entry_name = entry.name().unwrap().into_owned();
        output
            .start_file(&entry_name, zip::write::SimpleFileOptions::default())
            .unwrap();
        if entry_name == name {
            output.write_all(data).unwrap();
        } else {
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            output.write_all(&bytes).unwrap();
        }
    }
    std::fs::write(path, output.finish().unwrap().into_inner()).unwrap();
}

/// Reject malicious declared string counts and sparse coordinate bounds before the workbook dependency allocates them.
#[test]
fn workbook_rejects_oversized_xml_allocation_hints() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("cells.xlsx");
    let data = WorkbookData {
        sheets: vec![Sheet {
            name: "Data".into(),
            rows: vec![vec![CellValue::Text("hello".into())]],
        }],
    };
    write_xlsx(&path, &data, &WorkbookLimits::default()).unwrap();
    replace_entry(&path,"xl/sharedStrings.xml",br#"<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" uniqueCount="9999999999999999"><si><t>x</t></si></sst>"#);
    assert!(read_workbook(&path, &WorkbookLimits::default()).is_err());
    write_xlsx(&path, &data, &WorkbookLimits::default()).unwrap();
    replace_entry(&path,"xl/worksheets/sheet1.xml",br#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1048576"><c><v>1</v></c></row></sheetData></worksheet>"#);
    assert!(read_workbook(&path, &WorkbookLimits::default()).is_err());

    let repeated = WorkbookData {
        sheets: vec![Sheet {
            name: "Repeated".into(),
            rows: vec![vec![CellValue::Text("x".repeat(1000))]; 100],
        }],
    };
    write_xlsx(&path, &repeated, &WorkbookLimits::default()).unwrap();
    let mut limited = WorkbookLimits::default();
    limited.zip.max_total_bytes = 50_000;
    assert!(read_workbook(&path, &limited).is_err());
}
