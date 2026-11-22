//! Protect the OpenDocument preflight extent and error positions against the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::preflight;
use crate::workbook::WorkbookLimits;
use serde_json::Value;
use std::collections::BTreeSet;
use std::io::{Cursor, Write};
use std::path::Path;

/// Return the parsed reference-vector file `name` of this crate.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Build the archive of one vector case: `mimetype` first and stored, then the other members with deflate.
/// A `null` member text writes no member.
fn archive(case: &Value) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("mimetype", stored).unwrap();
    zip.write_all(case["mimetype"].as_str().unwrap().as_bytes())
        .unwrap();
    for (member, key) in [
        ("META-INF/manifest.xml", "manifest_xml"),
        ("content.xml", "content_xml"),
        ("styles.xml", "styles_xml"),
    ] {
        if let Some(text) = case[key].as_str() {
            zip.start_file(member, deflated).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
    }
    zip.finish().unwrap().into_inner()
}

/// Convert an A1 coordinate, such as `D3`, into a zero-based `(row, column)` position.
fn position(coordinate: &str) -> (usize, usize) {
    let split = coordinate
        .find(|character: char| character.is_ascii_digit())
        .unwrap();
    let (letters, digits) = coordinate.split_at(split);
    let column = letters.bytes().fold(0usize, |column, letter| {
        column * 26 + usize::from(letter - b'A' + 1)
    });
    (digits.parse::<usize>().unwrap() - 1, column - 1)
}

/// The preflight of each valid case of `G332-opendocument-cells.json` gives the sheet names in document order,
/// the extent (`maximum_row`, `maximum_column`), and the error positions of DesignOptPy, with the default limits.
/// Fixture: the hand-written archives of the vector. Comparison: exact. Formula coordinates are not compared,
/// because no reader of this crate uses them.
/// Regression: the preflight extent or error positions differ from DesignOptPy, so a reader marks other cells
/// as errors or pads a grid that the parser did not build.
#[test]
fn opendocument_scan_follows_the_python_reference_vector() {
    let vector = reference_vector("G332-opendocument-cells.json");
    let mut valid_cases = 0;
    for case in vector["cases"].as_array().unwrap() {
        let Some(expected) = case.get("expected") else {
            continue;
        };
        valid_cases += 1;
        let name = case["name"].as_str().unwrap();
        let fill_sheet = case["fill_worksheets"]
            .as_array()
            .and_then(|names| names.first())
            .and_then(Value::as_str);
        let scan = preflight(&archive(case), &WorkbookLimits::default(), fill_sheet).unwrap();
        let sheets = expected["sheets"].as_array().unwrap();
        assert_eq!(scan.sheets.len(), sheets.len(), "{name}");
        for (scanned, sheet) in scan.sheets.iter().zip(sheets) {
            assert_eq!(scanned.name, sheet["name"].as_str().unwrap(), "{name}");
            assert_eq!(
                (scanned.rows, scanned.columns),
                (
                    sheet["maximum_row"].as_u64().unwrap() as usize,
                    sheet["maximum_column"].as_u64().unwrap() as usize
                ),
                "{name}"
            );
            let errors = sheet["error_coordinates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|coordinate| position(coordinate.as_str().unwrap()))
                .collect::<BTreeSet<_>>();
            assert_eq!(scanned.errors, errors, "{name}");
        }
    }
    assert_eq!(valid_cases, 3);
}
