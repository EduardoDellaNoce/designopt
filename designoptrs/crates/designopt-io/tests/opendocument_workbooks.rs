//! Protect OpenDocument spreadsheet (`.ods`) reading: values, error cells, fills, format errors, and the preflight bounds.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_io::model_data::read_workbook_model_data;
use designopt_io::workbook::{CellValue, WorkbookLimits, read_cell_fills, read_workbook};
use serde_json::Value;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

/// Return the parsed reference-vector file `name` of this crate.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return the archive bytes of the given members, with `mimetype` first and stored; a `None` member is not written.
fn archive(mimetype: &str, manifest: Option<&str>, content: &str, styles: Option<&str>) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("mimetype", stored).unwrap();
    zip.write_all(mimetype.as_bytes()).unwrap();
    for (member, text) in [
        ("META-INF/manifest.xml", manifest),
        ("content.xml", Some(content)),
        ("styles.xml", styles),
    ] {
        if let Some(text) = text {
            zip.start_file(member, deflated).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
    }
    zip.finish().unwrap().into_inner()
}

/// Write the archive of one vector case to `folder/<name>.ods` and return the path.
fn write_case(folder: &Path, case: &Value) -> PathBuf {
    let path = folder.join(format!("{}.ods", case["name"].as_str().unwrap()));
    let bytes = archive(
        case["mimetype"].as_str().unwrap(),
        case["manifest_xml"].as_str(),
        case["content_xml"].as_str().unwrap(),
        case["styles_xml"].as_str(),
    );
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Decode a vector number: a JSON number, or the nonfinite tag.
fn number(value: &Value) -> f64 {
    match value.get("state") {
        None => value.as_f64().unwrap(),
        Some(_) => match value["value"].as_str().unwrap() {
            "nan" => f64::NAN,
            "positive_infinity" => f64::INFINITY,
            "negative_infinity" => f64::NEG_INFINITY,
            other => panic!("unknown nonfinite tag {other}"),
        },
    }
}

/// Return whether a native cell equals a vector cell: numbers exactly, with NaN equal to NaN.
fn cell_matches(cell: &CellValue, expected: &Value) -> bool {
    match (expected["kind"].as_str().unwrap(), cell) {
        ("empty", CellValue::Empty) => true,
        ("number", CellValue::Number(value)) => {
            let expected = number(&expected["value"]);
            *value == expected || (value.is_nan() && expected.is_nan())
        }
        ("text", CellValue::Text(text)) => text == expected["value"].as_str().unwrap(),
        ("bool", CellValue::Bool(value)) => *value == expected["value"].as_bool().unwrap(),
        ("date-time", CellValue::DateTime(_)) => true,
        ("error", CellValue::Error(text)) => text == expected["value"].as_str().unwrap(),
        _ => false,
    }
}

/// Convert an A1 coordinate, such as `F1`, into a zero-based `(row, column)` position.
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

/// Convert `#rrggbb` text into red, green, and blue bytes.
fn rgb(text: &str) -> [u8; 3] {
    let channel = |index: usize| u8::from_str_radix(&text[index..index + 2], 16).unwrap();
    [channel(1), channel(3), channel(5)]
}

/// Every case of `G332-opendocument-cells.json` gives the values, error cells, fills, and format errors of DesignOptPy.
#[test]
fn opendocument_cells_follow_the_python_reference_vector() {
    let folder = tempfile::tempdir().unwrap();
    let limits = WorkbookLimits::default();
    let vector = reference_vector("G332-opendocument-cells.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let path = write_case(folder.path(), case);
        let result = read_workbook(&path, &limits);
        if let Some(error) = case.get("error") {
            // A format error has a message shared with DesignOptPy. The parser case `whitespace-in-row` has none.
            match (error.get("message"), result) {
                (Some(message), Err(DesignOptError::InvalidInput(text))) => {
                    assert_eq!(text, message.as_str().unwrap(), "{name}");
                }
                (None, Err(DesignOptError::Io(text))) => {
                    assert!(text.starts_with("parse ODS workbook: "), "{name}: {text}");
                }
                (_, other) => panic!("{name}: unexpected result {other:?}"),
            }
            continue;
        }
        let data = result.unwrap();
        let sheets = case["expected"]["sheets"].as_array().unwrap();
        assert_eq!(data.sheets.len(), sheets.len(), "{name}");
        let fill_worksheets = case["fill_worksheets"].as_array().unwrap();
        for (sheet, expected) in data.sheets.iter().zip(sheets) {
            assert_eq!(sheet.name, expected["name"].as_str().unwrap(), "{name}");
            let rows = expected["rows"].as_array().unwrap();
            assert_eq!(sheet.rows.len(), rows.len(), "{name}");
            for (row, expected_row) in sheet.rows.iter().zip(rows) {
                let expected_row = expected_row.as_array().unwrap();
                assert_eq!(row.len(), expected_row.len(), "{name}");
                for (cell, expected_cell) in row.iter().zip(expected_row) {
                    assert!(
                        cell_matches(cell, expected_cell),
                        "{name}: {cell:?} {expected_cell}"
                    );
                }
            }
            if fill_worksheets.iter().any(|fill| fill == &expected["name"]) {
                let fills = read_cell_fills(&path, &sheet.name, &limits).unwrap();
                let expected_fills = expected["fills"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(coordinate, color)| (position(coordinate), rgb(color.as_str().unwrap())))
                    .collect();
                assert_eq!(fills, expected_fills, "{name}");
            }
        }
        // A fill sheet that the workbook does not have (`Absent`) is an error, as for XLSX.
        for fill in fill_worksheets {
            let fill = fill.as_str().unwrap();
            if !data.sheets.iter().any(|sheet| sheet.name == fill) {
                assert!(matches!(
                    read_cell_fills(&path, fill, &limits),
                    Err(DesignOptError::InvalidInput(_))
                ));
            }
        }
    }
}

/// The `content.xml` text of the given `table:table` elements, without white space between the cells of a row.
fn content(tables: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><office:document-content \
         xmlns:office=\"urn:oasis:names:tc:opendocument:xmlns:office:1.0\" \
         xmlns:table=\"urn:oasis:names:tc:opendocument:xmlns:table:1.0\" \
         xmlns:text=\"urn:oasis:names:tc:opendocument:xmlns:text:1.0\" \
         xmlns:calcext=\"urn:org:documentfoundation:names:experimental:calc:xmlns:calcext:1.0\">\
         <office:automatic-styles></office:automatic-styles><office:body><office:spreadsheet>{tables}\
         </office:spreadsheet></office:body></office:document-content>"
    )
}

/// A named sheet of the given rows.
fn sheet(name: &str, rows: &str) -> String {
    format!("<table:table table:name=\"{name}\">{rows}</table:table>")
}

/// A row of the given cells, with optional row attributes.
fn row(cells: &str, attributes: &str) -> String {
    format!("<table:table-row {attributes}>{cells}</table:table-row>")
}

/// A float cell of value 1, with optional cell attributes.
fn number_cell(attributes: &str) -> String {
    format!("<table:table-cell office:value-type=\"float\" office:value=\"1\" {attributes}/>")
}

/// Repeats and text that expand a short file beyond the workbook limits return the limit message before parsing.
#[test]
fn opendocument_preflight_bounds_repeats_and_text_before_parsing() {
    let folder = tempfile::tempdir().unwrap();
    let small = WorkbookLimits {
        max_columns: 8,
        max_cells: 40,
        max_text_bytes: 16,
        ..WorkbookLimits::default()
    };
    let mut total_text = WorkbookLimits {
        max_text_bytes: 1_000,
        ..WorkbookLimits::default()
    };
    total_text.zip.max_total_bytes = 50_000;
    let grid = WorkbookLimits {
        max_columns: 16_384,
        max_cells: 50_000,
        ..WorkbookLimits::default()
    };
    let six = number_cell("").repeat(6);
    let long_text = "x".repeat(1_000);
    // The archives of the DesignOptPy preflight test, re-created with the Rust limit names.
    let cases = [
        (
            sheet(
                "Wide",
                &row(&number_cell("table:number-columns-repeated=\"9\""), ""),
            ),
            &small,
            "worksheet dimensions exceed workbook limits",
        ),
        // 42 cells. Rust bounds them by the sum rule, because it has no per-sheet rectangle limit.
        (
            sheet("Tall", &row(&six, "table:number-rows-repeated=\"7\"")),
            &small,
            "workbook sheets exceed max_cells together",
        ),
        // Two sheets of 5 by 6 values: 60 cells together.
        (
            ["First", "Second"]
                .map(|name| sheet(name, &row(&six, "table:number-rows-repeated=\"5\"")))
                .concat(),
            &small,
            "workbook sheets exceed max_cells together",
        ),
        (
            sheet(
                "Spaces",
                &row(
                    "<table:table-cell office:value-type=\"string\"><text:p>a<text:s text:c=\"20\"/>\
                     </text:p></table:table-cell>",
                    "",
                ),
            ),
            &small,
            "workbook text exceeds its byte limit",
        ),
        // A 1,000-byte text repeated over 10 by 10 cells: 100,000 bytes from a small archive.
        (
            sheet(
                "Text",
                &row(
                    &format!(
                        "<table:table-cell office:value-type=\"string\" \
                         table:number-columns-repeated=\"10\"><text:p>{long_text}</text:p>\
                         </table:table-cell>"
                    ),
                    "table:number-rows-repeated=\"10\"",
                ),
            ),
            &total_text,
            "workbook text exceeds zip.max_total_bytes",
        ),
        (
            sheet(
                "Grid",
                &row(&number_cell("table:number-columns-repeated=\"20000\""), ""),
            ),
            &grid,
            "the .ods sheet 'Grid' has a value beyond row 1,048,576 or column 16,384",
        ),
    ];
    let manifest = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><manifest:manifest \
                    xmlns:manifest=\"urn:oasis:names:tc:opendocument:xmlns:manifest:1.0\">\
                    <manifest:file-entry manifest:full-path=\"/\" \
                    manifest:media-type=\"application/vnd.oasis.opendocument.spreadsheet\"/>\
                    </manifest:manifest>";
    for (index, (tables, limits, message)) in cases.iter().enumerate() {
        let path = folder.path().join(format!("limit-{index}.ods"));
        let bytes = archive(
            "application/vnd.oasis.opendocument.spreadsheet",
            Some(manifest),
            &content(tables),
            None,
        );
        std::fs::write(&path, bytes).unwrap();
        match read_workbook(&path, limits) {
            Err(DesignOptError::InvalidInput(text)) => assert_eq!(text, *message, "{index}"),
            other => panic!("{index}: unexpected result {other:?}"),
        }
    }
}

/// A damaged `.ods` file returns the message shared with DesignOptPy, and a missing file stays an `Io` error.
#[test]
fn unreadable_opendocument_archive_gives_the_shared_message() {
    let folder = tempfile::tempdir().unwrap();
    let limits = WorkbookLimits::default();
    let complete = archive(
        "application/vnd.oasis.opendocument.spreadsheet",
        Some("<manifest:manifest/>"),
        &content(&sheet("Data", &row(&number_cell(""), ""))),
        None,
    );
    for (index, bytes) in [
        b"not a zip archive".to_vec(),
        complete[..complete.len() / 2].to_vec(),
    ]
    .iter()
    .enumerate()
    {
        let path = folder.path().join(format!("unreadable-{index}.ods"));
        std::fs::write(&path, bytes).unwrap();
        match read_workbook(&path, &limits) {
            Err(DesignOptError::InvalidInput(text)) => {
                assert_eq!(
                    text, "the .ods workbook is not a readable ZIP archive",
                    "{index}"
                );
            }
            other => panic!("{index}: unexpected result {other:?}"),
        }
    }
    assert!(matches!(
        read_workbook(folder.path().join("missing.ods"), &limits),
        Err(DesignOptError::Io(_))
    ));
}

/// The preflight rejects exactly the XML parts that DesignOptPy rejects as not well-formed, with the shared message.
#[test]
fn malformed_opendocument_xml_gives_the_shared_message() {
    let folder = tempfile::tempdir().unwrap();
    let limits = WorkbookLimits::default();
    let mimetype = "application/vnd.oasis.opendocument.spreadsheet";
    let manifest = "<manifest:manifest/>";
    let with_cell = |attributes: &str| content(&sheet("Data", &row(&number_cell(attributes), "")));
    let valid = with_cell("");
    let content_cases = [
        format!("{valid}<extra/>"),
        format!("{valid}text"),
        format!(" {valid}"),
        // Errors on a cell attribute that the scan does not read.
        with_cell("table:unread=\"&unknown;\""),
        with_cell("table:unread=\"<\""),
        with_cell("table:unread=\"1\" table:unread=\"2\""),
        with_cell("table:unread=\"\u{1}\""),
    ];
    let manifest_cases = [
        format!("{manifest}<extra/>"),
        "<manifest:manifest><1bad/></manifest:manifest>".to_owned(),
        "<manifest:manifest 1bad=\"x\"/>".to_owned(),
        // U+0221 is a name character only in the fifth edition of XML 1.0.
        "<manifest:manifest><\u{221}/></manifest:manifest>".to_owned(),
        "<manifest:manifest><!-- a -- b --></manifest:manifest>".to_owned(),
        "<manifest:manifest>x]]>y</manifest:manifest>".to_owned(),
        "<manifest:manifest a=\"1\"b=\"2\"/>".to_owned(),
        "<manifest:manifest a=\"&#1;\"/>".to_owned(),
        "<manifest:manifest>&#1;</manifest:manifest>".to_owned(),
        format!("<?xml?>{manifest}"),
        format!("<?xml version=\"1.0\" encoding=\"UTF-16\"?>{manifest}"),
    ];
    let cases = content_cases
        .iter()
        .map(|content| (manifest, content.as_str(), "content.xml"))
        .chain(
            manifest_cases
                .iter()
                .map(|manifest| (manifest.as_str(), valid.as_str(), "META-INF/manifest.xml")),
        );
    for (index, (manifest, content, member)) in cases.enumerate() {
        let path = folder.path().join(format!("malformed-{index}.ods"));
        std::fs::write(&path, archive(mimetype, Some(manifest), content, None)).unwrap();
        match read_workbook(&path, &limits) {
            Err(DesignOptError::InvalidInput(text)) => assert_eq!(
                text,
                format!("the .ods workbook member {member} is not well-formed XML"),
                "{index}"
            ),
            other => panic!("{index}: unexpected result {other:?}"),
        }
    }
    // These stay valid: `é` is a name character of XML 1.0 Appendix B, and DesignOptPy parses without namespace
    // processing, so it accepts two colons and an undeclared prefix.
    let trailing = format!("{valid}\n<!-- note --><?note text?>\n");
    let names = "<manifest:manifest><\u{e9}l\u{e9}ment a:b:c=\"&#x41;\"/></manifest:manifest>";
    for (index, (manifest, content)) in [(manifest, trailing.as_str()), (names, valid.as_str())]
        .iter()
        .enumerate()
    {
        let path = folder.path().join(format!("valid-{index}.ods"));
        std::fs::write(&path, archive(mimetype, Some(manifest), content, None)).unwrap();
        assert!(read_workbook(&path, &limits).is_ok(), "{index}");
    }
}

/// An ASCII part may declare an ASCII-compatible encoding known to DesignOptPy; a non-ASCII part must declare UTF-8.
#[test]
fn ascii_parts_may_declare_an_ascii_compatible_encoding() {
    let folder = tempfile::tempdir().unwrap();
    let limits = WorkbookLimits::default();
    let mimetype = "application/vnd.oasis.opendocument.spreadsheet";
    let content = content(&sheet("Data", &row(&number_cell(""), "")));
    let declared = |encoding: &str, body: &str| {
        format!("<?xml version=\"1.0\" encoding=\"{encoding}\"?>{body}")
    };
    let ascii = "<manifest:manifest/>";
    let accented = "<manifest:manifest a=\"\u{e9}\"/>";
    let read = |index: usize, manifest: &str| {
        let path = folder.path().join(format!("encoding-{index}.ods"));
        std::fs::write(&path, archive(mimetype, Some(manifest), &content, None)).unwrap();
        read_workbook(&path, &limits)
    };
    // Python aliases and repeated separators name known encodings. ASCII bytes read as the same text in both readers.
    let accepted = [
        "UTF8",
        "US-ASCII",
        "ascii",
        "ISO-8859-1",
        "latin1",
        "Windows-1252",
        "utf-8",
        "UTF__8",
        "UTF--8",
        "iso8859",
        "csisolatin2",
        "ISO-8859-2-1987",
        "macintosh",
        "cp437",
        "mac-cyrillic",
        "ISO-2022-JP",
    ]
    .map(|encoding| declared(encoding, ascii))
    .into_iter()
    .chain([declared("UTF-8", accented)]);
    // DesignOptPy rejects a non-ASCII part under `UTF8` or `US-ASCII` and decodes it to other characters under
    // `ISO-8859-1`. It does not know or cannot read the other encodings: EBCDIC `cp037`, zero-padded numbers,
    // dotted module names, `hz` (which reads `~` as an escape), and the Windows-only `mbcs`.
    let rejected = [
        declared("UTF8", accented),
        declared("US-ASCII", accented),
        declared("ISO-8859-1", accented),
        declared("foo", ascii),
        declared("cp037", ascii),
        declared("ISO-8859-01", ascii),
        declared("latin01", ascii),
        declared("windows-01252", ascii),
        declared("iso8859.2", ascii),
        declared("hz", ascii),
        declared("mbcs", ascii),
    ];
    for (index, manifest) in accepted.enumerate() {
        assert!(read(index, &manifest).is_ok(), "{manifest}");
    }
    for (index, manifest) in rejected.iter().enumerate() {
        match read(100 + index, manifest) {
            Err(DesignOptError::InvalidInput(text)) => assert_eq!(
                text, "the .ods workbook member META-INF/manifest.xml is not well-formed XML",
                "{manifest}"
            ),
            other => panic!("{manifest}: unexpected result {other:?}"),
        }
    }
}

/// A nontext error cell reads as the Python `str` text of its value that DesignOptPy writes, not as the Rust text.
#[test]
fn nontext_opendocument_error_cells_read_as_the_python_text() {
    let folder = tempfile::tempdir().unwrap();
    let error_cell =
        |attributes: &str| format!("<table:table-cell {attributes} calcext:value-type=\"error\"/>");
    let cells = [
        "office:value-type=\"float\" office:value=\"1\"",
        "office:value-type=\"float\" office:value=\"1e16\"",
        "office:value-type=\"float\" office:value=\"0.00001\"",
        "office:value-type=\"boolean\" office:boolean-value=\"true\"",
        "office:value-type=\"boolean\" office:boolean-value=\"false\"",
        "office:value-type=\"date\" office:date-value=\"2024-01-02\"",
        "office:value-type=\"date\" office:date-value=\"2024-01-02T03:04:05\"",
        "office:value-type=\"date\" office:date-value=\"03:04:05.25\"",
        "office:value-type=\"time\" office:time-value=\"PT03H04M05S\"",
        "office:value-type=\"date\" office:date-value=\"2024-02-30\"",
        "office:value-type=\"time\" office:time-value=\"PT36H00M00S\"",
    ]
    .map(error_cell)
    .concat();
    let path = folder.path().join("errors.ods");
    let bytes = archive(
        "application/vnd.oasis.opendocument.spreadsheet",
        Some("<manifest:manifest/>"),
        &content(&sheet("Errors", &row(&cells, ""))),
        None,
    );
    std::fs::write(&path, bytes).unwrap();
    let data = read_workbook(&path, &WorkbookLimits::default()).unwrap();
    // python-calamine keeps an impossible date (`2024-02-30`) and a 36-hour duration as ISO text.
    let expected = [
        "1.0",
        "1e+16",
        "1e-05",
        "True",
        "False",
        "2024-01-02",
        "2024-01-02 03:04:05",
        "03:04:05.250000",
        "03:04:05",
        "2024-02-30",
        "PT36H00M00S",
    ]
    .map(|text| CellValue::Error(text.to_owned()))
    .to_vec();
    assert_eq!(data.sheets[0].rows, vec![expected]);
}

/// The `model-data` case of `G332-opendocument-readers.json` gives the model data and names of DesignOptPy.
#[test]
fn opendocument_model_workbook_follows_the_python_reference_vector() {
    let folder = tempfile::tempdir().unwrap();
    let vector = reference_vector("G332-opendocument-readers.json");
    let case = vector["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "model-data")
        .unwrap();
    let path = write_case(folder.path(), case);
    let columns = case["quantity_columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|column| column.as_u64().unwrap() as usize)
        .collect::<Vec<_>>();
    let data = read_workbook_model_data(
        &path,
        &columns,
        case["has_header"].as_bool().unwrap(),
        &WorkbookLimits::default(),
    )
    .unwrap();
    let expected = &case["expected"];
    for (matrix, key) in [
        (&data.design_samples, "design_samples"),
        (&data.measure_samples, "measure_samples"),
    ] {
        let rows = expected[key].as_array().unwrap();
        assert_eq!(matrix.nrows(), rows.len(), "{key}");
        for (values, expected_row) in matrix.rows().into_iter().zip(rows) {
            let expected_row = expected_row.as_array().unwrap();
            assert_eq!(values.len(), expected_row.len(), "{key}");
            for (value, expected_value) in values.iter().zip(expected_row) {
                let expected_value = number(expected_value);
                // Exact comparison. Text and blank cells read as NaN, and NaN equals NaN.
                assert!(
                    *value == expected_value || (value.is_nan() && expected_value.is_nan()),
                    "{key}: {value} {expected_value}"
                );
            }
        }
    }
    let names = |key: &str| -> Vec<String> {
        expected[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(data.design_variable_names, names("design_variable_names"));
    assert_eq!(data.measure_names, names("measure_names"));
}
