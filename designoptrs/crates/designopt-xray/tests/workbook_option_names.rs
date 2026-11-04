//! Protect the exact Other Options names of X-Ray workbooks in the reader and the writer.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_io::workbook::{CellValue, WorkbookData, WorkbookLimits, read_xlsx};
use designopt_xray::workbook::{configuration_from_workbook, configuration_workbook};
use designopt_xray::{ProjectionView, XRayConfig, XRayResourceLimits};

/// Read the shipped crash workbook as a cell tree.
fn crash_workbook() -> WorkbookData {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/XRayInputCarCrash.xlsx");
    read_xlsx(path, &WorkbookLimits::default()).unwrap()
}

/// Return a copy of `workbook` with one more Other Options row.
fn with_option(workbook: &WorkbookData, name: &str, value: CellValue) -> WorkbookData {
    let mut workbook = workbook.clone();
    let options = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    options.rows.push(vec![CellValue::Text(name.into()), value]);
    workbook
}

/// Read a workbook cell tree with the crash model identity.
fn read(workbook: &WorkbookData) -> designopt_xray::Result<XRayConfig> {
    configuration_from_workbook(
        workbook,
        "examples.constant_force_crash",
        "1",
        &XRayResourceLimits::default(),
    )
}

/// Protects exact option names: snake_case names map to their fields, and any other name fails, blank or not.
/// The regression is a reader that accepts spelling variants, or that skips an unknown name when its value is blank.
#[test]
fn other_options_names_are_exact_and_checked_before_values() {
    let workbook = crash_workbook();
    let base = read(&workbook).unwrap();
    assert_eq!(base.samples_per_pair, 1000);
    let changed = with_option(
        &with_option(&workbook, "initial_view", CellValue::Text("Matrix".into())),
        "reuse_transposed_pair_samples",
        CellValue::Text("TRUE".into()),
    );
    let config = read(&changed).unwrap();
    assert_eq!(config.projection_view, ProjectionView::Matrix);
    assert!(config.reuse_samples_of_equivalent_pairs);
    // `[]` and a blank value keep the default. A row without a name is ignored.
    let unchanged = with_option(
        &with_option(&workbook, "batch_size", CellValue::Text("[]".into())),
        "  ",
        CellValue::Text("ignored".into()),
    );
    assert_eq!(read(&unchanged).unwrap().batch_size, base.batch_size);
    for name in [
        "Monitor",
        "Initial View",
        "Number Of Samples Per Plot",
        "samples_per_pair",
        "monitor ",
        "plot_options_valid",
        "evaluator",
    ] {
        for value in [CellValue::Empty, CellValue::Number(3.0)] {
            let error = read(&with_option(&workbook, name, value)).unwrap_err();
            assert!(error.to_string().contains(name), "{name}: {error}");
        }
    }
    assert!(read(&with_option(&workbook, "monitor", CellValue::Number(1.0))).is_err());
}

/// Protects the writer names: a written workbook uses the reader's names and reads back to the same options.
/// The regression is a writer row that its own reader rejects, or a lost value.
#[test]
fn written_other_options_use_the_reader_names() {
    let mut config = read(&crash_workbook()).unwrap();
    config.monitor = 3;
    config.maximum_number_of_plots_per_row = 5;
    config.projection_view = ProjectionView::Matrix;
    let mut workbook = configuration_workbook(&config).unwrap();
    let options = workbook
        .sheets
        .iter()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    let names: Vec<String> = options.rows[1..]
        .iter()
        .map(|row| match &row[0] {
            CellValue::Text(name) => name.clone(),
            other => panic!("option name cell {other:?}"),
        })
        .collect();
    assert_eq!(
        names,
        [
            "monitor",
            "maximum_number_of_plots_per_row",
            "number_samples_per_plot",
            "marker_colors_criterion",
            "initial_view",
            "reuse_transposed_pair_samples",
        ]
    );
    // Without the native JSON sheet, the Other Options rows alone carry these values.
    workbook
        .sheets
        .retain(|sheet| sheet.name != "Native Configuration");
    let reread = read(&workbook).unwrap();
    assert_eq!(reread.monitor, 3);
    assert_eq!(reread.maximum_number_of_plots_per_row, 5);
    assert_eq!(reread.samples_per_pair, config.samples_per_pair);
    assert_eq!(reread.projection_view, ProjectionView::Matrix);
}
