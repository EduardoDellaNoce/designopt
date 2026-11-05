//! Protect the cell values of the shared X-Ray workbook sheets: number text, blank solution bounds, and colors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_io::workbook::{CellValue, WorkbookData};
use designopt_xray::workbook::{configuration_from_workbook, configuration_workbook};
use designopt_xray::{DesignVariable, QuantityOfInterest, XRayConfig, XRayResourceLimits};

/// Write the shared sheets of a model configuration with variables `x` and `y` on [0.3, 0.9] and one quantity `q`.
/// The `Native Configuration` sheet is removed, so the shared sheets alone give every value.
fn shared_workbook() -> WorkbookData {
    let variables = ["x", "y"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.3, 0.9, 0.4, 0.8).unwrap())
        .collect();
    let quantities = vec![QuantityOfInterest::new("q", 0.0, 1.0).unwrap()];
    let config = XRayConfig::new(variables, quantities, "model").unwrap();
    let mut workbook = configuration_workbook(&config).unwrap();
    workbook
        .sheets
        .retain(|sheet| sheet.name != "Native Configuration");
    workbook
}

/// Return a copy of `workbook` with the cell of `column` in the first data row of `sheet` replaced by `value`.
fn with_cell(workbook: &WorkbookData, sheet: &str, column: &str, value: CellValue) -> WorkbookData {
    let mut workbook = workbook.clone();
    let rows = &mut workbook
        .sheets
        .iter_mut()
        .find(|item| item.name == sheet)
        .unwrap()
        .rows;
    let index = rows[0]
        .iter()
        .position(|cell| *cell == CellValue::Text(column.into()))
        .unwrap();
    rows[1][index] = value;
    workbook
}

/// Return a copy of `workbook` with the value of the Other Options row `name` replaced by `value`.
fn with_option(workbook: &WorkbookData, name: &str, value: CellValue) -> WorkbookData {
    let mut workbook = workbook.clone();
    let options = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    let row = options
        .rows
        .iter_mut()
        .find(|row| row[0] == CellValue::Text(name.into()))
        .unwrap();
    row[1] = value;
    workbook
}

/// Read a workbook cell tree with the model identity of `shared_workbook`.
fn read(workbook: &WorkbookData) -> designopt_xray::Result<XRayConfig> {
    configuration_from_workbook(workbook, "model", "1", &XRayResourceLimits::default())
}

/// Protects the shared number token of the numeric sheets and the decimal comma of the real-scalar Other Options.
/// Regression: the same text read as a limit in one reader and failed in the other.
#[test]
fn numeric_sheet_text_uses_the_shared_number_token() {
    let workbook = shared_workbook();
    let text = |value: &str| CellValue::Text(value.into());
    let quantities = "Quantities of Interest";
    let upper = read(&with_cell(
        &workbook,
        quantities,
        "Critical Upper Value",
        text("INF"),
    ))
    .unwrap();
    assert_eq!(upper.quantities[0].upper, f64::INFINITY);
    // The text `nan` means not given, as a blank cell does, so a blank lower limit removes that side.
    let lower = read(&with_cell(
        &workbook,
        quantities,
        "Critical Lower Value",
        text("nan"),
    ))
    .unwrap();
    assert_eq!(lower.quantities[0].lower, f64::NEG_INFINITY);
    let variables = "Design Variables";
    let bound = read(&with_cell(
        &workbook,
        variables,
        "Design Space Upper Bound",
        text("1d0"),
    ))
    .unwrap();
    assert_eq!(bound.variables[0].upper, 1.0);
    for rejected in ["1_000", "1e999"] {
        let changed = with_cell(
            &workbook,
            variables,
            "Design Space Upper Bound",
            text(rejected),
        );
        let error = read(&changed).expect_err(rejected);
        assert!(
            error.to_string().contains("Design Space Upper Bound"),
            "{error}"
        );
    }
    let monitor = read(&with_option(&workbook, "monitor", text("2,0"))).unwrap();
    assert_eq!(monitor.monitor, 2);
    assert!(read(&with_option(&workbook, "monitor", text("1,5"))).is_err());
}

/// Protects the default box of blank solution bounds, computed with the box interpolation rule of both cores.
/// Regression: the two readers gave different default boxes for one file, in the last bit.
#[test]
fn blank_solution_bounds_use_the_box_interpolation_rule() {
    let workbook = shared_workbook();
    let variables = "Design Variables";
    let blank = with_cell(
        &with_cell(
            &workbook,
            variables,
            "Solution Box Lower Bound",
            CellValue::Empty,
        ),
        variables,
        "Solution Box Upper Bound",
        CellValue::Empty,
    );
    let variable = &read(&blank).unwrap().variables[0];
    assert_eq!(variable.box_lower.to_bits(), 0.45_f64.to_bits());
    assert_eq!(variable.box_upper.to_bits(), 0.75_f64.to_bits());
}

/// Protects the portable violation color forms and their Matplotlib values.
/// Regression: the same color cell drew different colors in the two readers.
#[test]
fn violation_color_text_uses_the_shared_forms() {
    let workbook = shared_workbook();
    let color = |value: &str| {
        read(&with_cell(
            &workbook,
            "Quantities of Interest",
            "Color of points where violated",
            CellValue::Text(value.into()),
        ))
        .map(|config| config.quantities[0].violation_color)
    };
    assert_eq!(color("y").unwrap(), [191, 191, 0]);
    assert_eq!(color(" Yellow ").unwrap(), [255, 255, 0]);
    assert_eq!(color("[0.5 0.5 0.5]").unwrap(), [128, 128, 128]);
    for rejected in ["0.5 0.5 0.5", "(1,0,0)", "Y", "#+f0000"] {
        assert!(color(rejected).is_err(), "{rejected}");
    }
}
