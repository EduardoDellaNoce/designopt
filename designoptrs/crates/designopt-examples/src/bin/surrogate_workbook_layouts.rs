//! Read paired design and measure data from a one-sheet and a two-sheet workbook.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_workbook_layouts`.
//!
//! Model data pair each design (one row of design-variable values) with its measures (the responses of that design).
//! A surrogate model learns from these pairs. Spreadsheet files store such data in two common layouts, and
//! `designopt_io::model_data::read_workbook_model_data` reads both:
//!
//! - One sheet. Designs and measures share one worksheet. `quantity_columns` names the measure columns; every other
//!   column is a design variable. The indices are zero-based: index 0 is the first column. In the bundled one-sheet
//!   workbook, `quantity_columns = [3, 4]` selects the fourth and fifth columns.
//! - Two sheets. The first worksheet holds the designs, and the second worksheet holds the measures, row by row.
//!   The reader ignores `quantity_columns` in this layout.
//!
//! The header choice `has_header` is required. With `true`, the first row of each sheet holds the column names.
//! With `false`, every row is data, and the reader names the columns `Column1`, `Column2`, and so on.
//!
//! The lesson reads the two bundled workbooks `data/model_data_one_sheet.xlsx` and `data/model_data_two_sheets.xlsx`.
//! Both hold the same five synthetic observations of three design variables and two measures. The one-sheet file has
//! a header row; the two-sheet file has none. A third read takes the one-sheet file with the wrong header choice.
//!
//! Row diagnostics. The reader converts every cell to a number. An empty or unparseable cell becomes NaN (not a
//! number). Five methods of `WorkbookModelData` report the data rows that hold a nonfinite value (NaN or an infinity):
//! `invalid_design_rows` and `invalid_measure_rows` (rows with at least one nonfinite design or measure value),
//! `complete_rows` (rows that are finite in every column), and `invalid_design_rows_by_column` and
//! `invalid_measure_rows_by_column` (one list of nonfinite rows per column). Each list holds zero-based data-row
//! indices: data row 0 is the first row after the header row, or the first row of the sheet without a header.
//!
//! Theory: a header row and a data row cannot be told apart in general, so the caller states the header choice.
//! A model fit keeps only the complete rows, because one nonfinite value leaves a design or its response undefined
//! (complete-case filtering). The diagnostics show, before any fit, which rows a fit will use. In the third read the
//! header text becomes data row 0, which holds no number, so the diagnostics flag row 0.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.
//! The lesson draws no figure and no random number.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_io::model_data::{WorkbookModelData, read_workbook_model_data};
use designopt_io::workbook::WorkbookLimits;

/// Return the path of a workbook in the `data` folder of this crate.
fn bundled_workbook(file_name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(file_name)
}

/// Return `text` with `indent` before each of its lines, for a matrix printed below its heading.
fn indented(text: &str, indent: &str) -> String {
    text.lines()
        .map(|line| format!("{indent}{line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Print the call, the names, the matrices, and the five row diagnostics of one workbook read.
///
/// Inputs: the run output, the file name, the zero-based measure columns of the call (empty for two sheets),
/// the header choice, and the read record. The row lists are zero-based data-row indices; the per-column lists
/// follow the order of the column names. NaN prints as `NaN`.
fn print_read(
    out: &RunOutput,
    file_name: &str,
    quantity_columns: &[usize],
    has_header: bool,
    data: &WorkbookModelData,
) {
    let columns = if quantity_columns.is_empty() {
        String::new()
    } else {
        format!("quantity_columns={quantity_columns:?}, ")
    };
    say!(out, "{file_name}, {columns}has_header={has_header}");
    say!(
        out,
        "  design names:  {}",
        data.design_variable_names.join(", ")
    );
    say!(out, "  measure names: {}", data.measure_names.join(", "));
    say!(out, "  design matrix:");
    say!(
        out,
        "{}",
        indented(&data.design_samples.to_string(), "    ")
    );
    say!(out, "  measure matrix:");
    say!(
        out,
        "{}",
        indented(&data.measure_samples.to_string(), "    ")
    );
    say!(
        out,
        "  invalid design rows:  {:?}",
        data.invalid_design_rows()
    );
    say!(
        out,
        "  invalid measure rows: {:?}",
        data.invalid_measure_rows()
    );
    say!(out, "  complete rows:        {:?}", data.complete_rows());
    say!(
        out,
        "  invalid design rows by column:  {:?}",
        data.invalid_design_rows_by_column()
    );
    say!(
        out,
        "  invalid measure rows by column: {:?}",
        data.invalid_measure_rows_by_column()
    );
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Read paired design and measure data from a one-sheet and a two-sheet workbook.";

/// Read the bundled workbooks in both layouts and with a wrong header choice, and print each read.
///
/// Reference result: the first two reads give equal design and measure matrices, because both files hold the same
/// five observations; only the column names differ. The third read has the header text as data row 0, so its
/// `invalid_design_rows` and `invalid_measure_rows` are `[0]` and its `complete_rows` are `[1, 2, 3, 4, 5]`.
/// The binary returns a numerical error when one of these checks fails. The checks cover only the bundled files.
fn main() -> Result<()> {
    let Some(mut run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so library records at INFO appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let one_sheet_file = "model_data_one_sheet.xlsx";
    let two_sheet_file = "model_data_two_sheets.xlsx";
    let limits = WorkbookLimits::default();

    // One sheet with a header row: the zero-based columns 3 and 4 are the measures, and the remaining columns 0 to 2
    // are the design variables.
    let one_sheet =
        read_workbook_model_data(bundled_workbook(one_sheet_file), &[3, 4], true, &limits)?;
    print_read(&out, one_sheet_file, &[3, 4], true, &one_sheet);

    // Two sheets without a header row: the first sheet holds the designs and the second sheet the measures.
    // quantity_columns is not used in this layout.
    let two_sheets =
        read_workbook_model_data(bundled_workbook(two_sheet_file), &[], false, &limits)?;
    print_read(&out, two_sheet_file, &[], false, &two_sheets);
    let identical = one_sheet.design_samples == two_sheets.design_samples
        && one_sheet.measure_samples == two_sheets.measure_samples;
    say!(
        out,
        "Both layouts give identical design and measure matrices: {identical}"
    );

    // The wrong header choice: the header text becomes data row 0.
    let header_read_as_data =
        read_workbook_model_data(bundled_workbook(one_sheet_file), &[3, 4], false, &limits)?;
    print_read(&out, one_sheet_file, &[3, 4], false, &header_read_as_data);
    say!(
        out,
        "The header row became data row 0, which holds no number, so its cells are NaN \
         and complete-case fitting would drop that row."
    );

    let header_row_flagged = header_read_as_data.invalid_design_rows() == [0]
        && header_read_as_data.invalid_measure_rows() == [0]
        && header_read_as_data.complete_rows() == [1, 2, 3, 4, 5];
    if !identical || !header_row_flagged {
        return Err(DesignOptError::Numerical(
            "surrogate_workbook_layouts did not read the documented bundled data; inspect the printed evidence"
                .into(),
        ));
    }
    out.finish()
}
