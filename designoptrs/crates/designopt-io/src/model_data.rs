// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Paired design and response samples from a workbook, for model training.
//!
//! A workbook holds the samples in one of two layouts. One sheet: each row is a sample, and selected columns
//! hold the responses. Two sheets: the first holds the designs and the second the responses, row by row.
//! A cell that does not convert to a number becomes NaN, so one bad cell never shifts the other values.
//!
//! The row diagnostics of [`WorkbookModelData`] locate the NaN and infinite values. Removing the incomplete rows
//! (*complete-case filtering*: a fit keeps only the rows that are finite in every column) is the job of the
//! model fit, not of this reader. [`WorkbookModelData::complete_rows`] gives the rows that such a fit keeps.
//! A *data row* is a worksheet row after the header row, when there is one, counted from 0.

use crate::workbook::{
    CellValue, Sheet, WorkbookData, WorkbookLimits, read_workbook, validate_data,
};
use crate::{Result, invalid};
use ndarray::{Array2, Axis};
use std::collections::BTreeSet;
use std::path::Path;

/// Numerical training tables. Row `i` of both matrices is data row `i`: one design and its responses.
///
/// The row diagnostics are computed from the two matrices on each call, so they always agree with them.
#[derive(Clone, Debug)]
pub struct WorkbookModelData {
    /// Design variables, one column per design variable, with NaN for missing or unparseable cells.
    pub design_samples: Array2<f64>,
    /// Responses in the selected column order, with NaN for missing or unparseable cells.
    pub measure_samples: Array2<f64>,
    /// Design variable names: the header text, or `ColumnN` with the one-based sheet column `N` when there is no
    /// header or the header cell is blank.
    pub design_variable_names: Vec<String>,
    /// Response names, in the same order and with the same naming rule as `design_variable_names`.
    pub measure_names: Vec<String>,
}

impl WorkbookModelData {
    /// Return the ascending data rows with at least one NaN or infinite design value.
    ///
    /// A design matrix with zero columns or zero rows gives an empty list.
    pub fn invalid_design_rows(&self) -> Vec<usize> {
        nonfinite_rows(&self.design_samples)
    }

    /// Return the ascending data rows with at least one NaN or infinite response value.
    ///
    /// A response matrix with zero columns or zero rows gives an empty list.
    pub fn invalid_measure_rows(&self) -> Vec<usize> {
        nonfinite_rows(&self.measure_samples)
    }

    /// Return the ascending data rows that are finite in every design and response column.
    ///
    /// NaN and both infinities make a row incomplete. With zero response columns, the complete rows are the rows
    /// with a finite design. These are the rows that a complete-case model fit keeps.
    pub fn complete_rows(&self) -> Vec<usize> {
        self.design_samples
            .rows()
            .into_iter()
            .zip(self.measure_samples.rows())
            .enumerate()
            .filter(|(_, (design, measure))| {
                design.iter().all(|value| value.is_finite())
                    && measure.iter().all(|value| value.is_finite())
            })
            .map(|(row, _)| row)
            .collect()
    }

    /// Return, for each design column, the ascending data rows whose value is NaN or infinite.
    ///
    /// The outer list has one entry per name of `design_variable_names`, in that order.
    pub fn invalid_design_rows_by_column(&self) -> Vec<Vec<usize>> {
        nonfinite_rows_by_column(&self.design_samples)
    }

    /// Return, for each response column, the ascending data rows whose value is NaN or infinite.
    ///
    /// The outer list has one entry per name of `measure_names`, in that order.
    pub fn invalid_measure_rows_by_column(&self) -> Vec<Vec<usize>> {
        nonfinite_rows_by_column(&self.measure_samples)
    }
}

/// Return the ascending rows of `matrix` that hold at least one NaN or infinite value.
fn nonfinite_rows(matrix: &Array2<f64>) -> Vec<usize> {
    matrix
        .rows()
        .into_iter()
        .enumerate()
        .filter(|(_, row)| row.iter().any(|value| !value.is_finite()))
        .map(|(row, _)| row)
        .collect()
}

/// Return, for each column of `matrix` in order, the ascending rows whose value is NaN or infinite.
fn nonfinite_rows_by_column(matrix: &Array2<f64>) -> Vec<Vec<usize>> {
    matrix
        .columns()
        .into_iter()
        .map(|column| {
            column
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_finite())
                .map(|(row, _)| row)
                .collect()
        })
        .collect()
}

/// Read the training samples of an XLSX or ODS workbook with one or two sheets.
///
/// This is [`read_workbook`] followed by [`workbook_model_data`]; see those functions for the format rules,
/// the conversion, and the errors.
pub fn read_workbook_model_data(
    path: impl AsRef<Path>,
    quantity_columns: &[usize],
    has_header: bool,
    limits: &WorkbookLimits,
) -> Result<WorkbookModelData> {
    workbook_model_data(
        &read_workbook(path, limits)?,
        quantity_columns,
        has_header,
        limits,
    )
}

/// Convert the cells of a one- or two-sheet workbook into paired design and response samples.
///
/// Inputs: `quantity_columns` holds the zero-based response columns of a one-sheet workbook; the other
/// columns are design variables. A two-sheet workbook uses its second sheet for the responses, so it requires an
/// empty `quantity_columns`. `has_header` makes the first row of each sheet the names.
///
/// Conversion: a number stays; `true` and `false` become 1 and 0; text is trimmed and parsed as Rust `f64`
/// text, which includes `NaN`, `inf`, and `infinity` in any letter case. Empty, error, and date cells and other
/// text become NaN. A short row keeps its column positions. Trailing empty rows are removed, and a header-only
/// sheet gives zero samples with its column count.
///
/// # Errors
///
/// `InvalidInput` when `workbook` fails the checks of the limits (see [`WorkbookLimits`]), it has no sheet or
/// more than two sheets, `quantity_columns` repeats a column or has more entries than `max_columns`, it is not
/// empty for a two-sheet workbook, the two sheets have different sample counts, or a quantity column lies outside a
/// one-sheet workbook.
pub fn workbook_model_data(
    workbook: &WorkbookData,
    quantity_columns: &[usize],
    has_header: bool,
    limits: &WorkbookLimits,
) -> Result<WorkbookModelData> {
    validate_data(workbook, limits)?;
    if !(1..=2).contains(&workbook.sheets.len())
        || quantity_columns.len() > limits.max_columns
        || quantity_columns
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            != quantity_columns.len()
    {
        return Err(invalid(
            "model workbook needs one or two sheets and unique quantity columns",
        ));
    }
    if workbook.sheets.len() == 2 && !quantity_columns.is_empty() {
        return Err(invalid(
            "quantity_columns must be empty for a two-sheet workbook; its second sheet holds the measures",
        ));
    }
    let (first, names) = numeric_sheet(&workbook.sheets[0], has_header);
    if workbook.sheets.len() == 2 {
        let (second, measure_names) = numeric_sheet(&workbook.sheets[1], has_header);
        if first.nrows() != second.nrows() {
            return Err(invalid(
                "design and response sheets have different sample counts",
            ));
        }
        return Ok(WorkbookModelData {
            design_samples: first,
            measure_samples: second,
            design_variable_names: names,
            measure_names,
        });
    }
    if quantity_columns.iter().any(|&i| i >= first.ncols()) {
        return Err(invalid("quantity column is outside the workbook"));
    }
    let design: Vec<_> = (0..first.ncols())
        .filter(|i| !quantity_columns.contains(i))
        .collect();
    Ok(WorkbookModelData {
        design_samples: first.select(Axis(1), &design),
        measure_samples: first.select(Axis(1), quantity_columns),
        design_variable_names: design.iter().map(|&i| names[i].clone()).collect(),
        measure_names: quantity_columns.iter().map(|&i| names[i].clone()).collect(),
    })
}

/// Trim blank tail rows, retain rectangular alignment, then coerce cells independently.
fn numeric_sheet(sheet: &Sheet, has_header: bool) -> (Array2<f64>, Vec<String>) {
    let end = sheet
        .rows
        .iter()
        .rposition(|row| row.iter().any(|v| !matches!(v, CellValue::Empty)))
        .map_or(0, |i| i + 1);
    let rows = &sheet.rows[..end];
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let offset = usize::from(has_header && !rows.is_empty());
    let names = (0..width)
        .map(|i| {
            let name = if offset == 1 {
                rows[0].get(i).map(cell_name).unwrap_or_default()
            } else {
                String::new()
            };
            if name.is_empty() {
                format!("Column{}", i + 1)
            } else {
                name
            }
        })
        .collect();
    let mut data = Array2::from_elem((rows.len() - offset, width), f64::NAN);
    for (r, row) in rows[offset..].iter().enumerate() {
        for (c, cell) in row.iter().enumerate() {
            data[[r, c]] = match cell {
                CellValue::Number(v) => *v,
                CellValue::Bool(v) => f64::from(*v),
                CellValue::Text(v) => v.trim().parse().unwrap_or(f64::NAN),
                _ => f64::NAN,
            };
        }
    }
    (data, names)
}

/// Retain a header cell as readable text. Missing cells supply the caller's fallback name.
fn cell_name(cell: &CellValue) -> String {
    match cell {
        CellValue::Empty => String::new(),
        CellValue::Number(v) => v.to_string(),
        CellValue::Bool(v) => if *v { "True" } else { "False" }.into(),
        CellValue::Text(v) | CellValue::DateTime(v) | CellValue::Error(v) => v.clone(),
    }
}
