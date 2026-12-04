// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Paired design/response samples from bounded value workbooks.

use crate::workbook::{
    CellValue, Sheet, WorkbookData, WorkbookLimits, read_workbook, validate_data,
};
use crate::{Result, invalid};
use ndarray::{Array2, Axis};
use std::collections::BTreeSet;
use std::path::Path;

/// Numerical training tables. One design and its corresponding response occupy the same row.
///
/// Row diagnostics: [`invalid_design_rows`](Self::invalid_design_rows), [`invalid_measure_rows`](Self::invalid_measure_rows),
/// [`complete_rows`](Self::complete_rows), [`invalid_design_rows_by_column`](Self::invalid_design_rows_by_column), and
/// [`invalid_measure_rows_by_column`](Self::invalid_measure_rows_by_column) report which data rows hold NaN or infinite values.
/// They are computed from the two matrices on each call, so they cannot disagree with them.
/// A data row is a worksheet row after the header row, when there is one, counted from zero.
/// Theory: complete-case filtering, which keeps only rows finite in every column, is the job of the model fit.
/// The complete rows are the rows that such a fit keeps, and the per-column lists locate the cells that did not convert.
#[derive(Clone, Debug)]
pub struct WorkbookModelData {
    /// Design variables, including NaN for missing or unparseable cells.
    pub design_samples: Array2<f64>,
    /// Responses in selected column order, including NaN for unavailable cells.
    pub measure_samples: Array2<f64>,
    /// Header text, or `Column1`, `Column2`, and so on when names are missing.
    pub design_variable_names: Vec<String>,
    /// Response column names in the same order as `measure_samples`.
    pub measure_names: Vec<String>,
}

impl WorkbookModelData {
    /// Return ascending zero-based data rows with at least one NaN or infinite design value.
    ///
    /// Output: data-row indices that skip the header row. A design matrix with zero columns or zero rows gives an empty list.
    /// The matrices do not change.
    pub fn invalid_design_rows(&self) -> Vec<usize> {
        nonfinite_rows(&self.design_samples)
    }

    /// Return ascending zero-based data rows with at least one NaN or infinite measure value.
    ///
    /// Output: data-row indices that skip the header row. A measure matrix with zero columns or zero rows gives an empty list.
    /// The matrices do not change.
    pub fn invalid_measure_rows(&self) -> Vec<usize> {
        nonfinite_rows(&self.measure_samples)
    }

    /// Return ascending zero-based data rows that are finite in every design and measure column.
    ///
    /// Output: data-row indices that skip the header row. NaN and both infinities make a row incomplete.
    /// With zero measure columns, the complete rows are the rows with a finite design. With zero rows, the list is empty.
    /// These are the rows that a complete-case model fit keeps.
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

    /// Return, for each design column in name order, the ascending data rows whose value is NaN or infinite.
    ///
    /// Output: one list per entry of `design_variable_names`, each with zero-based data-row indices that skip the header row.
    /// Zero design columns give an empty outer list. Zero rows give one empty list per column.
    pub fn invalid_design_rows_by_column(&self) -> Vec<Vec<usize>> {
        nonfinite_rows_by_column(&self.design_samples)
    }

    /// Return, for each measure column in name order, the ascending data rows whose value is NaN or infinite.
    ///
    /// Output: one list per entry of `measure_names`, each with zero-based data-row indices that skip the header row.
    /// Zero measure columns give an empty outer list. Zero rows give one empty list per column.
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

/// Read a bounded one- or two-sheet XLSX or ODS training workbook.
/// A path whose suffix is `.ods` in any letter case is an OpenDocument spreadsheet, read with the preflight of
/// `workbook::read_workbook`; every other path is an Office Open XML workbook.
/// One sheet uses unique zero-based response columns; the other columns remain design variables.
/// Two sheets contain designs then responses; selectors are ignored except for duplicate validation.
/// `has_header` explicitly selects names in the first row. Formulas use saved results only.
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

/// Convert typed workbook cells into paired numerical arrays under the supplied dense-cell limits.
/// Booleans become 0/1. Numeric text accepts decimal numbers, NaN, and signed infinity.
/// Empty, error, date, and unparseable cells become NaN. Short rows retain their column positions.
/// Trailing wholly empty rows are removed. A header-only sheet keeps its column count with zero samples.
/// Mismatched sample counts and invalid selectors return errors.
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
