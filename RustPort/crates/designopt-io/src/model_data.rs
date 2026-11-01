// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Paired design/response samples from bounded value workbooks.

use crate::workbook::{CellValue, Sheet, WorkbookData, WorkbookLimits, read_xlsx, validate_data};
use crate::{Result, invalid};
use ndarray::{Array2, Axis};
use std::collections::BTreeSet;
use std::path::Path;

/// Numerical training tables. One design and its corresponding response occupy the same row.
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

/// Read a bounded one- or two-sheet XLSX training workbook.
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
        &read_xlsx(path, limits)?,
        quantity_columns,
        has_header,
        limits,
    )
}

/// Convert typed workbook cells into paired numerical arrays under the supplied dense-cell limits.
/// Booleans become 0/1. Numeric text accepts decimal numbers, NaN, and signed infinity.
/// Empty, error, date, and unparseable cells become NaN. Short rows retain their column positions.
/// Trailing wholly empty rows are removed. Mismatched sample counts and invalid selectors return errors.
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
