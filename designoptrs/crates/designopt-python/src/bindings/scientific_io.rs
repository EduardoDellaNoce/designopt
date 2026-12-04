//! Bind the scientific input and output formats: run archives, CSV tables, workbooks, spreadsheet
//! literals, and staged output files.

use super::scalars::checked_extract;
use super::{RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_io::{
    archive::*,
    csv::CsvOptions,
    literals::{LiteralLimits, SpreadsheetValue},
    workbook::*,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString};
use std::{cell::RefCell, path::PathBuf};

/// Define a parser of a limits mapping; omitted keys keep the native defaults.
macro_rules! limits_parser {
    ($name:ident, $kind:ty, $( $field:ident ),+ $(,)?) => {
        fn $name(options: Option<&Bound<'_, PyDict>>) -> PyResult<$kind> {
            let mut result = <$kind>::default();
            if let Some(options) = options {
                for (key, value) in options {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        $(stringify!($field) => result.$field = checked_extract(&value)?,)+
                        _ => return Err(PyValueError::new_err(format!("unknown {} option: {name}", stringify!($name)))),
                    }
                }
            }
            Ok(result)
        }
    };
}
limits_parser!(
    zip_limits,
    designopt_io::ZipLimits,
    max_file_bytes,
    max_entry_bytes,
    max_total_bytes,
    max_entries
);
limits_parser!(
    literal_limits,
    LiteralLimits,
    max_text_bytes,
    max_depth,
    max_elements
);
limits_parser!(
    output_limits,
    designopt_io::outputs::OutputLimits,
    max_files,
    max_output_bytes,
    max_backup_bytes
);

/// Read the `limits` mapping of `RunArchive`; `RunArchive` documents the keys.
pub(super) fn archive_limits(options: Option<&Bound<'_, PyDict>>) -> PyResult<ArchiveLimits> {
    let mut result = ArchiveLimits::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "zip" => result.zip = zip_limits(Some(value.cast::<PyDict>()?))?,
                "max_manifest_bytes" => result.max_manifest_bytes = checked_extract(&value)?,
                "max_arrays" => result.max_arrays = checked_extract(&value)?,
                "max_metadata" => result.max_metadata = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown archive limit: {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}

/// Parse the ZIP compression of an archive writer: "deflated" or "stored"; other text raises
/// `ValueError`.
pub(super) fn archive_compression(name: &str) -> PyResult<ArchiveCompression> {
    match designopt_core::choice!(name, ["deflated", "stored"]) {
        Some("deflated") => Ok(ArchiveCompression::Deflated),
        Some("stored") => Ok(ArchiveCompression::Stored),
        _ => Err(PyValueError::new_err(format!(
            "unknown archive compression: {name}; use 'deflated' or 'stored'"
        ))),
    }
}

/// Read the `limits` mapping of `Workbook`; `Workbook` documents the keys.
pub(super) fn workbook_limits(options: Option<&Bound<'_, PyDict>>) -> PyResult<WorkbookLimits> {
    let mut result = WorkbookLimits::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "zip" => result.zip = zip_limits(Some(value.cast::<PyDict>()?))?,
                "max_sheets" => result.max_sheets = checked_extract(&value)?,
                "max_rows" => result.max_rows = checked_extract(&value)?,
                "max_columns" => result.max_columns = checked_extract(&value)?,
                "max_cells" => result.max_cells = checked_extract(&value)?,
                "max_text_bytes" => result.max_text_bytes = checked_extract(&value)?,
                "decode_markers" => result.decode_markers = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown workbook limit: {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}

/// Read the `options` mapping of the CSV functions; `read_csv` documents the keys.
fn csv_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<CsvOptions> {
    let mut result = CsvOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "delimiter" => {
                    let delimiter: String = value.extract()?;
                    if delimiter.len() != 1 || !delimiter.is_ascii() {
                        return Err(PyValueError::new_err(
                            "delimiter must be one ASCII character",
                        ));
                    }
                    result.delimiter = delimiter.as_bytes()[0];
                }
                "max_bytes" => result.max_bytes = checked_extract(&value)?,
                "max_rows" => result.max_rows = checked_extract(&value)?,
                "max_columns" => result.max_columns = checked_extract(&value)?,
                "max_field_bytes" => result.max_field_bytes = checked_extract(&value)?,
                name => return Err(PyValueError::new_err(format!("unknown CSV option: {name}"))),
            }
        }
    }
    Ok(result)
}

/// Convert one metadata value; None, bool, int, float, and str stay distinct, and None differs from
/// NaN.
fn metadata_value(value: &Bound<'_, PyAny>) -> PyResult<MetadataValue> {
    if value.is_none() {
        return Ok(MetadataValue::Missing);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(MetadataValue::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(MetadataValue::Text(value.extract()?));
    }
    if value.is_instance_of::<pyo3::types::PyInt>() {
        return if let Ok(value) = checked_extract::<i64>(value) {
            Ok(MetadataValue::Integer(value))
        } else {
            Ok(MetadataValue::Unsigned(checked_extract(value)?))
        };
    }
    Ok(MetadataValue::Number(Number::from_f64(checked_extract(
        value,
    )?)))
}

/// Immutable run data: named real arrays of any shape and typed scalar metadata, stored as a
/// versioned ZIP archive.
///
/// The archive keeps every array bit, including NaN payloads and signed infinities. Reading never
/// extracts a file to the filesystem.
///
/// Parameters:
/// - `arrays` (dict of str to array of float): the named arrays; they are copied.
/// - `metadata` (dict of str to None, bool, int, float, or str, or None): the scalar metadata.
///
/// Limits: the `limits` argument of the methods is None or a mapping with `max_manifest_bytes`,
/// `max_arrays`, `max_metadata`, and `zip` (a mapping with `max_file_bytes`, `max_entry_bytes`,
/// `max_total_bytes`, and `max_entries`). The native `ArchiveLimits` (designopt-io) documents their
/// defaults. An unknown key raises `ValueError`. The limits make a damaged or hostile file fail with
/// an error instead of exhausting memory.
#[pyclass(name = "RunArchive", frozen, module = "designoptrs")]
pub(super) struct PyRunArchive {
    pub(super) inner: RunArchive,
}

#[pymethods]
impl PyRunArchive {
    /// Copy the arrays and the metadata.
    #[new]
    #[pyo3(signature=(arrays, *, metadata=None))]
    fn new(arrays: &Bound<'_, PyDict>, metadata: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = RunArchive::default();
        for (key, value) in arrays {
            inner.arrays.insert(
                key.extract()?,
                NumericArray::from_ndarray(value.extract::<RealArrayDyn>()?.0.view()),
            );
        }
        if let Some(metadata) = metadata {
            for (key, value) in metadata {
                inner
                    .metadata
                    .insert(key.extract()?, metadata_value(&value)?);
            }
        }
        Ok(Self { inner })
    }
    /// The arrays, as a new dictionary of new arrays.
    #[getter]
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        for (name, value) in &self.inner.arrays {
            output.set_item(
                name,
                value.to_ndarray().map_err(native_error)?.into_pyarray(py),
            )?;
        }
        Ok(output)
    }
    /// The metadata, as a new dictionary; None, bool, int, float, and str stay distinct.
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        for (name, value) in &self.inner.metadata {
            match value {
                MetadataValue::Missing => output.set_item(name, py.None())?,
                MetadataValue::Bool(value) => output.set_item(name, value)?,
                MetadataValue::Integer(value) => output.set_item(name, value)?,
                MetadataValue::Unsigned(value) => output.set_item(name, value)?,
                MetadataValue::Number(value) => output.set_item(name, value.to_f64())?,
                MetadataValue::Text(value) => output.set_item(name, value)?,
            }
        }
        Ok(output)
    }
    /// Return the archive as bytes.
    ///
    /// `compression` is "deflated" (default; every entry compressed, the smallest file) or "stored"
    /// (no compression: faster, but a larger file). The decoded arrays are bit-identical for both.
    #[pyo3(signature=(*, limits=None, compression="deflated"))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        limits: Option<&Bound<'_, PyDict>>,
        compression: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let compression = archive_compression(compression)?;
        Ok(PyBytes::new(
            py,
            &encode_archive_with_compression(&self.inner, &archive_limits(limits)?, compression)
                .map_err(native_error)?,
        ))
    }
    /// Write the archive to `path`; the parent folder must exist. `limits` and `compression` are as
    /// for `encode`.
    #[pyo3(signature=(path, *, limits=None, compression="deflated"))]
    fn write(
        &self,
        path: PathBuf,
        limits: Option<&Bound<'_, PyDict>>,
        compression: &str,
    ) -> PyResult<()> {
        let compression = archive_compression(compression)?;
        write_archive_with_compression(path, &self.inner, &archive_limits(limits)?, compression)
            .map_err(native_error)
    }
    /// Return the archive decoded from bytes; a malformed structure or an unsupported schema raises
    /// `ValueError`.
    #[staticmethod]
    #[pyo3(signature=(data, *, limits=None))]
    fn decode(data: &[u8], limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: decode_archive(data, &archive_limits(limits)?).map_err(native_error)?,
        })
    }
    /// Return the archive read from `path`.
    #[staticmethod]
    #[pyo3(signature=(path, *, limits=None))]
    fn read(path: PathBuf, limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: read_archive(path, &archive_limits(limits)?).map_err(native_error)?,
        })
    }
}

/// One typed workbook cell; an empty cell differs from zero, empty text, and NaN.
///
/// Parameters:
/// - `kind` (str): "empty", "number", "bool", "text", "error", or "date-time".
/// - `value`: None for "empty"; otherwise the float, bool, or str payload. Text is never evaluated
///   as a formula.
#[pyclass(name = "WorkbookCell", frozen, module = "designoptrs")]
#[derive(Clone)]
struct PyWorkbookCell {
    inner: CellValue,
}

/// Accepted names of the `kind` of a `WorkbookCell`.
const WORKBOOK_CELL_KIND_NAMES: &[&str] =
    &["empty", "number", "bool", "text", "error", "date-time"];

#[pymethods]
impl PyWorkbookCell {
    /// Check the kind and copy the value.
    #[new]
    #[pyo3(signature=(kind, value=None))]
    fn new(kind: &str, value: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let required = || value.ok_or_else(|| PyValueError::new_err("cell kind requires a value"));
        let inner = match designopt_core::choice!(kind, WORKBOOK_CELL_KIND_NAMES) {
            Some("empty") => {
                if value.is_some_and(|value| !value.is_none()) {
                    return Err(PyValueError::new_err("empty cell requires None"));
                }
                CellValue::Empty
            }
            Some("number") => CellValue::Number(checked_extract(required()?)?),
            Some("bool") => CellValue::Bool(checked_extract(required()?)?),
            Some("text") => CellValue::Text(required()?.extract()?),
            Some("error") => CellValue::Error(required()?.extract()?),
            Some("date-time") => CellValue::DateTime(required()?.extract()?),
            _ => {
                return Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "workbook cell kind",
                        kind,
                        WORKBOOK_CELL_KIND_NAMES,
                    ),
                ));
            }
        };
        Ok(Self { inner })
    }
    /// The cell kind; it is never inferred from the text.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CellValue::Empty => "empty",
            CellValue::Number(_) => "number",
            CellValue::Text(_) => "text",
            CellValue::Bool(_) => "bool",
            CellValue::Error(_) => "error",
            CellValue::DateTime(_) => "date-time",
        }
    }
    /// The cell value, or None for an empty cell.
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        match &self.inner {
            CellValue::Empty => Ok(py.None()),
            CellValue::Number(value) => value.into_py_any(py),
            CellValue::Bool(value) => value.into_py_any(py),
            CellValue::Text(value) | CellValue::Error(value) | CellValue::DateTime(value) => {
                value.into_py_any(py)
            }
        }
    }
}

/// Immutable ordered workbook sheets of `WorkbookCell` rows, with bounded XLSX and ODS persistence.
///
/// Parameters:
/// - `sheets` (dict of str to list of lists of `WorkbookCell`): the sheets in insertion order; the
///   rows can have different lengths.
///
/// Limits: the `limits` argument of the methods is None or a mapping with `max_sheets`, `max_rows`,
/// `max_columns`, `max_cells`, `max_text_bytes`, `decode_markers` (bool), and `zip` (as for
/// `RunArchive`). The native `WorkbookLimits` (designopt-io) documents their defaults. An unknown
/// key raises `ValueError`.
#[pyclass(name = "Workbook", frozen, module = "designoptrs")]
struct PyWorkbook {
    inner: WorkbookData,
}

#[pymethods]
impl PyWorkbook {
    /// Copy the sheets and check every cell.
    #[new]
    fn new(sheets: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut output = Vec::new();
        for (key, value) in sheets {
            let rows: Vec<Vec<PyRef<'_, PyWorkbookCell>>> = value.extract()?;
            output.push(Sheet {
                name: key.extract()?,
                rows: rows
                    .into_iter()
                    .map(|row| row.into_iter().map(|cell| cell.inner.clone()).collect())
                    .collect(),
            });
        }
        Ok(Self {
            inner: WorkbookData { sheets: output },
        })
    }
    /// The sheets, as a new dictionary of new rows; the sheet order and the row lengths stay.
    #[getter]
    fn sheets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        for sheet in &self.inner.sheets {
            let rows = PyList::empty(py);
            for row in &sheet.rows {
                let cells = PyList::empty(py);
                for cell in row {
                    cells.append(PyWorkbookCell {
                        inner: cell.clone(),
                    })?;
                }
                rows.append(cells)?;
            }
            output.set_item(&sheet.name, rows)?;
        }
        Ok(output)
    }
    /// Read an XLSX or ODS file; a formula cell gives its saved result.
    ///
    /// No formula is evaluated, and no external program runs.
    /// A path whose suffix is `.ods`, in any letter case, is read as an OpenDocument spreadsheet;
    /// every other path is read as XLSX.
    #[staticmethod]
    #[pyo3(signature=(path, *, limits=None))]
    fn read(path: PathBuf, limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: read_workbook(path, &workbook_limits(limits)?).map_err(native_error)?,
        })
    }
    /// Write the sheets as XLSX literal values; reserved markers keep nonfinite numbers, errors,
    /// and dates.
    #[pyo3(signature=(path, *, limits=None))]
    fn write(&self, path: PathBuf, limits: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        write_xlsx(path, &self.inner, &workbook_limits(limits)?).map_err(native_error)
    }
    /// Return the paired design and response arrays of a one- or two-sheet workbook.
    ///
    /// A two-sheet workbook holds the designs in its first sheet and the responses in its second
    /// sheet. A number stays; True and False become 1 and 0; text is parsed as a float. Empty,
    /// error, and date cells and other text become NaN.
    ///
    /// Parameters:
    /// - `quantity_columns` (sequence of int): the zero-based response columns of a one-sheet
    ///   workbook; the other columns are design variables. A two-sheet workbook checks it only for
    ///   duplicates.
    /// - `has_header` (bool): the first row of each sheet holds the names. Default True.
    /// - `limits`: see `Workbook`.
    ///
    /// Returns: a dictionary with `design_samples`, `measure_samples` (2D arrays),
    /// `design_variable_names`, `measure_names`, `invalid_design_rows`, `invalid_measure_rows`,
    /// `complete_rows`, `invalid_design_rows_by_column`, and `invalid_measure_rows_by_column`.
    #[pyo3(signature=(quantity_columns, *, has_header=true, limits=None))]
    fn model_data<'py>(
        &self,
        py: Python<'py>,
        quantity_columns: &Bound<'_, PyAny>,
        #[pyo3(from_py_with=checked_extract)] has_header: bool,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        model_data_to_python(
            py,
            designopt_io::model_data::workbook_model_data(
                &self.inner,
                &checked_extract::<Vec<usize>>(quantity_columns)?,
                has_header,
                &workbook_limits(limits)?,
            )
            .map_err(native_error)?,
        )
    }
}

/// Copy the workbook model data; an unavailable cell stays NaN and never becomes zero.
fn model_data_to_python<'py>(
    py: Python<'py>,
    value: designopt_io::model_data::WorkbookModelData,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    // The row checks read the arrays, so they run before the arrays move into Python.
    let invalid_design_rows = value.invalid_design_rows();
    let invalid_measure_rows = value.invalid_measure_rows();
    let complete_rows = value.complete_rows();
    let invalid_design_rows_by_column = value.invalid_design_rows_by_column();
    let invalid_measure_rows_by_column = value.invalid_measure_rows_by_column();
    output.set_item("design_samples", value.design_samples.into_pyarray(py))?;
    output.set_item("measure_samples", value.measure_samples.into_pyarray(py))?;
    output.set_item("design_variable_names", value.design_variable_names)?;
    output.set_item("measure_names", value.measure_names)?;
    output.set_item("invalid_design_rows", invalid_design_rows)?;
    output.set_item("invalid_measure_rows", invalid_measure_rows)?;
    output.set_item("complete_rows", complete_rows)?;
    output.set_item(
        "invalid_design_rows_by_column",
        invalid_design_rows_by_column,
    )?;
    output.set_item(
        "invalid_measure_rows_by_column",
        invalid_measure_rows_by_column,
    )?;
    Ok(output)
}

/// Read the model data of an XLSX or ODS file; the parameters and the result are as for
/// `Workbook.model_data`.
#[pyfunction(name="read_workbook_model_data", signature=(path, quantity_columns, *, has_header=true, limits=None))]
fn py_model_data<'py>(
    py: Python<'py>,
    path: PathBuf,
    quantity_columns: &Bound<'_, PyAny>,
    #[pyo3(from_py_with=checked_extract)] has_header: bool,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    model_data_to_python(
        py,
        designopt_io::model_data::read_workbook_model_data(
            path,
            &checked_extract::<Vec<usize>>(quantity_columns)?,
            has_header,
            &workbook_limits(limits)?,
        )
        .map_err(native_error)?,
    )
}

/// Read the literal text rows of a CSV file.
///
/// A header row is an ordinary record, and a quoted newline stays text.
///
/// Parameters:
/// - `path` (str or path): the file.
/// - `options` (dict or None): `delimiter` (one ASCII character), `max_bytes`, `max_rows`,
///   `max_columns`, and `max_field_bytes`. The native `CsvOptions` (designopt-io) documents the
///   defaults. An unknown key raises `ValueError`.
/// - `rectangular` (bool, default True): require equal row lengths. False accepts ragged rows.
///
/// Returns: a list of rows, each a list of str.
#[pyfunction(name="read_csv", signature=(path, *, options=None, rectangular=true))]
fn py_read_csv(
    path: PathBuf,
    options: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] rectangular: bool,
) -> PyResult<Vec<Vec<String>>> {
    let file = std::fs::File::open(path)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?;
    designopt_io::csv::read_csv(file, &csv_options(options)?, rectangular).map_err(native_error)
}
/// Write literal text rows to a CSV file with native quoting; `options` and `rectangular` are as
/// for `read_csv`.
#[pyfunction(name="write_csv", signature=(path, rows, *, options=None, rectangular=true))]
fn py_write_csv(
    path: PathBuf,
    rows: Vec<Vec<String>>,
    options: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] rectangular: bool,
) -> PyResult<()> {
    let mut bytes = Vec::new();
    designopt_io::csv::write_csv(&mut bytes, &rows, &csv_options(options)?, rectangular)
        .map_err(native_error)?;
    std::fs::write(path, bytes)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
}
/// Read a CSV file of numbers; an empty cell is None, which differs from an explicit NaN or
/// infinity.
///
/// `options` are as for `read_csv`. Returns a list of rows of float or None.
#[pyfunction(name="read_numeric_csv", signature=(path, *, options=None))]
fn py_read_numeric(
    path: PathBuf,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<Vec<Option<f64>>>> {
    let file = std::fs::File::open(path)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?;
    designopt_io::csv::read_numeric_csv(file, &csv_options(options)?).map_err(native_error)
}
/// Write rows of float or None to a CSV file; None, NaN, and signed infinities stay distinct.
///
/// `options` are as for `read_csv`.
#[pyfunction(name="write_numeric_csv", signature=(path, rows, *, options=None))]
fn py_write_numeric(
    path: PathBuf,
    rows: &Bound<'_, PyAny>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let rows = checked_extract::<Vec<Vec<Option<f64>>>>(rows)?;
    let mut bytes = Vec::new();
    designopt_io::csv::write_numeric_csv(&mut bytes, &rows, &csv_options(options)?)
        .map_err(native_error)?;
    std::fs::write(path, bytes)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
}

/// A parsed spreadsheet literal: a number, bool, text, matrix, or nested cells.
///
/// Parameters:
/// - `kind` (str): "number", "bool", "text", "matrix", or "cells".
/// - `value`: the float, bool, or str payload; a 2D array of float for "matrix" (copied); a list of
///   rows of `SpreadsheetValue` for "cells".
#[pyclass(name = "SpreadsheetValue", frozen, module = "designoptrs")]
struct PySpreadsheetValue {
    inner: SpreadsheetValue,
}
#[pymethods]
impl PySpreadsheetValue {
    /// Check the kind and copy the value.
    #[new]
    fn new(kind: &str, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inner =
            match designopt_core::choice!(kind, ["number", "bool", "text", "matrix", "cells"]) {
                Some("number") => SpreadsheetValue::Number(checked_extract(value)?),
                Some("bool") => SpreadsheetValue::Bool(checked_extract(value)?),
                Some("text") => SpreadsheetValue::Text(value.extract()?),
                Some("matrix") => SpreadsheetValue::Matrix(value.extract::<RealArray2>()?.0),
                Some("cells") => {
                    let rows: Vec<Vec<PyRef<'_, Self>>> = value.extract()?;
                    SpreadsheetValue::Cells(
                        rows.into_iter()
                            .map(|row| row.into_iter().map(|v| v.inner.clone()).collect())
                            .collect(),
                    )
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "kind must be number, bool, text, matrix, or cells",
                    ));
                }
            };
        Ok(Self { inner })
    }
    /// The literal kind; no text or matrix is evaluated as code.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            SpreadsheetValue::Number(_) => "number",
            SpreadsheetValue::Bool(_) => "bool",
            SpreadsheetValue::Text(_) => "text",
            SpreadsheetValue::Matrix(_) => "matrix",
            SpreadsheetValue::Cells(_) => "cells",
        }
    }
    /// The value: a copied scalar or matrix, or new rows of nested literals.
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        match &self.inner {
            SpreadsheetValue::Number(v) => v.into_py_any(py),
            SpreadsheetValue::Bool(v) => v.into_py_any(py),
            SpreadsheetValue::Text(v) => v.into_py_any(py),
            SpreadsheetValue::Matrix(v) => Ok(v.to_owned().into_pyarray(py).into_any().unbind()),
            SpreadsheetValue::Cells(rows) => {
                let output = PyList::empty(py);
                for row in rows {
                    let cells = PyList::empty(py);
                    for value in row {
                        cells.append(Self {
                            inner: value.clone(),
                        })?;
                    }
                    output.append(cells)?;
                }
                Ok(output.into_any().unbind())
            }
        }
    }
}
/// Parse literal text into a `SpreadsheetValue` with a data grammar; no expression is evaluated.
///
/// `limits` (dict or None): `max_text_bytes`, `max_depth`, and `max_elements`. The native
/// `LiteralLimits` (designopt-io) documents the defaults.
#[pyfunction(name="parse_spreadsheet_value",signature=(text,*,limits=None))]
fn py_parse_literal(
    text: &str,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySpreadsheetValue> {
    Ok(PySpreadsheetValue {
        inner: designopt_io::literals::parse_spreadsheet_value(text, &literal_limits(limits)?)
            .map_err(native_error)?,
    })
}
/// Format a `SpreadsheetValue` as literal text; `limits` are as for `parse_spreadsheet_value`.
#[pyfunction(name="format_spreadsheet_value",signature=(value,*,limits=None))]
fn py_format_literal(
    value: &PySpreadsheetValue,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    designopt_io::literals::format_spreadsheet_value(&value.inner, &literal_limits(limits)?)
        .map_err(native_error)
}

/// Write a group of output files through staged paths, so the destinations change together or not
/// at all.
///
/// Parameters:
/// - `destinations` (list of str or path): the final paths.
/// - `write` (callable): `write(staged_paths)` receives one str per destination and writes the
///   files there. Its return value is returned.
/// - `limits` (dict or None): `max_files`, `max_output_bytes`, and `max_backup_bytes`. The native
///   `OutputLimits` (designopt-io) documents the defaults.
///
/// When `write` raises or a limit fails, the destinations stay unchanged, and the exception of
/// `write` is raised unchanged. A failed replacement is rolled back; a backup that cannot be
/// restored stays on disk, and the `OSError` message names its path.
#[pyfunction(name="staged_output_files",signature=(destinations,write,*,limits=None))]
fn py_staged(
    py: Python<'_>,
    destinations: Vec<PathBuf>,
    write: Bound<'_, PyAny>,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let errors = RefCell::new(None);
    let result = designopt_io::outputs::staged_output_files(
        &destinations,
        &output_limits(limits)?,
        |paths| match write.call1((paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>(),))
        {
            Ok(value) => Ok(value.unbind()),
            Err(error) => callback_failure(&errors, error),
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let _ = py;
    result.map_err(native_error)
}

/// Register the scientific input and output functions and classes.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRunArchive>()?;
    module.add_class::<PyWorkbookCell>()?;
    module.add_class::<PyWorkbook>()?;
    module.add_class::<PySpreadsheetValue>()?;
    module.add_function(wrap_pyfunction!(py_read_csv, module)?)?;
    module.add_function(wrap_pyfunction!(py_write_csv, module)?)?;
    module.add_function(wrap_pyfunction!(py_read_numeric, module)?)?;
    module.add_function(wrap_pyfunction!(py_write_numeric, module)?)?;
    module.add_function(wrap_pyfunction!(py_model_data, module)?)?;
    module.add_function(wrap_pyfunction!(py_parse_literal, module)?)?;
    module.add_function(wrap_pyfunction!(py_format_literal, module)?)?;
    module.add_function(wrap_pyfunction!(py_staged, module)?)?;
    Ok(())
}
