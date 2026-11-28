//! Native bounded archives, numerical tables, workbooks, literals, and staged output.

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

/// Parse checked limit fields; omitted controls retain native defaults.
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

/// Parse independent archive limits and nested ZIP bounds with strict integer controls.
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

/// Parse the ZIP compression of an archive writer.
///
/// Input: `"deflated"`, which compresses every entry and gives the smallest file, or `"stored"`,
/// which writes the bytes without compression: encoding is faster and the file is larger.
/// The decoded arrays are bit-identical for both. Other text is a `ValueError`.
pub(super) fn archive_compression(name: &str) -> PyResult<ArchiveCompression> {
    match designopt_core::choice!(name, ["deflated", "stored"]) {
        Some("deflated") => Ok(ArchiveCompression::Deflated),
        Some("stored") => Ok(ArchiveCompression::Stored),
        _ => Err(PyValueError::new_err(format!(
            "unknown archive compression: {name}; use 'deflated' or 'stored'"
        ))),
    }
}

/// Parse independent workbook cell limits, optional marker decoding, and nested ZIP bounds.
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

/// Parse bounded delimited-text controls without numeric delimiter coercion.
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
                "rectangular" => result.rectangular = checked_extract(&value)?,
                name => return Err(PyValueError::new_err(format!("unknown CSV option: {name}"))),
            }
        }
    }
    Ok(result)
}

/// Convert one explicit scalar metadata value without merging missing values and NaN.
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

/// Checked immutable run metadata and arbitrary-rank copied arrays, including nonfinite bit patterns.
#[pyclass(name = "RunArchive", frozen, module = "designoptrs")]
pub(super) struct PyRunArchive {
    pub(super) inner: RunArchive,
}

#[pymethods]
impl PyRunArchive {
    /// Copy named real arrays and typed scalar metadata; serialization applies explicit native resource limits.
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
    /// Return a new dictionary of copied arrays; no archive buffer is shared.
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
    /// Return typed scalar values, preserving None, Boolean, integer, real, and text distinctions.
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
    /// Encode a bounded versioned native ZIP archive without extracting files or changing array bits.
    /// `compression` is `"deflated"` (default, smallest file) or `"stored"` (faster, larger file).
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
    /// Write a bounded native archive to a caller-owned path whose parent directory exists.
    /// `compression` has the meaning of `encode`.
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
    /// Decode bounded native archive bytes; malformed structure and unsupported schemas are errors.
    #[staticmethod]
    #[pyo3(signature=(data, *, limits=None))]
    fn decode(data: &[u8], limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: decode_archive(data, &archive_limits(limits)?).map_err(native_error)?,
        })
    }
    /// Read a bounded native archive without extracting any entry to the filesystem.
    #[staticmethod]
    #[pyo3(signature=(path, *, limits=None))]
    fn read(path: PathBuf, limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: read_archive(path, &archive_limits(limits)?).map_err(native_error)?,
        })
    }
}

/// Typed immutable workbook cell; missing cells remain distinct from zero, empty text, and NaN.
#[pyclass(name = "WorkbookCell", frozen, module = "designoptrs")]
#[derive(Clone)]
struct PyWorkbookCell {
    inner: CellValue,
}

/// Canonical names of `workbook cell kind`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const WORKBOOK_CELL_KIND_NAMES: &[&str] =
    &["empty", "number", "bool", "text", "error", "date-time"];

#[pymethods]
impl PyWorkbookCell {
    /// Construct empty, number, text, bool, error, or date_time data; text is never evaluated as a formula.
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
    /// Return the explicit cell type, without inferring meaning from its text.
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
    /// Return the immutable scalar cell payload, or None for a missing cell.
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

/// Immutable ordered workbook tables with literal values and bounded native XLSX persistence.
#[pyclass(name = "Workbook", frozen, module = "designoptrs")]
struct PyWorkbook {
    inner: WorkbookData,
}

#[pymethods]
impl PyWorkbook {
    /// Copy an insertion-ordered dictionary of sheet names to rows of checked WorkbookCell values.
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
    /// Return detached sheet rows of immutable checked cells, preserving sheet order and ragged row positions.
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
    /// Read bounded XLSX or ODS values using saved formula results; no formula evaluation or external process occurs.
    /// A path whose suffix is `.ods` in any letter case is an OpenDocument spreadsheet; every other path is XLSX.
    #[staticmethod]
    #[pyo3(signature=(path, *, limits=None))]
    fn read(path: PathBuf, limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: read_workbook(path, &workbook_limits(limits)?).map_err(native_error)?,
        })
    }
    /// Write literal XLSX values with reserved markers retaining nonfinite numbers, errors, and dates.
    #[pyo3(signature=(path, *, limits=None))]
    fn write(&self, path: PathBuf, limits: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        write_xlsx(path, &self.inner, &workbook_limits(limits)?).map_err(native_error)
    }
    /// Extract paired design/response arrays using zero-based selected response columns and explicit header policy.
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

/// Copy native workbook model data without replacing unavailable numeric cells by zero.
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

/// Read bounded native XLSX or ODS workbook training data; missing or unparseable numeric cells remain NaN.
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

/// Read bounded literal CSV rows; header rows are ordinary records and quoted newlines remain text.
#[pyfunction(name="read_csv", signature=(path, *, options=None))]
fn py_read_csv(path: PathBuf, options: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<Vec<String>>> {
    let file = std::fs::File::open(path)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?;
    designopt_io::csv::read_csv(file, &csv_options(options)?).map_err(native_error)
}
/// Write bounded literal CSV rows with native quoting and explicit rectangular-table policy.
#[pyfunction(name="write_csv", signature=(path, rows, *, options=None))]
fn py_write_csv(
    path: PathBuf,
    rows: Vec<Vec<String>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let mut bytes = Vec::new();
    designopt_io::csv::write_csv(&mut bytes, &rows, &csv_options(options)?)
        .map_err(native_error)?;
    std::fs::write(path, bytes)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
}
/// Parse bounded CSV text into optional real cells; missing cells differ from explicit NaN or infinity.
#[pyfunction(name="read_numeric_csv", signature=(path, *, options=None))]
fn py_read_numeric(
    path: PathBuf,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<Vec<Option<f64>>>> {
    let file = std::fs::File::open(path)
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?;
    designopt_io::csv::read_numeric_csv(file, &csv_options(options)?).map_err(native_error)
}
/// Write checked optional scalar cells through native formatting, preserving missing, NaN, and signed infinity.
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

/// A native parsed spreadsheet literal with explicit scalar, matrix, or nested-cell kind.
#[pyclass(name = "SpreadsheetValue", frozen, module = "designoptrs")]
struct PySpreadsheetValue {
    inner: SpreadsheetValue,
}
#[pymethods]
impl PySpreadsheetValue {
    /// Construct an explicit native literal kind; matrices copy real arrays and cells require nested checked literals.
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
    /// Return the explicit parsed literal kind; no text or matrix is evaluated as code.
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
    /// Return a copied scalar/matrix payload or detached nested checked literal rows.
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
/// Parse bounded scalar, matrix, and nested-cell literal text using a data grammar without expression evaluation.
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
/// Format a checked native literal under independent depth, element, and UTF-8 byte limits.
#[pyfunction(name="format_spreadsheet_value",signature=(value,*,limits=None))]
fn py_format_literal(
    value: &PySpreadsheetValue,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    designopt_io::literals::format_spreadsheet_value(&value.inner, &literal_limits(limits)?)
        .map_err(native_error)
}

/// Write a group through native staged paths; callback failures retain their original Python exception and restore outputs.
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

/// Register complete bounded native scientific input/output workflows with no external application dependency.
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
