//! Comparison batches of solution space runs with matched random starts, case tables, and paired statistics.

use super::components::{PyComponentLayout, region_values, regions_to_python};
use super::dynamic_regions::{finish_native, take_region_error};
use super::evaluators::PythonEvaluator;
use super::regions::to_python;
use super::scalars::checked_extract;
use super::{PyDesignBox, native_error};
use designopt_sso::batch::*;
use designopt_sso::{BoxSsoOptions, components::ComponentSsoOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, collections::BTreeMap, path::PathBuf};

pyo3::create_exception!(
    designoptrs,
    CaseLimitsWarning,
    pyo3::exceptions::PyUserWarning,
    "Warning that the batch case limits changed the settings of a case or made two cases run equal settings."
);

/// Limits that apply to every case of a batch. Each limit is None (no limit) or a nonnegative integer.
///
/// `sample_count` must be positive; `maximum_iterations` and `maximum_function_evaluations` can be zero.
/// When a limit changes the settings of a case, the batch issues a `CaseLimitsWarning`, and the case
/// result records the settings that ran in `executed_options`.
#[pyclass(name = "BatchCaseLimits", frozen, module = "designoptrs")]
struct PyBatchCaseLimits {
    inner: BatchCaseLimits,
}

#[pymethods]
impl PyBatchCaseLimits {
    /// Create the limits; a Boolean or fractional count raises `TypeError`, a zero sample count `ValueError`.
    #[new]
    #[pyo3(signature = (*, sample_count=None, maximum_iterations=None, maximum_function_evaluations=None))]
    fn new(
        #[pyo3(from_py_with = checked_extract)] sample_count: Option<usize>,
        #[pyo3(from_py_with = checked_extract)] maximum_iterations: Option<usize>,
        #[pyo3(from_py_with = checked_extract)] maximum_function_evaluations: Option<usize>,
    ) -> PyResult<Self> {
        let inner = BatchCaseLimits {
            sample_count,
            maximum_iterations,
            maximum_function_evaluations,
        };
        inner.validate().map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Return the maximum sample count of each phase, or None.
    #[getter]
    fn sample_count(&self) -> Option<usize> {
        self.inner.sample_count
    }
    /// Return the cap on the iteration count of each phase, or None.
    #[getter]
    fn maximum_iterations(&self) -> Option<usize> {
        self.inner.maximum_iterations
    }
    /// Return the cap on the total evaluated model rows of each case, or None.
    #[getter]
    fn maximum_function_evaluations(&self) -> Option<usize> {
        self.inner.maximum_function_evaluations
    }
}

/// Warn when the case limits changed the settings of a case or made two cases run equal settings.
fn warn_case_limits(py: Python<'_>, diagnostics: &BatchCaseLimitDiagnostics) -> PyResult<()> {
    if !diagnostics.changed_cases.is_empty() {
        py.import("warnings")?.call_method1("warn", (format!("case_limits changed the executed settings of cases {}. executed_options records the settings that ran.", diagnostics.changed_cases.join(", ")), py.get_type::<CaseLimitsWarning>(), 2))?;
    }
    if !diagnostics.equalized_cases.is_empty() {
        let pairs = diagnostics
            .equalized_cases
            .iter()
            .map(|(first, second)| format!("{first} and {second}"))
            .collect::<Vec<_>>()
            .join("; ");
        py.import("warnings")?.call_method1("warn", (format!("case_limits made these cases execute equal settings: {pairs}. Their comparison cannot show the effect of their declared differences."), py.get_type::<CaseLimitsWarning>(), 2))?;
    }
    Ok(())
}

/// Read the `id`, optional `reference_id`, and optional `options` of one case; another key raises `ValueError`.
fn case_fields<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<(String, Option<String>, Option<Bound<'py, PyDict>>)> {
    let dictionary = value.cast::<PyDict>()?;
    for (key, _) in dictionary {
        if !matches!(
            key.extract::<String>()?.as_str(),
            "id" | "reference_id" | "options"
        ) {
            return Err(PyValueError::new_err("unknown batch case field"));
        }
    }
    let id = dictionary
        .get_item("id")?
        .ok_or_else(|| PyValueError::new_err("batch case requires id"))?
        .extract()?;
    let reference = dictionary
        .get_item("reference_id")?
        .map(|value| checked_extract::<Option<String>>(&value))
        .transpose()?
        .flatten();
    let options = dictionary
        .get_item("options")?
        .filter(|value| !value.is_none())
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    Ok((id, reference, options))
}

/// Parse the box cases; each `options` dictionary has the keys of the box solution space options.
fn box_cases(values: &Bound<'_, PyAny>) -> PyResult<Vec<BatchCase<BoxSsoOptions>>> {
    values
        .try_iter()?
        .map(|value| {
            let (id, reference, options) = case_fields(&value?)?;
            BatchCase::new(id, reference, super::sso::sso_options(options.as_ref())?)
                .map_err(native_error)
        })
        .collect()
}

/// Parse the component cases; each `options` dictionary has the keys of the component solution space options.
fn component_cases(values: &Bound<'_, PyAny>) -> PyResult<Vec<BatchCase<ComponentSsoOptions>>> {
    values
        .try_iter()?
        .map(|value| {
            let (id, reference, options) = case_fields(&value?)?;
            BatchCase::new(
                id,
                reference,
                super::components::sso_options(options.as_ref())?,
            )
            .map_err(native_error)
        })
        .collect()
}

/// Convert a failed case to a Python error with the attribute `case_id`.
fn batch_error(py: Python<'_>, failure: BatchFailure) -> PyErr {
    let error = native_error(failure.source);
    let _ = error.value(py).setattr("case_id", failure.case_id);
    error
}

/// Run box solution space cases in input order, each from the same seeded random stream.
///
/// Parameters: `evaluator` is a `NativeEvaluator` or a Python evaluator callable. `initial` and `domain`
/// are `DesignBox` objects. `cases` is a sequence of dicts with `id`, optional `reference_id`, and optional
/// `options`. The reference only names the comparison; it does not change the run. `seed` (default 0)
/// starts the common random stream, so the cases share their random numbers. `retain_optimization_results`
/// (default True) keeps the optimization traces; False keeps only the metrics and the solution space.
/// `case_limits` is an optional `BatchCaseLimits`.
///
/// Returns a list of `{case, result}` dicts; `result` has `solution_space`, `metrics`, `executed_options`,
/// and `optimization_result` (None when not retained). Every case is checked before the first model call.
/// A failed case raises its error with the attribute `case_id`; an evaluator exception propagates unchanged.
#[pyfunction(signature = (evaluator, initial, domain, cases, *, seed=0, retain_optimization_results=true, case_limits=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn run_box_batch<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial: &PyDesignBox,
    domain: &PyDesignBox,
    cases: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    #[pyo3(from_py_with = checked_extract)] retain_optimization_results: bool,
    case_limits: Option<PyRef<'py, PyBatchCaseLimits>>,
) -> PyResult<Bound<'py, PyList>> {
    let cases = box_cases(cases)?;
    let errors = RefCell::new(None);
    // A NativeEvaluator runs natively; any other callable is called through Python.
    let mut evaluator = PythonEvaluator::new(py, evaluator, &errors)?;
    let baseline = ChaCha8Rng::seed_from_u64(seed);
    let runs = iter_batch_box(
        &cases,
        &mut evaluator,
        &initial.inner,
        &domain.inner,
        &baseline,
        retain_optimization_results,
        case_limits.as_ref().map(|limits| &limits.inner),
    )
    .map_err(native_error)?;
    // The stream is lazy, so the warnings still come before the first case runs.
    warn_case_limits(py, &runs.limit_diagnostics)?;
    let output = PyList::empty(py);
    for run in runs {
        if let Some(error) = errors.borrow_mut().take() {
            return Err(error);
        }
        let run = run.map_err(|failure| batch_error(py, failure))?;
        let item = PyDict::new(py);
        let case = to_python(py, &run.case)?
            .into_bound(py)
            .cast_into::<PyDict>()?;
        case.set_item(
            "options",
            super::sso::options_to_python(py, &run.case.options)?,
        )?;
        item.set_item("case", case)?;
        let result = PyDict::new(py);
        result.set_item(
            "solution_space",
            PyDesignBox {
                inner: run.result.solution_space,
            },
        )?;
        result.set_item("metrics", to_python(py, &run.result.metrics)?)?;
        result.set_item(
            "executed_options",
            super::sso::options_to_python(py, &run.result.executed_options)?,
        )?;
        result.set_item(
            "optimization_result",
            run.result
                .optimization_result
                .as_ref()
                .map(|value| super::sso::result_to_python(py, value))
                .transpose()?,
        )?;
        item.set_item("result", result)?;
        output.append(item)?;
    }
    Ok(output)
}

/// Run component solution space cases in input order, each from the same seeded random stream.
///
/// `initial_regions` holds one region per component of `layout`. The other parameters, the result, and
/// the errors are those of `run_box_batch`. An unavailable metric is None.
#[pyfunction(signature = (evaluator, initial_regions, domain, layout, cases, *, seed=0, retain_optimization_results=true, case_limits=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Model, product geometry, cases, and retention are distinct controls."
)]
fn run_component_batch<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial_regions: &Bound<'py, PyAny>,
    domain: &PyDesignBox,
    layout: &PyComponentLayout,
    cases: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    #[pyo3(from_py_with = checked_extract)] retain_optimization_results: bool,
    case_limits: Option<PyRef<'py, PyBatchCaseLimits>>,
) -> PyResult<Bound<'py, PyList>> {
    let cases = component_cases(cases)?;
    let regions = region_values(initial_regions)?;
    let errors = RefCell::new(None);
    // A NativeEvaluator runs natively; any other callable is called through Python.
    let mut evaluator = PythonEvaluator::new(py, evaluator, &errors)?;
    let baseline = ChaCha8Rng::seed_from_u64(seed);
    let runs = iter_batch_components(
        &cases,
        &mut evaluator,
        &regions,
        &domain.inner,
        &layout.inner,
        &baseline,
        retain_optimization_results,
        case_limits.as_ref().map(|limits| &limits.inner),
    );
    let runs = finish_native(runs, &regions)?;
    // The stream is lazy, so the warnings still come before the first case runs.
    warn_case_limits(py, &runs.limit_diagnostics)?;
    let output = PyList::empty(py);
    for run in runs {
        if let Some(error) = errors.borrow_mut().take() {
            return Err(error);
        }
        if let Some(error) = take_region_error(&regions) {
            return Err(error);
        }
        let run = run.map_err(|failure| batch_error(py, failure))?;
        let item = PyDict::new(py);
        item.set_item("case", to_python(py, &run.case)?)?;
        let result = PyDict::new(py);
        result.set_item(
            "solution_space",
            regions_to_python(py, &run.result.solution_space)?,
        )?;
        result.set_item("metrics", to_python(py, &run.result.metrics)?)?;
        result.set_item(
            "executed_options",
            to_python(py, &run.result.executed_options)?,
        )?;
        result.set_item(
            "optimization_result",
            run.result
                .optimization_result
                .as_ref()
                .map(|value| super::components::result_to_python(py, value))
                .transpose()?,
        )?;
        item.set_item("result", result)?;
        output.append(item)?;
    }
    Ok(output)
}

/// Summarize finite observations with the mean and the unbiased sample variance.
///
/// None counts as missing. With one observation, the variance and the standard error are unavailable.
/// A nonfinite observation raises `ValueError`.
#[pyfunction(name = "descriptive_statistics")]
fn py_statistics(
    py: Python<'_>,
    #[pyo3(from_py_with = checked_extract)] values: Vec<Option<f64>>,
) -> PyResult<Py<PyAny>> {
    to_python(py, &descriptive_statistics(values).map_err(native_error)?)
}

/// Summarize the differences of (case, reference) pairs, as `descriptive_statistics` does.
///
/// Paired differences keep the covariance that common random numbers create, so they detect smaller effects
/// than two independent summaries. A pair with a missing observation counts as one missing difference.
#[pyfunction(name = "paired_difference_statistics")]
fn py_paired_statistics(
    py: Python<'_>,
    #[pyo3(from_py_with = checked_extract)] pairs: Vec<(Option<f64>, Option<f64>)>,
) -> PyResult<Py<PyAny>> {
    to_python(
        py,
        &paired_difference_statistics(pairs).map_err(native_error)?,
    )
}

/// Convert the optional `delimiter` of the batch table readers to one byte; another text raises `ValueError`.
fn table_delimiter(delimiter: Option<String>) -> PyResult<Option<u8>> {
    delimiter
        .map(|text| match text.as_bytes() {
            [byte] if byte.is_ascii() => Ok(*byte),
            _ => Err(PyValueError::new_err(
                "delimiter must be one ASCII character other than a double quote, a line break, or NUL",
            )),
        })
        .transpose()
}

/// Read a box case table (CSV, TSV, TXT, DAT, XLSX, or ODS) and return checked cases for `run_box_batch`.
///
/// `fixed_options` gives the box options that every case inherits. `sheet` selects a workbook sheet.
/// `delimiter` is None or one ASCII character other than a double quote, a line break, or NUL. None selects
/// the suffix rule: comma for `.csv`, tab for `.tsv`, and detection from the header line for `.txt` and
/// `.dat`. A delimiter with a workbook path raises `ValueError`. Read errors raise `OSError`.
#[pyfunction(signature = (path, *, fixed_options=None, sheet=None, delimiter=None))]
fn read_box_batch_cases(
    py: Python<'_>,
    path: PathBuf,
    fixed_options: Option<&Bound<'_, PyDict>>,
    sheet: Option<String>,
    delimiter: Option<String>,
) -> PyResult<Py<PyAny>> {
    let options = BatchTableOptions {
        sheet,
        delimiter: table_delimiter(delimiter)?,
        ..BatchTableOptions::default()
    };
    let literal = read_batch_cases(path, &options).map_err(native_error)?;
    let cases = prepare_box_batch_cases(&literal, &super::sso::sso_options(fixed_options)?)
        .map_err(native_error)?;
    to_python(py, &cases)
}

/// Read a component case table and return checked cases for `run_component_batch`.
///
/// The parameters and errors are those of `read_box_batch_cases`; `fixed_options` holds component options.
#[pyfunction(signature = (path, *, fixed_options=None, sheet=None, delimiter=None))]
fn read_component_batch_cases(
    py: Python<'_>,
    path: PathBuf,
    fixed_options: Option<&Bound<'_, PyDict>>,
    sheet: Option<String>,
    delimiter: Option<String>,
) -> PyResult<Py<PyAny>> {
    let options = BatchTableOptions {
        sheet,
        delimiter: table_delimiter(delimiter)?,
        ..BatchTableOptions::default()
    };
    let literal = read_batch_cases(path, &options).map_err(native_error)?;
    let cases =
        prepare_component_batch_cases(&literal, &super::components::sso_options(fixed_options)?)
            .map_err(native_error)?;
    to_python(py, &cases)
}

/// Write a batch case table (CSV or XLSX) that the case table readers can read back.
///
/// `cases` holds dicts with `id`, optional `reference_id`, and optional `options`: a dict from column
/// name to literal text. An empty text means that the case inherits the fixed option. The writer parses each
/// text as a literal and never executes it as an expression. `sheet` names the XLSX sheet. Raises
/// `ValueError` for an invalid case and `OSError` for a write failure.
#[pyfunction(name = "write_batch_cases", signature = (path, cases, *, sheet=None))]
fn py_write_cases(path: PathBuf, cases: &Bound<'_, PyAny>, sheet: Option<String>) -> PyResult<()> {
    let options = BatchTableOptions {
        sheet,
        ..BatchTableOptions::default()
    };
    let mut parsed = Vec::new();
    for case in cases.try_iter()? {
        let (id, reference, values) = case_fields(&case?)?;
        let mut configuration = BTreeMap::new();
        if let Some(values) = values {
            for (key, value) in values {
                let name: String = key.extract()?;
                let literal: String = value.extract()?;
                configuration.insert(
                    name,
                    parse_batch_option(&literal, &options).map_err(native_error)?,
                );
            }
        }
        parsed.push(BatchCase::new(id, reference, configuration).map_err(native_error)?);
    }
    write_batch_cases(path, &parsed, &options).map_err(native_error)
}

/// Register the batch, case table, and statistics bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBatchCaseLimits>()?;
    module.add(
        "CaseLimitsWarning",
        module.py().get_type::<CaseLimitsWarning>(),
    )?;
    module.add_function(wrap_pyfunction!(run_box_batch, module)?)?;
    module.add_function(wrap_pyfunction!(run_component_batch, module)?)?;
    module.add_function(wrap_pyfunction!(py_statistics, module)?)?;
    module.add_function(wrap_pyfunction!(py_paired_statistics, module)?)?;
    module.add_function(wrap_pyfunction!(read_box_batch_cases, module)?)?;
    module.add_function(wrap_pyfunction!(read_component_batch_cases, module)?)?;
    module.add_function(wrap_pyfunction!(py_write_cases, module)?)?;
    Ok(())
}
