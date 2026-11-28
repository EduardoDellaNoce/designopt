//! Bind native response aggregation while retaining selected-term evidence and target markers.

use super::{RealArray1, RealArrayDyn, native_error};
use designopt_point::scalarization::{self, Aggregation, ScalarizationOptions};
use ndarray::{Array2, Ix1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Copy finite response rows; a vector represents sample rows of one response column.
fn response_matrix(values: RealArrayDyn) -> PyResult<Array2<f64>> {
    match values.0.ndim() {
        1 => Ok(values
            .0
            .into_dimensionality::<Ix1>()
            .expect("checked dimension")
            .insert_axis(ndarray::Axis(1))),
        2 => Ok(values
            .0
            .into_dimensionality::<Ix2>()
            .expect("checked dimension")),
        _ => Err(PyValueError::new_err(
            "values must be a sample-major matrix or a one-response vector",
        )),
    }
}

/// Read owned option vectors; None keeps the native unit-weight or omitted-target default.
fn options_from_python(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ScalarizationOptions> {
    let mut options = ScalarizationOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            let target = match name.as_str() {
                "weights" => &mut options.weights,
                "normalization" => &mut options.normalization,
                "nominal" => &mut options.nominal,
                "lower" => &mut options.lower,
                "upper" => &mut options.upper,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown scalarization option: {name}"
                    )));
                }
            };
            *target = if value.is_none() {
                None
            } else {
                Some(value.extract::<RealArray1>()?.0)
            };
        }
    }
    options.validate().map_err(native_error)?;
    Ok(options)
}

/// Return the weighted raw, nominal-deviation, lower-violation, and upper-violation matrices with target masks.
///
/// Values are finite sample rows, with at least one response column. A vector is
/// one response column. Optional vectors broadcast from length one or match the
/// response width. NaN omits a target. Outward infinite limits select zero
/// violations. Weights are finite and signed. Normalization divides limit
/// violations only. Missing term families contain NaN. Arithmetic overflow raises.
/// Return a record with the four sample-by-response matrices raw, nominal, lower, and upper,
/// and the Boolean masks has_nominal, has_lower, and has_upper (one entry per response column)
/// that mark a defined (not NaN) target. A mask depends only on the options.
#[pyfunction(signature = (values, options=None))]
fn objective_base_terms<'py>(
    py: Python<'py>,
    values: RealArrayDyn,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = response_matrix(values)?;
    let options = options_from_python(options)?;
    let terms =
        scalarization::objective_base_terms(values.view(), Some(&options)).map_err(native_error)?;
    let item = PyDict::new(py);
    item.set_item("raw", terms.raw.into_pyarray(py))?;
    item.set_item("nominal", terms.nominal.into_pyarray(py))?;
    item.set_item("lower", terms.lower.into_pyarray(py))?;
    item.set_item("upper", terms.upper.into_pyarray(py))?;
    item.set_item("has_nominal", terms.has_nominal.into_pyarray(py))?;
    item.set_item("has_lower", terms.has_lower.into_pyarray(py))?;
    item.set_item("has_upper", terms.has_upper.into_pyarray(py))?;
    Ok(item)
}

/// Return the selected weighted term matrix for finite sample-major response rows.
///
/// Options follow objective_base_terms. Limits replace nominal and raw terms.
/// Paired lower and upper violations add before aggregation. Without limits,
/// nominal deviation replaces raw values. Unused term families are not evaluated.
#[pyfunction(signature = (values, options=None))]
fn select_objective_terms<'py>(
    py: Python<'py>,
    values: RealArrayDyn,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let values = response_matrix(values)?;
    let options = options_from_python(options)?;
    Ok(
        scalarization::select_objective_terms(values.view(), Some(&options))
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Reduce finite response rows and optionally return their selected weighted terms.
///
/// Values and options follow objective_base_terms. Aggregation is linear,
/// quadratic, or worst_case. Linear sums signed terms. Quadratic squares weighted
/// terms. Worst-case takes the signed maximum. Return values of shape (n_samples,)
/// and selected_terms, which is None unless retain_terms is true. Empty row sets
/// are valid with positive response width. Overflow raises a numerical error.
#[pyfunction(signature = (values, *, options=None, aggregation="linear", retain_terms=false))]
fn scalarize<'py>(
    py: Python<'py>,
    values: RealArrayDyn,
    options: Option<&Bound<'py, PyDict>>,
    aggregation: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] retain_terms: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let values = response_matrix(values)?;
    let options = options_from_python(options)?;
    let aggregation =
        match designopt_core::choice!(aggregation, ["linear", "quadratic", "worst-case"]) {
            Some("linear") => Aggregation::Linear,
            Some("quadratic") => Aggregation::Quadratic,
            Some("worst-case") => Aggregation::WorstCase,
            _ => {
                return Err(PyValueError::new_err(
                    "aggregation must be linear, quadratic, or worst_case",
                ));
            }
        };
    let result = scalarization::scalarize(values.view(), Some(&options), aggregation, retain_terms)
        .map_err(native_error)?;
    let dictionary = PyDict::new(py);
    dictionary.set_item("values", result.values.into_pyarray(py))?;
    dictionary.set_item(
        "selected_terms",
        result.selected_terms.map(|terms| terms.into_pyarray(py)),
    )?;
    Ok(dictionary)
}

/// Sum selected signed terms per finite sample row; optional target vectors follow objective_base_terms.
#[pyfunction(signature = (values, options=None))]
fn scalarize_linear<'py>(
    py: Python<'py>,
    values: RealArrayDyn,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = response_matrix(values)?;
    let options = options_from_python(options)?;
    Ok(
        scalarization::scalarize_linear(values.view(), Some(&options))
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Sum squared selected weighted terms per finite sample row; options follow objective_base_terms.
#[pyfunction(signature = (values, options=None))]
fn scalarize_quadratic<'py>(
    py: Python<'py>,
    values: RealArrayDyn,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = response_matrix(values)?;
    let options = options_from_python(options)?;
    Ok(
        scalarization::scalarize_quadratic(values.view(), Some(&options))
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Take the signed maximum selected term per finite sample row; options follow objective_base_terms.
#[pyfunction(signature = (values, options=None))]
fn scalarize_worst_case<'py>(
    py: Python<'py>,
    values: RealArrayDyn,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = response_matrix(values)?;
    let options = options_from_python(options)?;
    Ok(
        scalarization::scalarize_worst_case(values.view(), Some(&options))
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Register native scalarization functions; no numerical aggregation runs in Python.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(objective_base_terms, module)?)?;
    module.add_function(wrap_pyfunction!(select_objective_terms, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize_linear, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize_worst_case, module)?)?;
    Ok(())
}
