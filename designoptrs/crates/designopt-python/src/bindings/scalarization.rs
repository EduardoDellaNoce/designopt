//! Bind the scalarization of response matrices: the term matrices and the aggregations.

use super::{RealArray1, RealArrayDyn, native_error};
use designopt_point::scalarization::{self, Aggregation, ScalarizationOptions};
use ndarray::{Array2, Ix1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Copy finite response rows; a vector is one response column.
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

/// Read the scalarization `options`; `objective_base_terms` documents the keys.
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

/// Return the weighted raw, nominal-deviation, lower-violation, and upper-violation term matrices.
///
/// Parameters:
/// - `values` (array of float): finite responses, one row per sample and at least one column. A 1D
///   array is one response column.
/// - `options` (dict or None): `weights`, `normalization`, `nominal`, `lower`, and `upper`, each
///   None or a 1D array of length 1 (broadcast) or of the response width. None keeps unit weights
///   and omits the targets. NaN omits one target. An outward infinite limit gives zero violation.
///   The finite weights can be negative. `normalization` divides the limit violations only. An
///   unknown key raises `ValueError`.
///
/// Returns: a dictionary with the four sample-by-response matrices `raw`, `nominal`, `lower`, and
/// `upper` (NaN for an omitted term family), and the bool masks `has_nominal`, `has_lower`, and
/// `has_upper`, one entry per response column, which mark a defined target. A mask depends only on
/// the options.
///
/// Raises:
/// - `ValueError`: invalid values or options.
/// - `RuntimeError`: arithmetic overflow.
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

/// Return the selected weighted term matrix of finite response rows.
///
/// The limits replace the nominal and raw terms; paired lower and upper violations add before
/// aggregation. Without limits, the nominal deviation replaces the raw value. The unused term
/// families are not evaluated. `values` and `options` are as for `objective_base_terms`.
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

/// Reduce finite response rows to one value per row, and optionally return the selected terms.
///
/// Parameters:
/// - `values`, `options`: as for `objective_base_terms`. Zero rows are valid with a positive
///   response width.
/// - `aggregation` (str): "linear" sums the signed terms, "quadratic" sums the squared weighted
///   terms, and "worst-case" takes the signed maximum. Default "linear".
/// - `retain_terms` (bool): also return the selected terms. Default False.
///
/// Returns: `{values, selected_terms}`; `values` has shape `(n_samples,)`, and `selected_terms` is
/// None unless `retain_terms` is True.
///
/// Raises:
/// - `ValueError`: an unknown aggregation, or invalid values or options.
/// - `RuntimeError`: arithmetic overflow.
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
    const AGGREGATIONS: &[&str] = &["linear", "quadratic", "worst-case"];
    let aggregation = match designopt_core::choice!(aggregation, AGGREGATIONS) {
        Some("linear") => Aggregation::Linear,
        Some("quadratic") => Aggregation::Quadratic,
        Some("worst-case") => Aggregation::WorstCase,
        _ => {
            return Err(PyValueError::new_err(
                designopt_core::choice_names::unknown_choice(
                    "aggregation",
                    aggregation,
                    AGGREGATIONS,
                ),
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

/// Sum the selected signed terms of each finite response row; see `scalarize`.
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

/// Sum the squared selected weighted terms of each finite response row; see `scalarize`.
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

/// Take the signed maximum selected term of each finite response row; see `scalarize`.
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

/// Register the scalarization functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(objective_base_terms, module)?)?;
    module.add_function(wrap_pyfunction!(select_objective_terms, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize_linear, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(scalarize_worst_case, module)?)?;
    Ok(())
}
