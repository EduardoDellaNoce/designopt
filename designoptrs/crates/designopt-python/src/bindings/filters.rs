//! First-order filters, derivative estimation, and Spencer smoothing of sampled signals.

use super::{RealArray1, native_error, scalars::checked_extract};
use designopt_core::{FilterKind, FilterOptions, FilterState, FilterTimeConstantPolicy};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Parse the filter kind: "low-pass" or "derivative".
fn filter_kind(value: &str) -> PyResult<FilterKind> {
    match designopt_core::choice!(value, ["low-pass", "derivative"]) {
        Some("low-pass") => Ok(FilterKind::LowPass),
        Some("derivative") => Ok(FilterKind::Derivative),
        _ => Err(PyValueError::new_err("kind must be low_pass or derivative")),
    }
}

/// The saved state of a first-order filter, to continue filtering with the next chunk of samples.
///
/// The values and the time are finite; the effective time constant is positive and finite. A continuation
/// call checks that the new times come after `time`.
#[pyclass(name = "FilterState", frozen, module = "designoptrs")]
struct PyFilterState {
    inner: FilterState,
}

#[pymethods]
impl PyFilterState {
    /// Create a state from finite values; `kind` is "low-pass" (default) or "derivative".
    #[new]
    #[pyo3(signature = (value, signal_value, time, time_constant, *, kind="low-pass"))]
    fn new(
        #[pyo3(from_py_with = checked_extract)] value: f64,
        #[pyo3(from_py_with = checked_extract)] signal_value: f64,
        #[pyo3(from_py_with = checked_extract)] time: f64,
        #[pyo3(from_py_with = checked_extract)] time_constant: f64,
        kind: &str,
    ) -> PyResult<Self> {
        if [value, signal_value, time, time_constant]
            .iter()
            .any(|value| !value.is_finite())
            || time_constant <= 0.0
        {
            return Err(PyValueError::new_err(
                "filter state requires finite values and a positive finite time constant",
            ));
        }
        Ok(Self {
            inner: FilterState {
                value,
                signal_value,
                time,
                time_constant,
                kind: filter_kind(kind)?,
            },
        })
    }

    /// Return the last filtered output or derivative estimate.
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    /// Return the last unfiltered signal observation.
    #[getter]
    fn signal_value(&self) -> f64 {
        self.inner.signal_value
    }

    /// Return the last processed sample time.
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time
    }

    /// Return the effective time constant of the filter recurrence.
    #[getter]
    fn time_constant(&self) -> f64 {
        self.inner.time_constant
    }

    /// Return the filter kind that produced this state.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner.kind {
            FilterKind::LowPass => "low-pass",
            FilterKind::Derivative => "derivative",
        }
    }
}

/// Read the filter options; an omitted key keeps the default, and an unknown key raises `ValueError`.
fn filter_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<FilterOptions> {
    let mut result = FilterOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "time_constant" => result.time_constant = checked_extract(&value)?,
                "initial_value" => result.initial_value = checked_extract(&value)?,
                "startup_polynomial_degree" => {
                    result.startup_polynomial_degree = checked_extract(&value)?
                }
                "time_constant_policy" => {
                    result.time_constant_policy = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["clamp", "error"]
                    ) {
                        Some("clamp") => FilterTimeConstantPolicy::Clamp,
                        Some("error") => FilterTimeConstantPolicy::Error,
                        _ => {
                            return Err(PyValueError::new_err(
                                "time_constant_policy must be clamp or error",
                            ));
                        }
                    }
                }
                "continuation_state" => {
                    result.continuation_state = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<PyRef<'_, PyFilterState>>()?.inner.clone())
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown filter option: {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}

/// Filter finite signal samples at strictly increasing times; return `{values, state}`.
///
/// `kind` is "low-pass" (default) or "derivative". `options` keys and defaults: `time_constant` (0.01),
/// `time_constant_policy` ("clamp" or "error"; default "clamp"), `initial_value` (None),
/// `startup_polynomial_degree` (3), and `continuation_state` (a `FilterState` or None). A fresh call needs
/// two samples; a continuation accepts one or more later samples and keeps the saved effective time constant.
/// The updates use the trapezoidal rule.
#[pyfunction(name = "filter_first_order", signature = (signal, times, *, kind="low-pass", options=None))]
fn py_filter<'py>(
    py: Python<'py>,
    signal: RealArray1,
    times: RealArray1,
    kind: &str,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = designopt_core::filter_first_order(
        signal.as_array(),
        times.as_array(),
        filter_kind(kind)?,
        &filter_options(options)?,
    )
    .map_err(native_error)?;
    let dictionary = PyDict::new(py);
    dictionary.set_item("values", result.values.into_pyarray(py))?;
    dictionary.set_item(
        "state",
        PyFilterState {
            inner: result.state,
        },
    )?;
    Ok(dictionary)
}

/// Smooth a finite signal with a first-order low-pass filter; the first output equals the first sample.
///
/// `signal` and `times` have equal length, at least two samples, and strictly increasing times. The positive
/// `time_constant` is clamped to the largest time interval, which prevents alternating transients.
#[pyfunction(name = "low_pass_filter_first_order", signature = (signal, times, time_constant=0.01))]
fn py_low_pass<'py>(
    py: Python<'py>,
    signal: RealArray1,
    times: RealArray1,
    #[pyo3(from_py_with = checked_extract)] time_constant: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_core::low_pass_filter_first_order(
        signal.as_array(),
        times.as_array(),
        time_constant,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Estimate the derivative of a finite signal with a first-order low-pass filter.
///
/// Returns one value per sample; the times strictly increase. The startup uses a polynomial fit of positive
/// degree `startup_polynomial_degree`, limited by the available samples. An affine signal gives its constant
/// slope.
#[pyfunction(name = "derivative_with_low_pass_filter", signature = (signal, times, time_constant=0.01, *, startup_polynomial_degree=3))]
fn py_derivative<'py>(
    py: Python<'py>,
    signal: RealArray1,
    times: RealArray1,
    #[pyo3(from_py_with = checked_extract)] time_constant: f64,
    #[pyo3(from_py_with = checked_extract)] startup_polynomial_degree: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_core::derivative_with_low_pass_filter(
        signal.as_array(),
        times.as_array(),
        time_constant,
        startup_polynomial_degree,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Smooth at least nine finite samples with the Spencer filter inside and polynomial filters at the edges.
///
/// Returns one value per sample; the first and last three values equal the samples.
#[pyfunction(name = "spencer_smoothing")]
fn py_spencer<'py>(py: Python<'py>, signal: RealArray1) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_core::spencer_smoothing(signal.as_array())
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Register the filter bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFilterState>()?;
    module.add_function(wrap_pyfunction!(py_filter, module)?)?;
    module.add_function(wrap_pyfunction!(py_low_pass, module)?)?;
    module.add_function(wrap_pyfunction!(py_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(py_spencer, module)?)?;
    Ok(())
}
