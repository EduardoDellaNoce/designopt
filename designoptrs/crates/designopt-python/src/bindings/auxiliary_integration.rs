//! Expose checked native ordinary-differential-equation outputs and separate output-work counts.

use super::numerics::{integration_options, integration_result_to_python};
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{AuxiliaryOutputPolicy, OdeEvaluation};
use ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// A finite derivative vector and optional finite auxiliary-output vector.
///
/// The integrator checks derivative width and consistent output presence and width.
/// Array properties return owned copies. Outputs do not change the state equations.
#[pyclass(name = "OdeEvaluation", frozen, module = "designoptrs")]
struct PyOdeEvaluation {
    inner: OdeEvaluation,
}

#[pymethods]
impl PyOdeEvaluation {
    /// Copy finite derivative and optional output vectors into a checked model record.
    #[new]
    #[pyo3(signature = (derivative, output=None))]
    fn new(derivative: RealArray1, output: Option<RealArray1>) -> PyResult<Self> {
        Ok(Self {
            inner: OdeEvaluation::new(derivative.0, output.map(|value| value.0))
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        })
    }

    /// Return an owned copy of the finite state-derivative vector.
    #[getter]
    fn derivative<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.derivative().to_owned().into_pyarray(py)
    }

    /// Return copied auxiliary values, or None when the model supplied none.
    #[getter]
    fn output<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .output()
            .map(|value| value.to_owned().into_pyarray(py))
    }
}

/// Integrate a finite model that returns OdeEvaluation and optionally sample auxiliary outputs.
///
/// Times strictly increase. Inputs contain one finite row per requested time.
/// Native derivative stages use interval-start inputs. Auxiliary calls use each stored
/// state and that time's input. Auto detects outputs on multi-time requests; required
/// also evaluates a single initial time; disabled makes no additional output calls.
/// The first stage of each interval evaluates the stored start point, so its output is reused;
/// usually only the last time row needs an additional call.
/// Return complete reached intervals with separate derivative and additional output counts.
#[pyfunction(name = "integrate_ode_runge_kutta_with_outputs", signature = (ode, times, initial_state, *, external_input=None, options=None, output_policy="auto"))]
fn py_integrate_outputs<'py>(
    py: Python<'py>,
    ode: Bound<'py, PyAny>,
    times: RealArray1,
    initial_state: RealArray1,
    external_input: Option<RealArray2>,
    options: Option<&Bound<'py, PyDict>>,
    output_policy: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let policy = match designopt_core::choice!(output_policy, ["auto", "required", "disabled"]) {
        Some("auto") => AuxiliaryOutputPolicy::Auto,
        Some("required") => AuxiliaryOutputPolicy::Required,
        Some("disabled") => AuxiliaryOutputPolicy::Disabled,
        _ => {
            return Err(PyValueError::new_err(
                "output_policy must be auto, required, or disabled",
            ));
        }
    };
    let settings = integration_options(options)?;
    let errors = RefCell::new(None);
    let mut model = |state: ArrayView1<'_, f64>, input: ArrayView1<'_, f64>, time: f64| {
        let output = ode
            .call1((
                state.to_owned().into_pyarray(py),
                input.to_owned().into_pyarray(py),
                time,
            ))
            .and_then(|value| {
                let record = value.extract::<PyRef<'_, PyOdeEvaluation>>()?;
                Ok(record.inner.clone())
            });
        match output {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let result = designopt_core::integrate_ode_runge_kutta_with_outputs(
        &mut model,
        times.as_array(),
        initial_state.as_array(),
        external_input.as_ref().map(|value| value.as_array()),
        &settings,
        policy,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    integration_result_to_python(py, result.map_err(native_error)?)
}

/// Register the complete checked auxiliary-output model and integration interface.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyOdeEvaluation>()?;
    module.add_function(wrap_pyfunction!(py_integrate_outputs, module)?)?;
    Ok(())
}
