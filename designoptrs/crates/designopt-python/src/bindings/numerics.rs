//! Bind native derivative stencils and fixed-grid coupled-state integration.

use super::{
    PyDesignBox, RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error,
    scalar_or_vector,
};
use designopt_core::{
    DerivativeOrder, DifferentiationOptions, DifferentiationTermination, IntegrationOptions,
    RungeKuttaMethod, RungeKuttaTableau, differentiate, finite_differences_coefficients,
    finite_differences_derivative, integrate_ode_runge_kutta,
};
use ndarray::{ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// A checked explicit Runge-Kutta coefficient table with copied array properties.
///
/// The coefficient matrix is finite and strictly lower triangular. Row sums
/// equal the time nodes; final weights sum to one. These checks establish
/// explicitness and consistency. They do not prove a higher convergence order.
#[pyclass(name = "RungeKuttaTableau", frozen, module = "designoptrs")]
struct PyRungeKuttaTableau {
    inner: RungeKuttaTableau,
}

#[pymethods]
impl PyRungeKuttaTableau {
    /// Copy a square coefficient matrix and matching finite weight and node vectors.
    #[new]
    fn new(coefficients: RealArray2, weights: RealArray1, nodes: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: RungeKuttaTableau::new(coefficients.0, weights.0, nodes.0)
                .map_err(native_error)?,
        })
    }
    /// Return the positive number of derivative stages per interval.
    #[getter]
    fn stages(&self) -> usize {
        self.inner.stages()
    }
    /// Return a copy of the strictly lower triangular stage coefficients.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.coefficients().to_owned().into_pyarray(py)
    }
    /// Return copied final stage weights.
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.weights().to_owned().into_pyarray(py)
    }
    /// Return copied stage time fractions.
    #[getter]
    fn nodes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.nodes().to_owned().into_pyarray(py)
    }
}

/// Return native polynomial finite-difference weights for distinct finite offsets.
///
/// The derivative order must be smaller than the node count. Divide the weighted
/// value sum by physical spacing**order. Poorly separated nodes can be ill-conditioned.
#[pyfunction(name = "finite_differences_coefficients")]
fn py_coefficients<'py>(
    py: Python<'py>,
    offsets: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] order: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(finite_differences_coefficients(offsets.as_array(), order)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Differentiate a finite uniformly spaced signal with shifted endpoint stencils.
///
/// Step is finite and positive. Stencil width exceeds derivative order and cannot
/// exceed signal length. Return one derivative per value. Polynomial reproduction
/// assumes uniform spacing and sufficient smoothness across every stencil.
#[pyfunction(name = "finite_differences_derivative", signature = (values, step, *, order=1, stencil_width=3))]
fn py_signal_derivative<'py>(
    py: Python<'py>,
    values: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] order: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] stencil_width: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(
        finite_differences_derivative(values.as_array(), step, order, stencil_width)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Estimate native Jacobians and optional Hessians for finite sample-major designs.
///
/// Model receives owned design batches and returns a finite sample-major matrix
/// with constant output width. Options control steps, characteristic coordinate
/// scales, bounds, evaluation budget, batch size, and diagnostic retention.
/// Return values, jacobian, optional hessian, counts, termination, elapsed time,
/// and optional stencil diagnostics. Only complete sample derivatives are returned
/// on budget exhaustion. Bounded stencils shift near faces; fixed coordinates
/// have zero allowed-motion derivatives. Smaller steps can amplify rounding and noise.
#[pyfunction(name = "differentiate", signature = (samples, model, *, order="jacobian", options=None))]
fn py_differentiate<'py>(
    py: Python<'py>,
    samples: RealArray2,
    model: Bound<'py, PyAny>,
    order: &str,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let order = match designopt_core::choice!(order, ["jacobian", "hessian"]) {
        Some("jacobian") => DerivativeOrder::Jacobian,
        Some("hessian") => DerivativeOrder::Hessian,
        _ => return Err(PyValueError::new_err("order must be jacobian or hessian")),
    };
    let mut settings = DifferentiationOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "step_size" => {
                    settings.step_size = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), &name)?
                    }
                }
                "typical_x" => {
                    settings.typical_x = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), &name)?
                    }
                }
                "use_relative_step_size" => {
                    settings.use_relative_step_size = super::scalars::checked_extract(&value)?
                }
                "bounds" => {
                    settings.bounds = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<PyRef<'_, PyDesignBox>>()?.inner.clone())
                    }
                }
                "max_evaluations" => {
                    settings.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "evaluation_batch_size" => {
                    settings.evaluation_batch_size = super::scalars::checked_extract(&value)?
                }
                "retain_diagnostics" => {
                    settings.retain_diagnostics = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown differentiation option: {name}"
                    )));
                }
            }
        }
    }
    let errors = RefCell::new(None);
    let mut callback = |points: ArrayView2<'_, f64>| {
        let result = model
            .call1((points.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray2>().map(|array| array.0));
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let result = differentiate(samples.as_array(), &mut callback, order, &settings);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let dictionary = PyDict::new(py);
    dictionary.set_item("values", result.values.into_pyarray(py))?;
    dictionary.set_item("jacobian", result.jacobian.into_pyarray(py))?;
    dictionary.set_item(
        "hessian",
        result.hessian.map(|array| array.into_pyarray(py)),
    )?;
    dictionary.set_item("evaluations", result.evaluations)?;
    dictionary.set_item(
        "termination",
        match result.termination {
            DifferentiationTermination::AllSamplesCompleted => "all-samples-completed",
            DifferentiationTermination::EvaluationBudgetExhausted => "evaluation-budget-exhausted",
        },
    )?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let diagnostics = result
        .diagnostics
        .map(|record| -> PyResult<_> {
            let item = PyDict::new(py);
            item.set_item("points", record.points.into_pyarray(py))?;
            item.set_item("values", record.values.into_pyarray(py))?;
            item.set_item("step_size", record.step_size.into_pyarray(py))?;
            item.set_item("batches", record.batches)?;
            Ok(item)
        })
        .transpose()?;
    dictionary.set_item("diagnostics", diagnostics)?;
    Ok(dictionary)
}

/// Integrate a finite coupled ordinary differential equation on increasing fixed times.
///
/// Ode receives owned (state, external_input, time) and returns a finite vector
/// with the state dimension. Optional input rows match requested times; each
/// interval holds its starting input constant. Options select a built-in method
/// or custom tableau, derivative budget, and stage retention. Return reached
/// times, states, counts, termination, elapsed seconds, and optional stage history.
/// A budget stop returns only complete intervals. The grid is never adapted;
/// accuracy and stability require suitably spaced times.
#[pyfunction(name = "integrate_ode_runge_kutta", signature = (ode, times, initial_state, *, external_input=None, options=None))]
fn py_integrate<'py>(
    py: Python<'py>,
    ode: Bound<'py, PyAny>,
    times: RealArray1,
    initial_state: RealArray1,
    external_input: Option<RealArray2>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = integration_options(options)?;
    let errors = RefCell::new(None);
    let mut callback = |state: ArrayView1<'_, f64>, input: ArrayView1<'_, f64>, time: f64| {
        let result = ode
            .call1((
                state.to_owned().into_pyarray(py),
                input.to_owned().into_pyarray(py),
                time,
            ))
            .and_then(|value| value.extract::<RealArray1>().map(|array| array.0));
        match result {
            Ok(derivative) => Ok(derivative),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let result = integrate_ode_runge_kutta(
        &mut callback,
        times.as_array(),
        initial_state.as_array(),
        external_input.as_ref().map(|array| array.as_array()),
        &settings,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    integration_result_to_python(py, result)
}

/// Canonical names of `Runge-Kutta method`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RUNGE_KUTTA_METHOD_NAMES: &[&str] = &[
    "ForwardEuler",
    "HeunMethod",
    "MidpointRule",
    "3rdOrder",
    "4thOrder",
    "3/8Rule",
    "DormandPrince5Fixed",
];

/// Parse integration overrides while retaining native defaults and checked scalar controls.
pub(super) fn integration_options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<IntegrationOptions> {
    let mut settings = IntegrationOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "method" => {
                    settings.method = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        RUNGE_KUTTA_METHOD_NAMES
                    ) {
                        Some("ForwardEuler") => RungeKuttaMethod::ForwardEuler,
                        Some("HeunMethod") => RungeKuttaMethod::Heun,
                        Some("MidpointRule") => RungeKuttaMethod::Midpoint,
                        Some("3rdOrder") => RungeKuttaMethod::ThirdOrder,
                        Some("4thOrder") => RungeKuttaMethod::FourthOrder,
                        Some("3/8Rule") => RungeKuttaMethod::ThreeEighths,
                        Some("DormandPrince5Fixed") => RungeKuttaMethod::DormandPrince5,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "Runge-Kutta method",
                                    &value.to_string(),
                                    RUNGE_KUTTA_METHOD_NAMES,
                                ),
                            ));
                        }
                    }
                }
                "tableau" => {
                    settings.tableau = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<PyRef<'_, PyRungeKuttaTableau>>()?
                                .inner
                                .clone(),
                        )
                    }
                }
                "retain_stage_history" => {
                    settings.retain_stage_history = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown integration option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Copy complete native trajectories, optional outputs, counters, and stage evidence into Python.
pub(super) fn integration_result_to_python<'py>(
    py: Python<'py>,
    result: designopt_core::IntegrationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("times", result.times.into_pyarray(py))?;
    dictionary.set_item("states", result.states.into_pyarray(py))?;
    dictionary.set_item(
        "outputs",
        result.outputs.map(|array| array.into_pyarray(py)),
    )?;
    dictionary.set_item("output_evaluations", result.output_evaluations)?;
    dictionary.set_item("evaluations", result.evaluations)?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = result
        .history
        .map(|records| -> PyResult<_> {
            let list = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("interval", record.interval)?;
                item.set_item("stage", record.stage)?;
                item.set_item("time", record.time)?;
                item.set_item("state", record.state.into_pyarray(py))?;
                item.set_item("derivative", record.derivative.into_pyarray(py))?;
                list.append(item)?;
            }
            Ok(list)
        })
        .transpose()?;
    dictionary.set_item("history", history)?;
    Ok(dictionary)
}

/// Register native stencil, derivative, and integration interfaces.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRungeKuttaTableau>()?;
    module.add_function(wrap_pyfunction!(py_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(py_signal_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(py_differentiate, module)?)?;
    module.add_function(wrap_pyfunction!(py_integrate, module)?)?;
    Ok(())
}
