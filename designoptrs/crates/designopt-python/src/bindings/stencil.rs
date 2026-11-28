//! Expose native custom finite-difference plans, grouped responses, and conditioning evidence.

use super::scalars::checked_extract;
use super::{
    RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error, scalar_or_vector,
};
use designopt_core::{
    DerivativeOrder, FunctionEvaluation, StencilDifferentiationOptions, StencilDifferentiationPlan,
    StencilFunction, StencilStepSize,
};
use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Parse a derivative order without guessing from the requested result shape.
fn derivative_order(order: &str) -> PyResult<DerivativeOrder> {
    match designopt_core::choice!(order, ["jacobian", "hessian"]) {
        Some("jacobian") => Ok(DerivativeOrder::Jacobian),
        Some("hessian") => Ok(DerivativeOrder::Hessian),
        _ => Err(PyValueError::new_err("order must be jacobian or hessian")),
    }
}

/// Parse native step and retention controls; reject unknown controls before evaluating a model.
fn stencil_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<StencilDifferentiationOptions> {
    let mut settings = StencilDifferentiationOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "relative_points" => settings.relative_points = value.extract::<RealArray1>()?.0,
                "step_size" => {
                    settings.step_size = if value.is_none() {
                        StencilStepSize::Default
                    } else if let Ok(name) = value.extract::<String>() {
                        match designopt_core::choice!(name.as_str(), ["default", "automatic"]) {
                            Some("default") => StencilStepSize::Default,
                            Some("automatic") => StencilStepSize::Automatic,
                            _ => {
                                return Err(PyValueError::new_err(
                                    "step_size must be default, automatic, or positive real steps",
                                ));
                            }
                        }
                    } else {
                        StencilStepSize::Fixed(
                            scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), "step_size")?
                                .expect("supplied step exists"),
                        )
                    }
                }
                "use_relative_step_size" => {
                    settings.use_relative_step_size = checked_extract(&value)?
                }
                "typical_x" | "lower_bound" | "upper_bound" => {
                    let values = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), name.as_str())?
                    };
                    match name.as_str() {
                        "typical_x" => settings.typical_x = values,
                        "lower_bound" => settings.lower_bound = values,
                        "upper_bound" => settings.upper_bound = values,
                        _ => unreachable!("matched coordinate option"),
                    }
                }
                "retain_evaluation_trace" => {
                    settings.retain_evaluation_trace = checked_extract(&value)?
                }
                // Hard cap on the rows of one evaluation, checked before any model call; None means no cap.
                "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
                // Largest row count of one model call; None sends all rows in one call. Zero is invalid.
                "evaluation_batch_size" => {
                    settings.evaluation_batch_size = checked_extract(&value)?
                }
                // Known finite model rows at the single sample, one row per output group, in group order.
                "base_value" => {
                    settings.base_value = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .try_iter()?
                                .map(|row| Ok(row?.extract::<RealArray1>()?.0))
                                .collect::<PyResult<Vec<_>>>()?,
                        )
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown stencil option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Retain copied grouped derivatives, optional Hessians, and the exact native plan diagnostics.
fn result_to_python<'py>(
    py: Python<'py>,
    result: designopt_core::StencilDerivativeResult,
) -> PyResult<Bound<'py, PyAny>> {
    super::regions::to_python(py, &result).map(|value| value.into_bound(py))
}

/// Read one model or adapter reply: a `FunctionEvaluation` keeps its metadata; a sequence of matrices has none.
fn stencil_reply(output: &Bound<'_, PyAny>) -> PyResult<FunctionEvaluation> {
    if let Ok(evaluation) = output.cast::<super::programming_callbacks::PyFunctionEvaluation>() {
        return Ok(evaluation.get().inner.clone());
    }
    Ok(FunctionEvaluation {
        values: output
            .extract::<Vec<RealArray2>>()?
            .into_iter()
            .map(|group| group.0)
            .collect(),
        metadata: BTreeMap::new(),
    })
}

/// Call a Python model, or an adapter with the original model, once per native stencil call.
///
/// Each call receives an owned copy of its rows. The reply is a sequence of finite matrices or a
/// `FunctionEvaluation`, whose textual metadata the plan keeps once per call in `batch_metadata`.
/// The first Python exception is kept in `errors` and raised after the native call returns.
struct PythonStencilModel<'a, 'py> {
    model: &'a Bound<'py, PyAny>,
    adapter: Option<&'a Bound<'py, PyAny>>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl StencilFunction for PythonStencilModel<'_, '_> {
    /// Return the response groups of one call without its metadata.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Vec<Array2<f64>>> {
        Ok(self.evaluate_with_metadata(samples)?.values)
    }

    /// Return the response groups and the textual metadata of one call.
    fn evaluate_with_metadata(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<FunctionEvaluation> {
        let py = self.model.py();
        let owned = samples.to_owned().into_pyarray(py);
        let output = match self.adapter {
            Some(adapter) => adapter.call1((self.model, owned)),
            None => self.model.call1((owned,)),
        };
        match output.and_then(|output| stencil_reply(&output)) {
            Ok(evaluation) => Ok(evaluation),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// A checked finite-difference plan for finite sample rows and distinct integer stencil offsets.
///
/// The native plan shares base evaluations and keeps sample-first evaluation order.
/// Independent optional bounds fit each coordinate's stencil before any model call.
#[pyclass(name = "StencilDifferentiationPlan", frozen, module = "designoptrs")]
struct PyStencilPlan {
    inner: StencilDifferentiationPlan,
}

#[pymethods]
impl PyStencilPlan {
    /// Plan finite samples with native absolute or relative steps; no callback runs during construction.
    #[new]
    #[pyo3(signature = (samples, *, order="jacobian", options=None))]
    fn new(
        samples: RealArray2,
        order: &str,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: StencilDifferentiationPlan::new(
                samples.as_array(),
                derivative_order(order)?,
                &stencil_options(options)?,
            )
            .map_err(native_error)?,
        })
    }
    /// Return copied model evaluation rows, ordered by base sample then stencil block.
    #[getter]
    fn evaluation_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.evaluation_points().to_owned().into_pyarray(py)
    }
    /// Return requested physical steps before bound fitting, shaped samples by coordinates.
    #[getter]
    fn step_sizes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.step_sizes().to_owned().into_pyarray(py)
    }
    /// Return copied original integer offsets, including pruned zero-weight entries.
    #[getter]
    fn relative_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.relative_points().to_owned().into_pyarray(py)
    }
    /// Return copied per-sample row layouts and per-coordinate fitted stencil records.
    /// Each record has global response-row indices. Fixed coordinates remain None.
    #[getter]
    fn sample_layouts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        super::regions::to_python(py, &self.inner.sample_layouts())
            .map(|value| value.into_bound(py))
    }
    /// Return whether the known `base_value` replaced planned row 0, so `evaluation_points` omits it.
    #[getter]
    fn replaces_base_row(&self) -> bool {
        self.inner.replaces_base_row()
    }
    /// Return the smallest applied fitted-stencil reciprocal condition, or one when no stencil is applied.
    #[getter]
    fn reciprocal_condition(&self) -> f64 {
        self.inner.reciprocal_condition()
    }
    /// Return whether reciprocal condition falls below 1e-12; no warning state changes.
    #[getter]
    fn ill_conditioned(&self) -> bool {
        self.inner.is_ill_conditioned()
    }
    /// Reconstruct one output group's derivatives from finite row-aligned stored responses.
    #[pyo3(name = "from_function_values")]
    fn reconstruct_from_values<'py>(
        &self,
        py: Python<'py>,
        values: RealArray2,
    ) -> PyResult<Bound<'py, PyAny>> {
        result_to_python(
            py,
            self.inner
                .from_function_values(values.as_array())
                .map_err(native_error)?,
        )
    }
    /// Reconstruct the derivatives of output group `group` from finite row-aligned stored responses.
    ///
    /// With a known `base_value`, the row `base_value[group]` fills planned row 0 when the plan replaced it.
    /// Without `base_value` the group index is unused and the result equals `from_function_values`.
    #[pyo3(name = "from_group_values")]
    fn reconstruct_from_group_values<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = checked_extract)] group: usize,
        values: RealArray2,
    ) -> PyResult<Bound<'py, PyAny>> {
        result_to_python(
            py,
            self.inner
                .from_group_values(group, values.as_array())
                .map_err(native_error)?,
        )
    }
    /// Evaluate owned point rows and differentiate every returned finite matrix group.
    ///
    /// Model returns a nonempty sequence of matrices, including zero-column matrices, or a
    /// `FunctionEvaluation` whose metadata reaches `batch_metadata`. With `evaluation_batch_size` the
    /// rows go to consecutive calls. Optional adapter receives the original Python model and copied rows.
    #[pyo3(signature = (model, *, adapter=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        model: Bound<'py, PyAny>,
        adapter: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let errors = RefCell::new(None);
        let mut callback = PythonStencilModel {
            model: &model,
            adapter: adapter.as_ref(),
            errors: &errors,
        };
        let result = self.inner.evaluate(&mut callback, None);
        if let Some(error) = errors.borrow_mut().take() {
            return Err(error);
        }
        let output = PyList::empty(py);
        for result in result.map_err(native_error)? {
            output.append(result_to_python(py, result)?)?;
        }
        Ok(output)
    }
}

/// Plan and evaluate grouped finite responses with optional Hessians and copied native diagnostics.
#[pyfunction(name = "differentiate_stencil", signature = (samples, model, *, order="jacobian", options=None, adapter=None))]
fn py_differentiate<'py>(
    py: Python<'py>,
    samples: RealArray2,
    model: Bound<'py, PyAny>,
    order: &str,
    options: Option<&Bound<'py, PyDict>>,
    adapter: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    PyStencilPlan::new(samples, order, options)?.evaluate(py, model, adapter)
}

/// Return polynomial derivative weights and native conditioning evidence for finite distinct offsets.
#[pyfunction(name = "finite_differences_coefficients_with_diagnostics", signature = (offsets, order, *, threshold=1e-12))]
fn py_coefficients<'py>(
    py: Python<'py>,
    offsets: RealArray1,
    #[pyo3(from_py_with=checked_extract)] order: usize,
    #[pyo3(from_py_with=checked_extract)] threshold: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let result = designopt_core::finite_differences_coefficients_with_diagnostics(
        offsets.as_array(),
        order,
        threshold,
    )
    .map_err(native_error)?;
    super::regions::to_python(py, &result).map(|value| value.into_bound(py))
}

/// Differentiate finite uniformly spaced signal values and retain the worst native stencil condition estimate.
#[pyfunction(name = "signal_derivative", signature = (values, spacing=None, *, order=1, stencil_width=3))]
fn py_signal<'py>(
    py: Python<'py>,
    values: RealArray1,
    spacing: Option<RealArrayDyn>,
    #[pyo3(from_py_with=checked_extract)] order: usize,
    #[pyo3(from_py_with=checked_extract)] stencil_width: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let spacing = match spacing {
        None => designopt_core::SignalSpacing::default(),
        Some(spacing) if spacing.0.ndim() == 0 => {
            designopt_core::SignalSpacing::Step(spacing.0[ndarray::IxDyn(&[])])
        }
        Some(spacing) if spacing.0.ndim() == 1 => designopt_core::SignalSpacing::Coordinates(
            ndarray::Array1::from_iter(spacing.0.iter().copied()),
        ),
        Some(_) => {
            return Err(PyValueError::new_err(
                "spacing must be a real scalar or one-dimensional coordinate vector",
            ));
        }
    };
    super::regions::to_python(
        py,
        &designopt_core::signal_derivative(values.as_array(), &spacing, order, stencil_width)
            .map_err(native_error)?,
    )
    .map(|value| value.into_bound(py))
}

/// Reuse finite stored sample-first response blocks to compute sample/output/coordinate Jacobians.
#[pyfunction(name = "gradient_from_function_values")]
fn py_reuse<'py>(
    py: Python<'py>,
    values: RealArray2,
    #[pyo3(from_py_with=checked_extract)] is_base_point_included: bool,
    active_coefficients: RealArray1,
    step_sizes: RealArray2,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    Ok(designopt_core::gradient_from_function_values(
        values.as_array(),
        is_base_point_included,
        active_coefficients.as_array(),
        step_sizes.as_array(),
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Register complete custom-stencil workflows and stored-response reuse.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStencilPlan>()?;
    module.add_function(wrap_pyfunction!(py_differentiate, module)?)?;
    module.add_function(wrap_pyfunction!(py_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(py_signal, module)?)?;
    module.add_function(wrap_pyfunction!(py_reuse, module)?)?;
    Ok(())
}
