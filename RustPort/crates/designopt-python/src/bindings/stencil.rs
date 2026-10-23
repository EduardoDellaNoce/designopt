//! Expose native custom finite-difference plans, grouped responses, and conditioning evidence.

use super::scalars::checked_extract;
use super::{
    RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error, scalar_or_vector,
};
use designopt_core::{
    DerivativeOrder, StencilDifferentiationOptions, StencilDifferentiationPlan, StencilStepSize,
};
use ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Parse a derivative order without guessing from the requested result shape.
fn derivative_order(order: &str) -> PyResult<DerivativeOrder> {
    match order {
        "jacobian" => Ok(DerivativeOrder::Jacobian),
        "hessian" => Ok(DerivativeOrder::Hessian),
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
                        match name.as_str() {
                            "default" => StencilStepSize::Default,
                            "automatic" => StencilStepSize::Automatic,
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
                "relative_step" => settings.relative_step = checked_extract(&value)?,
                "retain_evaluation_trace" => {
                    settings.retain_evaluation_trace = checked_extract(&value)?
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

/// A checked finite-difference plan for finite sample rows and distinct integer stencil offsets.
///
/// The native plan shares base evaluations and keeps sample-first evaluation order.
/// This plan is unbounded. Use differentiate for derivatives restricted to box faces.
#[pyclass(name = "StencilDifferentiationPlan", frozen, module = "designopt_rust")]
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
    /// Return positive physical steps, shaped base samples by design coordinates.
    #[getter]
    fn step_sizes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.step_sizes().to_owned().into_pyarray(py)
    }
    /// Return copied original integer offsets, including pruned zero-weight entries.
    #[getter]
    fn relative_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.relative_points().to_owned().into_pyarray(py)
    }
    /// Return copied active offsets in the native evaluation order.
    #[getter]
    fn active_relative_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .active_relative_points()
            .to_owned()
            .into_pyarray(py)
    }
    /// Return first-derivative weights aligned with active offsets.
    #[getter]
    fn first_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.first_coefficients().to_owned().into_pyarray(py)
    }
    /// Return second-derivative weights, or None for a Jacobian-only plan.
    #[getter]
    fn second_coefficients<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .second_coefficients()
            .map(|value| value.to_owned().into_pyarray(py))
    }
    /// Return whether each evaluation block includes a shared base row.
    #[getter]
    fn has_base_point(&self) -> bool {
        self.inner.has_base_point()
    }
    /// Return the number of model rows per base sample.
    #[getter]
    fn block_size(&self) -> usize {
        self.inner.block_size()
    }
    /// Return the native two-norm reciprocal moment-system condition estimate.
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
    /// Evaluate owned point rows once and differentiate every returned finite matrix group.
    ///
    /// Model returns a nonempty sequence of matrices, including zero-column matrices.
    /// Optional adapter receives the original Python model and copied point rows.
    #[pyo3(signature = (model, *, adapter=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        model: Bound<'py, PyAny>,
        adapter: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let errors = RefCell::new(None);
        let mut callback = |points: ArrayView2<'_, f64>| {
            let owned = points.to_owned().into_pyarray(py);
            let output = match &adapter {
                Some(adapter) => adapter.call1((&model, owned)),
                None => model.call1((owned,)),
            };
            match output.and_then(|output| output.extract::<Vec<RealArray2>>()) {
                Ok(groups) => Ok(groups.into_iter().map(|group| group.0).collect()),
                Err(error) => callback_failure(&errors, error),
            }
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
