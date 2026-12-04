//! Bind custom finite-difference plans, grouped response differentiation, and stencil conditioning
//! records.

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

/// Parse a derivative order: "jacobian" or "hessian".
fn derivative_order(order: &str) -> PyResult<DerivativeOrder> {
    match designopt_core::choice!(order, ["jacobian", "hessian"]) {
        Some("jacobian") => Ok(DerivativeOrder::Jacobian),
        Some("hessian") => Ok(DerivativeOrder::Hessian),
        _ => Err(PyValueError::new_err("order must be jacobian or hessian")),
    }
}

/// Read the `options` mapping of `StencilDifferentiationPlan`; unknown keys fail before any model
/// call.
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
                // Hard cap on the rows of one evaluation, checked before any model call; None means
                // no cap.
                "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
                // Largest row count of one model call; None sends all rows in one call. Zero is
                // invalid.
                "evaluation_batch_size" => {
                    settings.evaluation_batch_size = checked_extract(&value)?
                }
                // Known finite model rows at the single sample, one row per output group, in group
                // order.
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

/// Copy grouped derivatives, the optional Hessians, and the plan diagnostics.
fn result_to_python<'py>(
    py: Python<'py>,
    result: designopt_core::StencilDerivativeResult,
) -> PyResult<Bound<'py, PyAny>> {
    super::regions::to_python(py, &result).map(|value| value.into_bound(py))
}

/// Read one model or adapter reply: a `FunctionEvaluation` keeps its metadata; a sequence of
/// matrices has none.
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
/// Each call receives a copy of its rows. The reply is a sequence of finite matrices or a
/// `FunctionEvaluation`, whose text metadata the plan keeps once per call in `batch_metadata`. The
/// first Python exception is kept in `errors` and raised after the native call returns.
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

    /// Return the response groups and the text metadata of one call.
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

/// A finite-difference plan for finite sample rows and distinct integer stencil offsets.
///
/// The plan shares the base evaluations between coordinates and keeps the sample-first order of the
/// evaluation rows. Optional bounds fit the stencil of each coordinate inside them before any model
/// call. No callback runs during construction.
///
/// Parameters:
/// - `samples` (2D array of float): finite designs, one per row.
/// - `order` (str): "jacobian" (default) or "hessian".
/// - `options` (dict or None): the fields of the native `StencilDifferentiationOptions`
///   (designopt-core), which documents their meanings and defaults: `relative_points` (the integer
///   offsets), `step_size` (None or "default", "automatic", or positive steps as a scalar or one
///   per coordinate), `use_relative_step_size`, `typical_x`, `lower_bound`, `upper_bound` (None, a
///   scalar, or one value per coordinate), `retain_evaluation_trace`, `max_evaluations` (a cap on
///   the rows of one evaluation, checked before any model call; None sets no cap),
///   `evaluation_batch_size` (the largest row count of one model call; None sends all rows in one
///   call; 0 is invalid), and `base_value` (known finite model rows at a single sample, one row per
///   output group). An unknown key raises `ValueError`.
#[pyclass(name = "StencilDifferentiationPlan", frozen, module = "designoptrs")]
struct PyStencilPlan {
    inner: StencilDifferentiationPlan,
}

#[pymethods]
impl PyStencilPlan {
    /// Check the samples and the options and build the plan.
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
    /// The model evaluation rows, as a new array, ordered by sample and then by stencil block.
    #[getter]
    fn evaluation_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.evaluation_points().to_owned().into_pyarray(py)
    }
    /// The requested steps before bound fitting, as a new array of shape `(samples, coordinates)`.
    #[getter]
    fn step_sizes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.step_sizes().to_owned().into_pyarray(py)
    }
    /// The original integer offsets, as a new array, including the pruned zero-weight entries.
    #[getter]
    fn relative_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.relative_points().to_owned().into_pyarray(py)
    }
    /// The row layout of each sample and the fitted stencil record of each coordinate.
    ///
    /// Each record holds global response-row indices. A fixed coordinate has None.
    #[getter]
    fn sample_layouts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        super::regions::to_python(py, &self.inner.sample_layouts())
            .map(|value| value.into_bound(py))
    }
    /// Whether the known `base_value` replaced planned row 0, so `evaluation_points` omits it.
    #[getter]
    fn replaces_base_row(&self) -> bool {
        self.inner.replaces_base_row()
    }
    /// The smallest reciprocal condition of the applied fitted stencils, or 1 when no stencil is
    /// applied.
    #[getter]
    fn reciprocal_condition(&self) -> f64 {
        self.inner.reciprocal_condition()
    }
    /// Whether `reciprocal_condition` is below 1e-12; no warning is issued.
    #[getter]
    fn ill_conditioned(&self) -> bool {
        self.inner.is_ill_conditioned()
    }
    /// Return the derivatives of one output group from stored responses aligned with
    /// `evaluation_points`.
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
    /// Return the derivatives of output group `group` from stored responses aligned with
    /// `evaluation_points`.
    ///
    /// When the plan replaced row 0 with a known `base_value`, the row `base_value[group]` fills
    /// it. Without `base_value`, `group` is not used and the result equals `from_function_values`.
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
    /// Evaluate the plan rows with `model` and differentiate every returned response group.
    ///
    /// `model` takes a copied 2D array of rows and returns a nonempty sequence of finite matrices
    /// (a zero-column matrix is valid) or a `FunctionEvaluation`, whose metadata reaches
    /// `batch_metadata`. With `evaluation_batch_size`, the rows go to consecutive calls.
    /// `adapter(model, rows)`, when given, is called instead of `model`. Returns one derivative
    /// record per response group. The first exception of a callable is raised unchanged.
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

/// Plan and evaluate a finite-difference derivative in one call.
///
/// The parameters are as for `StencilDifferentiationPlan` and
/// `StencilDifferentiationPlan.evaluate`; the result is as for `evaluate`.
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

/// Return the polynomial derivative weights of finite distinct `offsets` and their conditioning
/// record.
///
/// `order` (int) is the derivative order. `threshold` (float; default 1e-12) is the reciprocal
/// condition below which the record reports ill conditioning.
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

/// Differentiate a finite signal on a uniform grid with polynomial finite-difference stencils.
///
/// Each stencil is centered on its sample and shifted inward at the ends, so every stencil has the
/// full width. The weights are exact for polynomials up to degree `stencil_width - 1`.
///
/// Parameters:
/// - `values` (1D array of float): the finite signal.
/// - `spacing` (float, 1D array of float, or None): a positive step, or strictly increasing uniform
///   coordinates, one per sample. None uses a step of 1.
/// - `order` (int): the derivative order, at least 1. Default 1.
/// - `stencil_width` (int): odd, at least 3, larger than `order`, and at most the signal length.
///   Default 3.
///
/// Returns: the record with one derivative per sample and the worst conditioning estimate of the
/// stencils used.
///
/// Raises:
/// - `ValueError`: an invalid order, width, value, or spacing.
/// - `RuntimeError`: a derivative that is not finite.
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

/// Return Jacobians from stored response blocks of a finite-difference stencil.
///
/// Parameters:
/// - `values` (2D array of float): one finite response row per evaluated point and one column per
///   output. Each sample has one block of rows: the base response first when
///   `is_base_point_included`, then the perturbation rows, grouped by coordinate in coefficient
///   order.
/// - `is_base_point_included` (bool): whether each block starts with the base response.
/// - `active_coefficients` (1D array of float): the base weight first (when included), then at
///   least one perturbation weight.
/// - `step_sizes` (2D array of float): positive finite steps, shape `(samples, coordinates)`.
///
/// Returns: a 3D array of shape `(samples, outputs, coordinates)`.
///
/// Raises:
/// - `ValueError`: a nonfinite value or weight, no perturbation weight, an invalid step, or a row
///   count that does not match the block layout.
/// - `RuntimeError`: a product, sum, or derivative that is not finite or underflows to zero.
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

/// Register the stencil plan and the derivative functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStencilPlan>()?;
    module.add_function(wrap_pyfunction!(py_differentiate, module)?)?;
    module.add_function(wrap_pyfunction!(py_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(py_signal, module)?)?;
    module.add_function(wrap_pyfunction!(py_reuse, module)?)?;
    Ok(())
}
