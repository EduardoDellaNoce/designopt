//! Sample evaluation with shape checks, classification metrics, and design grids.

use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_core::{ClassificationMetrics, GridResponse, SampleEvaluationMode};
use ndarray::{ArrayD, IxDyn};
use numpy::{AllowTypeChange, IntoPyArray, PyArray, PyArray2, PyArrayLike};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use std::cell::RefCell;

/// A Boolean array of any shape; numeric arrays are not converted to labels.
struct BooleanArrayDyn(ArrayD<bool>);

impl<'a, 'py> FromPyObject<'a, 'py> for BooleanArrayDyn {
    type Error = PyErr;

    /// Copy a Boolean array with its shape, also a scalar or an empty array.
    ///
    /// Other data types raise `TypeError`.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let numpy = PyModule::import(value.py(), "numpy")?;
        let raw = numpy.call_method1("asarray", (value,))?;
        let kind: String = raw.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind != "b" {
            return Err(PyTypeError::new_err(
                "classification labels and memberships require actual Boolean arrays",
            ));
        }
        let array: PyArrayLike<'py, bool, IxDyn, AllowTypeChange> = raw.extract()?;
        Ok(Self(array.as_array().to_owned()))
    }
}

/// Copy a real callback response; a zero-dimensional response goes through the strict scalar check.
pub(super) fn callback_array(value: &Bound<'_, PyAny>) -> PyResult<ArrayD<f64>> {
    let array = value.extract::<RealArrayDyn>()?;
    if array.0.ndim() == 0 {
        let _: f64 = checked_extract(value)?;
    }
    Ok(array.0)
}

/// Read one node count for every coordinate, or a sequence of node counts.
pub(super) fn node_counts(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    match checked_extract::<usize>(value) {
        Ok(count) => Ok(vec![count]),
        Err(_) => checked_extract(value),
    }
}

/// Evaluate `function` on finite design rows and return the stacked responses.
///
/// `mode` is "vectorized" (default: one call with all rows) or "per-row" (one call per row).
/// `output_shape` declares the trailing response axes; an empty shape declares one scalar column. An empty
/// batch in "per-row" mode needs `output_shape`. The exception of `function` propagates unchanged.
#[pyfunction]
#[pyo3(signature=(function, samples, *, mode="vectorized", output_shape=None))]
fn evaluate_samples<'py>(
    py: Python<'py>,
    function: Py<PyAny>,
    samples: RealArray2,
    mode: &str,
    #[pyo3(from_py_with=checked_extract)] output_shape: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray<f64, IxDyn>>> {
    if !function.bind(py).is_callable() {
        return Err(PyTypeError::new_err("function must be callable"));
    }
    let mode = match designopt_core::choice!(mode, ["vectorized", "per-row"]) {
        Some("vectorized") => SampleEvaluationMode::Vectorized,
        Some("per-row") => SampleEvaluationMode::PerRow,
        _ => return Err(PyValueError::new_err("mode must be vectorized or per_row")),
    };
    let errors = RefCell::new(None);
    let mut callback = |samples: ndarray::ArrayViewD<'_, f64>| match function
        .call1(py, (samples.to_owned().into_pyarray(py),))
        .and_then(|value| callback_array(value.bind(py)))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = designopt_core::evaluate_samples(
        &mut callback,
        samples.as_array(),
        mode,
        output_shape.as_deref(),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Copy the classification ratios; a ratio with a zero denominator is NaN.
fn metrics_result<'py>(
    py: Python<'py>,
    record: ClassificationMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("accuracy", record.accuracy)?;
    result.set_item("precision", record.precision)?;
    result.set_item("recall", record.recall)?;
    result.set_item("specificity", record.specificity)?;
    result.set_item("f1_score", record.f1_score)?;
    result.set_item("balanced_accuracy", record.balanced_accuracy)?;
    result.set_item("false_positive_rate", record.false_positive_rate)?;
    result.set_item("false_negative_rate", record.false_negative_rate)?;
    result.set_item("matthews_correlation", record.matthews_correlation)?;
    Ok(result)
}

/// Compare two Boolean label arrays of equal shape over all entries and return the classification ratios.
///
/// The dict keys are `accuracy`, `precision`, `recall`, `specificity`, `f1_score`, `balanced_accuracy`,
/// `false_positive_rate`, `false_negative_rate`, and `matthews_correlation`. A ratio with a zero denominator,
/// for example of empty arrays, is NaN.
#[pyfunction]
fn classification_metrics<'py>(
    py: Python<'py>,
    expected: BooleanArrayDyn,
    predicted: BooleanArrayDyn,
) -> PyResult<Bound<'py, PyDict>> {
    metrics_result(
        py,
        designopt_core::classification_metrics(expected.0.view(), predicted.0.view())
            .map_err(native_error)?,
    )
}

/// Return the classification ratios of four counts.
///
/// The false-positive, false-negative, true-positive, and true-negative counts are finite and nonnegative.
/// A Boolean or complex count raises `TypeError`. A ratio with a zero denominator is NaN.
#[pyfunction]
fn classification_evaluation_metrics<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with=checked_extract)] false_positive: f64,
    #[pyo3(from_py_with=checked_extract)] false_negative: f64,
    #[pyo3(from_py_with=checked_extract)] true_positive: f64,
    #[pyo3(from_py_with=checked_extract)] true_negative: f64,
) -> PyResult<Bound<'py, PyDict>> {
    metrics_result(
        py,
        designopt_core::classification_evaluation_metrics(
            false_positive,
            false_negative,
            true_positive,
            true_negative,
        )
        .map_err(native_error)?,
    )
}

/// Return the confusion masks of two Boolean label arrays, with their counts and `sample_count`.
///
/// The keys are `true_positive`, `true_negative`, `false_positive`, and `false_negative` (mutually exclusive
/// masks) and the matching `*_count` entries.
#[pyfunction]
fn confusion_matrix<'py>(
    py: Python<'py>,
    expected: BooleanArrayDyn,
    predicted: BooleanArrayDyn,
) -> PyResult<Bound<'py, PyDict>> {
    let record = designopt_core::confusion_matrix(expected.0.view(), predicted.0.view())
        .map_err(native_error)?;
    let counts = record.counts();
    let result = PyDict::new(py);
    result.set_item("sample_count", record.sample_count())?;
    result.set_item("true_positive", record.true_positive.into_pyarray(py))?;
    result.set_item("true_positive_count", counts.true_positive())?;
    result.set_item("true_negative", record.true_negative.into_pyarray(py))?;
    result.set_item("true_negative_count", counts.true_negative())?;
    result.set_item("false_positive", record.false_positive.into_pyarray(py))?;
    result.set_item("false_positive_count", counts.false_positive())?;
    result.set_item("false_negative", record.false_negative.into_pyarray(py))?;
    result.set_item("false_negative_count", counts.false_negative())?;
    Ok(result)
}

/// Return the classification ratios of four Boolean membership arrays, counted along axis zero.
///
/// The four inputs have equal shapes with at least one axis. Each ratio is an array over the other axes.
/// The memberships need not be exclusive; each is counted on its own. The keys are those of
/// `classification_metrics`.
#[pyfunction]
fn classification_membership_metrics<'py>(
    py: Python<'py>,
    false_positive: BooleanArrayDyn,
    false_negative: BooleanArrayDyn,
    true_positive: BooleanArrayDyn,
    true_negative: BooleanArrayDyn,
) -> PyResult<Bound<'py, PyDict>> {
    let record = designopt_core::classification_membership_metrics(
        false_positive.0.view(),
        false_negative.0.view(),
        true_positive.0.view(),
        true_negative.0.view(),
    )
    .map_err(native_error)?;
    let result = PyDict::new(py);
    result.set_item("accuracy", record.accuracy.into_pyarray(py))?;
    result.set_item("precision", record.precision.into_pyarray(py))?;
    result.set_item("recall", record.recall.into_pyarray(py))?;
    result.set_item("specificity", record.specificity.into_pyarray(py))?;
    result.set_item("f1_score", record.f1_score.into_pyarray(py))?;
    result.set_item(
        "balanced_accuracy",
        record.balanced_accuracy.into_pyarray(py),
    )?;
    result.set_item(
        "false_positive_rate",
        record.false_positive_rate.into_pyarray(py),
    )?;
    result.set_item(
        "false_negative_rate",
        record.false_negative_rate.into_pyarray(py),
    )?;
    result.set_item(
        "matthews_correlation",
        record.matthews_correlation.into_pyarray(py),
    )?;
    Ok(result)
}

/// The response of a grid callback: one primary column, optional secondary values, and opaque metadata.
///
/// The arrays are copied. The metadata keeps its Python identity, and the native code never reads it.
#[pyclass(name = "GridResponse", frozen, module = "designoptrs")]
struct PyGridResponse {
    primary: ndarray::Array2<f64>,
    secondary: Option<ndarray::Array2<f64>>,
    metadata: Option<Py<PyAny>>,
}

#[pymethods]
impl PyGridResponse {
    /// Copy one finite primary column and optional row-aligned secondary values with zero or one column.
    #[new]
    #[pyo3(signature=(primary, secondary=None, metadata=None))]
    fn new(
        primary: RealArray2,
        secondary: Option<RealArray2>,
        metadata: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let primary = primary.0;
        let secondary = secondary.map(|value| value.0);
        GridResponse::<()>::new(primary.clone(), secondary.clone(), None).map_err(native_error)?;
        Ok(Self {
            primary,
            secondary,
            metadata,
        })
    }

    /// Support the type hint `GridResponse[Metadata]`; every parameter gives the same class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Return a copy of the primary column.
    #[getter]
    fn primary<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.primary.to_owned().into_pyarray(py)
    }

    /// Return a copy of the secondary values, or None.
    #[getter]
    fn secondary<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.secondary
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py))
    }

    /// Return the metadata object by identity, or None.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.metadata.as_ref().map(|value| value.clone_ref(py))
    }
}

/// Evaluate `function` on a structured grid of one to three free coordinates of the design space.
///
/// `number_points` is one count for every free coordinate or one count per free coordinate.
/// `fixed_variables` fixes the other coordinates of the full design. `function(designs)` receives the grid
/// designs, one per row, and returns a `GridResponse`. Two- and three-dimensional outputs use "xy" indexing,
/// as `numpy.meshgrid` does. The metadata keeps its identity.
#[pyfunction]
#[pyo3(signature=(function, bounds, number_points, *, fixed_variables=None))]
fn compute_design_space_grid_value<'py>(
    py: Python<'py>,
    function: Py<PyAny>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=node_counts)] number_points: Vec<usize>,
    fixed_variables: Option<RealArray1>,
) -> PyResult<Bound<'py, PyDict>> {
    if !function.bind(py).is_callable() {
        return Err(PyTypeError::new_err("function must be callable"));
    }
    let errors = RefCell::new(None);
    let mut callback = |samples: ndarray::ArrayView2<'_, f64>| {
        let result = (|| {
            let response = function.call1(py, (samples.to_owned().into_pyarray(py),))?;
            let response = response.extract::<PyRef<'_, PyGridResponse>>(py)?;
            GridResponse::new(
                response.primary.clone(),
                response.secondary.clone(),
                response.metadata.as_ref().map(|value| value.clone_ref(py)),
            )
            .map_err(native_error)
        })();
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let record = designopt_core::compute_design_space_grid_value(
        &mut callback,
        &bounds.inner,
        &number_points,
        fixed_variables.as_ref().map(|value| value.as_array()),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let record = record.map_err(native_error)?;
    let result = PyDict::new(py);
    result.set_item("points_evaluated", record.points_evaluated.into_pyarray(py))?;
    result.set_item("function_values", record.function_values.into_pyarray(py))?;
    result.set_item("primary_grid", record.primary_grid.into_pyarray(py))?;
    result.set_item(
        "secondary_function_values",
        record
            .secondary_function_values
            .map(|value| value.into_pyarray(py)),
    )?;
    result.set_item(
        "secondary_grid",
        record.secondary_grid.map(|value| value.into_pyarray(py)),
    )?;
    result.set_item("function_metadata", record.function_metadata)?;
    result.set_item("free_variables", record.free_variables)?;
    result.set_item("grid_shape", record.grid_shape)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Register the sample evaluation, classification metric, and design grid bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGridResponse>()?;
    module.add_function(wrap_pyfunction!(evaluate_samples, module)?)?;
    module.add_function(wrap_pyfunction!(classification_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(classification_evaluation_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(confusion_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(classification_membership_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(compute_design_space_grid_value, module)?)?;
    Ok(())
}
