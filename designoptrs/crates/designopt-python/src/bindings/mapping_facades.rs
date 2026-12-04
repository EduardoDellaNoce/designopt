//! Callable and surrogate mappings that keep absent measure groups and Python metadata.

use super::callback_surrogate::ModelTemplate;
use super::mapping::PyMappingResponse;
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{
    BottomUpMapping, CallableMapping, CallableMappingResponseMetadata, MappingPrediction,
    MappingResult, MeasureOutput, Result, SurrogateMapping, SurrogateMappingMetadata,
};
use designopt_surrogate::{Prediction, PredictionModel};
use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use std::{cell::RefCell, rc::Rc};

/// The response of a mapping: optional performance and physical feasibility groups and optional metadata.
///
/// An absent group (None) differs from a present group with zero columns.
#[pyclass(name = "MappingResult", frozen, module = "designoptrs")]
struct PyMappingResult {
    inner: MappingResult<Py<PyAny>>,
}

impl PyMappingResult {
    /// Copy the numerical groups and share the Python metadata object.
    fn copied(&self, py: Python<'_>) -> Result<MappingResult<Py<PyAny>>> {
        MappingResult::new(
            self.inner.n_samples(),
            self.inner.performance().cloned(),
            self.inner.physical_feasibility().cloned(),
            self.inner.metadata().map(|value| value.clone_ref(py)),
        )
    }
}

#[pymethods]
impl PyMappingResult {
    /// Create a result for `n_samples` designs.
    ///
    /// Each group has one row per design and no NaN. It can hold signed infinity or have zero columns.
    /// `metadata` is kept as the same object.
    #[new]
    #[pyo3(signature=(n_samples, performance=None, physical_feasibility=None, metadata=None))]
    fn new(
        #[pyo3(from_py_with=checked_extract)] n_samples: usize,
        performance: Option<RealArray2>,
        physical_feasibility: Option<RealArray2>,
        metadata: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: MappingResult::new(
                n_samples,
                performance.map(|value| value.0),
                physical_feasibility.map(|value| value.0),
                metadata,
            )
            .map_err(native_error)?,
        })
    }
    /// Return the class itself, so that `MappingResult[T]` works as a type annotation.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return the number of designs, also when both groups are absent.
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }
    /// Return a copy of the performance measures, or None when the group is absent.
    #[getter]
    fn performance<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .performance()
            .map(|value| value.to_owned().into_pyarray(py))
    }
    /// Return a copy of the physical feasibility measures, or None when the group is absent.
    #[getter]
    fn physical_feasibility<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .physical_feasibility()
            .map(|value| value.to_owned().into_pyarray(py))
    }
    /// Return the metadata object itself, or None.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner.metadata().map(|value| value.clone_ref(py))
    }
    /// Return a `MappingResponse` in which an absent group has zero columns; this result does not change.
    fn to_response(&self, py: Python<'_>) -> PyResult<PyMappingResponse> {
        let (inner, _) = self
            .copied(py)
            .map_err(native_error)?
            .into_response()
            .map_err(native_error)?;
        Ok(PyMappingResponse { inner })
    }
}

/// The output of a separate physical feasibility function: real measure rows and optional metadata.
#[pyclass(name = "MeasureOutput", frozen, module = "designoptrs")]
struct PyMeasureOutput {
    values: Array2<f64>,
    metadata: Option<Py<PyAny>>,
}

#[pymethods]
impl PyMeasureOutput {
    /// Create an output from real measure rows and an optional metadata object.
    ///
    /// `CallableMapping` checks the row count and rejects NaN when it uses the output.
    #[new]
    #[pyo3(signature=(values, metadata=None))]
    fn new(values: RealArray2, metadata: Option<Py<PyAny>>) -> Self {
        Self {
            values: values.0,
            metadata,
        }
    }
    /// Return the class itself, so that `MeasureOutput[T]` works as a type annotation.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return a copy of the measure rows; +inf marks a design that the function rejects.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.values.to_owned().into_pyarray(py)
    }
    /// Return the metadata object itself, or None.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.metadata.as_ref().map(|value| value.clone_ref(py))
    }
}

/// The output of a custom predictor: the predicted means and the model output object.
#[pyclass(name = "MappingPrediction", frozen, module = "designoptrs")]
struct PyMappingPrediction {
    values: Array2<f64>,
    output: Py<PyAny>,
}

#[pymethods]
impl PyMappingPrediction {
    /// Create a prediction from the predicted means (one row per design) and a model output object.
    ///
    /// `SurrogateMapping` checks that the means are finite and have one row per design.
    #[new]
    fn new(values: RealArray2, output: Py<PyAny>) -> Self {
        Self {
            values: values.0,
            output,
        }
    }
    /// Return the class itself, so that `MappingPrediction[T]` works as a type annotation.
    #[classmethod]
    fn __class_getitem__(class: &Bound<'_, PyType>, _output_type: &Bound<'_, PyAny>) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return a copy of the predicted means.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.values.to_owned().into_pyarray(py)
    }
    /// Return the model output object itself.
    #[getter]
    fn output(&self, py: Python<'_>) -> Py<PyAny> {
        self.output.clone_ref(py)
    }
}

type SystemFunction =
    Box<dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<Py<PyAny>>>>;
type Predictor =
    Box<dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<Py<PyAny>>>>;

/// Copy a native mapping result into a `MappingResult` with the given metadata object.
fn result_record<M>(
    record: &MappingResult<M>,
    metadata: Option<Py<PyAny>>,
) -> PyResult<PyMappingResult> {
    Ok(PyMappingResult {
        inner: MappingResult::new(
            record.n_samples(),
            record.performance().cloned(),
            record.physical_feasibility().cloned(),
            metadata,
        )
        .map_err(native_error)?,
    })
}

/// Raise the first Python callback exception unchanged; otherwise convert the native error.
fn finish<T>(errors: &RefCell<Option<PyErr>>, result: Result<T>) -> PyResult<T> {
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Return the system metadata, or a dict that also holds the metadata of the physical feasibility function.
///
/// The dict has the keys `system_function_metadata` and `physical_feasibility_function_metadata`. It is used
/// when a separate function supplied the physical feasibility group.
fn callable_metadata<F>(
    py: Python<'_>,
    record: &CallableMappingResponseMetadata<Py<PyAny>, F>,
    convert: impl Fn(&F) -> Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    match record {
        CallableMappingResponseMetadata::System(value) => Ok(value.clone_ref(py)),
        CallableMappingResponseMetadata::Combined(record) => {
            let result = PyDict::new(py);
            result.set_item(
                "system_function_metadata",
                record
                    .system_function_metadata
                    .as_ref()
                    .map(|value| value.clone_ref(py)),
            )?;
            result.set_item(
                "physical_feasibility_function_metadata",
                record
                    .physical_feasibility_function_metadata
                    .as_ref()
                    .map(convert),
            )?;
            Ok(result.into_any().unbind())
        }
    }
}

enum CallableInner {
    System(CallableMapping<'static, SystemFunction, Py<PyAny>>),
    Separate(CallableMapping<'static, SystemFunction, Py<PyAny>, Py<PyAny>>),
}

/// A mapping from a Python system function, with an optional separate physical feasibility source.
///
/// The physical feasibility group comes from the first available source: the group of the system result (also
/// with zero columns), then `feasibility_function`, then the `default_feasibility` row repeated for each
/// design. A source with lower precedence is not used. Use the object only on the Python thread that created
/// it.
#[pyclass(name = "CallableMapping", unsendable, module = "designoptrs")]
struct PyCallableMapping {
    inner: CallableInner,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PyCallableMapping {
    /// Create the mapping from a system function and optional physical feasibility sources.
    ///
    /// `system_function(designs)` returns a `MappingResult`, and `feasibility_function(designs)` returns a
    /// `MeasureOutput`. The `default_feasibility` row can hold signed infinity but no NaN. Raises `TypeError`
    /// when a supplied function is not callable.
    #[new]
    #[pyo3(signature=(system_function, *, feasibility_function=None, default_feasibility=None))]
    fn new(
        py: Python<'_>,
        system_function: Py<PyAny>,
        feasibility_function: Option<Py<PyAny>>,
        default_feasibility: Option<RealArray1>,
    ) -> PyResult<Self> {
        if !system_function.bind(py).is_callable()
            || feasibility_function
                .as_ref()
                .is_some_and(|callback| !callback.bind(py).is_callable())
        {
            return Err(PyTypeError::new_err(
                "system_function and supplied feasibility_function must be callable",
            ));
        }
        let errors = Rc::new(RefCell::new(None));
        let failures = errors.clone();
        let system: SystemFunction = Box::new(move |samples| {
            let result = Python::attach(|py| {
                let value = system_function.call1(py, (samples.to_owned().into_pyarray(py),))?;
                let value = value.extract::<PyRef<'_, PyMappingResult>>(py)?;
                value.copied(py).map_err(native_error)
            });
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&failures, error),
            }
        });
        let native = CallableMapping::new(system)
            .with_default_feasibility(default_feasibility.map(|value| value.0));
        let inner = match feasibility_function {
            None => CallableInner::System(native),
            Some(callback) => {
                let failures = errors.clone();
                CallableInner::Separate(native.with_feasibility_function(
                    move |samples: ArrayView2<'_, f64>| {
                        let result = Python::attach(|py| {
                            let value =
                                callback.call1(py, (samples.to_owned().into_pyarray(py),))?;
                            let value = value.extract::<PyRef<'_, PyMeasureOutput>>(py)?;
                            Ok(MeasureOutput {
                                values: value.values.to_owned(),
                                metadata: value.metadata.as_ref().map(|value| value.clone_ref(py)),
                            })
                        });
                        match result {
                            Ok(value) => Ok(value),
                            Err(error) => callback_failure(&failures, error),
                        }
                    },
                ))
            }
        };
        Ok(Self { inner, errors })
    }
    /// Return the class itself, so that `CallableMapping[S, F]` works as a type annotation.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_types: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return the `MappingResult` of finite design rows; an absent group stays None.
    fn response(&mut self, py: Python<'_>, samples: RealArray2) -> PyResult<PyMappingResult> {
        self.errors.borrow_mut().take();
        match &mut self.inner {
            CallableInner::System(inner) => {
                let record = finish(&self.errors, inner.response(samples.as_array()))?;
                let metadata = record
                    .metadata()
                    .map(|value| callable_metadata(py, value, |_| py.None()))
                    .transpose()?;
                result_record(&record, metadata)
            }
            CallableInner::Separate(inner) => {
                let record = finish(&self.errors, inner.response(samples.as_array()))?;
                let metadata = record
                    .metadata()
                    .map(|value| callable_metadata(py, value, |value| value.clone_ref(py)))
                    .transpose()?;
                result_record(&record, metadata)
            }
        }
    }
    /// Return the `MappingResponse` of finite design rows and keep its metadata in `last_output`.
    ///
    /// An absent group has zero columns.
    fn __call__(&mut self, samples: RealArray2) -> PyResult<PyMappingResponse> {
        self.errors.borrow_mut().take();
        let result = match &mut self.inner {
            CallableInner::System(inner) => inner.map(samples.as_array()),
            CallableInner::Separate(inner) => inner.map(samples.as_array()),
        };
        Ok(PyMappingResponse {
            inner: finish(&self.errors, result)?,
        })
    }
    /// Return the metadata of the last successful call of the object, or None; `response` does not change it.
    #[getter]
    fn last_output(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.inner {
            CallableInner::System(inner) => inner
                .last_output()
                .map(|value| callable_metadata(py, value, |_| py.None()))
                .transpose(),
            CallableInner::Separate(inner) => inner
                .last_output()
                .map(|value| callable_metadata(py, value, |value| value.clone_ref(py)))
                .transpose(),
        }
    }
    /// Return the metadata of the last call of the object and clear it.
    fn take_output(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &mut self.inner {
            CallableInner::System(inner) => inner
                .take_output()
                .as_ref()
                .map(|value| callable_metadata(py, value, |_| py.None()))
                .transpose(),
            CallableInner::Separate(inner) => inner
                .take_output()
                .as_ref()
                .map(|value| callable_metadata(py, value, |value| value.clone_ref(py)))
                .transpose(),
        }
    }
}

/// Adapt a `Surrogate`, a `CallbackSurrogate`, or a callable that returns a `MappingPrediction` as a predictor.
///
/// With `mean_only`, a model predictor returns only its means, and the kept `Prediction` has no deviations.
/// A model that supports mean-only prediction then skips its deviation work, for example the Gaussian-process
/// variance solve. A callable returns its own `MappingPrediction`, so `mean_only` with a callable raises
/// `ValueError`. Another object raises `TypeError`.
fn predictor(
    py: Python<'_>,
    value: Py<PyAny>,
    errors: Rc<RefCell<Option<PyErr>>>,
    mean_only: bool,
) -> PyResult<Predictor> {
    if let Ok(model) = value.extract::<ModelTemplate>(py) {
        return Ok(Box::new(move |samples| {
            model.errors.borrow_mut().take();
            let prediction = if mean_only {
                model
                    .inner
                    .predict_mean(samples)
                    .and_then(|mean| Prediction::new(mean, None, None))
            } else {
                model.inner.predict(samples)
            };
            if let Some(error) = model.errors.borrow_mut().take() {
                return callback_failure(&errors, error);
            }
            let prediction = prediction?;
            let result = Python::attach(|py| {
                let values = prediction.mean.to_owned();
                let output = Py::new(py, PyPrediction { inner: prediction })?.into_any();
                Ok(MappingPrediction { values, output })
            });
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&errors, error),
            }
        }));
    }
    if !value.bind(py).is_callable() {
        return Err(PyTypeError::new_err(
            "mapping predictor must be Surrogate, CallbackSurrogate, or a callable returning MappingPrediction",
        ));
    }
    if mean_only {
        return Err(PyValueError::new_err(
            "mean_only requires Surrogate or CallbackSurrogate predictors; a callable returns its own MappingPrediction",
        ));
    }
    Ok(Box::new(move |samples| {
        let result = Python::attach(|py| {
            let result = value.call1(py, (samples.to_owned().into_pyarray(py),))?;
            let result = result.extract::<PyRef<'_, PyMappingPrediction>>(py)?;
            Ok(MappingPrediction {
                values: result.values.to_owned(),
                output: result.output.clone_ref(py),
            })
        });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    }))
}

/// Return the surrogate metadata dict: the prediction metadata and the skipped-design masks of each group.
///
/// The entries of an absent group are None.
fn surrogate_metadata<P, F>(
    py: Python<'_>,
    record: &SurrogateMappingMetadata<P, F>,
    performance: impl Fn(&P) -> Py<PyAny>,
    feasibility: impl Fn(&F) -> Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    result.set_item(
        "performance_prediction_metadata",
        record
            .performance_prediction_metadata
            .as_ref()
            .map(performance),
    )?;
    result.set_item(
        "physical_feasibility_prediction_metadata",
        record
            .physical_feasibility_prediction_metadata
            .as_ref()
            .map(feasibility),
    )?;
    result.set_item(
        "performance_prediction_skipped",
        record
            .performance_prediction_skipped
            .as_ref()
            .map(|values| values.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "physical_feasibility_prediction_skipped",
        record
            .physical_feasibility_prediction_skipped
            .as_ref()
            .map(|values| values.to_owned().into_pyarray(py)),
    )?;
    Ok(result.into_any().unbind())
}

enum SurrogateInner {
    Neither(SurrogateMapping<'static>),
    Performance(SurrogateMapping<'static, Py<PyAny>>),
    Feasibility(SurrogateMapping<'static, (), Py<PyAny>>),
    Both(SurrogateMapping<'static, Py<PyAny>, Py<PyAny>>),
}

/// A mapping whose measure groups come from surrogate predictions or default rows.
///
/// A model of a group takes precedence over its default row. An optional trusted range skips the designs
/// outside it before prediction; their measure rows are +inf. Use the object only on the Python thread that
/// created it.
#[pyclass(name = "SurrogateMapping", unsendable, module = "designoptrs")]
struct PySurrogateMapping {
    inner: SurrogateInner,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PySurrogateMapping {
    /// Create the mapping from optional models and optional finite default rows.
    ///
    /// Each model is a `Surrogate`, a `CallbackSurrogate`, or a callable that returns a `MappingPrediction`.
    /// An omitted or empty default leaves its group absent. The predicted means must be finite. A trusted range
    /// is a two-row matrix of lower and upper bounds. `mean_only=True` (default False) makes the model
    /// predictors return means only. `performance_measure_index` and `feasibility_measure_index` select
    /// zero-based prediction columns, in order (None keeps every column). A trusted range or an index without
    /// the model of its group raises `ValueError`.
    #[new]
    #[pyo3(signature=(*, performance_model=None, feasibility_model=None, default_performance=None, default_feasibility=None, performance_trusted_range=None, feasibility_trusted_range=None, mean_only=false, performance_measure_index=None, feasibility_measure_index=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        performance_model: Option<Py<PyAny>>,
        feasibility_model: Option<Py<PyAny>>,
        default_performance: Option<RealArray1>,
        default_feasibility: Option<RealArray1>,
        performance_trusted_range: Option<RealArray2>,
        feasibility_trusted_range: Option<RealArray2>,
        #[pyo3(from_py_with = checked_extract)] mean_only: bool,
        #[pyo3(from_py_with = checked_extract)] performance_measure_index: Option<Vec<usize>>,
        #[pyo3(from_py_with = checked_extract)] feasibility_measure_index: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let errors = Rc::new(RefCell::new(None));
        let performance = performance_model
            .map(|value| predictor(py, value, errors.clone(), mean_only))
            .transpose()?;
        let feasibility = feasibility_model
            .map(|value| predictor(py, value, errors.clone(), mean_only))
            .transpose()?;
        let native = SurrogateMapping::new()
            .with_default_performance(default_performance.map(|value| value.0))
            .with_default_feasibility(default_feasibility.map(|value| value.0))
            .with_performance_trusted_range(performance_trusted_range.map(|value| value.0))
            .map_err(native_error)?
            .with_feasibility_trusted_range(feasibility_trusted_range.map(|value| value.0))
            .map_err(native_error)?
            .with_performance_measure_index(performance_measure_index)
            .map_err(native_error)?
            .with_feasibility_measure_index(feasibility_measure_index)
            .map_err(native_error)?;
        let inner = match (performance, feasibility) {
            (None, None) => SurrogateInner::Neither(native),
            (Some(performance), None) => {
                SurrogateInner::Performance(native.with_performance_model(performance))
            }
            (None, Some(feasibility)) => {
                SurrogateInner::Feasibility(native.with_feasibility_model(feasibility))
            }
            (Some(performance), Some(feasibility)) => SurrogateInner::Both(
                native
                    .with_performance_model(performance)
                    .with_feasibility_model(feasibility),
            ),
        };
        // The ranges and indices are set before the models attach, so check their model requirements now.
        match &inner {
            SurrogateInner::Neither(mapping) => mapping.validate(),
            SurrogateInner::Performance(mapping) => mapping.validate(),
            SurrogateInner::Feasibility(mapping) => mapping.validate(),
            SurrogateInner::Both(mapping) => mapping.validate(),
        }
        .map_err(native_error)?;
        Ok(Self { inner, errors })
    }
    /// Return the class itself, so that `SurrogateMapping[P, F]` works as a type annotation.
    #[classmethod]
    fn __class_getitem__(class: &Bound<'_, PyType>, _output_types: &Bound<'_, PyAny>) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return the `MappingResult` of finite design rows; its metadata is the surrogate metadata dict.
    fn response(&mut self, py: Python<'_>, samples: RealArray2) -> PyResult<PyMappingResult> {
        self.errors.borrow_mut().take();
        match &mut self.inner {
            SurrogateInner::Neither(inner) => {
                let record = finish(&self.errors, inner.response(samples.as_array()))?;
                result_record(
                    &record,
                    record
                        .metadata()
                        .map(|value| surrogate_metadata(py, value, |_| py.None(), |_| py.None()))
                        .transpose()?,
                )
            }
            SurrogateInner::Performance(inner) => {
                let record = finish(&self.errors, inner.response(samples.as_array()))?;
                result_record(
                    &record,
                    record
                        .metadata()
                        .map(|value| {
                            surrogate_metadata(
                                py,
                                value,
                                |value| value.clone_ref(py),
                                |_| py.None(),
                            )
                        })
                        .transpose()?,
                )
            }
            SurrogateInner::Feasibility(inner) => {
                let record = finish(&self.errors, inner.response(samples.as_array()))?;
                result_record(
                    &record,
                    record
                        .metadata()
                        .map(|value| {
                            surrogate_metadata(
                                py,
                                value,
                                |_| py.None(),
                                |value| value.clone_ref(py),
                            )
                        })
                        .transpose()?,
                )
            }
            SurrogateInner::Both(inner) => {
                let record = finish(&self.errors, inner.response(samples.as_array()))?;
                result_record(
                    &record,
                    record
                        .metadata()
                        .map(|value| {
                            surrogate_metadata(
                                py,
                                value,
                                |value| value.clone_ref(py),
                                |value| value.clone_ref(py),
                            )
                        })
                        .transpose()?,
                )
            }
        }
    }
    /// Return the `MappingResponse` of finite design rows and keep its metadata in `last_output`.
    fn __call__(&mut self, samples: RealArray2) -> PyResult<PyMappingResponse> {
        self.errors.borrow_mut().take();
        let result = match &mut self.inner {
            SurrogateInner::Neither(inner) => inner.map(samples.as_array()),
            SurrogateInner::Performance(inner) => inner.map(samples.as_array()),
            SurrogateInner::Feasibility(inner) => inner.map(samples.as_array()),
            SurrogateInner::Both(inner) => inner.map(samples.as_array()),
        };
        Ok(PyMappingResponse {
            inner: finish(&self.errors, result)?,
        })
    }
    /// Return the metadata of the last successful call of the object, or None before the first call.
    #[getter]
    fn last_output(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.inner {
            SurrogateInner::Neither(inner) => inner
                .last_output()
                .map(|value| surrogate_metadata(py, value, |_| py.None(), |_| py.None()))
                .transpose(),
            SurrogateInner::Performance(inner) => inner
                .last_output()
                .map(|value| {
                    surrogate_metadata(py, value, |value| value.clone_ref(py), |_| py.None())
                })
                .transpose(),
            SurrogateInner::Feasibility(inner) => inner
                .last_output()
                .map(|value| {
                    surrogate_metadata(py, value, |_| py.None(), |value| value.clone_ref(py))
                })
                .transpose(),
            SurrogateInner::Both(inner) => inner
                .last_output()
                .map(|value| {
                    surrogate_metadata(
                        py,
                        value,
                        |value| value.clone_ref(py),
                        |value| value.clone_ref(py),
                    )
                })
                .transpose(),
        }
    }
    /// Return the metadata of the last call of the object and clear it.
    fn take_output(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &mut self.inner {
            SurrogateInner::Neither(inner) => inner
                .take_output()
                .as_ref()
                .map(|value| surrogate_metadata(py, value, |_| py.None(), |_| py.None()))
                .transpose(),
            SurrogateInner::Performance(inner) => inner
                .take_output()
                .as_ref()
                .map(|value| {
                    surrogate_metadata(py, value, |value| value.clone_ref(py), |_| py.None())
                })
                .transpose(),
            SurrogateInner::Feasibility(inner) => inner
                .take_output()
                .as_ref()
                .map(|value| {
                    surrogate_metadata(py, value, |_| py.None(), |value| value.clone_ref(py))
                })
                .transpose(),
            SurrogateInner::Both(inner) => inner
                .take_output()
                .as_ref()
                .map(|value| {
                    surrogate_metadata(
                        py,
                        value,
                        |value| value.clone_ref(py),
                        |value| value.clone_ref(py),
                    )
                })
                .transpose(),
        }
    }
}

/// Register the typed mapping bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMappingResult>()?;
    module.add_class::<PyMeasureOutput>()?;
    module.add_class::<PyMappingPrediction>()?;
    module.add_class::<PyCallableMapping>()?;
    module.add_class::<PySurrogateMapping>()?;
    Ok(())
}
