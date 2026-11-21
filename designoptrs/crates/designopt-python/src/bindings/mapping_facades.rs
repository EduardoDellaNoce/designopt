//! Typed callable and surrogate mappings preserve unavailable groups and opaque metadata through native source precedence.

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

/// Own checked optional response groups and opaque metadata without collapsing unavailable and available empty groups.
#[pyclass(name = "MappingResult", frozen, module = "designoptrs")]
struct PyMappingResult {
    inner: MappingResult<Py<PyAny>>,
}

impl PyMappingResult {
    /// Copy numerical groups and clone only the opaque Python metadata handle for one native callback result.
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
    /// Copy optional sample-major groups without NaN and retain metadata identity; signed infinity and zero columns are valid.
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
    /// Support generic opaque metadata typing with one runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return the declared row count, including when both groups are unavailable.
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }
    /// Return a copied performance matrix, or None when unavailable.
    #[getter]
    fn performance<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .performance()
            .map(|value| value.to_owned().into_pyarray(py))
    }
    /// Return copied physical measures, including available zero-column groups, or None when unavailable.
    #[getter]
    fn physical_feasibility<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .physical_feasibility()
            .map(|value| value.to_owned().into_pyarray(py))
    }
    /// Return opaque metadata by identity, or None when absent.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner.metadata().map(|value| value.clone_ref(py))
    }
    /// Explicitly bridge unavailable groups to zero-column MappingResponse groups while preserving this original record and metadata.
    fn to_response(&self, py: Python<'_>) -> PyResult<PyMappingResponse> {
        let (inner, _) = self
            .copied(py)
            .map_err(native_error)?
            .into_response()
            .map_err(native_error)?;
        Ok(PyMappingResponse { inner })
    }
}

/// Own real feasibility measures and opaque auxiliary output for a separate native callable-mapping source.
#[pyclass(name = "MeasureOutput", frozen, module = "designoptrs")]
struct PyMeasureOutput {
    values: Array2<f64>,
    metadata: Option<Py<PyAny>>,
}

#[pymethods]
impl PyMeasureOutput {
    /// Copy real measure rows and retain metadata identity; the native consuming adapter checks row alignment and excludes NaN.
    #[new]
    #[pyo3(signature=(values, metadata=None))]
    fn new(values: RealArray2, metadata: Option<Py<PyAny>>) -> Self {
        Self {
            values: values.0,
            metadata,
        }
    }
    /// Support generic opaque metadata typing with one runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return copied real measure rows; signed infinity retains callable rejection signals.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.values.to_owned().into_pyarray(py)
    }
    /// Return opaque callback metadata by identity, or None when absent.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.metadata.as_ref().map(|value| value.clone_ref(py))
    }
}

/// Own explicit predicted means and their typed opaque model output without dynamic attribute reflection.
#[pyclass(name = "MappingPrediction", frozen, module = "designoptrs")]
struct PyMappingPrediction {
    values: Array2<f64>,
    output: Py<PyAny>,
}

#[pymethods]
impl PyMappingPrediction {
    /// Copy sample-major predicted means and retain explicit model output identity; native consumption checks finite aligned rows.
    #[new]
    fn new(values: RealArray2, output: Py<PyAny>) -> Self {
        Self {
            values: values.0,
            output,
        }
    }
    /// Support generic opaque model-output typing with one runtime class.
    #[classmethod]
    fn __class_getitem__(class: &Bound<'_, PyType>, _output_type: &Bound<'_, PyAny>) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Return an independent predicted-mean matrix.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.values.to_owned().into_pyarray(py)
    }
    /// Return the explicit opaque model output by identity.
    #[getter]
    fn output(&self, py: Python<'_>) -> Py<PyAny> {
        self.output.clone_ref(py)
    }
}

type SystemFunction =
    Box<dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<Py<PyAny>>>>;
type Predictor =
    Box<dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<Py<PyAny>>>>;

/// Copy native optional groups into a Python record and preserve the supplied opaque metadata representation.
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

/// Restore the original callback failure before converting native validation and numerical errors.
fn finish<T>(errors: &RefCell<Option<PyErr>>, result: Result<T>) -> PyResult<T> {
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Preserve original system metadata directly or create the native separate-source combined output record.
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

/// Compose native callable source precedence, defaults, and metadata while keeping Python callbacks thread-affine.
#[pyclass(name = "CallableMapping", unsendable, module = "designoptrs")]
struct PyCallableMapping {
    inner: CallableInner,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PyCallableMapping {
    /// Store a strict MappingResult-returning system callback and optional MeasureOutput-returning feasibility callback.
    /// System feasibility overrides separate logic even with zero columns. A used default row excludes NaN and permits signed infinity.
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
    /// Support generic system/feasibility metadata typing with one runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_types: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Evaluate finite sample-major designs natively and retain unavailable-versus-empty groups in a typed response record.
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
    /// Explicitly bridge native responses to MappingResponse, converting unavailable groups to zero columns and retaining bridge metadata.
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
    /// Return opaque metadata from the last successful bridge call; explicit response calls leave this evidence unchanged.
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
    /// Move out the latest bridge metadata, preserving opaque marker identity, and clear that retained evidence.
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

/// Adapt a native-or-callback surrogate or a strict explicit MappingPrediction-returning predictor, preserving original callback errors.
/// With `mean_only`, a model predictor returns only its means, and the retained Prediction has no deviations.
/// A model that supports mean-only prediction then skips its deviation work, for example the Gaussian-process
/// variance solve. A callable predictor returns its own MappingPrediction, so `mean_only` rejects it.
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

/// Preserve missing model evidence and opaque output identity in a complete native surrogate metadata record.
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

/// Compose trusted native prediction/default channels and retain per-model outputs and skipped-design masks.
#[pyclass(name = "SurrogateMapping", unsendable, module = "designoptrs")]
struct PySurrogateMapping {
    inner: SurrogateInner,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PySurrogateMapping {
    /// Store optional native/callback models or strict predictor callbacks, with independent optional repeated finite default rows.
    /// A present predictor overrides its default. Empty defaults leave groups unavailable. Admitted predicted means must be finite.
    /// Each optional two-row trusted range screens designs before prediction. Skipped measure rows receive positive infinity.
    /// `mean_only=True` makes model predictors return means only; the retained Predictions then have no deviations.
    /// `performance_measure_index` and `feasibility_measure_index` select zero-based prediction columns, in order
    /// (None keeps every column). A trusted range or an index without the model of its group raises ValueError
    /// at construction, as in DesignOptPy.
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
    /// Support generic per-model output typing with one runtime class.
    #[classmethod]
    fn __class_getitem__(class: &Bound<'_, PyType>, _output_types: &Bound<'_, PyAny>) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }
    /// Evaluate native prediction/default channels for finite designs and preserve optional groups and complete per-model metadata.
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
    /// Explicitly bridge native mean groups to MappingResponse and retain per-model output metadata from this successful call.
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
    /// Return the latest successful bridge model-output record, or None before any bridge call.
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
    /// Move out the latest bridge metadata and clear retained model-output evidence.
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

/// Register complete typed mapping records and native callable/prediction facade classes.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMappingResult>()?;
    module.add_class::<PyMeasureOutput>()?;
    module.add_class::<PyMappingPrediction>()?;
    module.add_class::<PyCallableMapping>()?;
    module.add_class::<PySurrogateMapping>()?;
    Ok(())
}
