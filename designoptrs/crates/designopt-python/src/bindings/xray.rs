//! Bind the X-Ray domain, observations, evaluations, and synchronous projections.

use super::{PyDesignBox, PyDesignEvaluation, RealArray2, callback_failure, native_error};
use designopt_sso::RequirementSpace;
use designopt_xray::{
    DesignVariable, EvaluatorMetadata, JobControl, JobProgress, NumericChannel, Projection,
    ProjectionResult, QuantityOfInterest, SessionInputLimits, XRayConfig, XRayDomain, XRayError,
    XRayEvaluation, XRayResourceLimits, compute_projections,
};
use ndarray::ArrayView2;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyAttributeError, PyOSError, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

/// Keep the first original Python exception of one synchronous operation or native worker job.
pub(super) type XRayErrors = Arc<Mutex<Option<PyErr>>>;

/// Bind the same live declaration to the exception channel of another operation; the numerical
/// inputs do not change.
pub(super) type InputBinder =
    Arc<dyn Fn(&XRayErrors) -> designopt_xray::InputProvider + Send + Sync>;

/// Stored observations: finite design rows and their direct measures, for a stored X-Ray domain.
///
/// The measures can hold signed infinity but never NaN. Each getter returns an independent copy.
///
/// Parameters:
/// - `design_samples` (2D array of float): finite, one row per observation, at least one row.
/// - `performance_measures` (2D array of float): one row per observation.
/// - `physical_measures` (2D array of float or None): one row per observation. Default None, no
///   physical requirements.
/// - `variable_names`, `quantity_names` (list of str or None): unique column names. Default None,
///   no names.
///
/// Raises `ValueError` for invalid input.
#[pyclass(name = "XRaySampleData", frozen, module = "designoptrs")]
pub(super) struct PyXRaySampleData {
    inner: designopt_xray::XRaySampleData,
}

#[pymethods]
impl PyXRaySampleData {
    /// Copy and check the observations.
    #[new]
    #[pyo3(signature = (design_samples, performance_measures, *, physical_measures=None, variable_names=None, quantity_names=None))]
    fn new(
        design_samples: RealArray2,
        performance_measures: RealArray2,
        physical_measures: Option<RealArray2>,
        variable_names: Option<Vec<String>>,
        quantity_names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: designopt_xray::XRaySampleData::new(
                design_samples.0.view(),
                performance_measures.0.view(),
                physical_measures.as_ref().map(|array| array.0.view()),
                variable_names.unwrap_or_default(),
                quantity_names.unwrap_or_default(),
            )
            .map_err(xray_error)?,
        })
    }

    /// The number of stored observations, at least one.
    #[getter]
    fn number_rows(&self) -> usize {
        self.inner.number_rows()
    }

    /// The finite design rows.
    #[getter]
    fn design_samples<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.design_samples().to_owned().into_pyarray(py)
    }

    /// The direct performance measures, including infinite rejection markers.
    #[getter]
    fn performance_measures<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner
            .performance_measures()
            .to_owned()
            .into_pyarray(py)
    }

    /// The physical measures; zero columns mean no physical requirements.
    #[getter]
    fn physical_measures<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.physical_measures().to_owned().into_pyarray(py)
    }

    /// The design-column names; empty when none were given.
    #[getter]
    fn variable_names(&self) -> Vec<String> {
        self.inner.variable_names().to_vec()
    }

    /// The performance-column names; empty when none were given.
    #[getter]
    fn quantity_names(&self) -> Vec<String> {
        self.inner.quantity_names().to_vec()
    }

    /// Return a copy with the columns in the given name order.
    ///
    /// Parameters:
    /// - `variable_names`, `quantity_names` (list of str): every stored name once.
    ///
    /// Returns an `XRaySampleData`.
    ///
    /// Raises `ValueError` for an unknown, missing, or repeated name.
    fn aligned(&self, variable_names: Vec<String>, quantity_names: Vec<String>) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .aligned(&variable_names, &quantity_names)
                .map_err(xray_error)?,
        })
    }
}

/// Start an empty exception channel; synchronous model payloads need not be thread-safe.
pub(super) fn new_errors() -> XRayErrors {
    Arc::new(Mutex::new(None))
}

/// Keep an original Python failure and return a native callback failure; the traceback is not
/// converted to text.
pub(super) fn callback_error<T>(errors: &XRayErrors, error: PyErr) -> designopt_xray::Result<T> {
    let mut slot = errors
        .lock()
        .map_err(|_| XRayError::Worker("Python exception channel lock poisoned".into()))?;
    if slot.is_none() {
        *slot = Some(error);
    }
    Err(XRayError::Core(designopt_core::DesignOptError::Evaluation(
        "Python XRay callback failed".into(),
    )))
}

/// Raise the kept callback exception, if any, before a native failure is translated.
pub(super) fn take_error(errors: &XRayErrors) -> PyResult<()> {
    let mut slot = errors
        .lock()
        .map_err(|_| PyRuntimeError::new_err("Python exception channel lock poisoned"))?;
    if let Some(error) = slot.take() {
        return Err(error);
    }
    Ok(())
}

/// Copy a serializable native record into ordinary Python JSON containers.
pub(super) fn metadata_to_python<'py, T: serde::Serialize>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyAny>> {
    let json =
        serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))?;
    PyModule::import(py, "json")?.call_method1("loads", (json,))
}

/// Map an X-Ray error: core errors as `native_error`, invalid input to `ValueError`, file errors to
/// `OSError`, a passed deadline to `TimeoutError`, and other errors to `RuntimeError`.
pub(super) fn xray_error(error: XRayError) -> PyErr {
    match error {
        XRayError::Core(error) => native_error(error),
        XRayError::InvalidInput(message) => PyValueError::new_err(message),
        XRayError::Io(message) => PyOSError::new_err(message),
        XRayError::DeadlineExceeded => PyTimeoutError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

/// A checked, immutable X-Ray domain: the boxes, the quantities, the projection pairs, and the work
/// settings.
///
/// The variables are named `x1`, `x2`, and so on, as in `from_stored_data`. Each quantity is
/// active with the limits `(-inf, 0]`, so the evaluator returns deficits that already include any
/// conversion. Use `configuration_json` and `from_json` for other metadata, activation, pair order,
/// solver controls, and resource limits.
///
/// Parameters:
/// - `design_space` (`DesignBox`): finite outer intervals with positive widths.
/// - `solution_box` (`DesignBox`): the box intervals, inside the design space.
/// - `performance_quantities` (list of str): the performance deficit columns of the evaluator, in
///   order.
/// - `physical_quantities` (list of str or None): the physical-feasibility deficit columns. Default
///   None, none.
/// - `desired_pairs` (list of int pairs or None): zero-based variable pairs. Default None, every
///   unordered pair.
/// - `samples_per_pair` (int): model rows per projection. Default 3000.
/// - `batch_size` (int): maximum rows per evaluator call. Default 10000.
/// - `batch_across_pairs` (bool): draw every pair first and call the evaluator with batches of
///   `batch_size` rows that span pairs, so the calls drop to ceil(drawn pairs * samples_per_pair /
///   batch_size). The evaluator must give each row a result that depends only on that row. The
///   samples and labels do not change; the run is serial. Default False.
/// - `requirement_space` (str): "Omega0", "Omega1", "Omega2" (default), or "Omega3"; it decides the
///   acceptable and useful labels.
/// - `evaluator_id`, `evaluator_version` (str): the model identity in the producing configuration.
///   Default "python-callback" and "1".
///
/// Raises `ValueError` for boxes of different dimensions or another invalid input.
#[pyclass(name = "XRayDomain", frozen, module = "designoptrs")]
pub(super) struct PyXRayDomain {
    pub(super) inner: XRayDomain,
    pub(super) errors: Option<XRayErrors>,
    pub(super) evaluator_binder: Option<InputBinder>,
    pub(super) sampler_binder: Option<InputBinder>,
}

#[pymethods]
impl PyXRayDomain {
    /// Build the domain.
    #[new]
    #[pyo3(signature = (design_space, solution_box, performance_quantities, *, physical_quantities=None, desired_pairs=None, samples_per_pair=3000, batch_size=10000, batch_across_pairs=false, requirement_space="Omega2", evaluator_id="python-callback", evaluator_version="1"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "A checked study snapshot separates geometry, schema, work, and model identity."
    )]
    fn new(
        design_space: &PyDesignBox,
        solution_box: &PyDesignBox,
        performance_quantities: Vec<String>,
        physical_quantities: Option<Vec<String>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] desired_pairs: Option<
            Vec<[usize; 2]>,
        >,
        #[pyo3(from_py_with = super::scalars::checked_extract)] samples_per_pair: usize,
        #[pyo3(from_py_with = super::scalars::checked_extract)] batch_size: usize,
        #[pyo3(from_py_with = super::scalars::checked_extract)] batch_across_pairs: bool,
        requirement_space: &str,
        evaluator_id: &str,
        evaluator_version: &str,
    ) -> PyResult<Self> {
        let dimension = design_space.inner.dimension();
        if dimension != solution_box.inner.dimension() {
            return Err(PyValueError::new_err(
                "X-Ray boxes need matching dimensions",
            ));
        }
        let variables = (0..dimension)
            .map(|i| {
                DesignVariable::new(
                    format!("x{}", i + 1),
                    design_space.inner.lower()[i],
                    design_space.inner.upper()[i],
                    solution_box.inner.lower()[i],
                    solution_box.inner.upper()[i],
                )
            })
            .collect::<designopt_xray::Result<Vec<_>>>()
            .map_err(xray_error)?;
        let quantities = performance_quantities
            .into_iter()
            .map(|name| QuantityOfInterest::new(name, f64::NEG_INFINITY, 0.0))
            .collect::<designopt_xray::Result<Vec<_>>>()
            .map_err(xray_error)?;
        let pairs = desired_pairs.unwrap_or_else(|| {
            (0..dimension)
                .flat_map(|i| ((i + 1)..dimension).map(move |j| [i, j]))
                .collect()
        });
        let mut config = XRayConfig::with_pairs(variables, quantities, evaluator_id, pairs)
            .map_err(xray_error)?;
        config.physical_quantities = physical_quantities
            .unwrap_or_default()
            .into_iter()
            .map(|name| QuantityOfInterest::new(name, f64::NEG_INFINITY, 0.0))
            .collect::<designopt_xray::Result<Vec<_>>>()
            .map_err(xray_error)?;
        config.samples_per_pair = samples_per_pair;
        config.evaluator_version = evaluator_version.into();
        config.batch_size = batch_size;
        config.batch_across_pairs = batch_across_pairs;
        config.requirement_space = {
            let choice = requirement_space;
            RequirementSpace::from_name(choice).ok_or_else(|| {
                PyValueError::new_err("requirement_space must be Omega0, Omega1, Omega2, or Omega3")
            })?
        };
        Ok(Self {
            inner: XRayDomain::new(config).map_err(xray_error)?,
            errors: None,
            evaluator_binder: None,
            sampler_binder: None,
        })
    }

    /// Return a domain from a complete JSON configuration, with a new identity.
    ///
    /// Parameters:
    /// - `configuration` (str): JSON text. Signed infinite limits use the strings "+Infinity" and
    ///   "-Infinity".
    ///
    /// Returns an `XRayDomain`.
    ///
    /// Raises `ValueError` for invalid JSON or an invalid configuration.
    #[staticmethod]
    fn from_json(configuration: &str) -> PyResult<Self> {
        let config: XRayConfig = serde_json::from_str(configuration)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner: XRayDomain::new(config).map_err(xray_error)?,
            errors: None,
            evaluator_binder: None,
            sampler_binder: None,
        })
    }

    /// Return a stored domain from observations and a complete JSON configuration.
    ///
    /// The configuration supplies the variable names, the finite boxes, and the direct-measure
    /// limits. The model identity is cleared.
    ///
    /// Parameters:
    /// - `sample_data` (`XRaySampleData`).
    /// - `configuration` (str): JSON text.
    ///
    /// Returns an `XRayDomain` in "stored" source mode.
    ///
    /// Raises `ValueError` for invalid JSON, an invalid configuration, or observations that do not
    /// match it.
    #[staticmethod]
    fn from_samples(sample_data: &PyXRaySampleData, configuration: &str) -> PyResult<Self> {
        let config: XRayConfig = serde_json::from_str(configuration)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner: XRayDomain::from_samples(config, sample_data.inner.clone())
                .map_err(xray_error)?,
            errors: None,
            evaluator_binder: None,
            sampler_binder: None,
        })
    }

    /// Return a stored domain from observations, with defaults for everything that the data do not
    /// fix.
    ///
    /// A stored domain runs no sampler and no evaluator. The default bounds make the end points of
    /// the data visible; they do not establish behavior between observed designs.
    ///
    /// Parameters:
    /// - `sample_data` (`XRaySampleData`).
    /// - `design_space` (`DesignBox` or None): Default None: each observed range, extended by 2
    ///   percent of the range at each end. A constant column has the half-width `max(abs(value), 1)
    ///   / 2`.
    /// - `solution_box` (`DesignBox` or None): Default None, the design space.
    /// - `quantity_lower`, `quantity_upper` (list of float or None): measure limits per quantity.
    ///   Default None, infinite limits, which mean no requirement.
    /// - `quantity_colors` (list of RGB triples or None): violation colors. Default None, the
    ///   Okabe-Ito palette.
    /// - `desired_pairs` (list of int pairs or None): Default None, every unordered pair.
    ///
    /// Returns an `XRayDomain` in "stored" source mode. Missing names become `x1`, `x2`, ... and
    /// `q1`, `q2`, ....
    ///
    /// Raises `ValueError` for invalid input.
    #[staticmethod]
    #[pyo3(signature = (sample_data, *, design_space=None, solution_box=None, quantity_lower=None, quantity_upper=None, quantity_colors=None, desired_pairs=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Each override is an independent optional input."
    )]
    fn from_stored_data(
        sample_data: &PyXRaySampleData,
        design_space: Option<&super::PyDesignBox>,
        solution_box: Option<&super::PyDesignBox>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] quantity_lower: Option<Vec<f64>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] quantity_upper: Option<Vec<f64>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] quantity_colors: Option<
            Vec<[u8; 3]>,
        >,
        #[pyo3(from_py_with = super::scalars::checked_extract)] desired_pairs: Option<
            Vec<[usize; 2]>,
        >,
    ) -> PyResult<Self> {
        let options = designopt_xray::StoredDataOptions {
            design_space: design_space.map(|value| value.inner.clone()),
            solution_box: solution_box.map(|value| value.inner.clone()),
            quantity_lower,
            quantity_upper,
            quantity_colors,
            desired_pairs,
        };
        Ok(Self {
            inner: XRayDomain::from_stored_data(sample_data.inner.clone(), &options)
                .map_err(xray_error)?,
            errors: None,
            evaluator_binder: None,
            sampler_binder: None,
        })
    }

    /// The source mode: "model" (a sampler and an evaluator run) or "stored" (observations only).
    #[getter]
    fn source_mode(&self) -> &'static str {
        match self.inner.config().source_mode() {
            designopt_xray::XRaySourceMode::Model => "model",
            designopt_xray::XRaySourceMode::Stored => "stored",
        }
    }

    /// Return the stored responses converted with the current measure limits, as an
    /// `XRayEvaluation`; no model is called.
    fn stored_evaluation(&self) -> PyResult<PyXRayEvaluation> {
        Ok(PyXRayEvaluation {
            inner: designopt_xray::stored_evaluation(&self.inner).map_err(xray_error)?,
        })
    }

    /// Shrink a box around the valid stored rows; no model or sampler runs.
    ///
    /// Valid means good and physically feasible with no rejected response. Designs between the
    /// observations stay untested.
    ///
    /// Parameters:
    /// - `options` (dict or None): `BoxSsoOptions` keys for the trimming only, not for growth or
    ///   sampling. Default None: the configured optimization options, or reduced passes with a
    ///   200-pass cap when none are configured.
    /// - `seed` (int): seed of the random row order. Default 0.
    /// - `measure`, `ordering`, `trimmer` (callable or None): custom strategies with the protocols
    ///   of `optimize_box`. Default None, the built-in strategy. When every trim row is valid,
    ///   `ordering` and `trimmer` are not called, and `measure` is called once, with
    ///   `fraction=1.0`, for the valid-row extent.
    ///
    /// Returns a dictionary: `candidate_box` and `initial_box` (`DesignBox`), `number_stored_rows`,
    /// `total_valid_rows`, `number_valid_rows`, `number_other_rows`, `trimming_complete`,
    /// `trimming_passes`, `final_measure`, `selected_measure`, and the effective `options`.
    ///
    /// Raises:
    /// - `TypeError` for a strategy that is not callable, before any trim work.
    /// - `ValueError` for a model domain, no valid stored row inside the design space, invalid
    ///   options, an invalid strategy reply, or a custom measure without a custom trimmer and with
    ///   more than one trimming worker.
    /// - The first exception of a strategy, unchanged.
    #[pyo3(signature = (*, options=None, seed=0, measure=None, ordering=None, trimmer=None))]
    fn trim_stored_box<'py>(
        &self,
        py: Python<'py>,
        options: Option<&Bound<'py, PyDict>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
        measure: Option<Bound<'py, PyAny>>,
        ordering: Option<Bound<'py, PyAny>>,
        trimmer: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        stored_trim(py, &self.inner, options, seed, measure, ordering, trimmer)
    }

    /// The complete JSON configuration; signed infinite limits use "+Infinity" and "-Infinity".
    #[getter]
    fn configuration_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// The planned work as a `designoptrs.XRayWorkPlan` dictionary. A model plan applies the row
    /// cap; stored observations do not.
    #[getter]
    fn work_plan<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        work_plan_to_python(
            py,
            &self.inner.config().plan_workload().map_err(xray_error)?,
        )
    }
}

/// Read the X-Ray resource limits: the key `maximum_wall_time_seconds` (positive). Another key
/// raises `ValueError`.
pub(super) fn resource_limits(options: Option<&Bound<'_, PyDict>>) -> PyResult<XRayResourceLimits> {
    let mut limits = XRayResourceLimits::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "maximum_wall_time_seconds" => {
                    limits.maximum_wall_time_seconds = super::scalars::checked_extract(&value)?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown XRay resource limit: {name}"
                    )));
                }
            }
        }
    }
    limits.validate().map_err(xray_error)?;
    Ok(limits)
}

/// Read the session input limits: the key `maximum_bytes` (positive). They change no output and no
/// freshness. Another key raises `ValueError`.
pub(super) fn session_input_limits(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<SessionInputLimits> {
    let mut limits = SessionInputLimits::default();
    if let Some(options) = options {
        for (name, value) in options {
            match name.extract::<String>()?.as_str() {
                "maximum_bytes" => limits.maximum_bytes = super::scalars::checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown session input limit: {name}"
                    )));
                }
            }
        }
    }
    limits.validate().map_err(xray_error)?;
    Ok(limits)
}

/// Copy a two-dimensional real numeric channel without changing its dtype or integer precision.
fn numeric_channel_from_python(value: &Bound<'_, PyAny>, rows: usize) -> PyResult<NumericChannel> {
    let py = value.py();
    let array = PyModule::import(py, "numpy")?.call_method1("asarray", (value,))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape.len() != 2 || shape[0] != rows {
        return Err(PyValueError::new_err(
            "numeric channels require a two-dimensional array aligned with evaluator rows",
        ));
    }
    let dtype: String = array.getattr("dtype")?.getattr("str")?.extract()?;
    NumericChannel::new(0, shape[1], dtype.clone(), Vec::new()).map_err(xray_error)?;
    let bytes = array
        .call_method1("tobytes", ("C",))?
        .cast_into::<PyBytes>()?;
    NumericChannel::new(rows, shape[1], dtype, bytes.as_bytes().to_vec()).map_err(xray_error)
}

/// Rebuild a detached, read-only numeric array from its exact row-major bytes and dtype.
fn numeric_channel_to_python<'py>(
    py: Python<'py>,
    channel: &NumericChannel,
) -> PyResult<Bound<'py, PyAny>> {
    channel.validate().map_err(xray_error)?;
    let numpy = PyModule::import(py, "numpy")?;
    let keywords = PyDict::new(py);
    keywords.set_item("dtype", &channel.dtype)?;
    let array = numpy
        .call_method(
            "frombuffer",
            (PyBytes::new(py, &channel.bytes),),
            Some(&keywords),
        )?
        .call_method1("reshape", ((channel.rows, channel.columns),))?
        .call_method0("copy")?;
    array.call_method1("setflags", (false,))?;
    Ok(array)
}

/// Keep the complete Python metadata and copy its known row-aligned numeric channels before the
/// callback buffers can change.
///
/// The known channels are the normalization factors and the prediction-range flags. Other payload
/// objects stay owned by the caller.
fn retained_metadata(
    metadata: Option<Bound<'_, PyAny>>,
    channels: &mut std::collections::BTreeMap<String, NumericChannel>,
    rows: usize,
    performance_columns: usize,
    physical_columns: usize,
) -> PyResult<EvaluatorMetadata> {
    let Some(metadata) = metadata else {
        return Ok(EvaluatorMetadata::default());
    };
    let py = metadata.py();
    let is_mapping =
        metadata.is_instance(&PyModule::import(py, "collections.abc")?.getattr("Mapping")?)?;
    let mut normalized = if is_mapping {
        PyModule::import(py, "builtins")?
            .getattr("dict")?
            .call1((&metadata,))?
    } else {
        metadata.clone()
    };
    let dataclasses = PyModule::import(py, "dataclasses")?;
    let is_dataclass = !metadata.is_instance_of::<PyType>()
        && dataclasses
            .call_method1("is_dataclass", (&metadata,))?
            .extract::<bool>()?;
    let declared = if is_dataclass {
        dataclasses
            .call_method1("fields", (&metadata,))?
            .try_iter()?
            .map(|field| field?.getattr("name")?.extract::<String>())
            .collect::<PyResult<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let replacements = PyDict::new(py);
    for name in [
        "performance_normalization_factor",
        "physical_feasibility_normalization_factor",
        "performance_prediction_range_valid",
        "physical_prediction_range_valid",
    ] {
        let value = if is_mapping {
            normalized.call_method1("get", (name,))?
        } else {
            match normalized.getattr(name) {
                Ok(value) => value,
                Err(error) if error.is_instance_of::<PyAttributeError>(py) => {
                    py.None().into_bound(py)
                }
                Err(error) => return Err(error),
            }
        };
        if value.is_none() {
            continue;
        }
        let numpy = PyModule::import(py, "numpy")?;
        let mut array = numpy.call_method1("asarray", (&value,))?;
        let shape: Vec<usize> = array.getattr("shape")?.extract()?;
        if name.ends_with("normalization_factor") {
            let columns = shape
                .last()
                .copied()
                .unwrap_or(if name.starts_with("physical") {
                    physical_columns
                } else {
                    performance_columns
                });
            array = numpy.call_method1("broadcast_to", (&array, (rows, columns)))?;
        } else if shape.len() == 1 {
            array = array.call_method1("reshape", ((rows, 1),))?;
        }
        let channel = numeric_channel_from_python(&array, rows)?;
        if let Some(explicit) = channels.get(name) {
            if explicit != &channel {
                return Err(PyValueError::new_err(
                    "metadata and explicit numeric channels disagree",
                ));
            }
        } else {
            channels.insert(name.into(), channel.clone());
        }
        if is_mapping {
            normalized.set_item(name, numeric_channel_to_python(py, &channel)?)?;
        } else if is_dataclass && declared.iter().any(|field| field == name) {
            replacements.set_item(name, numeric_channel_to_python(py, &channel)?)?;
        }
    }
    if is_dataclass && !replacements.is_empty() {
        normalized = dataclasses.call_method("replace", (&metadata,), Some(&replacements))?;
    }
    let mut budget = 8192usize;
    let portable = portable_metadata(&normalized, 0, &mut budget)?;
    Ok(EvaluatorMetadata {
        portable,
        retained_payload_present: true,
        retained: Some(Arc::new(normalized.unbind())),
    })
}

/// Build a bounded portable declaration of metadata; the complete Python payload is kept
/// separately.
///
/// An unsupported object is tagged by its type. No repr, pickle, user serializer, or executable
/// reconstruction is used.
fn portable_metadata(
    value: &Bound<'_, PyAny>,
    depth: usize,
    budget: &mut usize,
) -> PyResult<serde_json::Value> {
    use serde_json::{Value, json};
    if depth > 32 || *budget == 0 {
        return Ok(json!({"unavailable": "portable metadata declaration limit"}));
    }
    *budget -= 1;
    if value.is_none() {
        return Ok(Value::Null);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(json!(value.extract::<bool>()?));
    }
    if value.is_instance_of::<PyInt>() {
        if let Ok(number) = value.extract::<i64>() {
            return Ok(json!(number));
        }
        if let Ok(number) = value.extract::<u64>() {
            return Ok(json!(number));
        }
        return Ok(json!({"integer": value.str()?.to_str()?}));
    }
    if value.is_instance_of::<PyFloat>() {
        let number = value.extract::<f64>()?;
        return Ok(if number.is_finite() {
            json!(number)
        } else {
            json!({"float": if number.is_nan() { "NaN" } else if number.is_sign_positive() { "+Infinity" } else { "-Infinity" }})
        });
    }
    if value.is_instance_of::<PyString>() {
        return Ok(json!(value.extract::<String>()?));
    }
    if let Ok(mapping) = value.cast::<PyDict>() {
        let mut result = serde_json::Map::new();
        for (key, item) in mapping {
            let Ok(key) = key.extract::<String>() else {
                return Ok(json!({"unavailable": "non-string metadata mapping key"}));
            };
            result.insert(key, portable_metadata(&item, depth + 1, budget)?);
            if *budget == 0 {
                break;
            }
        }
        return Ok(Value::Object(result));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        let mut items = Vec::new();
        for item in value.try_iter()? {
            items.push(portable_metadata(&item?, depth + 1, budget)?);
            if *budget == 0 {
                break;
            }
        }
        return Ok(Value::Array(items));
    }
    let numpy = PyModule::import(value.py(), "numpy")?;
    if value.is_instance(&numpy.getattr("ndarray")?)?
        || value.is_instance(&numpy.getattr("generic")?)?
    {
        let dtype = value.getattr("dtype")?;
        let kind: String = dtype.getattr("kind")?.extract()?;
        let representation: String = dtype.getattr("str")?.extract()?;
        let shape: Vec<usize> = value.getattr("shape")?.extract()?;
        let count: usize = value.getattr("size")?.extract()?;
        if !matches!(kind.as_str(), "b" | "i" | "u" | "f") || count > *budget {
            return Ok(
                json!({"unavailable_numeric_array": {"dtype": representation, "shape": shape}}),
            );
        }
        *budget -= count;
        let bytes = value
            .call_method1("tobytes", ("C",))?
            .cast_into::<PyBytes>()?;
        return Ok(
            json!({"numeric_array": {"dtype": representation, "shape": shape, "row_major_bytes": bytes.as_bytes()}}),
        );
    }
    Ok(json!({"unavailable_python_type": value.get_type().name()?.to_str()?}))
}

/// Return the kept Python payload, or the portable declaration when the payload is not available.
fn evaluator_metadata_to_python<'py>(
    py: Python<'py>,
    metadata: &EvaluatorMetadata,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(payload) = &metadata.retained
        && let Some(value) = payload.downcast_ref::<Py<PyAny>>()
    {
        return Ok(value.bind(py).clone());
    }
    if metadata.retained_payload_present {
        let result = PyDict::new(py);
        result.set_item("retained_payload_available", false)?;
        result.set_item("portable", metadata_to_python(py, &metadata.portable)?)?;
        Ok(result.into_any())
    } else {
        metadata_to_python(py, &metadata.portable)
    }
}

/// Deficits of one evaluator batch, with optional raw measures, numeric channels, and metadata.
///
/// An X-Ray evaluator can return this record in place of a `DesignEvaluation` to keep more evidence
/// per row. `XRayEvaluation[T]` returns the class itself, so type hints can name a metadata type.
///
/// Parameters:
/// - `evaluation` (`DesignEvaluation`): the converted deficits.
/// - `performance_measure`, `physical_measure` (2D array of float or None): raw measures, one row
///   per sample. Default None.
/// - `numeric_channels` (dict of str to 2D array, or None): extra row-aligned numeric arrays; the
///   dtype is kept. Default None.
/// - `metadata` (object or None): any Python value, kept unchanged. A mapping or dataclass with
///   `performance_normalization_factor`, `physical_feasibility_normalization_factor`,
///   `performance_prediction_range_valid`, or `physical_prediction_range_valid` also gives those
///   numeric channels. Default None.
///
/// Raises `ValueError` for a channel that is not aligned with the rows, or for metadata that
/// disagrees with an explicit channel. The engine checks the row and column alignment of the
/// measures.
#[pyclass(name = "XRayEvaluation", frozen, module = "designoptrs")]
pub(super) struct PyXRayEvaluation {
    pub(super) inner: XRayEvaluation,
}

#[pymethods]
impl PyXRayEvaluation {
    /// The deficit record, as a new `DesignEvaluation`.
    #[getter]
    fn evaluation(&self) -> PyDesignEvaluation {
        PyDesignEvaluation {
            inner: self.inner.evaluation.clone(),
        }
    }

    /// The direct performance measures, or None when the evaluator gave deficits only.
    #[getter]
    fn performance_measure<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, numpy::PyArray2<f64>>> {
        self.inner
            .performance_measure
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py))
    }

    /// The direct physical measures, or None when not available. Zero columns are an explicit empty
    /// group.
    #[getter]
    fn physical_measure<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<f64>>> {
        self.inner
            .physical_measure
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py))
    }

    /// Return the class itself for `XRayEvaluation[T]`.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Copy the deficits, the measures, the channels, and the metadata.
    #[new]
    #[pyo3(signature = (evaluation, *, performance_measure=None, physical_measure=None, numeric_channels=None, metadata=None))]
    fn new(
        evaluation: &PyDesignEvaluation,
        performance_measure: Option<RealArray2>,
        physical_measure: Option<RealArray2>,
        numeric_channels: Option<&Bound<'_, PyDict>>,
        metadata: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let rows = evaluation.inner.n_samples();
        let mut channels = std::collections::BTreeMap::new();
        if let Some(values) = numeric_channels {
            for (name, value) in values {
                channels.insert(
                    name.extract::<String>()?,
                    numeric_channel_from_python(&value, rows)?,
                );
            }
        }
        let metadata = retained_metadata(
            metadata,
            &mut channels,
            rows,
            evaluation.inner.performance_deficit().ncols(),
            evaluation.inner.physical_feasibility_deficit().ncols(),
        )?;
        Ok(Self {
            inner: XRayEvaluation {
                evaluation: evaluation.inner.clone(),
                performance_measure: performance_measure.map(|array| array.0),
                physical_measure: physical_measure.map(|array| array.0),
                numeric_channels: channels,
                metadata,
            },
        })
    }
}

/// Copy the planned work of a domain or a result.
///
/// Keys: `pairs`, `samples_per_pair`, `sample_count`, `evaluation_count`, `figure_count`,
/// `numeric_channel_layout`, `retained_numeric_bytes`, `source_mode`, and `per_pair_counts`. Stored
/// panels can hold different row counts and need zero evaluations.
pub(super) fn work_plan_to_python<'py>(
    py: Python<'py>,
    plan: &designopt_xray::XRayWorkPlan,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("pairs", &plan.pairs)?;
    item.set_item("samples_per_pair", plan.samples_per_pair)?;
    item.set_item("sample_count", plan.sample_count)?;
    item.set_item("evaluation_count", plan.evaluation_count)?;
    item.set_item("figure_count", plan.figure_count)?;
    item.set_item(
        "numeric_channel_layout",
        metadata_to_python(py, &plan.numeric_channel_layout)?,
    )?;
    item.set_item("retained_numeric_bytes", plan.retained_numeric_bytes)?;
    item.set_item(
        "source_mode",
        match plan.source_mode {
            designopt_xray::XRaySourceMode::Model => "model",
            designopt_xray::XRaySourceMode::Stored => "stored",
        },
    )?;
    item.set_item("per_pair_counts", &plan.per_pair_counts)?;
    Ok(item)
}

/// Copy one projection: its rows, deficits, measures, channels, labels, and markers.
///
/// A stored panel holds only source row indices natively. Its rows are copied here into the same
/// arrays that a model panel gives, so the dictionary has one form for both sources.
pub(super) fn projection_to_python<'py>(
    py: Python<'py>,
    panel: &Projection,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("pair", panel.pair)?;
    item.set_item("source_indices", panel.source_indices())?;
    item.set_item(
        "performance_active",
        panel.performance_active.to_owned().into_pyarray(py),
    )?;
    let projection = panel.arrays();
    item.set_item(
        "samples",
        projection.samples.as_ref().to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "performance_deficit",
        projection
            .performance_deficit
            .as_ref()
            .to_owned()
            .into_pyarray(py),
    )?;
    item.set_item(
        "physical_deficit",
        projection
            .physical_deficit
            .as_ref()
            .to_owned()
            .into_pyarray(py),
    )?;
    item.set_item(
        "performance_measure",
        projection
            .performance_measure
            .as_deref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "physical_measure",
        projection
            .physical_measure
            .as_deref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    let channels = PyDict::new(py);
    for (name, channel) in projection.numeric_channels.iter() {
        channels.set_item(name, numeric_channel_to_python(py, channel)?)?;
    }
    item.set_item("numeric_channels", &channels)?;
    let metadata = projection
        .batch_metadata
        .iter()
        .map(|value| evaluator_metadata_to_python(py, value))
        .collect::<PyResult<Vec<_>>>()?;
    let output = if metadata.len() == 1 {
        metadata.into_iter().next().expect("one metadata entry")
    } else {
        let combined = channels.copy()?;
        combined.set_item(
            "chunk_lengths",
            PyTuple::new(py, &projection.chunk_lengths)?,
        )?;
        combined.set_item("batch_metadata", PyTuple::new(py, metadata)?)?;
        combined.into_any()
    };
    item.set_item("evaluator_output", output)?;
    item.set_item("score", projection.score.to_vec().into_pyarray(py))?;
    item.set_item(
        "is_good_performance",
        projection.is_good_performance.to_vec().into_pyarray(py),
    )?;
    item.set_item(
        "is_physically_feasible",
        projection.is_physically_feasible.to_vec().into_pyarray(py),
    )?;
    item.set_item(
        "is_acceptable",
        projection.is_acceptable.to_vec().into_pyarray(py),
    )?;
    item.set_item("is_useful", projection.is_useful.to_vec().into_pyarray(py))?;
    item.set_item(
        "model_rejected",
        projection.model_rejected.to_vec().into_pyarray(py),
    )?;
    item.set_item(
        "violated_requirement",
        projection.violated_requirement.as_slice(),
    )?;
    Ok(item)
}

/// Compute the two-variable projections of an X-Ray domain on the calling thread.
///
/// A projection of a variable pair draws samples whose two shown coordinates span the design space
/// and whose other coordinates stay inside the solution box. Each sample is evaluated and labeled.
/// A bad sample inside the box rectangle is a design of the box that fails. A stored domain selects
/// observed rows and evaluates nothing. Samples are evidence; they do not certify unsampled
/// designs. No GUI (graphical user interface) or background thread starts.
///
/// Parameters:
/// - `domain` (`XRayDomain`).
/// - `evaluator` (callable or None): `evaluator(samples) -> DesignEvaluation or XRayEvaluation`
///   with the declared columns; it receives copied finite rows. A model domain needs it; a stored
///   domain must not have it. Default None.
/// - `seed` (int): seed of the sampler. Default 0.
/// - `maximum_seconds` (float or None): cooperative time limit, at most the configured resource
///   limit. It cannot interrupt a running callback. Default None, the configured limit.
///
/// Returns a dictionary:
/// - `projections` (list of dict): per pair, `pair`, `source_indices`, `performance_active`,
///   `samples`, `performance_deficit`, `physical_deficit`, `performance_measure`,
///   `physical_measure`, `numeric_channels`, `evaluator_output`, `score`, the label arrays
///   `is_good_performance`, `is_physically_feasible`, `is_acceptable`, `is_useful`, and
///   `model_rejected`, and `violated_requirement`.
/// - `configuration_json`, `producing_configuration`, `work_plan`, `seed`, `random_algorithm`,
///   `evaluation_batches`, `sampling`, `elapsed_seconds`, `relabel`, `reused`, and `progress`
///   (`{evaluated_rows, completed_pairs, completed_iterations, elapsed_seconds, sampling}`;
///   `sampling` holds the optional sampler prediction work).
///
/// A failure returns no partial result.
///
/// Raises:
/// - `ValueError` for invalid input, an evaluator for a stored domain, a model domain without an
///   evaluator, or a time limit above the configured limit.
/// - `TimeoutError` when the time limit passes.
/// - The first exception of the evaluator, unchanged.
#[pyfunction(signature = (domain, evaluator=None, *, seed=0, maximum_seconds=None))]
fn compute_xray_projections<'py>(
    py: Python<'py>,
    domain: &PyXRayDomain,
    evaluator: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_seconds: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(errors) = &domain.errors {
        take_error(errors)?;
    }
    let limit = domain.inner.config().limits.maximum_wall_time_seconds;
    let seconds = maximum_seconds.unwrap_or(limit);
    if seconds > limit {
        return Err(PyValueError::new_err(
            "maximum_seconds must not exceed the configured native resource limit",
        ));
    }
    let control = JobControl::new(seconds).map_err(xray_error)?;
    if domain.inner.config().sample_data.is_some() {
        if evaluator.is_some() {
            return Err(PyValueError::new_err(
                "stored observations cannot also receive an evaluator",
            ));
        }
        let result = designopt_xray::compute_stored_projections(&domain.inner, seed, &control)
            .map_err(xray_error)?;
        let item = projection_result_to_python(py, &result)?;
        item.set_item(
            "progress",
            progress_to_python(py, &control.progress().map_err(xray_error)?)?,
        )?;
        return Ok(item);
    }
    let evaluator =
        evaluator.ok_or_else(|| PyValueError::new_err("model projections require an evaluator"))?;
    let errors = RefCell::new(None);
    let mut adapter = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        let result = evaluator
            .call1((samples.to_owned().into_pyarray(py),))
            .and_then(|value| {
                if let Ok(output) = value.extract::<PyRef<'_, PyDesignEvaluation>>() {
                    Ok(XRayEvaluation::deficits(output.inner.clone()))
                } else {
                    Ok(value
                        .extract::<PyRef<'_, PyXRayEvaluation>>()?
                        .inner
                        .clone())
                }
            });
        result.map_err(|error| {
            let error: designopt_core::Result<()> = callback_failure(&errors, error);
            XRayError::Core(error.expect_err("callback_failure always returns Err"))
        })
    };
    let result = compute_projections(&domain.inner, &mut adapter, seed, &control);
    if let Some(errors) = &domain.errors {
        take_error(errors)?;
    }
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(xray_error)?;
    let item = projection_result_to_python(py, &result)?;
    let progress = control.progress().map_err(xray_error)?;
    item.set_item("progress", progress_to_python(py, &progress)?)?;
    Ok(item)
}

/// Copy a projection result: the projections, the producing configuration, the work plan, and the
/// sampling record.
pub(super) fn projection_result_to_python<'py>(
    py: Python<'py>,
    result: &ProjectionResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    let projections = PyList::empty(py);
    for projection in &result.projections {
        projections.append(projection_to_python(py, projection)?)?;
    }
    item.set_item("projections", projections)?;
    item.set_item(
        "configuration_json",
        serde_json::to_string(&result.configuration)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    )?;
    item.set_item(
        "producing_configuration",
        metadata_to_python(py, &result.producing_configuration)?,
    )?;
    item.set_item("work_plan", work_plan_to_python(py, &result.work_plan)?)?;
    item.set_item("seed", result.seed)?;
    item.set_item("random_algorithm", &result.random_algorithm)?;
    item.set_item("evaluation_batches", result.evaluation_batches)?;
    item.set_item("sampling", metadata_to_python(py, &result.sampling)?)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    // None for a model run or a stored selection; a record of the model run for a relabel.
    item.set_item("relabel", metadata_to_python(py, &result.relabel)?)?;
    // None unless the result copies pairs of earlier model runs (`compute_projections_reusing`).
    item.set_item("reused", metadata_to_python(py, &result.reused)?)?;
    Ok(item)
}

/// Copy the progress of a job: `evaluated_rows`, `completed_pairs`, `completed_iterations`,
/// `elapsed_seconds`, and the `sampling` record.
pub(super) fn progress_to_python<'py>(
    py: Python<'py>,
    progress: &JobProgress,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("evaluated_rows", progress.evaluated_rows)?;
    item.set_item("completed_pairs", progress.completed_pairs)?;
    item.set_item("completed_iterations", progress.completed_iterations)?;
    item.set_item("elapsed_seconds", progress.elapsed_seconds)?;
    item.set_item("sampling", metadata_to_python(py, &progress.sampling)?)?;
    Ok(item)
}

/// Register the X-Ray classes and the synchronous projection function.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyXRaySampleData>()?;
    module.add_class::<PyXRayDomain>()?;
    module.add_class::<PyXRayEvaluation>()?;
    module.add_function(wrap_pyfunction!(compute_xray_projections, module)?)?;
    Ok(())
}

/// Copy a stored trim result into Python values.
pub(super) fn stored_box_to_python<'py>(
    py: Python<'py>,
    result: designopt_xray::XRayStoredBoxResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "candidate_box",
        Py::new(
            py,
            PyDesignBox {
                inner: result.candidate_box,
            },
        )?,
    )?;
    item.set_item(
        "initial_box",
        Py::new(
            py,
            PyDesignBox {
                inner: result.initial_box,
            },
        )?,
    )?;
    item.set_item("number_stored_rows", result.number_stored_rows)?;
    item.set_item("total_valid_rows", result.total_valid_rows)?;
    item.set_item("number_valid_rows", result.number_valid_rows)?;
    item.set_item("number_other_rows", result.number_other_rows)?;
    item.set_item("trimming_complete", result.trimming_complete)?;
    item.set_item("trimming_passes", result.trimming_passes)?;
    item.set_item("final_measure", result.final_measure)?;
    item.set_item("selected_measure", result.selected_measure)?;
    item.set_item(
        "options",
        super::sso::options_to_python(py, &result.options)?,
    )?;
    Ok(item)
}

/// Trim the stored rows of `domain` with optional Python strategies (native
/// `trim_stored_box_with`).
///
/// The strategies use the call protocols of `optimize_box`:
/// - `measure(box: DesignBox, fraction: float | None) -> float`, a finite nonnegative box measure;
/// - `ordering(scores: ndarray) -> list[list[int]]`, complete local permutations of the invalid
///   trim rows from their scores;
/// - `trimmer(samples, viable, orders, candidate: DesignBox, options: dict) -> dict` with the
///   `trim_box` result keys.
///
/// A missing strategy keeps the built-in one, so no strategy gives the result of the plain trim.
/// `XRayDomain.trim_stored_box` states when each strategy runs. A value that is not callable raises
/// `TypeError` before any trim work. A custom measure without a custom trimmer needs one trimming
/// worker (`ValueError` otherwise), because it runs on the calling thread. The first exception of a
/// strategy is raised unchanged; native checks of the replies raise `ValueError`.
pub(super) fn stored_trim<'py>(
    py: Python<'py>,
    domain: &XRayDomain,
    options: Option<&Bound<'py, PyDict>>,
    seed: u64,
    measure: Option<Bound<'py, PyAny>>,
    ordering: Option<Bound<'py, PyAny>>,
    trimmer: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = options
        .map(|value| super::sso::sso_options(Some(value)))
        .transpose()?;
    for (name, value) in [
        ("measure", &measure),
        ("ordering", &ordering),
        ("trimmer", &trimmer),
    ] {
        if value.as_ref().is_some_and(|value| !value.is_callable()) {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "stored trim {name} must be callable"
            )));
        }
    }
    let errors = RefCell::new(None);
    let measure_callback = |bounds: &designopt_core::DesignBox,
                            fraction: Option<f64>|
     -> designopt_core::Result<f64> {
        let result = measure
            .as_ref()
            .expect("measure adapter is used only when supplied")
            .call1((
                PyDesignBox {
                    inner: bounds.clone(),
                },
                fraction,
            ))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut order = |scores: ndarray::ArrayView1<'_, f64>| match ordering
        .as_ref()
        .expect("ordering adapter is used only when supplied")
        .call1((scores.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<Vec<Vec<usize>>>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let mut trimming = trimmer.as_ref().map(|callback| super::sso::PythonTrimmer {
        py,
        callback: callback.clone(),
        errors: &errors,
    });
    let mut callbacks = designopt_xray::StoredTrimCallbacks {
        measure: if measure.is_some() {
            Some(&measure_callback)
        } else {
            None
        },
        ordering: if ordering.is_some() {
            Some(&mut order)
        } else {
            None
        },
        trimmer: trimming
            .as_mut()
            .map(|value| value as &mut dyn designopt_sso::BoxTrimmer),
    };
    let result =
        designopt_xray::trim_stored_box_with(domain, options.as_ref(), seed, &mut callbacks);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    stored_box_to_python(py, result.map_err(xray_error)?)
}
