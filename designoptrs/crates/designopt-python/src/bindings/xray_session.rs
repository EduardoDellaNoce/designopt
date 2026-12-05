//! Bind the X-Ray session, its input declarations, checked results, job control, and persistence.

use super::xray::{
    InputBinder, PyXRayDomain, PyXRayEvaluation, XRayErrors, callback_error, metadata_to_python,
    new_errors, progress_to_python, projection_result_to_python, resource_limits,
    session_input_limits, take_error, xray_error,
};
use super::{PyDesignBox, PyDesignEvaluation, RealArray2};
use designopt_xray::{
    InputProvider, InputSnapshot, JobControl, JobProgress, JobResult, OptimizationResult,
    PredictionWork, ProjectionSampler, ProjectionSampling, RelabelScope, SamplingOutcome,
    XRayConfig, XRayDomain, XRayError, XRayEvaluation, XRayEvaluator, XRaySession,
    compute_optimization, compute_projections, compute_projections_with_sampler,
};
use ndarray::ArrayView2;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple, PyType};
use rand::RngCore;
use std::path::PathBuf;
use std::sync::Arc;

const DEFAULT_PROTOCOL: &str = "python-configuration-v1";

/// Copy a JSON-compatible mapping into native values; nonfinite numbers raise `ValueError` and a
/// non-mapping raises `TypeError`.
pub(super) fn object_to_json(value: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let py = value.py();
    if !value.is_instance(&PyModule::import(py, "collections.abc")?.getattr("Mapping")?)? {
        return Err(PyTypeError::new_err(
            "XRay inputs/options require a mapping",
        ));
    }
    let mapping = PyModule::import(py, "builtins")?
        .getattr("dict")?
        .call1((value,))?;
    validate_json_keys(&mapping, 0)?;
    let keywords = PyDict::new(py);
    keywords.set_item("allow_nan", false)?;
    let json: String = PyModule::import(py, "json")?
        .call_method("dumps", (mapping,), Some(&keywords))?
        .extract()?;
    serde_json::from_str(&json).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Reject non-string keys and container cycles before the JSON copy, so distinct declared input
/// names stay distinct.
fn validate_json_keys(value: &Bound<'_, PyAny>, depth: usize) -> PyResult<()> {
    if depth > 128 {
        return Err(PyValueError::new_err(
            "XRay JSON inputs exceed the native nesting limit or contain a cycle",
        ));
    }
    if let Ok(mapping) = value.cast::<PyDict>() {
        for (key, value) in mapping {
            if !key.is_instance_of::<PyString>() {
                return Err(PyTypeError::new_err(
                    "XRay JSON input names must be strings",
                ));
            }
            validate_json_keys(&value, depth + 1)?;
        }
    } else if let Ok(values) = value.cast::<PyList>() {
        for value in values {
            validate_json_keys(&value, depth + 1)?;
        }
    } else if let Ok(values) = value.cast::<PyTuple>() {
        for value in values {
            validate_json_keys(&value, depth + 1)?;
        }
    }
    Ok(())
}

/// A versioned JSON declaration of the inputs that affect the results of an evaluator or sampler.
///
/// A session compares these declarations to decide whether retained evidence is still current. Put
/// numerical values and metadata in the declaration. Keep runtime counters and caches out of it.
/// Each getter returns an independent copy.
///
/// Parameters:
/// - `version` (str): nonempty declaration protocol version.
/// - `inputs` (mapping): JSON-compatible values with string keys; NaN and infinity are not allowed.
///   None marks an unavailable value.
/// - `complete` (bool): the author's claim that the declaration covers every input that affects the
///   results. It does not certify undeclared inputs.
///
/// Raises `TypeError` for a non-mapping or a non-string key, and `ValueError` for an empty version,
/// a nonfinite value, or nesting deeper than 128 levels (or a cycle).
#[pyclass(name = "XRayInputSnapshot", frozen, module = "designoptrs")]
pub(super) struct PyXRayInputSnapshot {
    pub(super) inner: InputSnapshot,
}

#[pymethods]
impl PyXRayInputSnapshot {
    /// Copy and check the declaration.
    #[new]
    #[pyo3(signature = (version, inputs, *, complete))]
    fn new(
        version: String,
        inputs: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] complete: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: InputSnapshot::new(version, object_to_json(inputs)?, complete)
                .map_err(xray_error)?,
        })
    }
    /// The declaration protocol version.
    #[getter]
    fn version(&self) -> &str {
        &self.inner.version
    }
    /// The declared inputs as JSON-compatible containers; None marks an unavailable value.
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        metadata_to_python(py, &self.inner.inputs)
    }
    /// The author's completeness claim.
    #[getter]
    fn complete(&self) -> bool {
        self.inner.complete
    }
}

/// The live source of an input declaration: the `configuration_snapshot` protocol of a model, or an
/// explicit provider.
pub(super) enum InputDeclaration {
    Protocol { model: Py<PyAny>, version: String },
    Explicit { provider: Py<PyAny> },
}

impl InputDeclaration {
    /// Clone the Python references under the submitting interpreter; hidden numerical state is not
    /// cloned.
    pub(super) fn clone_ref(&self, py: Python<'_>) -> Self {
        match self {
            Self::Protocol { model, version } => Self::Protocol {
                model: model.clone_ref(py),
                version: version.clone(),
            },
            Self::Explicit { provider } => Self::Explicit {
                provider: provider.clone_ref(py),
            },
        }
    }
    /// Capture one declaration on the calling thread; a Python failure propagates unchanged.
    pub(super) fn capture(&self, py: Python<'_>) -> PyResult<InputSnapshot> {
        match self {
            Self::Protocol { model, version } => protocol_snapshot(model.bind(py), version)?
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "configuration_snapshot disappeared from a declared XRay collaborator",
                    )
                }),
            Self::Explicit { provider } => {
                let value = provider.bind(py).call0()?;
                Ok(value
                    .extract::<PyRef<'_, PyXRayInputSnapshot>>()?
                    .inner
                    .clone())
            }
        }
    }
    /// Build a thread-safe native observer that holds the interpreter lock only while it copies the
    /// declaration.
    pub(super) fn provider(&self, py: Python<'_>, errors: &XRayErrors) -> InputProvider {
        let declaration = self.clone_ref(py);
        let errors = errors.clone();
        Arc::new(move || {
            Python::attach(|py| match declaration.capture(py) {
                Ok(value) => Ok(value),
                Err(error) => callback_error(&errors, error),
            })
        })
    }
    /// Bind the same observer to the exception channel of each operation; the declaration does not
    /// change.
    pub(super) fn binder(&self, py: Python<'_>) -> InputBinder {
        let declaration = self.clone_ref(py);
        Arc::new(move |errors| Python::attach(|py| declaration.provider(py, errors)))
    }
}

/// Read the `configuration_snapshot() -> (mapping, complete)` protocol of a model, or None when the
/// model has no such method.
fn protocol_snapshot(model: &Bound<'_, PyAny>, version: &str) -> PyResult<Option<InputSnapshot>> {
    if !model.hasattr("configuration_snapshot")? {
        return Ok(None);
    }
    let snapshot = model.call_method0("configuration_snapshot")?;
    let snapshot = snapshot.cast::<PyTuple>()?;
    let (inputs, complete): (Bound<'_, PyAny>, Bound<'_, PyAny>) = snapshot.extract()?;
    Ok(Some(
        InputSnapshot::new(
            version,
            object_to_json(&inputs)?,
            super::scalars::checked_extract::<bool>(&complete)?,
        )
        .map_err(xray_error)?,
    ))
}

/// Return the live declaration of a model, or None without the protocol: an unknown configuration,
/// not an empty verified one.
pub(super) fn protocol_declaration(
    model: &Bound<'_, PyAny>,
    version: &str,
) -> PyResult<Option<InputDeclaration>> {
    if !model.hasattr("configuration_snapshot")? {
        return Ok(None);
    }
    Ok(Some(InputDeclaration::Protocol {
        model: model.clone().unbind(),
        version: version.into(),
    }))
}

/// The return value of a custom X-Ray sampler: design rows and optional prediction work.
///
/// A custom sampler has the protocol `sampler(bounds, count, seed, policy, control) ->
/// XRaySamplingOutcome`. It receives the sampling box (`DesignBox`), the number of rows, a fresh
/// seed (int), the sampling policy (dict), and an `XRayJobControl`. The projection engine checks
/// the bounds and the row count before any evaluator call.
///
/// Parameters:
/// - `samples` (2D array of float): finite design rows.
/// - `prediction_work` (dict or None): `{rows, batches}`, the nonnegative completed predictor rows
///   and batches that the sampler reports. Positive rows need positive batches. Default None,
///   unknown work.
///
/// Raises `ValueError` for a nonfinite sample, another key, or a missing key.
#[pyclass(name = "XRaySamplingOutcome", frozen, module = "designoptrs")]
pub(super) struct PyXRaySamplingOutcome {
    inner: SamplingOutcome,
}

#[pymethods]
impl PyXRaySamplingOutcome {
    /// Copy and check the outcome.
    #[new]
    #[pyo3(signature = (samples, *, prediction_work=None))]
    fn new(samples: RealArray2, prediction_work: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        if samples.0.iter().any(|value| !value.is_finite()) {
            return Err(PyValueError::new_err("XRay sampler rows must be finite"));
        }
        let prediction_work = prediction_work
            .map(|work| -> PyResult<_> {
                for (key, _) in work {
                    if !matches!(key.extract::<String>()?.as_str(), "rows" | "batches") {
                        return Err(PyValueError::new_err(
                            "prediction_work accepts rows and batches only",
                        ));
                    }
                }
                let result = PredictionWork {
                    rows: super::scalars::checked_extract(
                        &work.get_item("rows")?.ok_or_else(|| {
                            PyValueError::new_err("prediction_work requires rows")
                        })?,
                    )?,
                    batches: super::scalars::checked_extract(
                        &work.get_item("batches")?.ok_or_else(|| {
                            PyValueError::new_err("prediction_work requires batches")
                        })?,
                    )?,
                };
                if result.rows > 0 && result.batches == 0 {
                    return Err(PyValueError::new_err(
                        "positive prediction rows require a positive batch count",
                    ));
                }
                Ok(result)
            })
            .transpose()?;
        Ok(Self {
            inner: SamplingOutcome {
                samples: samples.0,
                prediction_work,
            },
        })
    }
    /// The design rows, as a new array.
    #[getter]
    fn samples<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.samples.to_owned().into_pyarray(py)
    }
    /// The reported prediction work `{rows, batches}`, or None when it is unknown.
    #[getter]
    fn prediction_work<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        metadata_to_python(py, &self.inner.prediction_work)
    }
}

/// Cooperative cancellation, completed-work progress, and a time allowance for one X-Ray job.
///
/// Cooperative means that the job stops at its next check; a running callback is not interrupted.
///
/// Parameters:
/// - `maximum_seconds` (float): positive finite time allowance.
///
/// Raises `ValueError` for an invalid allowance.
#[pyclass(name = "XRayJobControl", frozen, module = "designoptrs")]
pub(super) struct PyXRayJobControl {
    pub(super) inner: JobControl,
    maximum_seconds: f64,
}

#[pymethods]
impl PyXRayJobControl {
    /// Start the clock.
    #[new]
    fn new(
        #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_seconds: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: JobControl::new(maximum_seconds).map_err(xray_error)?,
            maximum_seconds,
        })
    }
    /// Request cancellation at the next cooperative check.
    fn cancel(&self) {
        self.inner.cancel();
    }
    /// Raise when the job is cancelled (`RuntimeError`) or the time allowance has passed
    /// (`TimeoutError`).
    fn check(&self) -> PyResult<()> {
        self.inner.check().map_err(xray_error)
    }
    /// The completed progress, as the dictionary of `compute_xray_projections`.
    #[getter]
    fn progress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        progress_to_python(py, &self.inner.progress().map_err(xray_error)?)
    }
    /// True after `cancel`; the time allowance does not change it.
    #[getter]
    fn cancellation_requested(&self) -> bool {
        self.inner.cancellation_requested()
    }
    /// The time allowance in seconds.
    #[getter]
    fn maximum_seconds(&self) -> f64 {
        self.maximum_seconds
    }
}

/// Hold a Python evaluator only on the thread that constructs and uses this adapter.
pub(super) struct PythonEvaluator {
    pub(super) callback: Option<Py<PyAny>>,
    pub(super) errors: XRayErrors,
}

impl Drop for PythonEvaluator {
    /// Release worker-created Python models under the interpreter lock of that worker.
    fn drop(&mut self) {
        if let Some(callback) = self.callback.take() {
            Python::attach(|_py| drop(callback));
        }
    }
}

impl XRayEvaluator for PythonEvaluator {
    /// Send copied sample rows to Python and keep the checked evaluation or the original Python
    /// failure.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        _configuration: &XRayConfig,
    ) -> designopt_xray::Result<XRayEvaluation> {
        Python::attach(|py| {
            let Some(callback) = &self.callback else {
                return Err(XRayError::Core(designopt_core::DesignOptError::Evaluation(
                    "Python evaluator factory failed".into(),
                )));
            };
            let result = callback
                .bind(py)
                .call1((samples.to_owned().into_pyarray(py),))
                .and_then(|value| {
                    if value.is_instance_of::<PyDesignEvaluation>() {
                        Ok(XRayEvaluation::deficits(
                            value
                                .extract::<PyRef<'_, PyDesignEvaluation>>()?
                                .inner
                                .clone(),
                        ))
                    } else {
                        Ok(value
                            .extract::<PyRef<'_, PyXRayEvaluation>>()?
                            .inner
                            .clone())
                    }
                });
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_error(&self.errors, error),
            }
        })
    }
}

/// Hold a Python sampler whose returned designs and work reports stay subject to native checks.
pub(super) struct PythonSampler {
    pub(super) callback: Py<PyAny>,
    pub(super) errors: XRayErrors,
    pub(super) maximum_seconds: f64,
}

impl Drop for PythonSampler {
    /// Release worker-created sampler objects under the interpreter lock of that worker.
    fn drop(&mut self) {
        Python::attach(|py| {
            let callback = std::mem::replace(&mut self.callback, py.None());
            drop(callback);
        });
    }
}

impl ProjectionSampler for PythonSampler {
    /// Call the sampler with the box, the row count, a fresh seed, the copied policy, and the
    /// shared job control.
    fn sample(
        &mut self,
        bounds: &designopt_core::DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
        policy: &ProjectionSampling,
        control: &JobControl,
    ) -> designopt_xray::Result<SamplingOutcome> {
        Python::attach(|py| {
            let result = metadata_to_python(py, policy)
                .and_then(|policy| {
                    self.callback.bind(py).call1((
                        PyDesignBox {
                            inner: bounds.clone(),
                        },
                        count,
                        rng.next_u64(),
                        policy,
                        PyXRayJobControl {
                            inner: control.clone(),
                            maximum_seconds: self.maximum_seconds,
                        },
                    ))
                })
                .and_then(|value| {
                    let returned = value.extract::<PyRef<'_, PyXRaySamplingOutcome>>()?;
                    Ok(SamplingOutcome {
                        samples: returned.inner.samples.to_owned(),
                        prediction_work: returned.inner.prediction_work,
                    })
                });
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_error(&self.errors, error),
            }
        })
    }
}

/// A complete X-Ray result and its producing inputs, kept until a session commits it.
///
/// A worker or a session compute method returns this record; it cannot be built from a dictionary.
/// A result does not claim that it is current; `XRaySession.commit` checks that.
/// `CheckedXRayResult[T]` returns the class itself, so type hints can name a metadata type.
#[pyclass(name = "CheckedXRayResult", frozen, module = "designoptrs")]
pub(super) struct PyCheckedXRayResult {
    pub(super) inner: JobResult,
    pub(super) progress: Option<JobProgress>,
}

#[pymethods]
impl PyCheckedXRayResult {
    /// Return the class itself for `CheckedXRayResult[T]`.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// The operation of the result: "projections", "optimization", or "stored-trim".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            JobResult::Projections(_) => "projections",
            JobResult::Optimization(_) => "optimization",
            JobResult::StoredTrim(_) => "stored-trim",
        }
    }
    /// The numerical evidence, as a new dictionary.
    ///
    /// Projections give the dictionary of `compute_xray_projections`. An optimization gives
    /// `producing_configuration`, `configuration_json`, `candidate_lower`, `candidate_upper`,
    /// `options`, `seed`, `random_algorithm`, `evaluated_rows`, `evaluation_batches`,
    /// `n_iterations`, `termination_reason`, `final_measure`, `elapsed_seconds`,
    /// `iteration_history`, and `diagnostics`. A stored trim gives the dictionary of
    /// `XRayDomain.trim_stored_box`. Each form adds `kind` and `progress` (None when not known).
    #[getter]
    fn evidence<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let item = match &self.inner {
            JobResult::Projections(result) => projection_result_to_python(py, result)?,
            JobResult::Optimization(result) => optimization_to_python(py, result)?,
            JobResult::StoredTrim(trim) => {
                super::xray::stored_box_to_python(py, trim.result.clone())?
            }
        };
        item.set_item("kind", self.kind())?;
        item.set_item(
            "progress",
            self.progress
                .as_ref()
                .map(|value| progress_to_python(py, value))
                .transpose()?,
        )?;
        Ok(item)
    }
    /// The candidate box of an optimization or a stored trim, or None for projections.
    #[getter]
    fn candidate_box(&self) -> PyResult<Option<PyDesignBox>> {
        match &self.inner {
            JobResult::Projections(_) => Ok(None),
            JobResult::Optimization(result) => Ok(Some(PyDesignBox {
                inner: result.candidate_box().map_err(xray_error)?,
            })),
            JobResult::StoredTrim(trim) => Ok(Some(PyDesignBox {
                inner: trim.result.candidate_box.clone(),
            })),
        }
    }
}

/// Copy the optimization fields and the retained SSO (solution space optimization) arrays; floats
/// are not converted through JSON.
fn optimization_to_python<'py>(
    py: Python<'py>,
    result: &OptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "producing_configuration",
        metadata_to_python(py, &result.producing_configuration)?,
    )?;
    item.set_item(
        "configuration_json",
        serde_json::to_string(&result.configuration)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    )?;
    item.set_item(
        "candidate_lower",
        result.candidate_lower.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "candidate_upper",
        result.candidate_upper.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "options",
        super::sso::options_to_python(py, &result.options)?,
    )?;
    item.set_item("seed", result.seed)?;
    item.set_item("random_algorithm", &result.random_algorithm)?;
    item.set_item("evaluated_rows", result.evaluated_rows)?;
    item.set_item("evaluation_batches", result.evaluation_batches)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item(
        "termination_reason",
        super::regions::to_python(py, &result.termination_reason)?,
    )?;
    item.set_item("final_measure", result.final_measure)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.iteration_history {
        let row = PyDict::new(py);
        row.set_item("iteration", record.iteration)?;
        row.set_item(
            "phase",
            match record.phase {
                designopt_sso::OptimizationPhase::Exploration => "exploration",
                designopt_sso::OptimizationPhase::Consolidation => "consolidation",
            },
        )?;
        row.set_item("number_samples", record.number_samples)?;
        row.set_item("number_acceptable", record.number_acceptable)?;
        row.set_item("number_useful", record.number_useful)?;
        row.set_item("number_joint", record.number_joint)?;
        row.set_item("purity", record.purity)?;
        row.set_item("growth_rate", record.growth_rate)?;
        row.set_item("rolled_back", record.rolled_back)?;
        row.set_item("measure_before", record.measure_before)?;
        row.set_item("measure_after", record.measure_after)?;
        row.set_item("timings", metadata_to_python(py, &record.timings)?)?;
        history.append(row)?;
    }
    item.set_item("iteration_history", history)?;
    item.set_item(
        "diagnostics",
        result
            .diagnostics
            .as_ref()
            .map(|value| super::sso::result_to_python(py, value))
            .transpose()?,
    )?;
    Ok(item)
}

/// Clone a collaborator that has `clone_configuration`, and check that the clone declares the
/// captured inputs.
fn clone_collaborator(
    model: &Bound<'_, PyAny>,
    expected: Option<&InputSnapshot>,
    version: &str,
) -> PyResult<(Py<PyAny>, bool)> {
    if !model.hasattr("clone_configuration")? {
        return Ok((model.clone().unbind(), false));
    }
    let cloned = model.call_method0("clone_configuration")?;
    if !cloned.get_type().is(model.get_type()) {
        return Err(PyTypeError::new_err(
            "clone_configuration must preserve the exact concrete collaborator class",
        ));
    }
    if protocol_snapshot(&cloned, version)?.as_ref() != expected {
        return Err(PyValueError::new_err(
            "clone_configuration declaration differs from the captured source inputs",
        ));
    }
    Ok((cloned.unbind(), true))
}

/// Freeze the declarations of cloned collaborators and keep live observers for the shared ones.
#[allow(
    clippy::too_many_arguments,
    reason = "Preserve distinct model, sampler, and native input-declaration boundaries."
)]
fn prepare_sync(
    py: Python<'_>,
    domain: &XRayDomain,
    evaluator: &Bound<'_, PyAny>,
    sampler: Option<&Bound<'_, PyAny>>,
    retained_sampler_inputs: Option<&InputBinder>,
    version: &str,
    errors: &XRayErrors,
) -> PyResult<(XRayDomain, Py<PyAny>, Option<Py<PyAny>>)> {
    let evaluator_inputs = protocol_declaration(evaluator, version)?;
    let sampler_inputs = if let Some(sampler) = sampler {
        protocol_declaration(sampler, version)?.map(|declaration| declaration.binder(py))
    } else {
        retained_sampler_inputs.cloned()
    };
    let mut live = domain.clone();
    let bound = live
        .set_evaluator_input_provider(
            evaluator_inputs
                .as_ref()
                .map(|value| value.provider(py, errors)),
        )
        .and_then(|_| {
            if sampler.is_some() || sampler_inputs.is_some() {
                live.set_sampler_input_provider(sampler_inputs.as_ref().map(|value| value(errors)))
            } else {
                Ok(())
            }
        });
    take_error(errors)?;
    bound.map_err(xray_error)?;
    let frozen = live.snapshot();
    take_error(errors)?;
    let mut frozen = frozen.map_err(xray_error)?;
    let expected_evaluator = frozen.evaluator_input_snapshot().map_err(xray_error)?;
    let (evaluator, evaluator_cloned) =
        clone_collaborator(evaluator, expected_evaluator.as_ref(), version)?;
    let sampler = sampler
        .map(|sampler| {
            let expected = frozen.sampler_input_snapshot().map_err(xray_error)?;
            clone_collaborator(sampler, expected.as_ref(), version)
        })
        .transpose()?;
    if !evaluator_cloned {
        let restored = frozen.set_evaluator_input_provider(
            evaluator_inputs
                .as_ref()
                .map(|value| value.provider(py, errors)),
        );
        take_error(errors)?;
        restored.map_err(xray_error)?;
    }
    if sampler.as_ref().is_some_and(|(_, cloned)| !cloned)
        || (sampler.is_none() && sampler_inputs.is_some())
    {
        let restored =
            frozen.set_sampler_input_provider(sampler_inputs.as_ref().map(|value| value(errors)));
        take_error(errors)?;
        restored.map_err(xray_error)?;
    }
    Ok((frozen, evaluator, sampler.map(|(model, _)| model)))
}

/// Choose the job control: `control` or `maximum_seconds`, at most the configured resource limit.
fn control_for(
    domain: &XRayDomain,
    supplied: Option<&PyXRayJobControl>,
    seconds: Option<f64>,
) -> PyResult<(JobControl, f64)> {
    if supplied.is_some() && seconds.is_some() {
        return Err(PyValueError::new_err(
            "provide control or maximum_seconds, not both",
        ));
    }
    let configured = domain.config().limits.maximum_wall_time_seconds;
    let maximum = supplied.map_or_else(
        || seconds.unwrap_or(configured),
        |control| control.maximum_seconds,
    );
    if maximum > configured {
        return Err(PyValueError::new_err(
            "maximum_seconds must not exceed the configured native resource limit",
        ));
    }
    match supplied {
        Some(control) => Ok((control.inner.clone(), maximum)),
        None => Ok((JobControl::new(maximum).map_err(xray_error)?, maximum)),
    }
}

/// A live X-Ray study: a domain, its Python evaluator and sampler, and its committed evidence.
///
/// The compute methods run the model callbacks on the calling thread and return a
/// `CheckedXRayResult`; they do not change the session. `commit` installs a result only when its
/// producing inputs still match the live session. `XRaySession[T]` returns the class itself, so
/// type hints can name a metadata type.
///
/// An evaluator or sampler declares the inputs that affect its results with
/// `configuration_snapshot() -> (mapping, complete)`. Without that method, its results stay
/// unverifiable. An optional `clone_configuration()` returns an independent copy of the same class
/// with an equal declaration for each computation. Without it, the collaborator is shared.
///
/// Parameters:
/// - `domain` (`XRayDomain`): the domain; the session copies it.
/// - `evaluator` (callable or None): the evaluator of `compute_xray_projections`. Default None.
/// - `sampler` (callable or None): a custom sampler with the protocol of `XRaySamplingOutcome`.
///   Default None, the sampler of the configuration.
/// - `protocol_version` (str): nonempty version of the declarations. Default
///   "python-configuration-v1".
///
/// Raises `ValueError` for an empty protocol version, and the errors of `bind_evaluator` and
/// `bind_sampler`.
#[pyclass(name = "XRaySession", unsendable, module = "designoptrs")]
pub(super) struct PyXRaySession {
    pub(super) inner: XRaySession,
    pub(super) errors: XRayErrors,
    pub(super) evaluator: Option<Py<PyAny>>,
    pub(super) sampler: Option<Py<PyAny>>,
    pub(super) evaluator_binder: Option<InputBinder>,
    pub(super) sampler_binder: Option<InputBinder>,
    protocol_version: String,
}

impl PyXRaySession {
    /// Restore a session from data only: no Python model and no live input observer.
    fn restored(inner: XRaySession) -> Self {
        Self {
            inner,
            errors: new_errors(),
            evaluator: None,
            sampler: None,
            evaluator_binder: None,
            sampler_binder: None,
            protocol_version: DEFAULT_PROTOCOL.into(),
        }
    }
}

#[pymethods]
impl PyXRaySession {
    /// Return the class itself for `XRaySession[T]`.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Copy the domain and bind the optional collaborators.
    #[new]
    #[pyo3(signature = (domain, evaluator=None, *, sampler=None, protocol_version="python-configuration-v1"))]
    fn new(
        py: Python<'_>,
        domain: &PyXRayDomain,
        evaluator: Option<Bound<'_, PyAny>>,
        sampler: Option<Bound<'_, PyAny>>,
        protocol_version: &str,
    ) -> PyResult<Self> {
        if protocol_version.trim().is_empty() {
            return Err(PyValueError::new_err("protocol_version must be nonempty"));
        }
        let mut session = Self::restored(XRaySession::new(domain.inner.clone()));
        session.errors = domain.errors.clone().unwrap_or_else(new_errors);
        session.evaluator_binder = domain.evaluator_binder.clone();
        session.sampler_binder = domain.sampler_binder.clone();
        session.protocol_version = protocol_version.into();
        if let Some(evaluator) = evaluator {
            session.bind_evaluator(py, evaluator)?;
        }
        if let Some(sampler) = sampler {
            session.bind_sampler(py, Some(sampler))?;
        }
        Ok(session)
    }

    /// Bind an evaluator and its live `configuration_snapshot` declaration; no sample row is
    /// evaluated.
    ///
    /// Raises `ValueError` for a stored domain, `TypeError` for a non-callable, and the first
    /// exception of the declaration.
    fn bind_evaluator(&mut self, py: Python<'_>, evaluator: Bound<'_, PyAny>) -> PyResult<()> {
        if self.inner.domain.config().sample_data.is_some() {
            return Err(PyValueError::new_err(
                "stored observations cannot bind an evaluator",
            ));
        }
        if !evaluator.is_callable() {
            return Err(PyTypeError::new_err("XRay evaluator must be callable"));
        }
        let declaration = protocol_declaration(&evaluator, &self.protocol_version)?;
        let binder = declaration.as_ref().map(|value| value.binder(py));
        let result = self
            .inner
            .domain
            .set_evaluator_input_provider(binder.as_ref().map(|value| value(&self.errors)));
        take_error(&self.errors)?;
        result.map_err(xray_error)?;
        self.evaluator_binder = binder;
        self.evaluator = Some(evaluator.unbind());
        Ok(())
    }

    /// Bind a custom sampler and its live declaration; None restores the sampler of the
    /// configuration.
    ///
    /// Raises `ValueError` for a sampler on a stored domain, `TypeError` for a non-callable, and
    /// the first exception of the declaration.
    #[pyo3(signature = (sampler=None))]
    fn bind_sampler(&mut self, py: Python<'_>, sampler: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        if self.inner.domain.config().sample_data.is_some() && sampler.is_some() {
            return Err(PyValueError::new_err(
                "stored observations cannot bind a sampler",
            ));
        }
        if sampler
            .as_ref()
            .is_some_and(|sampler| !sampler.is_callable())
        {
            return Err(PyTypeError::new_err("XRay sampler must be callable"));
        }
        let declaration = sampler
            .as_ref()
            .map(|sampler| protocol_declaration(sampler, &self.protocol_version))
            .transpose()?
            .flatten();
        let binder = declaration.as_ref().map(|value| value.binder(py));
        let result = self
            .inner
            .domain
            .set_sampler_input_provider(binder.as_ref().map(|value| value(&self.errors)));
        take_error(&self.errors)?;
        result.map_err(xray_error)?;
        self.sampler_binder = binder;
        self.sampler = sampler.map(Bound::unbind);
        Ok(())
    }

    /// A copy of the session domain with the live observers, the identity, and the revision.
    #[getter]
    fn domain(&self) -> PyXRayDomain {
        PyXRayDomain {
            inner: self.inner.domain.clone(),
            errors: Some(self.errors.clone()),
            evaluator_binder: self.evaluator_binder.clone(),
            sampler_binder: self.sampler_binder.clone(),
        }
    }

    /// Replace the complete JSON configuration in one step.
    ///
    /// A numerical change increases the revision; retained evidence stays as history. Raises
    /// `ValueError` for invalid JSON or an invalid configuration.
    fn replace_configuration_json(&mut self, configuration: &str) -> PyResult<()> {
        let configuration: XRayConfig = serde_json::from_str(configuration)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.inner
            .domain
            .replace_config(configuration)
            .map_err(xray_error)
    }

    /// Replace the solution box; it must have the dimension of the domain and lie inside the design
    /// space. No model is evaluated.
    fn set_solution_box(&mut self, bounds: &PyDesignBox) -> PyResult<()> {
        self.inner
            .domain
            .set_solution_box(&bounds.inner)
            .map_err(xray_error)
    }

    /// Select the projection sampling policy.
    ///
    /// Parameters:
    /// - `id` (str): "uniform", "latin-hypercube", or the ID of a custom sampler.
    /// - `version` (str): the policy version. Default "1".
    /// - `options` (mapping or None): JSON-compatible policy options. Default None, `{}`.
    ///
    /// Raises `ValueError` for an invalid policy.
    #[pyo3(signature = (id, *, version="1", options=None))]
    fn set_sampling(
        &mut self,
        id: String,
        version: &str,
        options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let policy = ProjectionSampling {
            id,
            version: version.into(),
            options: options
                .map(object_to_json)
                .transpose()?
                .unwrap_or_else(|| serde_json::json!({})),
        };
        policy.validate().map_err(xray_error)?;
        let mut configuration = self.inner.domain.config().clone();
        configuration.projection_sampling = policy;
        self.inner
            .domain
            .replace_config(configuration)
            .map_err(xray_error)
    }

    /// Set the box SSO options of the configuration (`BoxSsoOptions` keys). They change the
    /// numerical work and the retained diagnostics.
    fn set_optimization_options(&mut self, options: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut configuration = self.inner.domain.config().clone();
        configuration.optimization_options = Some(super::sso::sso_options(Some(options))?);
        self.inner
            .domain
            .replace_config(configuration)
            .map_err(xray_error)
    }

    /// The planned optimization rows and array work, as JSON-compatible values; no model is
    /// evaluated.
    #[getter]
    fn optimization_work_plan<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        metadata_to_python(
            py,
            &designopt_xray::plan_optimization(self.inner.domain.config()).map_err(xray_error)?,
        )
    }

    /// Compute the projections of the session domain and return a checked result; the live session
    /// does not change.
    ///
    /// Each computation uses a clone of a collaborator that has `clone_configuration`, or the
    /// shared collaborator with its live observer. The engine checks every sampler return before
    /// any evaluator call. A cancellation or a passed deadline returns no partial data.
    ///
    /// Parameters:
    /// - `seed` (int): Default 0.
    /// - `control` (`XRayJobControl` or None): Default None.
    /// - `maximum_seconds` (float or None): time allowance, at most the configured resource limit.
    ///   Give `control` or `maximum_seconds`, not both. Default None, the configured limit.
    ///
    /// Returns a `CheckedXRayResult` of kind "projections".
    ///
    /// Raises:
    /// - `ValueError` for both `control` and `maximum_seconds`, a model domain without an
    ///   evaluator, a custom sampler without a custom sampling policy ID, a clone whose declaration
    ///   differs from the captured inputs, or invalid input.
    /// - `TypeError` for a clone of another class.
    /// - `TimeoutError` when the time allowance passes.
    /// - The first exception of a collaborator, unchanged.
    #[pyo3(signature = (*, seed=0, control=None, maximum_seconds=None))]
    fn compute_projections(
        slf: Py<Self>,
        py: Python<'_>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
        control: Option<&PyXRayJobControl>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_seconds: Option<f64>,
    ) -> PyResult<PyCheckedXRayResult> {
        let stored_domain = {
            let session = slf.borrow(py);
            take_error(&session.errors)?;
            session
                .inner
                .domain
                .config()
                .sample_data
                .as_ref()
                .map(|_| session.inner.domain.clone())
        };
        if let Some(domain) = stored_domain {
            let (control, _) = control_for(&domain, control, maximum_seconds)?;
            let result = designopt_xray::compute_stored_projections(
                &domain.snapshot().map_err(xray_error)?,
                seed,
                &control,
            )
            .map_err(xray_error)?;
            return Ok(PyCheckedXRayResult {
                inner: JobResult::Projections(Box::new(result)),
                progress: Some(control.progress().map_err(xray_error)?),
            });
        }
        let (domain, evaluator, sampler, sampler_inputs, version) = {
            let session = slf.borrow(py);
            take_error(&session.errors)?;
            (
                session.inner.domain.clone(),
                session
                    .evaluator
                    .as_ref()
                    .ok_or_else(|| {
                        PyValueError::new_err(
                            "bind an evaluator before synchronous XRay computation",
                        )
                    })?
                    .clone_ref(py),
                session.sampler.as_ref().map(|value| value.clone_ref(py)),
                session.sampler_binder.clone(),
                session.protocol_version.clone(),
            )
        };
        domain.config().plan_workload().map_err(xray_error)?;
        let (control, maximum) = control_for(&domain, control, maximum_seconds)?;
        let errors = new_errors();
        let (domain, evaluator, sampler) = prepare_sync(
            py,
            &domain,
            evaluator.bind(py),
            sampler.as_ref().map(|value| value.bind(py)),
            sampler_inputs.as_ref(),
            &version,
            &errors,
        )?;
        if sampler.is_some() && domain.config().projection_sampling.is_builtin() {
            return Err(PyValueError::new_err(
                "a custom Python sampler requires a declared custom sampling policy ID",
            ));
        }
        let mut evaluator = PythonEvaluator {
            callback: Some(evaluator),
            errors: errors.clone(),
        };
        let result = if let Some(callback) = sampler {
            let mut sampler = PythonSampler {
                callback,
                errors: errors.clone(),
                maximum_seconds: maximum,
            };
            compute_projections_with_sampler(&domain, &mut evaluator, &mut sampler, seed, &control)
        } else {
            compute_projections(&domain, &mut evaluator, seed, &control)
        };
        take_error(&errors)?;
        let result = result.map_err(xray_error)?;
        Ok(PyCheckedXRayResult {
            inner: JobResult::Projections(Box::new(result)),
            progress: Some(control.progress().map_err(xray_error)?),
        })
    }

    /// Compute a box SSO candidate on the session domain and return a checked result with its
    /// arrays, counts, and producing inputs.
    ///
    /// Parameters and errors are those of `compute_projections`. A stored domain raises
    /// `ValueError`; use `trim_stored_box`.
    ///
    /// Returns a `CheckedXRayResult` of kind "optimization".
    #[pyo3(signature = (*, seed=0, control=None, maximum_seconds=None))]
    fn compute_optimization(
        slf: Py<Self>,
        py: Python<'_>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
        control: Option<&PyXRayJobControl>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_seconds: Option<f64>,
    ) -> PyResult<PyCheckedXRayResult> {
        if slf.borrow(py).inner.domain.config().sample_data.is_some() {
            return Err(PyValueError::new_err(
                "stored observations use trim_stored_box, not model optimization",
            ));
        }
        let (domain, evaluator, sampler, sampler_inputs, version) = {
            let session = slf.borrow(py);
            take_error(&session.errors)?;
            (
                session.inner.domain.clone(),
                session
                    .evaluator
                    .as_ref()
                    .ok_or_else(|| {
                        PyValueError::new_err(
                            "bind an evaluator before synchronous XRay computation",
                        )
                    })?
                    .clone_ref(py),
                session.sampler.as_ref().map(|value| value.clone_ref(py)),
                session.sampler_binder.clone(),
                session.protocol_version.clone(),
            )
        };
        let (control, _) = control_for(&domain, control, maximum_seconds)?;
        let errors = new_errors();
        let (domain, evaluator, _) = prepare_sync(
            py,
            &domain,
            evaluator.bind(py),
            sampler.as_ref().map(|value| value.bind(py)),
            sampler_inputs.as_ref(),
            &version,
            &errors,
        )?;
        let mut evaluator = PythonEvaluator {
            callback: Some(evaluator),
            errors: errors.clone(),
        };
        let result = compute_optimization(&domain, &mut evaluator, seed, &control);
        take_error(&errors)?;
        let result = result.map_err(xray_error)?;
        Ok(PyCheckedXRayResult {
            inner: JobResult::Optimization(Box::new(result)),
            progress: Some(control.progress().map_err(xray_error)?),
        })
    }

    /// Relabel the retained model projections for the current inputs without a sampler or model
    /// call.
    ///
    /// The result keeps the samples, seed, and counts of the earlier model run;
    /// `evidence["relabel"]` names that run. Commit it with `commit`.
    ///
    /// Parameters:
    /// - `scope` (str): "labels" (activation, requirement space, marker criterion, and optimization
    ///   options) or "labels-and-limits" (also the quantity limits; the deficits of a group with
    ///   changed limits are converted again from the retained raw measures). Use
    ///   "labels-and-limits" only for an evaluator whose raw measures do not depend on the limits.
    ///   Default "labels".
    /// - `seed`, `control`, `maximum_seconds`: those of `compute_projections`.
    ///
    /// Returns a `CheckedXRayResult` of kind "projections".
    ///
    /// Raises `ValueError` for an unknown scope, missing projections, or an edit that the scope
    /// does not cover.
    #[pyo3(signature = (*, scope="labels", seed=0, control=None, maximum_seconds=None))]
    fn relabel_projections(
        &self,
        scope: &str,
        #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
        control: Option<&PyXRayJobControl>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_seconds: Option<f64>,
    ) -> PyResult<PyCheckedXRayResult> {
        let scope = match designopt_core::choice!(scope, ["labels", "labels-and-limits"]) {
            Some("labels") => RelabelScope::Labels,
            Some("labels-and-limits") => RelabelScope::LabelsAndLimits,
            _ => {
                return Err(PyValueError::new_err(
                    "relabel scope must be labels or labels-and-limits",
                ));
            }
        };
        take_error(&self.errors)?;
        let previous = self.inner.projection_result().ok_or_else(|| {
            PyValueError::new_err("relabel needs retained projections; commit projections first")
        })?;
        let (control, _) = control_for(&self.inner.domain, control, maximum_seconds)?;
        let result = designopt_xray::relabel_projections(
            &self.inner.domain,
            previous,
            scope,
            seed,
            &control,
        );
        take_error(&self.errors)?;
        Ok(PyCheckedXRayResult {
            inner: JobResult::Projections(Box::new(result.map_err(xray_error)?)),
            progress: Some(control.progress().map_err(xray_error)?),
        })
    }

    /// Install a checked result when its producing inputs still match the live session.
    ///
    /// Raises `RuntimeError` for a stale result (the live configuration differs from the producing
    /// one), `ValueError` for an invalid result record, and the first exception of a declaration.
    fn commit(&mut self, result: &PyCheckedXRayResult) -> PyResult<()> {
        let applied = match &result.inner {
            JobResult::Projections(value) => self.inner.commit_projections(value.as_ref().clone()),
            JobResult::Optimization(value) => {
                self.inner.commit_optimization(value.as_ref().clone())
            }
            JobResult::StoredTrim(value) => self.inner.commit_stored_trim(value.as_ref().clone()),
        };
        take_error(&self.errors)?;
        applied.map_err(xray_error)
    }

    /// The retained projection result, also when it is history; None without evidence.
    #[getter]
    fn projection_result(&self) -> Option<PyCheckedXRayResult> {
        self.inner
            .projection_result()
            .map(|result| PyCheckedXRayResult {
                inner: JobResult::Projections(Box::new(result.clone())),
                progress: None,
            })
    }

    /// The retained optimization result; None without evidence. A restored session has no omitted
    /// detail arrays.
    #[getter]
    fn optimization_result(&self) -> Option<PyCheckedXRayResult> {
        self.inner
            .optimization_result()
            .map(|result| PyCheckedXRayResult {
                inner: JobResult::Optimization(Box::new(result.clone())),
                progress: None,
            })
    }

    /// The freshness record of the retained projections, from the input declarations; no sample row
    /// is evaluated.
    #[getter]
    fn projections_configuration_status<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = self.inner.projections_configuration_status();
        take_error(&self.errors)?;
        metadata_to_python(py, &result.map_err(xray_error)?)
    }

    /// The freshness record of the accepted optimization configuration.
    #[getter]
    fn optimization_configuration_status<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = self.inner.optimization_configuration_status();
        take_error(&self.errors)?;
        metadata_to_python(py, &result.map_err(xray_error)?)
    }

    /// True when the retained projections match the numerical inputs; undeclared inputs stay
    /// unverifiable.
    #[getter]
    fn projections_current(&self) -> PyResult<bool> {
        let current = self.inner.projections_current();
        take_error(&self.errors)?;
        Ok(current)
    }

    /// True when the retained optimization matches the installed candidate box and the live
    /// declarations.
    #[getter]
    fn optimization_current(&self) -> PyResult<bool> {
        let current = self.inner.optimization_current();
        take_error(&self.errors)?;
        Ok(current)
    }

    /// Discard the retained optimization; the domain and the projection evidence stay.
    fn discard_optimization(&mut self) {
        self.inner.discard_optimization();
    }

    /// Select the retained full design nearest to a point of one projection; no model is called.
    ///
    /// The distance uses the pair coordinates divided by the design-space widths.
    ///
    /// Parameters:
    /// - `projection_index` (int): the panel.
    /// - `x`, `y` (float): finite coordinates of the pair, inside its bounds.
    ///
    /// Returns the dictionary of `selected`.
    ///
    /// Raises `RuntimeError` without current projections, and `ValueError` for an invalid panel or
    /// point.
    fn select_nearest<'py>(
        &mut self,
        py: Python<'py>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] projection_index: usize,
        #[pyo3(from_py_with = super::scalars::checked_extract)] x: f64,
        #[pyo3(from_py_with = super::scalars::checked_extract)] y: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let selected = self.inner.select_nearest(projection_index, x, y);
        take_error(&self.errors)?;
        selected_to_python(py, &selected.map_err(xray_error)?, &self.inner)
    }

    /// The selected sample `{projection_index, sample_index, values, performance_deficit,
    /// physical_deficit, performance_measure, physical_measure}`, or None. A measure is None when
    /// its projection did not retain raw measures.
    #[getter]
    fn selected<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .selected()
            .map(|value| selected_to_python(py, value, &self.inner))
            .transpose()
    }

    /// Return the versioned session JSON as bytes; stale evidence raises before any byte is
    /// returned.
    fn session_json<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.session_json();
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &bytes.map_err(xray_error)?))
    }

    /// Restore a session from versioned JSON bytes, with no executable model and no invented detail
    /// arrays.
    ///
    /// Parameters:
    /// - `data` (bytes).
    /// - `limits` (dict or None): the X-Ray resource limits `{maximum_wall_time_seconds}`. Default
    ///   None.
    /// - `input_limits` (dict or None): the session input limits `{maximum_bytes}`. Default None.
    ///
    /// Raises `ValueError` for invalid data or limits.
    #[staticmethod]
    #[pyo3(signature = (data, *, limits=None, input_limits=None))]
    fn from_session_json(
        data: &[u8],
        limits: Option<&Bound<'_, PyDict>>,
        input_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self::restored(
            XRaySession::from_session_json(
                data,
                &resource_limits(limits)?,
                &session_input_limits(input_limits)?,
            )
            .map_err(xray_error)?,
        ))
    }

    /// Read and check a session file; the parameters are those of `from_session_json`.
    ///
    /// Changed resource limits keep the historical producing inputs. Raises `OSError` for a file
    /// error and `ValueError` for invalid data.
    #[staticmethod]
    #[pyo3(signature = (path, *, limits=None, input_limits=None))]
    fn read_session(
        path: PathBuf,
        limits: Option<&Bound<'_, PyDict>>,
        input_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self::restored(
            XRaySession::read_session(
                path,
                &resource_limits(limits)?,
                &session_input_limits(input_limits)?,
            )
            .map_err(xray_error)?,
        ))
    }

    /// Return the quoted CSV bytes of the current projections; signed infinite deficits stay
    /// explicit.
    fn results_csv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.results_csv();
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &bytes.map_err(xray_error)?))
    }

    /// Return the XLSX bytes of the results workbook of the current projections.
    ///
    /// Sheet `Results` has one row per projection row: the panel index and axes, the designs, the
    /// measures and deficits when retained, the classification, and the label columns. It continues
    /// on `Results 2` and later sheets after 1,048,575 rows. A last sheet `Columns` describes each
    /// column. A nonfinite number is the text `inf`, `-inf`, or `nan`.
    ///
    /// Raises `RuntimeError` without current projections, and `ValueError` for more than 16,384
    /// columns, a name with a control character, or a text cell above 32,767 characters.
    fn results_workbook<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.results_workbook();
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &bytes.map_err(xray_error)?))
    }

    /// Write the results workbook of `results_workbook` to a new file.
    ///
    /// The destination must not exist (`OSError`). A rejected export creates no file, and a failed
    /// write removes the incomplete file.
    fn export_results_workbook(&self, path: PathBuf) -> PyResult<()> {
        let result = self.inner.export_results_workbook(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Render one current projection as a bounded SVG (scalable vector graphics) document without a
    /// window.
    ///
    /// Parameters:
    /// - `projection_index` (int): the panel.
    /// - `width`, `height` (int): size in pixels. Default 720 and 540.
    ///
    /// Returns an `SvgPlot`.
    #[pyo3(signature = (projection_index, *, width=720, height=540))]
    fn projection_svg(
        &self,
        #[pyo3(from_py_with = super::scalars::checked_extract)] projection_index: usize,
        #[pyo3(from_py_with = super::scalars::checked_extract)] width: u32,
        #[pyo3(from_py_with = super::scalars::checked_extract)] height: u32,
    ) -> PyResult<super::plotting::PySvgPlot> {
        let svg = self.inner.projection_svg(projection_index, width, height);
        take_error(&self.errors)?;
        Ok(super::plotting::PySvgPlot {
            inner: svg.map_err(xray_error)?,
        })
    }

    /// Return the projection style of the session configuration, for `projection_svg_with_style`.
    ///
    /// Returns a `ProjectionStyle` mapping with every field (an unset override is None): the
    /// requirement colors and labels of the performance quantities (one "Bad design" class with the
    /// common bad class, `marker_criterion` None), and the marker, line, and text overrides of the
    /// display options, in typographic points. `axes_labels` is None, because the labels depend on
    /// the pair.
    ///
    /// Raises `ValueError` for invalid display options, an `edgecolors` without or different from
    /// `facecolors`, or a set window-only option (`draggable_lines_color`,
    /// `draggable_line_options`, `patch_relative_width`, `patch_alpha`, `patch_options`).
    fn projection_style<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let style =
            designopt_xray::projection_style(self.inner.domain.config()).map_err(xray_error)?;
        super::plotting_sso::projection_style_to_python(py, &style)
    }

    /// Render one current projection with a caller style.
    ///
    /// Parameters:
    /// - `projection_index` (int): a retained panel.
    /// - `style` (dict): a `ProjectionStyle` mapping, such as `projection_style()`, or `{}` for the
    ///   default style. With `style["axes_labels"]` None, the axes take the labels of the variables
    ///   of the pair.
    /// - `figure` (dict or None): the figure options. Default None.
    /// - `axes` (dict or None): the axes options. Without explicit limits, the axes span the
    ///   design-space bounds of the pair. Default None.
    ///
    /// Returns an `SvgPlot`.
    ///
    /// Raises `RuntimeError` without current projections, and `ValueError` for an invalid panel
    /// index, style, or plot option.
    #[pyo3(signature = (projection_index, style, *, figure=None, axes=None))]
    fn projection_svg_with_style(
        &self,
        #[pyo3(from_py_with = super::scalars::checked_extract)] projection_index: usize,
        style: &Bound<'_, PyDict>,
        figure: Option<&Bound<'_, PyDict>>,
        axes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<super::plotting::PySvgPlot> {
        let style = super::plotting_sso::projection_style_from_python(Some(style))?;
        let figure = super::plotting::figure_options(figure)?;
        let axes = super::plotting::axes_options(axes)?;
        let svg = self
            .inner
            .projection_svg_with_style(projection_index, &style, &figure, &axes);
        take_error(&self.errors)?;
        Ok(super::plotting::PySvgPlot {
            inner: svg.map_err(xray_error)?,
        })
    }

    /// Write the current sample tables as CSV to a new path. An existing file raises `OSError`; a
    /// failed write removes the incomplete file.
    fn export_csv(&self, path: PathBuf) -> PyResult<()> {
        let result = self.inner.export_csv(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Write one current SVG panel to a new path, within the encoded-byte limits; the parameters
    /// follow `projection_svg`.
    #[pyo3(signature = (path, projection_index, *, width=720, height=540))]
    fn export_svg(
        &self,
        path: PathBuf,
        #[pyo3(from_py_with = super::scalars::checked_extract)] projection_index: usize,
        #[pyo3(from_py_with = super::scalars::checked_extract)] width: u32,
        #[pyo3(from_py_with = super::scalars::checked_extract)] height: u32,
    ) -> PyResult<()> {
        let result = self.inner.export_svg(path, projection_index, width, height);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Write the versioned session evidence to a new path; an existing file raises `OSError`.
    fn export_session(&self, path: PathBuf) -> PyResult<()> {
        let result = self.inner.export_session(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Write the CSV, the session JSON, and every SVG panel into a new directory within one
    /// combined byte limit; return the written paths.
    fn export_bundle(&self, path: PathBuf) -> PyResult<Vec<PathBuf>> {
        let result = self.inner.export_bundle(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Return the SSO diagnostic archive as a `RunArchive`, with retained empty arrays and explicit
    /// missing metadata.
    fn diagnostic_archive(&self) -> PyResult<super::scientific_io::PyRunArchive> {
        let result = self.inner.diagnostic_archive();
        take_error(&self.errors)?;
        Ok(super::scientific_io::PyRunArchive {
            inner: result.map_err(xray_error)?,
        })
    }

    /// Return the diagnostic archive as bytes, with exact floating-point bit patterns.
    ///
    /// Arrays that the portable session omitted stay unavailable. `compression` is "deflated"
    /// (default, smallest file) or "stored" (faster, larger file).
    #[pyo3(signature = (*, compression="deflated"))]
    fn diagnostic_archive_bytes<'py>(
        &self,
        py: Python<'py>,
        compression: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let compression = super::scientific_io::archive_compression(compression)?;
        let result = self
            .inner
            .diagnostic_archive_bytes_with_compression(compression);
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &result.map_err(xray_error)?))
    }

    /// Write the diagnostic archive to a new path; `compression` is that of
    /// `diagnostic_archive_bytes`.
    #[pyo3(signature = (path, *, compression="deflated"))]
    fn export_diagnostics(&self, path: PathBuf, compression: &str) -> PyResult<()> {
        let compression = super::scientific_io::archive_compression(compression)?;
        let result = self
            .inner
            .export_diagnostics_with_compression(path, compression);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Write the five-sheet X-Ray configuration workbook to a new path; `workbook_limits` are the
    /// limits of `Workbook` (default None).
    #[pyo3(signature = (path, *, workbook_limits=None))]
    fn write_workbook(
        &self,
        path: PathBuf,
        workbook_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        designopt_xray::workbook::write_xray_workbook(
            path,
            self.inner.domain.config(),
            &super::scientific_io::workbook_limits(workbook_limits)?,
        )
        .map_err(xray_error)
    }

    /// Shrink a box around the valid stored rows; the session does not change.
    ///
    /// Installing the bounds is a separate edit (`set_solution_box`). The parameters, result, and
    /// errors are those of `XRayDomain.trim_stored_box`.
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
        super::xray::stored_trim(
            py,
            &self.inner.domain,
            options,
            seed,
            measure,
            ordering,
            trimmer,
        )
    }
}

/// Copy the selected sample; a raw measure is None when its projection did not retain it.
fn selected_to_python<'py>(
    py: Python<'py>,
    selected: &designopt_xray::SelectedSample,
    session: &XRaySession,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("projection_index", selected.projection_index)?;
    item.set_item("sample_index", selected.sample_index)?;
    item.set_item("values", selected.values.to_owned().into_pyarray(py))?;
    item.set_item(
        "performance_deficit",
        selected.performance_deficit.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "physical_deficit",
        selected.physical_deficit.to_owned().into_pyarray(py),
    )?;
    let projection = session
        .projection_result()
        .and_then(|value| value.projections.get(selected.projection_index));
    item.set_item(
        "performance_measure",
        projection
            .filter(|value| value.has_performance_measure())
            .map(|_| selected.performance_measure.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "physical_measure",
        projection
            .filter(|value| value.has_physical_measure())
            .map(|_| selected.physical_measure.to_owned().into_pyarray(py)),
    )?;
    Ok(item)
}

/// Read an X-Ray configuration workbook (XLSX or ODS) into a domain; no executable code is loaded.
///
/// Parameters:
/// - `path` (path-like).
/// - `evaluator_id`, `evaluator_version` (str): the model identity of the domain.
/// - `limits` (dict or None): the X-Ray resource limits `{maximum_wall_time_seconds}`. Default
///   None.
/// - `workbook_limits` (dict or None): the limits of `Workbook`. Default None.
///
/// Returns an `XRayDomain`.
///
/// Raises `OSError` for a file error and `ValueError` for invalid content.
#[pyfunction(name = "read_xray_workbook", signature = (path, evaluator_id, evaluator_version, *, limits=None, workbook_limits=None))]
fn py_read_workbook(
    path: PathBuf,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: Option<&Bound<'_, PyDict>>,
    workbook_limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyXRayDomain> {
    let config = designopt_xray::workbook::read_xray_workbook(
        path,
        evaluator_id,
        evaluator_version,
        &resource_limits(limits)?,
        &super::scientific_io::workbook_limits(workbook_limits)?,
    )
    .map_err(xray_error)?;
    Ok(PyXRayDomain {
        inner: XRayDomain::new(config).map_err(xray_error)?,
        errors: None,
        evaluator_binder: None,
        sampler_binder: None,
    })
}

/// Read an X-Ray diagnostic archive for inspection; no result is installed and no model is rebuilt.
///
/// Parameters:
/// - `path` (path-like).
/// - `limits` (dict or None): the limits of `RunArchive`. Default None.
///
/// Returns a `RunArchive`.
#[pyfunction(name = "read_xray_diagnostic_archive", signature = (path, *, limits=None))]
fn py_read_diagnostics(
    path: PathBuf,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<super::scientific_io::PyRunArchive> {
    Ok(super::scientific_io::PyRunArchive {
        inner: designopt_xray::read_diagnostic_archive(
            path,
            &super::scientific_io::archive_limits(limits)?,
        )
        .map_err(xray_error)?,
    })
}

/// Register the session, declaration, result, control, and sampling classes and the read functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyXRayInputSnapshot>()?;
    module.add_class::<PyXRaySamplingOutcome>()?;
    module.add_class::<PyXRayJobControl>()?;
    module.add_class::<PyCheckedXRayResult>()?;
    module.add_class::<PyXRaySession>()?;
    module.add_function(wrap_pyfunction!(py_read_workbook, module)?)?;
    module.add_function(wrap_pyfunction!(py_read_diagnostics, module)?)?;
    Ok(())
}
