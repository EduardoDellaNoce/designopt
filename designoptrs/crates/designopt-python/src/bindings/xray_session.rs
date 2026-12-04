//! Retain checked native XRay candidates, live input declarations, and synchronous session workflows.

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

/// Copy a finite JSON-compatible mapping into owned native values; reject nonfinite numbers and executable payloads.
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

/// Reject key coercion and recursive container cycles before JSON copying can hide distinct declared input names.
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

/// Own a versioned finite JSON declaration of result-affecting collaborator inputs.
///
/// Inputs are a mapping of JSON-compatible numerical values and metadata. Complete
/// is the author's explicit coverage claim. Runtime counters and caches belong
/// outside this declaration. Getter results are independent copied containers.
#[pyclass(name = "XRayInputSnapshot", frozen, module = "designoptrs")]
pub(super) struct PyXRayInputSnapshot {
    pub(super) inner: InputSnapshot,
}

#[pymethods]
impl PyXRayInputSnapshot {
    /// Copy a named JSON input mapping and a strict Boolean completeness claim into a validated native declaration.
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
    /// Return the nonempty declaration/protocol version.
    #[getter]
    fn version(&self) -> &str {
        &self.inner.version
    }
    /// Return independent JSON-compatible input containers, preserving explicit unavailable null values.
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        metadata_to_python(py, &self.inner.inputs)
    }
    /// Return the author's actual completeness claim; it does not certify undeclared inputs.
    #[getter]
    fn complete(&self) -> bool {
        self.inner.complete
    }
}

/// Retain the actual input-observation callback separately from frozen numerical declarations.
pub(super) enum InputDeclaration {
    Protocol { model: Py<PyAny>, version: String },
    Explicit { provider: Py<PyAny> },
}

impl InputDeclaration {
    /// Clone Python ownership under the submitting interpreter without cloning hidden numerical state.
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
    /// Capture one owned input declaration on the calling thread; original Python failures propagate unchanged.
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
    /// Build a thread-safe native observer that acquires Python only while copying its owned declaration.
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
    /// Rebind one live observer to each operation's original-exception channel without changing its declaration.
    pub(super) fn binder(&self, py: Python<'_>) -> InputBinder {
        let declaration = self.clone_ref(py);
        Arc::new(move |errors| Python::attach(|py| declaration.provider(py, errors)))
    }
}

/// Read the established configuration_snapshot()->(mapping,bool) protocol without generic object introspection.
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

/// Observe only explicitly declared model inputs; missing protocol means unknown configuration rather than an empty verified model.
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

/// Own one validated sampler return and optional actual completed predictor counts.
///
/// Samples are finite row-major design rows. Bounds/count validation occurs in
/// the native projection engine before any evaluator call. Prediction work stays
/// None when unobservable. Counts are a sampler-author claim about completed work.
#[pyclass(name = "XRaySamplingOutcome", frozen, module = "designoptrs")]
pub(super) struct PyXRaySamplingOutcome {
    inner: SamplingOutcome,
}

#[pymethods]
impl PyXRaySamplingOutcome {
    /// Copy real sample rows and optional strict nonnegative predictor rows/batches, without inventing unknown work.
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
    /// Return independent finite design rows; reading them does not run a sampler or model.
    #[getter]
    fn samples<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.samples.to_owned().into_pyarray(py)
    }
    /// Return reported actual predictor work, or None when that work is unavailable.
    #[getter]
    fn prediction_work<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        metadata_to_python(py, &self.inner.prediction_work)
    }
}

/// Share native cooperative cancellation, completed-work progress, and a positive finite elapsed-time allowance.
#[pyclass(name = "XRayJobControl", frozen, module = "designoptrs")]
pub(super) struct PyXRayJobControl {
    pub(super) inner: JobControl,
    maximum_seconds: f64,
}

#[pymethods]
impl PyXRayJobControl {
    /// Start a native cooperative clock; callbacks already running cannot be forcibly interrupted.
    #[new]
    fn new(
        #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_seconds: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: JobControl::new(maximum_seconds).map_err(xray_error)?,
            maximum_seconds,
        })
    }
    /// Request cancellation at the next native or custom-policy cooperative check.
    fn cancel(&self) {
        self.inner.cancel();
    }
    /// Raise a native cancellation/deadline error when the cooperative control has expired.
    fn check(&self) -> PyResult<()> {
        self.inner.check().map_err(xray_error)
    }
    /// Return actual completed rows, pairs, iterations, and separately optional sampler prediction work.
    #[getter]
    fn progress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        progress_to_python(py, &self.inner.progress().map_err(xray_error)?)
    }
    /// Return the explicit cancellation request independently of the elapsed-time allowance.
    #[getter]
    fn cancellation_requested(&self) -> bool {
        self.inner.cancellation_requested()
    }
    /// Return the original positive finite elapsed-time allowance in seconds.
    #[getter]
    fn maximum_seconds(&self) -> f64 {
        self.maximum_seconds
    }
}

/// Own a Python evaluator only on the thread that constructs and uses this adapter.
pub(super) struct PythonEvaluator {
    pub(super) callback: Option<Py<PyAny>>,
    pub(super) errors: XRayErrors,
}

impl Drop for PythonEvaluator {
    /// Release worker-created Python models under that worker's interpreter lock, including unsendable native captures.
    fn drop(&mut self) {
        if let Some(callback) = self.callback.take() {
            Python::attach(|_py| drop(callback));
        }
    }
}

impl XRayEvaluator for PythonEvaluator {
    /// Copy finite sample rows into Python and retain checked deficit/raw channels or the original Python failure.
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

/// Own a Python sampling policy whose returned designs and work reports stay subject to native validation.
pub(super) struct PythonSampler {
    pub(super) callback: Py<PyAny>,
    pub(super) errors: XRayErrors,
    pub(super) maximum_seconds: f64,
}

impl Drop for PythonSampler {
    /// Release worker-created sampler closures and native captures on their owning worker under the interpreter lock.
    fn drop(&mut self) {
        Python::attach(|py| {
            let callback = std::mem::replace(&mut self.callback, py.None());
            drop(callback);
        });
    }
}

impl ProjectionSampler for PythonSampler {
    /// Supply an owned mixed box, exact count, fresh native-stream seed, copied policy, and shared cooperative control.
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

/// Retain a complete native candidate and producing inputs until a native session accepts it.
///
/// Construction from arbitrary dictionaries is unavailable. Evidence properties
/// return owned copies. A candidate has no committed-currentness claim.
#[pyclass(name = "CheckedXRayResult", frozen, module = "designoptrs")]
pub(super) struct PyCheckedXRayResult {
    pub(super) inner: JobResult,
    pub(super) progress: Option<JobProgress>,
}

#[pymethods]
impl PyCheckedXRayResult {
    /// Support type-only metadata parameterization while retaining one native runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Identify the actual native operation represented by this complete candidate.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            JobResult::Projections(_) => "projections",
            JobResult::Optimization(_) => "optimization",
            JobResult::StoredTrim(_) => "stored-trim",
        }
    }
    /// Return copied numerical evidence and optional actual control progress, without losing native commit provenance.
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
    /// Return the native optimization candidate box, or None for a projection-only result.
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

/// Copy actual native optimization fields and detailed retained SSO arrays without JSON float coercion.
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

/// Clone only explicitly opted-in arbitrary Python collaborators, and verify their declared numerical inputs before computation.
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

/// Freeze cloned collaborator declarations and retain live observers for every shared collaborator.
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

/// Choose a checked native cooperative allowance without exceeding the domain resource limit.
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

/// Retain one native session, its live Python collaborators, and distinct native input observers.
///
/// Synchronous model callbacks remain on the submitting Python thread. Compute
/// methods return complete checked candidates. Commit methods compare against
/// the original live session and reject stale results before changing evidence.
/// An evaluator or sampler declares its result-affecting inputs with `configuration_snapshot() -> (mapping, complete)`;
/// without it, its results stay unverifiable. An optional `clone_configuration()` returns an independent copy of the
/// exact class with an equal declaration for each computation; without it, the collaborator stays shared.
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
    /// Restore data-only native evidence without manufacturing executable Python models or live input verification.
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
    /// Support type-only metadata parameterization while retaining one native runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Copy a checked domain and optionally bind Python evaluator/sampler objects with explicit configuration protocols.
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

    /// Bind one callable original evaluator and its live configuration_snapshot declaration, without evaluating sample rows.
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

    /// Bind an optional custom sampler and its live declaration; None restores the native sampler selected by configuration.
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

    /// Return a copied native domain that retains live observers and the original process-local identity/revision.
    #[getter]
    fn domain(&self) -> PyXRayDomain {
        PyXRayDomain {
            inner: self.inner.domain.clone(),
            errors: Some(self.errors.clone()),
            evaluator_binder: self.evaluator_binder.clone(),
            sampler_binder: self.sampler_binder.clone(),
        }
    }

    /// Atomically replace complete native configuration JSON; numerical changes advance revision and retain historical evidence.
    fn replace_configuration_json(&mut self, configuration: &str) -> PyResult<()> {
        let configuration: XRayConfig = serde_json::from_str(configuration)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.inner
            .domain
            .replace_config(configuration)
            .map_err(xray_error)
    }

    /// Replace finite contained solution bounds through native dimension/containment validation, without model evaluation.
    fn set_solution_box(&mut self, bounds: &PyDesignBox) -> PyResult<()> {
        self.inner
            .domain
            .set_solution_box(&bounds.inner)
            .map_err(xray_error)
    }

    /// Select a named native/custom projection policy with an owned JSON options mapping and explicit version.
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

    /// Install checked native box-SSO controls; these controls affect numerical work and retained optimization diagnostics.
    fn set_optimization_options(&mut self, options: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut configuration = self.inner.domain.config().clone();
        configuration.optimization_options = Some(super::sso::sso_options(Some(options))?);
        self.inner
            .domain
            .replace_config(configuration)
            .map_err(xray_error)
    }

    /// Plan admitted native optimization rows and estimated library array work without evaluating any model.
    #[getter]
    fn optimization_work_plan<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        metadata_to_python(
            py,
            &designopt_xray::plan_optimization(self.inner.domain.config()).map_err(xray_error)?,
        )
    }

    /// Compute complete checked projections on submission-time cloned/shared collaborators without changing the live session.
    ///
    /// Clones require the exact concrete class and matching captured declarations.
    /// Shared collaborators keep live observers. Every sampler return is checked
    /// natively before evaluator calls. Cancellation/deadlines commit no partial data.
    /// Give `control` or `maximum_seconds`, not both; both raise ValueError. Deadline expiry raises TimeoutError.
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

    /// Compute a native solution-space optimization candidate while preserving actual native arrays, counts, and producing inputs.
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

    /// Relabel the retained model projections for the current inputs without a sampler or model call.
    ///
    /// `scope` is "labels" (activation, requirement space, marker criterion, and optimization
    /// options) or "labels-and-limits" (also quantity limits; the deficits of a group with changed
    /// limits are converted again from the retained raw measures). Pass "labels-and-limits" only for
    /// an evaluator whose raw measures do not depend on the limits. Return a checked candidate that
    /// keeps the samples, seed, and counts of the earlier model run; `evidence["relabel"]` names that
    /// run. Commit it with `commit`. Missing projections or another edit raise ValueError.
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

    /// Commit only a native checked candidate whose producing inputs still match the original live session.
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

    /// Return retained projection evidence as an independent native holder, including historical data; None means no evidence.
    #[getter]
    fn projection_result(&self) -> Option<PyCheckedXRayResult> {
        self.inner
            .projection_result()
            .map(|result| PyCheckedXRayResult {
                inner: JobResult::Projections(Box::new(result.clone())),
                progress: None,
            })
    }

    /// Return retained optimization evidence and actual optional native arrays; portable restoration leaves omitted arrays unavailable.
    #[getter]
    fn optimization_result(&self) -> Option<PyCheckedXRayResult> {
        self.inner
            .optimization_result()
            .map(|result| PyCheckedXRayResult {
                inner: JobResult::Optimization(Box::new(result.clone())),
                progress: None,
            })
    }

    /// Return native declaration-aware freshness for retained projection inputs, without evaluating sample rows.
    #[getter]
    fn projections_configuration_status<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = self.inner.projections_configuration_status();
        take_error(&self.errors)?;
        metadata_to_python(py, &result.map_err(xray_error)?)
    }

    /// Return native declaration-aware freshness for the accepted optimization configuration.
    #[getter]
    fn optimization_configuration_status<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = self.inner.optimization_configuration_status();
        take_error(&self.errors)?;
        metadata_to_python(py, &result.map_err(xray_error)?)
    }

    /// Report native numerical matching for retained projections; matching undeclared inputs remain separately unverifiable.
    #[getter]
    fn projections_current(&self) -> PyResult<bool> {
        let current = self.inner.projections_current();
        take_error(&self.errors)?;
        Ok(current)
    }

    /// Report whether retained optimization evidence matches the installed candidate box and live declarations.
    #[getter]
    fn optimization_current(&self) -> PyResult<bool> {
        let current = self.inner.optimization_current();
        take_error(&self.errors)?;
        Ok(current)
    }

    /// Discard retained optimization evidence while preserving the current domain and any historical projection evidence.
    fn discard_optimization(&mut self) {
        self.inner.discard_optimization();
    }

    /// Select the nearest cached full design at finite bounded pair coordinates; native selection performs no model calls.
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

    /// Return the actual cached selection with copied arrays and unavailable raw measures preserved as None.
    #[getter]
    fn selected<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .selected()
            .map(|value| selected_to_python(py, value, &self.inner))
            .transpose()
    }

    /// Encode a current versioned native session as bytes; stale evidence is rejected before publication.
    fn session_json<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.session_json();
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &bytes.map_err(xray_error)?))
    }

    /// Restore bounded native versioned session bytes with no executable model and no fabricated detailed optimization arrays.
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

    /// Read and validate a bounded native session file; changed caller resource limits retain historical producing inputs.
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

    /// Return the native quoted CSV bytes for current projections, preserving explicit signed infinite deficit signals.
    fn results_csv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.results_csv();
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &bytes.map_err(xray_error)?))
    }

    /// Return the XLSX bytes of the results workbook of the current projections: sheet `Results`
    /// with one row per projection row (the panel index and axes, the designs, the measures and
    /// deficits when retained, the classification, and the label columns), continued on
    /// `Results 2` and later sheets after 1,048,575 rows, and a last sheet `Columns` that describes
    /// each column. A nonfinite number is the text `inf`, `-inf`, or `nan`. Errors: `RuntimeError`
    /// without current projections; `ValueError` for more than 16,384 columns, a name with a
    /// control character, or a text cell above 32,767 characters.
    fn results_workbook<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.results_workbook();
        take_error(&self.errors)?;
        Ok(PyBytes::new(py, &bytes.map_err(xray_error)?))
    }

    /// Write the results workbook of `results_workbook` to a new file. The destination must not
    /// exist (`OSError`); a rejected export creates no file, and a failed write removes the
    /// incomplete file.
    fn export_results_workbook(&self, path: PathBuf) -> PyResult<()> {
        let result = self.inner.export_results_workbook(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Render one current native projection as a bounded SVG document without opening a window.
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

    /// Return the projection style of the session configuration, as the DesignOptPy X-Ray app
    /// passes its classes and display options to `plot_projection`.
    ///
    /// Output: a `ProjectionStyle` mapping with every field (an unset override is None): the
    /// requirement colors and labels of the performance quantities (one "Bad design" class with
    /// the common bad class, `marker_criterion` None), and the marker, line, and text overrides of
    /// the display options, in typographic points. `axes_labels` is None, because the labels depend
    /// on the pair. Errors (`ValueError`): invalid display options, an `edgecolors` without or
    /// different from `facecolors`, and a set window-only option (`draggable_lines_color`,
    /// `draggable_line_options`, `patch_relative_width`, `patch_alpha`, `patch_options`).
    fn projection_style<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let style =
            designopt_xray::projection_style(self.inner.domain.config()).map_err(xray_error)?;
        super::plotting_sso::projection_style_to_python(py, &style)
    }

    /// Render one current projection with a caller style, as the DesignOptPy X-Ray app draws it.
    ///
    /// Inputs: `projection_index`, a retained panel; `style`, a `ProjectionStyle` mapping (such as
    /// `projection_style()`, or `{}` for the default style; see `projection_svg`); `options`, the
    /// plot options. With `style["axes_labels"]` None, the axes take the labels of the pair's
    /// variables; without explicit limits, they span the design-space bounds of the pair. Errors:
    /// `RuntimeError` without current projections, `ValueError` for an invalid panel index, style,
    /// or plot option.
    #[pyo3(signature = (projection_index, style, *, options=None))]
    fn projection_svg_with_style(
        &self,
        #[pyo3(from_py_with = super::scalars::checked_extract)] projection_index: usize,
        style: &Bound<'_, PyDict>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<super::plotting::PySvgPlot> {
        let style = super::plotting_sso::projection_style_from_python(Some(style))?;
        let options = super::plotting::plot_options(options)?;
        let svg = self
            .inner
            .projection_svg_with_style(projection_index, &style, &options);
        take_error(&self.errors)?;
        Ok(super::plotting::PySvgPlot {
            inner: svg.map_err(xray_error)?,
        })
    }

    /// Write current native sample tables to a new path; native export refuses existing files and removes incomplete writes.
    fn export_csv(&self, path: PathBuf) -> PyResult<()> {
        let result = self.inner.export_csv(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Write one current native SVG panel to a new path under actual encoded-byte limits.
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

    /// Write current versioned native session evidence to a new path without overwriting existing data.
    fn export_session(&self, path: PathBuf) -> PyResult<()> {
        let result = self.inner.export_session(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Publish native CSV, session JSON, and every SVG panel into a new directory under a combined actual-byte limit.
    fn export_bundle(&self, path: PathBuf) -> PyResult<Vec<PathBuf>> {
        let result = self.inner.export_bundle(path);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Return the actual native SSO diagnostic archive, including retained empty arrays and explicit missing metadata.
    fn diagnostic_archive(&self) -> PyResult<super::scientific_io::PyRunArchive> {
        let result = self.inner.diagnostic_archive();
        take_error(&self.errors)?;
        Ok(super::scientific_io::PyRunArchive {
            inner: result.map_err(xray_error)?,
        })
    }

    /// Encode actual native diagnostic arrays with exact floating-point bit patterns; omitted portable arrays remain unavailable.
    /// `compression` is `"deflated"` (default, smallest file) or `"stored"` (faster, larger file).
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

    /// Write the native bounded diagnostic archive to a new path, preserving historical-evidence metadata.
    /// `compression` has the meaning of `diagnostic_archive_bytes`.
    #[pyo3(signature = (path, *, compression="deflated"))]
    fn export_diagnostics(&self, path: PathBuf, compression: &str) -> PyResult<()> {
        let compression = super::scientific_io::archive_compression(compression)?;
        let result = self
            .inner
            .export_diagnostics_with_compression(path, compression);
        take_error(&self.errors)?;
        result.map_err(xray_error)
    }

    /// Write the native five-sheet XRay configuration workbook with its native configuration extension to a new path.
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

    /// Select an observed-only box without mutating the session. Installing its bounds is a separate explicit edit.
    /// None uses reduced passes and a 200-pass cap. No sampling or model evaluation occurs.
    /// `measure`, `ordering`, and `trimmer` have the rules of `XRayDomain.trim_stored_box`.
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

/// Copy cached selected channels and preserve optional raw-measure absence from its producing projection.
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

/// Read a bounded native XLSX or ODS XRay workbook using explicit evaluator identity/version without loading executable code.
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

/// Read a bounded native XRay diagnostic archive for inspection without installing results or reconstructing an executable model.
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

/// Register complete native session, declaration, checked-candidate, control, sampling, and persistence workflows.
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
