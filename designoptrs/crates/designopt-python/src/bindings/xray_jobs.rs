//! Bind the X-Ray factory registry and the background worker.

use super::xray::{
    XRayErrors, callback_error, new_errors, progress_to_python, take_error, xray_error,
};
use super::xray_session::{
    InputDeclaration, PyCheckedXRayResult, PyXRayInputSnapshot, PyXRaySession, PythonEvaluator,
    PythonSampler,
};
use designopt_xray::{
    EvaluatorRegistry, JobKind, JobProgress, ProjectionSamplerRegistry, XRayConfig, XRayDomain,
    XRayWorker,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Keep one worker factory, its version, and an optional live provider of copied input
/// declarations.
struct FactoryEntry {
    version: String,
    factory: Py<PyAny>,
    inputs: Option<InputDeclaration>,
}

/// Register one selected evaluator; its model is not constructed on the submitting thread.
fn add_evaluator(
    py: Python<'_>,
    registry: &mut EvaluatorRegistry,
    id: &str,
    entry: &FactoryEntry,
    errors: &XRayErrors,
) -> designopt_xray::Result<()> {
    let factory = entry.factory.clone_ref(py);
    let factory_errors = errors.clone();
    if let Some(inputs) = &entry.inputs {
        registry.register_with_inputs(
            id,
            &entry.version,
            inputs.provider(py, errors),
            Arc::new(move |snapshot| {
                Python::attach(|py| {
                    let result = factory
                        .bind(py)
                        .call1((PyXRayInputSnapshot {
                            inner: snapshot.clone(),
                        },))
                        .and_then(|model| {
                            require_callable(&model, "evaluator factory return")?;
                            Ok(model.unbind())
                        });
                    match result {
                        Ok(callback) => Ok(Box::new(PythonEvaluator {
                            callback: Some(callback),
                            errors: factory_errors.clone(),
                        })
                            as Box<dyn designopt_xray::XRayEvaluator + Send>),
                        Err(error) => callback_error(&factory_errors, error),
                    }
                })
            }),
        )
    } else {
        registry.register(
            id,
            &entry.version,
            Arc::new(move || {
                let callback = Python::attach(|py| {
                    let result = factory.bind(py).call0().and_then(|model| {
                        require_callable(&model, "evaluator factory return")?;
                        Ok(model.unbind())
                    });
                    match result {
                        Ok(callback) => Some(callback),
                        Err(error) => {
                            // The native plain factory cannot return Result. Keep the original
                            // failure; the adapter and poll never claim success.
                            let _ = callback_error::<()>(&factory_errors, error);
                            None
                        }
                    }
                });
                Box::new(PythonEvaluator {
                    callback,
                    errors: factory_errors.clone(),
                })
            }),
        )
    }
}

/// Register one selected sampler; the factory receives the copied sampling policy and the captured
/// inputs.
fn add_sampler(
    py: Python<'_>,
    registry: &mut ProjectionSamplerRegistry,
    id: &str,
    entry: &FactoryEntry,
    errors: &XRayErrors,
    maximum_seconds: f64,
) -> designopt_xray::Result<()> {
    let factory = entry.factory.clone_ref(py);
    let factory_errors = errors.clone();
    if let Some(inputs) = &entry.inputs {
        registry.register_with_inputs(
            id,
            &entry.version,
            inputs.provider(py, errors),
            Arc::new(move |policy, snapshot| {
                Python::attach(|py| {
                    let result = super::xray::metadata_to_python(py, policy)
                        .and_then(|policy| {
                            factory.bind(py).call1((
                                policy,
                                PyXRayInputSnapshot {
                                    inner: snapshot.clone(),
                                },
                            ))
                        })
                        .and_then(|model| {
                            require_callable(&model, "sampler factory return")?;
                            Ok(model.unbind())
                        });
                    match result {
                        Ok(callback) => Ok(Box::new(PythonSampler {
                            callback,
                            errors: factory_errors.clone(),
                            maximum_seconds,
                        })
                            as Box<dyn designopt_xray::ProjectionSampler + Send>),
                        Err(error) => callback_error(&factory_errors, error),
                    }
                })
            }),
        )
    } else {
        registry.register(
            id,
            &entry.version,
            Arc::new(move |policy| {
                Python::attach(|py| {
                    let result = super::xray::metadata_to_python(py, policy)
                        .and_then(|policy| factory.bind(py).call1((policy,)))
                        .and_then(|model| {
                            require_callable(&model, "sampler factory return")?;
                            Ok(model.unbind())
                        });
                    match result {
                        Ok(callback) => Ok(Box::new(PythonSampler {
                            callback,
                            errors: factory_errors.clone(),
                            maximum_seconds,
                        })
                            as Box<dyn designopt_xray::ProjectionSampler + Send>),
                        Err(error) => callback_error(&factory_errors, error),
                    }
                })
            }),
        )
    }
}

/// Require a callable at each executable boundary; a data-only declaration never becomes executable
/// code.
fn require_callable(value: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if !value.is_callable() {
        return Err(PyTypeError::new_err(format!("{name} must be callable")));
    }
    Ok(())
}

/// Python factories that construct X-Ray evaluators and samplers on a background worker.
///
/// A factory runs on the worker thread and must construct an independent model there. It must not
/// return or capture a `Surrogate`, because that native object cannot move between threads. An
/// input-aware factory receives the exact copied input snapshot of the submission. The built-in
/// "uniform" and "latin-hypercube" samplers need no registration. `XRayEvaluatorRegistry[T]`
/// returns the class itself, so type hints can name a metadata type.
///
/// The constructor takes no parameters and returns an empty registry.
#[pyclass(name = "XRayEvaluatorRegistry", unsendable, module = "designoptrs")]
pub(super) struct PyXRayEvaluatorRegistry {
    evaluators: BTreeMap<String, FactoryEntry>,
    samplers: BTreeMap<String, FactoryEntry>,
}

impl PyXRayEvaluatorRegistry {
    /// Build only the selected entries, so an unrelated input provider cannot add work or fail a
    /// submitted job.
    fn build(
        &self,
        py: Python<'_>,
        config: &XRayConfig,
        errors: &XRayErrors,
    ) -> PyResult<EvaluatorRegistry> {
        let mut registry = EvaluatorRegistry::default();
        if config.sample_data.is_some() {
            return Ok(registry);
        }
        if let Some(entry) = self.evaluators.get(&config.evaluator_id) {
            let result = add_evaluator(py, &mut registry, &config.evaluator_id, entry, errors);
            take_error(errors)?;
            result.map_err(xray_error)?;
        }
        if let Some(entry) = self.samplers.get(&config.projection_sampling.id) {
            let result = add_sampler(
                py,
                &mut registry.samplers,
                &config.projection_sampling.id,
                entry,
                errors,
                config.limits.maximum_wall_time_seconds,
            );
            take_error(errors)?;
            result.map_err(xray_error)?;
        }
        Ok(registry)
    }

    /// Bind the live input observers to the original session in one step, then return a copied job
    /// domain.
    fn bind(&self, py: Python<'_>, session: &Py<PyXRaySession>) -> PyResult<XRayDomain> {
        let (mut domain, errors) = {
            let session = session.borrow(py);
            take_error(&session.errors)?;
            (session.inner.domain.clone(), session.errors.clone())
        };
        let identity = domain.identity().to_owned();
        let revision = domain.revision();
        let registry = self.build(py, domain.config(), &errors)?;
        let result = registry.bind_domain(&mut domain);
        take_error(&errors)?;
        result.map_err(xray_error)?;
        let mut session = session.borrow_mut(py);
        if session.inner.domain.identity() != identity
            || session.inner.domain.revision() != revision
        {
            return Err(PyRuntimeError::new_err(
                "XRay session configuration changed while binding registry input declarations",
            ));
        }
        if let Some(inputs) = self
            .evaluators
            .get(&domain.config().evaluator_id)
            .and_then(|entry| entry.inputs.as_ref())
        {
            session.evaluator_binder = Some(inputs.binder(py));
        }
        if domain.config().projection_sampling.is_builtin() {
            session.sampler_binder = None;
        } else if let Some(inputs) = self
            .samplers
            .get(&domain.config().projection_sampling.id)
            .and_then(|entry| entry.inputs.as_ref())
        {
            session.sampler_binder = Some(inputs.binder(py));
        }
        session.inner.domain = domain.clone();
        Ok(domain)
    }
}

#[pymethods]
impl PyXRayEvaluatorRegistry {
    /// Return the class itself for `XRayEvaluatorRegistry[T]`.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Create an empty registry.
    #[new]
    fn new() -> Self {
        Self {
            evaluators: BTreeMap::new(),
            samplers: BTreeMap::new(),
        }
    }

    /// Register an evaluator factory under a unique ID.
    ///
    /// Parameters:
    /// - `id` (str): the evaluator ID that a domain configuration names.
    /// - `version` (str): the evaluator version.
    /// - `factory` (callable): `factory() -> evaluator`, or `factory(snapshot) -> evaluator` with
    ///   `inputs`. The evaluator has the protocol of `compute_xray_projections`.
    /// - `inputs` (callable or None): `inputs() -> XRayInputSnapshot`, the declared inputs of the
    ///   model. Default None.
    ///
    /// Raises `TypeError` for an argument that is not callable, and `ValueError` for a blank or
    /// repeated ID or a blank version.
    #[pyo3(signature = (id, version, factory, *, inputs=None))]
    fn register_evaluator_factory(
        &mut self,
        py: Python<'_>,
        id: String,
        version: String,
        factory: Bound<'_, PyAny>,
        inputs: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        require_callable(&factory, "evaluator factory")?;
        if let Some(inputs) = &inputs {
            require_callable(inputs, "input provider")?;
        }
        if self.evaluators.contains_key(&id) {
            return Err(PyValueError::new_err("evaluator ID must be unique"));
        }
        let entry = FactoryEntry {
            version,
            factory: factory.unbind(),
            inputs: inputs.map(|provider| InputDeclaration::Explicit {
                provider: provider.unbind(),
            }),
        };
        let errors = new_errors();
        let result = add_evaluator(py, &mut EvaluatorRegistry::default(), &id, &entry, &errors);
        take_error(&errors)?;
        result.map_err(xray_error)?;
        self.evaluators.insert(id, entry);
        Ok(())
    }

    /// Register a custom sampler factory under a unique ID.
    ///
    /// Parameters:
    /// - `id`, `version` (str): the sampler ID that a domain configuration names, and its version.
    /// - `factory` (callable): `factory(policy) -> sampler`, or `factory(policy, snapshot) ->
    ///   sampler` with `inputs`. `policy` is the sampling policy of the configuration as a
    ///   dictionary. The sampler has the protocol described on `XRaySamplingOutcome`.
    /// - `inputs` (callable or None): `inputs() -> XRayInputSnapshot`. Default None.
    ///
    /// Raises `TypeError` for an argument that is not callable, and `ValueError` for a blank,
    /// built-in, or repeated ID or a blank version.
    #[pyo3(signature = (id, version, factory, *, inputs=None))]
    fn register_sampler_factory(
        &mut self,
        py: Python<'_>,
        id: String,
        version: String,
        factory: Bound<'_, PyAny>,
        inputs: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        require_callable(&factory, "sampler factory")?;
        if let Some(inputs) = &inputs {
            require_callable(inputs, "input provider")?;
        }
        if self.samplers.contains_key(&id) {
            return Err(PyValueError::new_err("sampler ID must be unique"));
        }
        let entry = FactoryEntry {
            version,
            factory: factory.unbind(),
            inputs: inputs.map(|provider| InputDeclaration::Explicit {
                provider: provider.unbind(),
            }),
        };
        let errors = new_errors();
        let result = add_sampler(
            py,
            &mut ProjectionSamplerRegistry::default(),
            &id,
            &entry,
            &errors,
            1.0,
        );
        take_error(&errors)?;
        result.map_err(xray_error)?;
        self.samplers.insert(id, entry);
        Ok(())
    }

    /// The registered evaluator `(id, version)` pairs, in name order. No model is constructed.
    #[getter]
    fn models(&self) -> Vec<(String, String)> {
        self.evaluators
            .iter()
            .map(|(id, entry)| (id.clone(), entry.version.clone()))
            .collect()
    }

    /// The registered sampler `(id, version)` pairs and the built-in "uniform" and
    /// "latin-hypercube" policies, in name order.
    #[getter]
    fn sampler_policies(&self) -> Vec<(String, String)> {
        let mut policies = vec![
            ("uniform".into(), "1".into()),
            ("latin-hypercube".into(), "1".into()),
        ];
        policies.extend(
            self.samplers
                .iter()
                .map(|(id, entry)| (id.clone(), entry.version.clone())),
        );
        policies.sort_unstable();
        policies
    }

    /// Bind the selected live input declarations to the session; no model is constructed and no
    /// numerical work starts.
    ///
    /// Raises `RuntimeError` when the session configuration changes during the binding.
    fn bind_session(&self, py: Python<'_>, session: Py<PyXRaySession>) -> PyResult<()> {
        self.bind(py, &session).map(|_| ())
    }
}

/// Run one X-Ray calculation in the background, with its own channel for the original Python
/// exceptions.
///
/// The worker uses the factories of an `XRayEvaluatorRegistry`. `poll` returns a checked candidate
/// result; only `XRaySession.commit` installs it, after it checks the live configuration.
/// Cancellation is cooperative: a model call that does not return can keep the worker busy
/// indefinitely. `XRayWorker[T]` returns the class itself, so type hints can name a metadata type.
///
/// The constructor takes no parameters and returns an idle worker; it starts no thread and
/// constructs no model.
#[pyclass(name = "XRayWorker", unsendable, module = "designoptrs")]
pub(super) struct PyXRayWorker {
    inner: XRayWorker,
    errors: Option<XRayErrors>,
    completion_progress: Option<JobProgress>,
}

#[pymethods]
impl PyXRayWorker {
    /// Return the class itself for `XRayWorker[T]`.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Create an idle worker.
    #[new]
    fn new() -> Self {
        Self {
            inner: XRayWorker::default(),
            errors: None,
            completion_progress: None,
        }
    }

    /// Start a background job on a copy of the session domain.
    ///
    /// Parameters:
    /// - `kind` (str): "projections" or "optimization".
    /// - `session` (`XRaySession`): the session whose domain the job copies. A model domain first
    ///   binds the registry inputs to it.
    /// - `registry` (`XRayEvaluatorRegistry`): the factories of the configured evaluator and
    ///   sampler. A stored domain uses none.
    /// - `seed` (int): seed of the job. Default 0.
    ///
    /// Raises:
    /// - `ValueError` for an unknown kind or an invalid work plan.
    /// - `RuntimeError` when a previous job still owns the worker.
    /// - The first exception of an input provider or a factory, unchanged.
    #[pyo3(signature = (kind, session, registry, *, seed=0))]
    fn start(
        &mut self,
        py: Python<'_>,
        kind: &str,
        session: Py<PyXRaySession>,
        registry: &PyXRayEvaluatorRegistry,
        #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    ) -> PyResult<()> {
        let kind = match designopt_core::choice!(kind, ["projections", "optimization"]) {
            Some("projections") => JobKind::Projections,
            Some("optimization") => JobKind::Optimization,
            _ => {
                return Err(PyValueError::new_err(
                    "job kind must be projections or optimization",
                ));
            }
        };
        if self.inner.is_busy() {
            return Err(PyRuntimeError::new_err(
                "a previous calculation still owns the worker",
            ));
        }
        let stored_domain = {
            let session = session.borrow(py);
            session
                .inner
                .domain
                .config()
                .sample_data
                .as_ref()
                .map(|_| session.inner.domain.clone())
        };
        if let Some(domain) = stored_domain {
            self.inner
                .start(kind, &domain, &EvaluatorRegistry::default(), seed)
                .map_err(xray_error)?;
            self.errors = None;
            self.completion_progress = None;
            return Ok(());
        }
        if kind == JobKind::Projections {
            session
                .borrow(py)
                .inner
                .domain
                .config()
                .plan_workload()
                .map_err(xray_error)?;
        }
        let mut domain = registry.bind(py, &session)?;
        let (evaluator_inputs, sampler_inputs) = {
            let session = session.borrow(py);
            (
                session.evaluator_binder.clone(),
                session.sampler_binder.clone(),
            )
        };
        let errors = new_errors();
        // Keep the live shared observers but send their failures to the channel of this job.
        // Input-aware native factories freeze the copied values.
        if let Some(inputs) = evaluator_inputs {
            let result = domain.set_evaluator_input_provider(Some(inputs(&errors)));
            take_error(&errors)?;
            result.map_err(xray_error)?;
        }
        if let Some(inputs) = sampler_inputs {
            let result = domain.set_sampler_input_provider(Some(inputs(&errors)));
            take_error(&errors)?;
            result.map_err(xray_error)?;
        }
        let native_registry = registry.build(py, domain.config(), &errors)?;
        let result = self.inner.start(kind, &domain, &native_registry, seed);
        if let Err(error) = result {
            take_error(&errors)?;
            return Err(xray_error(error));
        }
        // A fast worker may already have failed. Poll owns every asynchronous failure; start must
        // not consume the exception channel of a running job.
        self.errors = Some(errors);
        self.completion_progress = None;
        Ok(())
    }

    /// True while an unfinished or unread job owns this worker, also during a cooperative
    /// cancellation.
    #[getter]
    fn is_busy(&self) -> bool {
        self.inner.is_busy()
    }

    /// The kind of the active job: "projections", "optimization", or "relabel"; None when idle.
    #[getter]
    fn kind(&self) -> Option<&'static str> {
        self.inner.kind().map(|kind| match kind {
            JobKind::Projections => "projections",
            JobKind::Optimization => "optimization",
            JobKind::Relabel => "relabel",
        })
    }

    /// The completed progress of the active job as the dictionary of `compute_xray_projections`, or
    /// None when idle. Unknown sampler prediction work stays None.
    #[getter]
    fn progress<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .progress()
            .map_err(xray_error)?
            .as_ref()
            .map(|value| progress_to_python(py, value))
            .transpose()
    }

    /// The progress at completion after `poll`, also for a failed job; None when there is no report
    /// or the report failed.
    #[getter]
    fn completion_progress<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.completion_progress
            .as_ref()
            .map(|value| progress_to_python(py, value))
            .transpose()
    }

    /// Request a cooperative cancellation. It does not block and does not stop a running Python
    /// model call.
    fn cancel(&self) {
        self.inner.cancel();
    }

    /// Return the complete result without waiting, or None while the job runs or the worker is
    /// idle.
    ///
    /// Returns a `CheckedXRayResult`, or None.
    ///
    /// Raises the first original exception of a Python callback before any native failure, then the
    /// native failure of the job.
    fn poll(&mut self) -> PyResult<Option<PyCheckedXRayResult>> {
        let Some(completion) = self.inner.poll_completion() else {
            return Ok(None);
        };
        // The native worker freezes this report at completion. Its failure is independent of the
        // job result and must not replace the original Python exception.
        self.completion_progress = completion.progress.ok();
        if let Some(errors) = self.errors.take() {
            take_error(&errors)?;
        }
        Ok(Some(PyCheckedXRayResult {
            inner: completion.result.map_err(xray_error)?,
            progress: self.completion_progress.clone(),
        }))
    }
}

/// Register the registry and worker classes; the session classes must be registered first.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyXRayEvaluatorRegistry>()?;
    module.add_class::<PyXRayWorker>()?;
    Ok(())
}
