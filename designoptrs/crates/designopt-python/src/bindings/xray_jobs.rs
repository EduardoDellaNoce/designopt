//! Construct explicit worker-owned Python collaborators and retain native job provenance and original failures.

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

/// Retain an explicit worker factory and an optional live provider of copied native input declarations.
struct FactoryEntry {
    version: String,
    factory: Py<PyAny>,
    inputs: Option<InputDeclaration>,
}

/// Register one selected evaluator without constructing its numerical model on the submitting thread.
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
                            // The native plain factory cannot return Result. Keep the
                            // original failure; the adapter and poll never claim success.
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

/// Register one selected sampler, copying its native policy and captured inputs into worker factory arguments.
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

/// Require an explicit callable at each executable boundary; data-only declarations never become executable code.
fn require_callable(value: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if !value.is_callable() {
        return Err(PyTypeError::new_err(format!("{name} must be callable")));
    }
    Ok(())
}

/// Own explicit Python factories whose returned collaborators are constructed and used on a native worker.
///
/// Factories opt into worker execution. They must construct independent models
/// there. They must not return or capture a native unsendable Surrogate instance.
/// Input-aware factories receive the exact copied native submission snapshot.
#[pyclass(name = "XRayEvaluatorRegistry", unsendable, module = "designoptrs")]
pub(super) struct PyXRayEvaluatorRegistry {
    evaluators: BTreeMap<String, FactoryEntry>,
    samplers: BTreeMap<String, FactoryEntry>,
}

impl PyXRayEvaluatorRegistry {
    /// Build only selected native entries, so unrelated input providers cannot add work or fail a submitted job.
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

    /// Atomically bind native live observers to the original session before returning a copied job domain.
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
    /// Support type-only metadata parameterization while retaining one native runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Create an empty explicit worker-factory registry; native uniform and Latin-hypercube samplers remain available.
    #[new]
    fn new() -> Self {
        Self {
            evaluators: BTreeMap::new(),
            samplers: BTreeMap::new(),
        }
    }

    /// Register a unique evaluator factory; optional inputs()->XRayInputSnapshot selects factory(snapshot) instead of factory().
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

    /// Register a custom sampler `factory(policy[,snapshot])`; its returned sampler receives copied native callback arguments.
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

    /// Return registered evaluator IDs and versions in deterministic name order without constructing models.
    #[getter]
    fn models(&self) -> Vec<(String, String)> {
        self.evaluators
            .iter()
            .map(|(id, entry)| (id.clone(), entry.version.clone()))
            .collect()
    }

    /// Return registered custom sampler IDs and versions plus the two reserved native sampling policies.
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

    /// Bind selected live declarations to the original session without constructing models or starting numerical work.
    fn bind_session(&self, py: Python<'_>, session: Py<PyXRaySession>) -> PyResult<()> {
        self.bind(py, &session).map(|_| ())
    }
}

/// Own one native background calculation and its separate channel for original Python exceptions.
///
/// Workers use explicit registered factories. Cancellation is cooperative. A
/// model call that does not return can keep this worker busy indefinitely.
/// Poll returns a checked native candidate. Only a separate session commit can
/// install that candidate after checking the original live configuration.
#[pyclass(name = "XRayWorker", unsendable, module = "designoptrs")]
pub(super) struct PyXRayWorker {
    inner: XRayWorker,
    errors: Option<XRayErrors>,
    completion_progress: Option<JobProgress>,
}

#[pymethods]
impl PyXRayWorker {
    /// Support type-only metadata parameterization while retaining one native runtime class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Create an idle native worker without starting threads or constructing model instances.
    #[new]
    fn new() -> Self {
        Self {
            inner: XRayWorker::default(),
            errors: None,
            completion_progress: None,
        }
    }

    /// Start a projection or optimization job using explicit worker-owned factories and exact captured native declarations.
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
        // Preserve live shared observers while moving their failures into this
        // job's channel. Input-aware native factories freeze the copied values.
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
        // A fast worker may already have failed. Poll owns every asynchronous
        // failure; start must not consume a running job's exception channel.
        self.errors = Some(errors);
        self.completion_progress = None;
        Ok(())
    }

    /// Return whether an unfinished or unread native job still owns this worker, including cooperative cancellation.
    #[getter]
    fn is_busy(&self) -> bool {
        self.inner.is_busy()
    }

    /// Return the active native operation, or None when no job owns this worker.
    #[getter]
    fn kind(&self) -> Option<&'static str> {
        self.inner.kind().map(|kind| match kind {
            JobKind::Projections => "projections",
            JobKind::Optimization => "optimization",
            JobKind::Relabel => "relabel",
        })
    }

    /// Return actual completed progress, or None when idle; unknown sampler predictor work remains None.
    #[getter]
    fn progress<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .progress()
            .map_err(xray_error)?
            .as_ref()
            .map(|value| progress_to_python(py, value))
            .transpose()
    }

    /// Return native completion-time work after poll, including a failed job; None means no report or an independent progress error.
    #[getter]
    fn completion_progress<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.completion_progress
            .as_ref()
            .map(|value| progress_to_python(py, value))
            .transpose()
    }

    /// Request native cooperative cancellation without blocking or claiming that a current Python model call has stopped.
    fn cancel(&self) {
        self.inner.cancel();
    }

    /// Read one complete native result without waiting; return None while busy or idle and preserve original worker PyErr.
    /// A failed Python callback raises its first original exception before any native failure is translated.
    fn poll(&mut self) -> PyResult<Option<PyCheckedXRayResult>> {
        let Some(completion) = self.inner.poll_completion() else {
            return Ok(None);
        };
        // The native worker freezes this report at completion. Its failure is
        // independent of the job result and must not replace the original PyErr.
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

/// Register complete explicit-factory and native-worker classes after the session module has been registered.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyXRayEvaluatorRegistry>()?;
    module.add_class::<PyXRayWorker>()?;
    Ok(())
}
