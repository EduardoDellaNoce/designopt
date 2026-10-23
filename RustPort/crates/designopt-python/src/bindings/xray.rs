//! Bind synchronous native two-variable projections and complete producing configurations.

use super::{PyDesignBox, PyDesignEvaluation, RealArray2, callback_failure, native_error};
use designopt_sso::RequirementSpace;
use designopt_xray::{
    DesignVariable, JobControl, JobProgress, Projection, ProjectionResult, QuantityOfInterest,
    XRayConfig, XRayDomain, XRayError, XRayEvaluation, XRayResourceLimits, compute_projections,
};
use ndarray::ArrayView2;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

/// Retain the first original Python exception across one synchronous operation or native worker job.
pub(super) type XRayErrors = Arc<Mutex<Option<PyErr>>>;

/// Rebind the same live declaration to a distinct operation's exception channel without changing numerical inputs.
pub(super) type InputBinder =
    Arc<dyn Fn(&XRayErrors) -> designopt_xray::InputProvider + Send + Sync>;

/// Start an empty exception channel without imposing thread-safety requirements on synchronous model payloads.
pub(super) fn new_errors() -> XRayErrors {
    Arc::new(Mutex::new(None))
}

/// Retain an original Python failure and return a native callback failure without converting its traceback to text.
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

/// Recover the original callback exception at the Python boundary before translating any native failure.
pub(super) fn take_error(errors: &XRayErrors) -> PyResult<()> {
    let mut slot = errors
        .lock()
        .map_err(|_| PyRuntimeError::new_err("Python exception channel lock poisoned"))?;
    if let Some(error) = slot.take() {
        return Err(error);
    }
    Ok(())
}

/// Copy a native serializable metadata record into independent ordinary Python JSON containers.
pub(super) fn metadata_to_python<'py, T: serde::Serialize>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyAny>> {
    let json =
        serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))?;
    PyModule::import(py, "json")?.call_method1("loads", (json,))
}

/// Preserve native invalid-input, numerical, cooperative-timeout, and file failure categories.
pub(super) fn xray_error(error: XRayError) -> PyErr {
    match error {
        XRayError::Core(error) => native_error(error),
        XRayError::InvalidInput(message) => PyValueError::new_err(message),
        XRayError::Io(message) => PyOSError::new_err(message),
        XRayError::DeadlineExceeded => PyTimeoutError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

/// An immutable checked projection-domain snapshot with a complete native configuration.
///
/// Variables need positive finite outer widths and contained solution intervals.
/// Quantity names define the callback deficit column order. Initial limits are
/// upper zero, lower negative infinity; activation defaults true. Deficit callbacks
/// already own conversion. Use configuration_json/from_json for other metadata,
/// activation, pair order, native solver controls, and resource-limit settings.
#[pyclass(name = "XRayDomain", frozen, module = "designopt_rust")]
pub(super) struct PyXRayDomain {
    pub(super) inner: XRayDomain,
    pub(super) errors: Option<XRayErrors>,
    pub(super) evaluator_binder: Option<InputBinder>,
    pub(super) sampler_binder: Option<InputBinder>,
}

#[pymethods]
impl PyXRayDomain {
    /// Build a native domain from boxes and ordered quantity names; default to every unordered pair.
    #[new]
    #[pyo3(signature = (design_space, solution_box, performance_quantities, *, physical_quantities=None, desired_pairs=None, samples_per_pair=3000, batch_size=10000, requirement_space="omega2", evaluator_id="python-callback", evaluator_version="1"))]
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
        requirement_space: &str,
        evaluator_id: &str,
        evaluator_version: &str,
    ) -> PyResult<Self> {
        let dimension = design_space.inner.dimension();
        if dimension != solution_box.inner.dimension()
            || dimension > XRayResourceLimits::default().maximum_variables
        {
            return Err(PyValueError::new_err(
                "X-Ray boxes need matching dimensions within native resource limits",
            ));
        }
        let variables = (0..dimension)
            .map(|i| {
                DesignVariable::new(
                    format!("x{i}"),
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
        config.requirement_space = match requirement_space {
            "omega0" => RequirementSpace::Omega0,
            "omega1" => RequirementSpace::Omega1,
            "omega2" => RequirementSpace::Omega2,
            "omega3" => RequirementSpace::Omega3,
            _ => {
                return Err(PyValueError::new_err(
                    "requirement_space must be omega0, omega1, omega2, or omega3",
                ));
            }
        };
        Ok(Self {
            inner: XRayDomain::new(config).map_err(xray_error)?,
            errors: None,
            evaluator_binder: None,
            sampler_binder: None,
        })
    }

    /// Deserialize and validate a complete native JSON configuration into a fresh domain identity.
    /// Signed infinite quantity limits use the strings +Infinity and -Infinity.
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

    /// Return complete native configuration JSON, preserving signed infinite limit tokens.
    #[getter]
    fn configuration_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Return preflight row, pair, memory, and output estimates; hard deadlines remain unenforced.
    #[getter]
    fn work_plan<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        work_plan_to_python(
            py,
            &self.inner.config().plan_workload().map_err(xray_error)?,
        )
    }
}

/// Parse positive native XRay resource limits through the strict shared scalar boundary.
pub(super) fn resource_limits(options: Option<&Bound<'_, PyDict>>) -> PyResult<XRayResourceLimits> {
    let mut limits = XRayResourceLimits::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "maximum_variables" => {
                    limits.maximum_variables = super::scalars::checked_extract(&value)?
                }
                "maximum_quantities" => {
                    limits.maximum_quantities = super::scalars::checked_extract(&value)?
                }
                "maximum_pairs" => limits.maximum_pairs = super::scalars::checked_extract(&value)?,
                "maximum_samples_per_pair" => {
                    limits.maximum_samples_per_pair = super::scalars::checked_extract(&value)?
                }
                "maximum_total_evaluations" => {
                    limits.maximum_total_evaluations = super::scalars::checked_extract(&value)?
                }
                "maximum_memory_bytes" => {
                    limits.maximum_memory_bytes = super::scalars::checked_extract(&value)?
                }
                "maximum_output_rows" => {
                    limits.maximum_output_rows = super::scalars::checked_extract(&value)?
                }
                "maximum_output_bytes" => {
                    limits.maximum_output_bytes = super::scalars::checked_extract(&value)?
                }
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

/// Optional raw channels accompany already converted native deficit evidence.
#[pyclass(name = "XRayEvaluation", frozen, module = "designopt_rust")]
pub(super) struct PyXRayEvaluation {
    pub(super) inner: XRayEvaluation,
}

#[pymethods]
impl PyXRayEvaluation {
    /// Copy optional sample-major raw measures; the engine validates their row and column alignment.
    #[new]
    #[pyo3(signature = (evaluation, *, performance_measure=None, physical_measure=None))]
    fn new(
        evaluation: &PyDesignEvaluation,
        performance_measure: Option<RealArray2>,
        physical_measure: Option<RealArray2>,
    ) -> Self {
        Self {
            inner: XRayEvaluation {
                evaluation: evaluation.inner.clone(),
                performance_measure: performance_measure.map(|array| array.0),
                physical_measure: physical_measure.map(|array| array.0),
            },
        }
    }
}

/// Copy bounded preflight work, including the explicit inability to enforce a hard model-call deadline.
pub(super) fn work_plan_to_python<'py>(
    py: Python<'py>,
    plan: &designopt_xray::XRayWorkPlan,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("pairs", &plan.pairs)?;
    item.set_item("samples_per_pair", plan.samples_per_pair)?;
    item.set_item("sample_count", plan.sample_count)?;
    item.set_item("evaluation_count", plan.evaluation_count)?;
    item.set_item("memory_estimate_bytes", plan.memory_estimate_bytes)?;
    item.set_item("export_byte_estimate", plan.export_byte_estimate)?;
    item.set_item("hard_deadline_enforced", plan.hard_deadline_enforced)?;
    Ok(item)
}

/// Copy one projection's aligned raw/effective deficits, optional measures, labels, and markers.
pub(super) fn projection_to_python<'py>(
    py: Python<'py>,
    projection: &Projection,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("pair", projection.pair)?;
    item.set_item("samples", projection.samples.to_owned().into_pyarray(py))?;
    item.set_item(
        "performance_deficit",
        projection.performance_deficit.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "physical_deficit",
        projection.physical_deficit.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "raw_performance_deficit",
        projection
            .raw_performance_deficit
            .to_owned()
            .into_pyarray(py),
    )?;
    item.set_item(
        "raw_physical_deficit",
        projection.raw_physical_deficit.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "performance_measure",
        projection
            .performance_measure
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "physical_measure",
        projection
            .physical_measure
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("score", projection.score.to_owned().into_pyarray(py))?;
    item.set_item(
        "is_good_performance",
        projection.is_good_performance.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "is_physically_feasible",
        projection
            .is_physically_feasible
            .to_owned()
            .into_pyarray(py),
    )?;
    item.set_item(
        "is_acceptable",
        projection.is_acceptable.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "is_useful",
        projection.is_useful.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "model_rejected",
        projection.model_rejected.to_owned().into_pyarray(py),
    )?;
    item.set_item("violated_requirement", &projection.violated_requirement)?;
    Ok(item)
}

/// Compute complete synchronous two-variable sections using the native headless engine.
///
/// Evaluator receives copied finite sample rows and returns DesignEvaluation or
/// XRayEvaluation with the declared column schema. Projected coordinates span the
/// outer box; other coordinates stay in the selected solution box. Return copied
/// projection channels, native work estimates, completed counts, seed, and producing
/// configuration. Cancellation/deadline/model failure returns no partial result.
/// The elapsed-time limit is cooperative and cannot interrupt a running callback.
/// It must not exceed the configured native resource limit. Sampling is evidence,
/// not certification of unsampled designs. No GUI or background thread is started.
#[pyfunction(signature = (domain, evaluator, *, seed=0, maximum_seconds=None))]
fn compute_xray_projections<'py>(
    py: Python<'py>,
    domain: &PyXRayDomain,
    evaluator: Bound<'py, PyAny>,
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

/// Copy every native producing declaration and sampling diagnostic without replacing unavailable predictor work.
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
    Ok(item)
}

/// Copy actual completed progress and separately optional sampler prediction work from the native control.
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

/// Register checked headless study snapshots and complete synchronous projection computation.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyXRayDomain>()?;
    module.add_class::<PyXRayEvaluation>()?;
    module.add_function(wrap_pyfunction!(compute_xray_projections, module)?)?;
    Ok(())
}
