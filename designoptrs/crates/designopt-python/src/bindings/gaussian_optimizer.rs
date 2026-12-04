//! Gaussian-process surrogate options, custom covariance optimizers, and custom selection losses.

use super::scalars::checked_extract;
use super::surrogate::{NativeSurrogate, PySurrogate};
use super::{RealArray1, callback_failure, native_error};
use designopt_core::choice_names::unknown_choice;
use designopt_surrogate::{
    GaussianCovarianceOptimizerDiagnostics, GaussianCovarianceProblem, GaussianCovarianceSolution,
    GaussianLogParameter, GaussianOptimizerStatus,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Copy the meaning of one log-parameter and its zero-based length-scale coordinate; noise has no coordinate.
fn coordinate_result<'py>(
    py: Python<'py>,
    value: GaussianLogParameter,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    match value {
        GaussianLogParameter::LengthScale { coordinate } => {
            result.set_item("kind", "length-scale")?;
            result.set_item("coordinate", coordinate)?;
        }
        GaussianLogParameter::RationalQuadraticShape => {
            result.set_item("kind", "rational-quadratic-shape")?;
            result.set_item("coordinate", py.None())?;
        }
        GaussianLogParameter::SignalStandardDeviation => {
            result.set_item("kind", "signal-standard-deviation")?;
            result.set_item("coordinate", py.None())?;
        }
        GaussianLogParameter::NoiseStandardDeviationOffset => {
            result.set_item("kind", "noise-standard-deviation-offset")?;
            result.set_item("coordinate", py.None())?;
        }
    }
    Ok(result)
}

/// Copy one optimization start and its controls for the Python optimizer; the objective stays native.
fn problem_controls<'py>(
    py: Python<'py>,
    problem: &GaussianCovarianceProblem<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("initial", problem.initial.to_owned().into_pyarray(py))?;
    result.set_item(
        "noise_standard_deviation_lower_bound",
        problem.noise_standard_deviation_lower_bound,
    )?;
    result.set_item("analytic_gradient", problem.analytic_gradient)?;
    let coordinates = PyList::empty(py);
    for &coordinate in problem.coordinates {
        coordinates.append(coordinate_result(py, coordinate)?)?;
    }
    result.set_item("coordinates", coordinates)?;
    result.set_item("start_index", problem.start_index)?;
    result.set_item("start_count", problem.start_count)?;
    result.set_item("maximum_iterations", problem.maximum_iterations)?;
    result.set_item("step_tolerance", problem.step_tolerance)?;
    Ok(result)
}

/// Parse the report of a covariance optimizer: `status` and the optional `log_parameters`,
/// `reported_objective`, `reported_objective_calls`, `iterations`, and `message`. A missing value stays None,
/// not zero.
fn solution_from_python(dictionary: &Bound<'_, PyDict>) -> PyResult<GaussianCovarianceSolution> {
    let status = dictionary
        .get_item("status")?
        .ok_or_else(|| PyValueError::new_err("Gaussian optimizer report requires status"))?;
    let status = match designopt_core::choice!(
        status.extract::<String>()?.as_str(),
        ["converged", "line-search-stopped", "nonconverged"]
    ) {
        Some("converged") => GaussianOptimizerStatus::Converged,
        Some("line-search-stopped") => GaussianOptimizerStatus::LineSearchStopped,
        Some("nonconverged") => GaussianOptimizerStatus::Nonconverged,
        _ => {
            return Err(PyValueError::new_err(
                "Gaussian optimizer status must be converged, line_search_stopped, or nonconverged",
            ));
        }
    };
    let mut result = GaussianCovarianceSolution {
        status,
        log_parameters: None,
        reported_objective: None,
        reported_objective_calls: None,
        iterations: None,
        message: None,
    };
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "status" => {}
            "log_parameters" => {
                result.log_parameters = if value.is_none() {
                    None
                } else {
                    Some(value.extract::<RealArray1>()?.0)
                }
            }
            "reported_objective" => result.reported_objective = checked_extract(&value)?,
            "reported_objective_calls" => {
                result.reported_objective_calls = checked_extract(&value)?
            }
            "iterations" => result.iterations = checked_extract(&value)?,
            "message" => result.message = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown Gaussian optimizer report field: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Run one Python covariance optimizer: a direct report, or a generator that requests likelihood values.
///
/// The generator yields a log-parameter vector and receives the negative log-likelihood, or yields
/// `{"parameters": vector, "gradient": True}` and receives `{"value", "gradient"}`. The likelihood is a
/// native borrow, so it never reaches Python.
fn optimize(
    py: Python<'_>,
    callback: &Py<PyAny>,
    problem: &mut GaussianCovarianceProblem<'_>,
) -> PyResult<GaussianCovarianceSolution> {
    let optimizer = callback.call1(py, (problem_controls(py, problem)?,))?;
    if let Ok(report) = optimizer.bind(py).cast::<PyDict>() {
        return solution_from_python(report);
    }
    let mut request = optimizer.call_method0(py, "__next__");
    loop {
        let parameters = match request {
            Ok(parameters) => parameters,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                let report = error.value(py).getattr("value")?;
                return solution_from_python(report.cast::<PyDict>()?);
            }
            Err(error) => return Err(error),
        };
        if let Ok(query) = parameters.bind(py).cast::<PyDict>() {
            for (key, _) in query {
                if !matches!(key.extract::<String>()?.as_str(), "parameters" | "gradient") {
                    return Err(PyValueError::new_err(
                        "unknown Gaussian optimizer query field",
                    ));
                }
            }
            let point = query
                .get_item("parameters")?
                .ok_or_else(|| PyValueError::new_err("gradient query requires parameters"))?
                .extract::<RealArray1>()?;
            let value = problem
                .objective
                .evaluate(point.as_array())
                .map_err(native_error)?;
            let wants_gradient = query
                .get_item("gradient")?
                .map(|flag| checked_extract::<bool>(&flag))
                .transpose()?
                .unwrap_or(false);
            let response = PyDict::new(py);
            response.set_item("value", value)?;
            response.set_item(
                "gradient",
                if wants_gradient {
                    problem
                        .objective
                        .gradient(point.as_array())
                        .map_err(native_error)?
                        .map(|g| g.into_pyarray(py))
                } else {
                    None
                },
            )?;
            request = optimizer.call_method1(py, "send", (response,));
        } else {
            let parameters = parameters.extract::<RealArray1>(py)?;
            let value = problem
                .objective
                .evaluate(parameters.as_array())
                .map_err(native_error)?;
            request = optimizer.call_method1(py, "send", (value,));
        }
    }
}

/// Return a copy of a Gaussian-process `Surrogate` whose next fits use a custom covariance optimizer.
///
/// `optimizer(problem)` receives a dict with `initial` (the start, in log-parameters),
/// `noise_standard_deviation_lower_bound`, `analytic_gradient`, `coordinates`, `start_index`, `start_count`,
/// `maximum_iterations`, and `step_tolerance`. It returns a report dict `{status, log_parameters, ...}` with
/// `status` "converged", "line-search-stopped", or "nonconverged", or a generator that yields log-parameter
/// vectors (or `{"parameters", "gradient"}` dicts) and receives the negative log-likelihood. None restores
/// the built-in optimizer. The native fit keeps the likelihood, the bounds, the multistart checks, the
/// numerical rejection, and the fallback policy. The copy keeps the last successful fit of `model`. Raises
/// `TypeError` when `optimizer` is not callable, and `ValueError` for a surrogate that is not a Gaussian
/// process.
#[pyfunction]
#[pyo3(signature=(model, optimizer=None, *, name="python_covariance_optimizer"))]
fn with_gaussian_covariance_optimizer(
    model: &PySurrogate,
    optimizer: Option<Py<PyAny>>,
    name: &str,
) -> PyResult<PySurrogate> {
    Python::attach(|py| {
        if optimizer
            .as_ref()
            .is_some_and(|callback| !callback.bind(py).is_callable())
        {
            return Err(PyTypeError::new_err("optimizer must be callable"));
        }
        Ok(())
    })?;
    let NativeSurrogate::Gaussian(gaussian) = &model.inner else {
        return Err(PyValueError::new_err(
            "covariance optimizer requires a gaussian_process surrogate",
        ));
    };
    let errors = model.errors.clone();
    let gaussian = if let Some(optimizer) = optimizer {
        let failures = errors.clone();
        (**gaussian)
            .clone()
            .with_covariance_optimizer(name, move |problem: &mut GaussianCovarianceProblem<'_>| {
                let result = Python::attach(|py| optimize(py, &optimizer, problem));
                match result {
                    Ok(value) => Ok(value),
                    Err(error) => callback_failure(&failures, error),
                }
            })
            .map_err(native_error)?
    } else {
        (**gaussian).clone().use_builtin_covariance_optimizer()
    };
    Ok(PySurrogate::from_native(
        NativeSurrogate::Gaussian(Box::new(gaussian)),
        errors,
    ))
}

/// Copy the reported status and values of a custom optimizer, separate from the native objective counts.
fn solution_result<'py>(
    py: Python<'py>,
    record: &GaussianCovarianceSolution,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "status",
        match record.status {
            GaussianOptimizerStatus::Converged => "converged",
            GaussianOptimizerStatus::LineSearchStopped => "line-search-stopped",
            GaussianOptimizerStatus::Nonconverged => "nonconverged",
        },
    )?;
    result.set_item(
        "log_parameters",
        record
            .log_parameters
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item("reported_objective", record.reported_objective)?;
    result.set_item("reported_objective_calls", record.reported_objective_calls)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("message", &record.message)?;
    Ok(result)
}

/// Copy the custom optimizer diagnostics.
///
/// Reported counts are not taken as measured work, and absent values stay None.
pub(super) fn diagnostics_result<'py>(
    py: Python<'py>,
    record: &GaussianCovarianceOptimizerDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("name", &record.name)?;
    let coordinates = PyList::empty(py);
    for &coordinate in &record.coordinates {
        coordinates.append(coordinate_result(py, coordinate)?)?;
    }
    result.set_item("coordinates", coordinates)?;
    let trials = PyList::empty(py);
    for record in &record.trials {
        let item = PyDict::new(py);
        item.set_item("start_index", record.start_index)?;
        item.set_item(
            "initial_log_parameters",
            record.initial_log_parameters.to_owned().into_pyarray(py),
        )?;
        item.set_item("solution", solution_result(py, &record.solution)?)?;
        item.set_item("actual_objective_calls", record.actual_objective_calls)?;
        item.set_item("actual_gradient_calls", record.actual_gradient_calls)?;
        item.set_item("accepted", record.accepted)?;
        item.set_item("recomputed_objective", record.recomputed_objective)?;
        item.set_item("numerical_rejection", &record.numerical_rejection)?;
        trials.append(item)?;
    }
    result.set_item("trials", trials)?;
    result.set_item("accepted_start", record.accepted_start)?;
    result.set_item("actual_optimizer_calls", record.actual_optimizer_calls)?;
    result.set_item("actual_objective_calls", record.actual_objective_calls)?;
    result.set_item("actual_gradient_calls", record.actual_gradient_calls)?;
    result.set_item("validated_candidates", record.validated_candidates)?;
    Ok(result)
}

/// Register the Gaussian-process customization bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        with_gaussian_covariance_optimizer,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(with_gaussian_selection_loss, module)?)?;
    Ok(())
}

/// The covariance (kernel) family names.
const KERNEL_NAMES: &[&str] = &[
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
];
/// The trend (basis) family names.
const BASIS_NAMES: &[&str] = &["zero", "constant", "linear", "quadratic"];
/// The text values of `optimize_hyperparameters`: the whole selections (`all`, `auto`, `none`, `off`) and the
/// continuous settings. The names match under the rule of `designopt_core::choice_names`, so `LENGTH-SCALE`
/// selects `length_scale`.
const OPTIMIZATION_NAMES: &[&str] = &[
    "all",
    "auto",
    "none",
    "off",
    "length_scale",
    "signal",
    "noise",
    "shape",
];

/// Parse a kernel family name; an unknown name raises `ValueError`.
pub(super) fn kernel(value: &Bound<'_, PyAny>) -> PyResult<designopt_surrogate::GaussianKernel> {
    use designopt_surrogate::GaussianKernel as K;
    let text = value.extract::<String>()?;
    match designopt_core::choice!(text.as_str(), KERNEL_NAMES) {
        Some("squared_exponential") => Ok(K::SquaredExponential),
        Some("exponential") => Ok(K::Exponential),
        Some("matern32") => Ok(K::Matern32),
        Some("matern52") => Ok(K::Matern52),
        Some("rational_quadratic") => Ok(K::RationalQuadratic),
        _ => Err(PyValueError::new_err(unknown_choice(
            "Gaussian kernel",
            &text,
            KERNEL_NAMES,
        ))),
    }
}

/// Parse a basis family name. "quadratic" holds pure squares and no cross products.
pub(super) fn basis(value: &Bound<'_, PyAny>) -> PyResult<designopt_surrogate::GaussianBasis> {
    use designopt_surrogate::GaussianBasis as B;
    let text = value.extract::<String>()?;
    match designopt_core::choice!(text.as_str(), BASIS_NAMES) {
        Some("zero") => Ok(B::Zero),
        Some("constant") => Ok(B::Constant),
        Some("linear") => Ok(B::Linear),
        Some("quadratic") => Ok(B::Quadratic),
        _ => Err(PyValueError::new_err(unknown_choice(
            "Gaussian mean basis",
            &text,
            BASIS_NAMES,
        ))),
    }
}

/// Parse a length scale: a scalar or one value per coordinate. None and an empty vector select a start from
/// the data.
fn lengths(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    Ok(super::scalar_or_vector(
        Some(value.extract::<super::RealArrayDyn>()?),
        "length_scales",
    )?
    .expect("supplied lengths")
    .to_vec())
}

/// Parse `optimize_hyperparameters`: a Boolean, a whole selection name, or continuous setting names.
///
/// Discrete choices (kernel and basis families) need the candidate options instead.
fn optimization(
    value: &Bound<'_, PyAny>,
    options: &mut designopt_surrogate::GaussianProcessOptions,
) -> PyResult<()> {
    if let Ok(flag) = checked_extract::<bool>(value) {
        options.optimize_hyperparameters = flag;
        return Ok(());
    }
    let names = if let Ok(name) = value.extract::<String>() {
        vec![name]
    } else {
        value.extract::<Vec<String>>()?
    };
    options.optimize_hyperparameters = true;
    options.optimize_length_scales = false;
    options.optimize_signal = false;
    options.optimize_noise = false;
    options.optimize_shape = false;
    for name in names {
        match designopt_core::choice!(name.as_str(), OPTIMIZATION_NAMES) {
            Some("all" | "auto") => {
                options.optimize_length_scales = true;
                options.optimize_signal = true;
                options.optimize_noise = true;
                options.optimize_shape = true;
            }
            Some("none" | "off") => {}
            Some("length_scale") => options.optimize_length_scales = true,
            Some("signal") => options.optimize_signal = true,
            Some("noise") => options.optimize_noise = true,
            Some("shape") => options.optimize_shape = true,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "{}; continuous optimization changes only these settings, so use kernel_candidates or basis_candidates for family choices",
                    unknown_choice("optimize_hyperparameters", &name, OPTIMIZATION_NAMES)
                )));
            }
        }
    }
    Ok(())
}

/// Parse the fallback fit options.
///
/// A fallback cannot override the standardization or the recovery policy, and cannot nest.
fn fallback(
    dictionary: &Bound<'_, PyDict>,
) -> PyResult<designopt_surrogate::GaussianFallbackOptions> {
    let mut result = designopt_surrogate::GaussianFallbackOptions::default();
    for (key, value) in dictionary {
        let name = key.extract::<String>()?;
        match name.as_str() {
            "kernel" => result.kernel = kernel(&value)?,
            "basis" => result.basis = basis(&value)?,
            "length_scales" => result.length_scales = lengths(&value)?,
            "signal_standard_deviation" => {
                result.signal_standard_deviation = checked_extract(&value)?
            }
            "noise_standard_deviation" => {
                result.noise_standard_deviation = checked_extract(&value)?
            }
            "noise_standard_deviation_lower_bound" => {
                result.noise_standard_deviation_lower_bound = checked_extract(&value)?
            }
            "rational_quadratic_alpha" => {
                result.rational_quadratic_alpha = checked_extract(&value)?
            }
            "optimize_hyperparameters" => {
                let mut flags = designopt_surrogate::GaussianProcessOptions::default();
                optimization(&value, &mut flags)?;
                result.optimize_hyperparameters = flags.optimize_hyperparameters;
                result.optimize_length_scales = flags.optimize_length_scales;
                result.optimize_signal = flags.optimize_signal;
                result.optimize_noise = flags.optimize_noise;
                result.optimize_shape = flags.optimize_shape;
            }
            "optimize_length_scales" => result.optimize_length_scales = checked_extract(&value)?,
            "optimize_signal" => result.optimize_signal = checked_extract(&value)?,
            "optimize_noise" => result.optimize_noise = checked_extract(&value)?,
            "optimize_shape" => result.optimize_shape = checked_extract(&value)?,
            "optimizer_starts" => result.optimizer_starts = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown or nonrecursive Gaussian fallback option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Create a Gaussian-process surrogate from an options dictionary; an unknown key raises `ValueError`.
pub(super) fn construct_model(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<NativeSurrogate> {
    let mut options = designopt_surrogate::GaussianProcessOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name = key.extract::<String>()?;
            match name.as_str() {
                "kernel" => options.kernel = kernel(&value)?,
                "basis" => options.basis = basis(&value)?,
                // A list with a Python callable is installed by the Surrogate constructor instead.
                "kernel_candidates" | "basis_candidates"
                    if super::surrogate::has_callable_entry(&value)? => {}
                "kernel_candidates" => {
                    options.kernel_candidates = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .try_iter()?
                                .map(|v| kernel(&v?))
                                .collect::<PyResult<Vec<_>>>()?,
                        )
                    }
                }
                "basis_candidates" => {
                    options.basis_candidates = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .try_iter()?
                                .map(|v| basis(&v?))
                                .collect::<PyResult<Vec<_>>>()?,
                        )
                    }
                }
                "length_scales" => options.length_scales = lengths(&value)?,
                "signal_standard_deviation" => {
                    options.signal_standard_deviation = checked_extract(&value)?
                }
                "noise_standard_deviation" => {
                    options.noise_standard_deviation = checked_extract(&value)?
                }
                "noise_standard_deviation_lower_bound" => {
                    options.noise_standard_deviation_lower_bound = checked_extract(&value)?
                }
                "rational_quadratic_alpha" => {
                    options.rational_quadratic_alpha = checked_extract(&value)?
                }
                "standardize" => options.standardize = checked_extract(&value)?,
                "uncertainty_kind" => {
                    options.uncertainty_kind = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["latent", "response"]
                    ) {
                        Some("latent") => designopt_surrogate::UncertaintyKind::Latent,
                        Some("response") => designopt_surrogate::UncertaintyKind::Response,
                        _ => {
                            return Err(PyValueError::new_err(
                                "uncertainty_kind must be response or latent",
                            ));
                        }
                    }
                }
                "optimize_hyperparameters" => optimization(&value, &mut options)?,
                "optimize_length_scales" => {
                    options.optimize_length_scales = checked_extract(&value)?
                }
                "optimize_signal" => options.optimize_signal = checked_extract(&value)?,
                "optimize_noise" => options.optimize_noise = checked_extract(&value)?,
                "optimize_shape" => options.optimize_shape = checked_extract(&value)?,
                "optimizer_starts" => options.optimizer_starts = checked_extract(&value)?,
                "seed" => options.seed = checked_extract(&value)?,
                "maximum_search_iterations" => {
                    options.maximum_search_iterations = checked_extract(&value)?
                }
                "search_step_tolerance" => options.search_step_tolerance = checked_extract(&value)?,
                "fit_failure_action" => {
                    options.fit_failure_action = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["error", "fallback"]
                    ) {
                        Some("error") => designopt_surrogate::FitFailureAction::Error,
                        Some("fallback") => designopt_surrogate::FitFailureAction::Fallback,
                        _ => {
                            return Err(PyValueError::new_err(
                                "fit_failure_action must be error or fallback",
                            ));
                        }
                    }
                }
                "fallback_options" => options.fallback_options = fallback(value.cast::<PyDict>()?)?,
                "model_selection_folds" => options.model_selection_folds = checked_extract(&value)?,
                "maximum_model_selection_fits" => {
                    options.maximum_model_selection_fits = checked_extract(&value)?
                }
                "model_selection_weights" => {
                    options.model_selection_weights = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "model_selection_plan" => {
                    options.model_selection_plan = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<PyRef<'_, super::model_selection::PyValidationPlan>>()?
                                .inner
                                .clone(),
                        )
                    };
                }
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "covariance_callback_rows" => {
                    options.covariance_callback_rows = checked_extract(&value)?
                }
                // The native loops use worker threads only without Python callbacks, so no worker holds a Python object.
                "workers" => {
                    options.workers =
                        designopt_core::parallel::WorkerCount::new(checked_extract(&value)?)
                            .ok_or_else(|| {
                                PyValueError::new_err("Gaussian-process workers must be positive")
                            })?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown Gaussian-process option: {name}"
                    )));
                }
            }
        }
    }
    Ok(NativeSurrogate::Gaussian(Box::new(
        designopt_surrogate::GaussianProcessSurrogate::new(options),
    )))
}

/// Return a copy of a Gaussian-process `Surrogate` whose model selection uses a custom loss.
///
/// `loss(truth, prediction)` receives two single-output arrays and returns a finite real loss; its exception
/// propagates unchanged. `name` labels the loss in the diagnostics. Raises `TypeError` when `loss` is not
/// callable, and `ValueError` for a surrogate that is not a Gaussian process.
#[pyfunction]
#[pyo3(signature=(model, loss, *, name="python_gaussian_selection_loss"))]
fn with_gaussian_selection_loss(
    model: &PySurrogate,
    loss: Py<PyAny>,
    name: &str,
) -> PyResult<PySurrogate> {
    Python::attach(|py| {
        if loss.bind(py).is_callable() {
            Ok(())
        } else {
            Err(PyTypeError::new_err("selection loss must be callable"))
        }
    })?;
    let NativeSurrogate::Gaussian(gaussian) = &model.inner else {
        return Err(PyValueError::new_err(
            "selection loss requires gaussian_process",
        ));
    };
    let errors = model.errors.clone();
    let failures = errors.clone();
    let gaussian = (**gaussian)
        .clone()
        .with_selection_loss(
            name,
            move |truth: ndarray::ArrayView2<'_, f64>, prediction: ndarray::ArrayView2<'_, f64>| {
                let result = Python::attach(|py| {
                    let value = loss.call1(
                        py,
                        (
                            truth.to_owned().into_pyarray(py),
                            prediction.to_owned().into_pyarray(py),
                        ),
                    )?;
                    checked_extract::<f64>(value.bind(py))
                });
                match result {
                    Ok(value) => Ok(value),
                    Err(error) => callback_failure(&failures, error),
                }
            },
        )
        .map_err(native_error)?;
    Ok(PySurrogate::from_native(
        NativeSurrogate::Gaussian(Box::new(gaussian)),
        errors,
    ))
}

/// Copy the fit diagnostics of each output: work counts and the selected or recovered families.
pub(super) fn fit_diagnostics<'py>(
    py: Python<'py>,
    record: &designopt_surrogate::GaussianProcessFitDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("accepted_rows", record.accepted_rows)?;
    result.set_item("discarded_rows", record.discarded_rows)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    let outputs = PyList::empty(py);
    for record in &record.outputs {
        let item = PyDict::new(py);
        item.set_item(
            "selected_kernel",
            super::surrogate::evidence(py, &record.selected_kernel)?,
        )?;
        item.set_item(
            "selected_basis",
            super::surrogate::evidence(py, &record.selected_basis)?,
        )?;
        item.set_item(
            "fitted_provenance",
            super::surrogate::evidence(py, &record.fitted_provenance)?,
        )?;
        item.set_item(
            "model_selection_fit_count",
            record.model_selection_fit_count,
        )?;
        let scores = PyList::empty(py);
        for score in &record.model_selection_scores {
            let evidence = PyDict::new(py);
            evidence.set_item("kernel", super::surrogate::evidence(py, &score.kernel)?)?;
            evidence.set_item("basis", super::surrogate::evidence(py, &score.basis)?)?;
            evidence.set_item("loss", score.loss)?;
            evidence.set_item("failure", &score.failure)?;
            scores.append(evidence)?;
        }
        item.set_item("model_selection_scores", scores)?;
        item.set_item("used_fallback", record.used_fallback)?;
        item.set_item("primary_failure", &record.primary_failure)?;
        item.set_item(
            "primary_failure_kind",
            record.primary_failure_kind.map(|v| match v {
                designopt_surrogate::GaussianFitFailureKind::Numerical => "numerical",
                designopt_surrogate::GaussianFitFailureKind::Convergence => "convergence",
            }),
        )?;
        item.set_item(
            "primary_search_termination",
            record.primary_search_termination.map(termination),
        )?;
        item.set_item(
            "primary_likelihood_evaluations",
            record.primary_likelihood_evaluations,
        )?;
        item.set_item(
            "primary_covariance_optimizer",
            record
                .primary_covariance_optimizer
                .as_ref()
                .map(|r| diagnostics_result(py, r))
                .transpose()?,
        )?;
        item.set_item("search_termination", termination(record.search_termination))?;
        item.set_item("likelihood_evaluations", record.likelihood_evaluations)?;
        item.set_item(
            "negative_log_marginal_likelihood",
            record.negative_log_marginal_likelihood,
        )?;
        item.set_item(
            "hyperparameters_at_bounds",
            record.hyperparameters_at_bounds,
        )?;
        item.set_item("objective_history", &record.objective_history)?;
        item.set_item(
            "covariance_optimizer",
            record
                .covariance_optimizer
                .as_ref()
                .map(|r| diagnostics_result(py, r))
                .transpose()?,
        )?;
        item.set_item(
            "basis_coefficients",
            record.basis_coefficients.to_owned().into_pyarray(py),
        )?;
        item.set_item("basis_rank", record.basis_rank)?;
        item.set_item(
            "response_sample_standard_deviation",
            record.response_sample_standard_deviation,
        )?;
        item.set_item("elapsed_seconds", record.elapsed_seconds)?;
        outputs.append(item)?;
    }
    result.set_item("outputs", outputs)?;
    Ok(result)
}

/// Return the Python name of a hyperparameter termination.
fn termination(value: designopt_surrogate::HyperparameterTermination) -> &'static str {
    use designopt_surrogate::HyperparameterTermination as T;
    match value {
        T::Fixed => "fixed",
        T::StepTolerance => "step-tolerance",
        T::IterationLimit => "iteration-limit",
        T::NumericalFailure => "numerical-failure",
        T::OptimizerConverged => "optimizer-converged",
        T::OptimizerNonconvergence => "optimizer-nonconvergence",
    }
}
