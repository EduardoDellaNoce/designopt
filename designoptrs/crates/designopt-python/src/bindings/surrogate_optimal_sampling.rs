//! Bind the multistart optimal acquisition samplers and the Python optimizer protocol.

use super::acquisition::{PyResponseLimits, optimizer_options, selection_result};
use super::callback_surrogate::ModelTemplate;
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::choice_names::unknown_choice;
use designopt_surrogate::{
    AcquisitionOptimizerOptions, CandidateRequest, OptimalSamplingCallbacks,
    OptimalSamplingDiagnostics, OptimalSamplingOptions, OptimalSamplingResult, Prediction,
    ResponseLimits, SamplingAcquisitionProblem, SamplingNonconvergence,
    SamplingOptimizationIteration, SamplingOptimizationTrial, SamplingTarget,
};
use ndarray::Array2;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Canonical names of the `nonconvergence` option.
const NONCONVERGENCE: &[&str] = &["use-candidate", "error"];

/// Read optimal-sampling options over the defaults; `sample_limit_optimal_acquisition` documents the keys.
///
/// The standalone samplers and the "optimal" method of `ScheduledSelector` share this parser. An unknown key
/// or `nonconvergence` name raises `ValueError`.
pub(super) fn optimal_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<OptimalSamplingOptions> {
    let mut options = OptimalSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "trial_count" => options.trial_count = checked_extract(&value)?,
                "exploration_factor" => options.exploration_factor = checked_extract(&value)?,
                "optimizer" => {
                    options.optimizer = optimizer_options(Some(value.cast::<PyDict>()?))?
                }
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                "nonconvergence" => {
                    let given = value.extract::<String>()?;
                    options.nonconvergence =
                        match designopt_core::choice!(given.as_str(), NONCONVERGENCE) {
                            Some("use-candidate") => SamplingNonconvergence::UseCandidate,
                            Some("error") => SamplingNonconvergence::Error,
                            _ => {
                                return Err(PyValueError::new_err(unknown_choice(
                                    "nonconvergence",
                                    &given,
                                    NONCONVERGENCE,
                                )));
                            }
                        }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown optimal-sampling option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy the acquisition optimizer options into the dictionary that a Python optimizer receives.
pub(super) fn optimizer_controls<'py>(
    py: Python<'py>,
    options: &AcquisitionOptimizerOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("maximum_iterations", options.maximum_iterations)?;
    result.set_item("initial_step", options.initial_step)?;
    result.set_item("step_tolerance", options.step_tolerance)?;
    result.set_item("retain_history", options.retain_history)?;
    result.set_item("refined_starts", options.refined_starts)?;
    Ok(result)
}

/// Read a required report field; a missing field raises `ValueError`.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("optimizer report requires {name}")))
}

/// Read the optional `history` of an optimizer report; every field is checked.
fn history_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<SamplingOptimizationIteration>>> {
    if value.is_none() {
        return Ok(None);
    }
    let mut history = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        let item = item.cast::<PyDict>()?;
        for (key, _) in item {
            let name: String = key.extract()?;
            if !matches!(
                name.as_str(),
                "iteration" | "design" | "acquisition" | "constraint_residual" | "relative_step"
            ) {
                return Err(PyValueError::new_err(format!(
                    "unknown optimizer history field: {name}"
                )));
            }
        }
        history.push(SamplingOptimizationIteration {
            iteration: checked_extract(&required(item, "iteration")?)?,
            design: required(item, "design")?.extract::<RealArray1>()?.0,
            acquisition: checked_extract(&required(item, "acquisition")?)?,
            constraint_residual: item
                .get_item("constraint_residual")?
                .map(|value| checked_extract(&value))
                .transpose()?
                .flatten(),
            relative_step: checked_extract(&required(item, "relative_step")?)?,
        });
    }
    Ok(Some(history))
}

/// Read an optimizer report; an absent `converged` stays unknown and never becomes success.
pub(super) fn trial_from_python(
    dictionary: &Bound<'_, PyDict>,
) -> PyResult<SamplingOptimizationTrial> {
    let mut result = SamplingOptimizationTrial::coordinates(
        required(dictionary, "design")?.extract::<RealArray1>()?.0,
        checked_extract(&required(dictionary, "objective")?)?,
    );
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "design" | "objective" => {}
            "converged" => result.converged = checked_extract(&value)?,
            "termination" => result.termination = checked_extract(&value)?,
            "reported_query_rows" => result.reported_query_rows = checked_extract(&value)?,
            "iterations" => result.iterations = checked_extract(&value)?,
            "status_codes" => result.status_codes = checked_extract(&value)?,
            "history" => result.history = history_from_python(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown optimizer report field: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Drive a Python optimizer; `sample_limit_optimal_acquisition` documents the protocol.
///
/// A generator optimizer yields queries while the native query functions stay borrowed in this
/// stack frame.
pub(super) fn python_optimizer(
    py: Python<'_>,
    callback: &Py<PyAny>,
    problem: &mut SamplingAcquisitionProblem<'_>,
) -> PyResult<SamplingOptimizationTrial> {
    let optimizer = callback.call1(
        py,
        (
            problem.start.to_owned().into_pyarray(py),
            PyDesignBox {
                inner: problem.bounds.clone(),
            },
            optimizer_controls(py, problem.options)?,
        ),
    )?;
    if let Ok(report) = optimizer.bind(py).cast::<PyDict>() {
        return trial_from_python(report);
    }
    let mut request = optimizer.call_method0(py, "__next__");
    loop {
        let query = match request {
            Ok(value) => value,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                let report = error.value(py).getattr("value")?;
                return trial_from_python(report.cast::<PyDict>()?);
            }
            Err(error) => return Err(error),
        };
        let dictionary = query.bind(py).cast::<PyDict>()?;
        for (key, _) in dictionary {
            let name: String = key.extract()?;
            if !matches!(name.as_str(), "kind" | "samples") {
                return Err(PyValueError::new_err(format!(
                    "unknown optimizer query field: {name}"
                )));
            }
        }
        let kind: String = required(dictionary, "kind")?.extract()?;
        let samples = required(dictionary, "samples")?.extract::<RealArray2>()?;
        let values = match kind.as_str() {
            "acquisition" => problem.acquisition.evaluate(samples.as_array()),
            "constraint" => problem
                .constraint
                .as_mut()
                .ok_or_else(|| PyValueError::new_err("this optimizer problem has no constraint"))?
                .evaluate(samples.as_array()),
            _ => {
                return Err(PyValueError::new_err(
                    "optimizer query kind must be acquisition or constraint",
                ));
            }
        }
        .map_err(native_error)?;
        request = optimizer.call_method1(py, "send", (values.into_pyarray(py),));
    }
}

/// Copy one trial: its design, objective, and optional convergence and work records.
pub(super) fn trial_result<'py>(
    py: Python<'py>,
    record: &SamplingOptimizationTrial,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("design", record.design.to_owned().into_pyarray(py))?;
    result.set_item("objective", record.objective)?;
    result.set_item("converged", record.converged)?;
    result.set_item("termination", &record.termination)?;
    result.set_item("reported_query_rows", record.reported_query_rows)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("status_codes", &record.status_codes)?;
    let history = record
        .history
        .as_ref()
        .map(|records| {
            let history = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("iteration", record.iteration)?;
                item.set_item("design", record.design.to_owned().into_pyarray(py))?;
                item.set_item("acquisition", record.acquisition)?;
                item.set_item("constraint_residual", record.constraint_residual)?;
                item.set_item("relative_step", record.relative_step)?;
                history.append(item)?;
            }
            PyResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Copy the optimal-sampling counts and reports; the candidate arrays are None unless retained.
pub(super) fn diagnostics_result<'py>(
    py: Python<'py>,
    record: &OptimalSamplingDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let target = PyDict::new(py);
    target.set_item("output", record.target.output)?;
    target.set_item("lower", record.target.lower)?;
    target.set_item("upper", record.target.upper)?;
    result.set_item("target", target)?;
    result.set_item("mode", super::surrogate::evidence(py, &record.mode)?)?;
    let options = PyDict::new(py);
    options.set_item("trial_count", record.effective_options.trial_count)?;
    options.set_item(
        "exploration_factor",
        record.effective_options.exploration_factor,
    )?;
    options.set_item(
        "optimizer",
        optimizer_controls(py, &record.effective_options.optimizer)?,
    )?;
    options.set_item(
        "nonconvergence",
        match record.effective_options.nonconvergence {
            SamplingNonconvergence::UseCandidate => "use-candidate",
            SamplingNonconvergence::Error => "error",
        },
    )?;
    options.set_item(
        "retain_candidates",
        record.effective_options.retain_candidates,
    )?;
    result.set_item("effective_options", options)?;
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("acquisition_calls", record.acquisition_calls)?;
    result.set_item("constraint_calls", record.constraint_calls)?;
    result.set_item("optimizer_calls", record.optimizer_calls)?;
    result.set_item("combined_converged", record.combined_converged)?;
    result.set_item("reported_optimizer_rows", record.reported_optimizer_rows)?;
    result.set_item(
        "reported_optimizer_iterations",
        record.reported_optimizer_iterations,
    )?;
    result.set_item("novel_candidates", record.novel_candidates)?;
    result.set_item("regional_candidates", record.regional_candidates)?;
    result.set_item("selected_rows", record.selected_rows)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "used_start_fallback",
        record.used_start_fallback.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "starts",
        record
            .starts
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_acquisition",
        record
            .candidate_acquisition
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_membership",
        record
            .candidate_membership
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    let trials = PyList::empty(py);
    for trial in &record.trial_results {
        trials.append(trial_result(py, trial)?)?;
    }
    result.set_item("trial_results", trials)?;
    Ok(result)
}

/// Copy the selected design with its membership, reported convergence, and actual predictor work.
fn sampling_result<'py>(
    py: Python<'py>,
    record: OptimalSamplingResult,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("selection", selection_result(py, &record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record
            .is_in_requested_region
            .map(|value| value.into_pyarray(py)),
    )?;
    result.set_item("diagnostics", diagnostics_result(py, &record.diagnostics)?)?;
    Ok(result)
}

/// Run the limit or exploration optimal sampler with the optional Python callbacks.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep target, ledger, budgets, and each independent collaborator visible."
)]
fn sample_optimal<'py>(
    py: Python<'py>,
    model: &ModelTemplate,
    bounds: &PyDesignBox,
    target: SamplingTarget,
    evaluation_ledger: Option<RealArray2>,
    allow_repeated_evaluations: bool,
    requested_count: usize,
    dictionary: Option<&Bound<'py, PyDict>>,
    seed: u64,
    sampler: Option<Py<PyAny>>,
    acquisition: Option<Py<PyAny>>,
    optimizer: Option<Py<PyAny>>,
    exploration: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = optimal_options(dictionary)?;
    let ledger = evaluation_ledger.map_or_else(
        || Array2::zeros((0, bounds.inner.dimension())),
        |value| value.0,
    );
    let request = CandidateRequest {
        model: &model.inner,
        bounds: &bounds.inner,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations,
        requested_count,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    model.errors.borrow_mut().take();
    let mut sample = |region: &designopt_core::DesignBox, count: usize, _rng: &mut dyn RngCore| {
        let callback = sampler
            .as_ref()
            .expect("the sampler is installed only when supplied");
        match callback
            .call1(
                py,
                (
                    PyDesignBox {
                        inner: region.clone(),
                    },
                    count,
                ),
            )
            .and_then(|value| value.extract::<RealArray2>(py))
        {
            Ok(value) => Ok(value.0),
            Err(error) => callback_failure(&model.errors, error),
        }
    };
    let mut score = |prediction: &Prediction, limits: &ResponseLimits, factor: f64| {
        let callback = acquisition
            .as_ref()
            .expect("the acquisition is installed only when supplied");
        match callback
            .call1(
                py,
                (
                    PyPrediction {
                        inner: prediction.clone(),
                    },
                    PyResponseLimits {
                        inner: limits.clone(),
                    },
                    factor,
                ),
            )
            .and_then(|value| value.extract::<RealArray1>(py))
        {
            Ok(value) => Ok(value.0),
            Err(error) => callback_failure(&model.errors, error),
        }
    };
    let mut optimize = |problem: &mut SamplingAcquisitionProblem<'_>, _rng: &mut dyn RngCore| {
        let callback = optimizer
            .as_ref()
            .expect("the optimizer is installed only when supplied");
        match python_optimizer(py, callback, problem) {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&model.errors, error),
        }
    };
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: if sampler.is_some() {
            Some(&mut sample)
        } else {
            None
        },
        acquisition: if acquisition.is_some() {
            Some(&mut score)
        } else {
            None
        },
        optimizer: if optimizer.is_some() {
            Some(&mut optimize)
        } else {
            None
        },
    };
    let result = if exploration {
        designopt_surrogate::sample_exploration_optimal_acquisition(
            &request,
            &target,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )
    } else {
        designopt_surrogate::sample_limit_optimal_acquisition(
            &request,
            &target,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )
    };
    sampling_result(py, model.finish(result)?)
}

/// Select up to one novel design near the response limits by maximizing an acquisition from several
/// starts.
///
/// Each sampled start is optimized independently, and the largest eligible gain wins. When repeated
/// evaluations are not allowed, a refinement that repeats a ledger design or an earlier refinement
/// falls back to its start, and its gain is recomputed.
///
/// Parameters:
/// - `model`, `bounds`, `output`, `lower`, `upper`, `evaluation_ledger`,
///   `allow_repeated_evaluations`, `requested_count`, `seed`: as for `sample_limit_random`.
/// - `options` (dict or None): the fields of the native `OptimalSamplingOptions`
///   (designopt-surrogate), which documents their meanings and defaults: `trial_count`,
///   `exploration_factor`, `optimizer` (the acquisition optimizer options: `maximum_iterations`,
///   `initial_step`, `step_tolerance`, `retain_history`, and `refined_starts`, which must stay
///   unset here), `retain_candidates`, and `nonconvergence` ("use-candidate" or "error").
/// - `sampler` (callable or None): `sampler(region, count)` returns the start rows, as for
///   `sample_limit_random`.
/// - `acquisition` (callable or None): `acquisition(prediction, limits, factor)` takes a
///   `Prediction`, a `ResponseLimits`, and the exploration factor, and returns one value per
///   predicted row.
/// - `optimizer` (callable or None): `optimizer(start, bounds, options)` takes the start (1D
///   array), a `DesignBox`, and the optimizer options dictionary. It returns a report, or it is a
///   generator: it yields queries `{"kind": "acquisition" | "constraint", "samples": 2D array}`,
///   receives the values through `send`, and returns the report. A report has `design` and
///   `objective`, and optionally `converged`, `termination`, `reported_query_rows`, `iterations`,
///   `status_codes`, and `history` (a list of `{iteration, design, acquisition,
///   constraint_residual, relative_step}`).
///
/// Returns: a dictionary with the selected design, its membership, the reported convergence, and
/// the actual predictor work.
///
/// Raises:
/// - `ValueError`: invalid input, an unknown option, report, or query field.
/// - `RuntimeError`: a gain that is not finite, a prediction of the wrong shape, or a trial that
///   does not converge under `nonconvergence="error"`.
///
/// The first exception of a Python callable is raised unchanged.
#[pyfunction]
#[pyo3(signature=(model, bounds, output, *, lower=None, upper=None, evaluation_ledger=None, allow_repeated_evaluations=false, requested_count=1, options=None, seed=0, sampler=None, acquisition=None, optimizer=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose the native numerical target and optional independent collaborators explicitly."
)]
fn sample_limit_optimal_acquisition<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] lower: Option<f64>,
    #[pyo3(from_py_with=checked_extract)] upper: Option<f64>,
    evaluation_ledger: Option<RealArray2>,
    #[pyo3(from_py_with=checked_extract)] allow_repeated_evaluations: bool,
    #[pyo3(from_py_with=checked_extract)] requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    sampler: Option<Py<PyAny>>,
    acquisition: Option<Py<PyAny>>,
    optimizer: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    sample_optimal(
        py,
        &model,
        bounds,
        SamplingTarget {
            output,
            lower,
            upper,
        },
        evaluation_ledger,
        allow_repeated_evaluations,
        requested_count,
        options,
        seed,
        sampler,
        acquisition,
        optimizer,
        false,
    )
}

/// Select up to one novel design inside the requested response region by maximizing an acquisition
/// from several starts.
///
/// The default acquisition is the predicted standard deviation. When no eligible result belongs to
/// the region, the largest gain is kept and the regional fallback is reported. Parameters and
/// errors are as for `sample_limit_optimal_acquisition`, but at least one of `lower` and `upper` is
/// required, and `options["exploration_factor"]` raises `ValueError`.
#[pyfunction]
#[pyo3(signature=(model, bounds, output, *, lower=None, upper=None, evaluation_ledger=None, allow_repeated_evaluations=false, requested_count=1, options=None, seed=0, sampler=None, acquisition=None, optimizer=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose the native numerical target and optional independent collaborators explicitly."
)]
fn sample_exploration_optimal_acquisition<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] lower: Option<f64>,
    #[pyo3(from_py_with=checked_extract)] upper: Option<f64>,
    evaluation_ledger: Option<RealArray2>,
    #[pyo3(from_py_with=checked_extract)] allow_repeated_evaluations: bool,
    #[pyo3(from_py_with=checked_extract)] requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    sampler: Option<Py<PyAny>>,
    acquisition: Option<Py<PyAny>>,
    optimizer: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    sample_optimal(
        py,
        &model,
        bounds,
        SamplingTarget {
            output,
            lower,
            upper,
        },
        evaluation_ledger,
        allow_repeated_evaluations,
        requested_count,
        options,
        seed,
        sampler,
        acquisition,
        optimizer,
        true,
    )
}

/// Register the optimal acquisition samplers.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(sample_limit_optimal_acquisition, module)?)?;
    module.add_function(wrap_pyfunction!(
        sample_exploration_optimal_acquisition,
        module
    )?)?;
    Ok(())
}
