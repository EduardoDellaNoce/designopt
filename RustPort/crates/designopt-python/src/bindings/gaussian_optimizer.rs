//! Safely drive caller-owned covariance optimizers while native Gaussian likelihood callbacks remain borrowed on the Rust stack.

use super::scalars::checked_extract;
use super::surrogate::{NativeSurrogate, PySurrogate};
use super::{RealArray1, callback_failure, native_error};
use designopt_surrogate::{
    GaussianCovarianceOptimizerDiagnostics, GaussianCovarianceProblem, GaussianCovarianceSolution,
    GaussianLogParameter, GaussianOptimizerStatus,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Copy the native parameter meaning and zero-based length-scale coordinate; noise has no coordinate index.
fn coordinate_result<'py>(
    py: Python<'py>,
    value: GaussianLogParameter,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    match value {
        GaussianLogParameter::LengthScale { coordinate } => {
            result.set_item("kind", "length_scale")?;
            result.set_item("coordinate", coordinate)?;
        }
        GaussianLogParameter::NoiseVariance => {
            result.set_item("kind", "noise_variance")?;
            result.set_item("coordinate", py.None())?;
        }
    }
    Ok(result)
}

/// Copy one native optimization start and its complete bounded logarithmic controls; no borrowed objective escapes into Python.
fn problem_controls<'py>(
    py: Python<'py>,
    problem: &GaussianCovarianceProblem<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("initial", problem.initial.to_owned().into_pyarray(py))?;
    let bounds = ndarray::Array2::from_shape_fn((problem.log_bounds.len(), 2), |(row, column)| {
        if column == 0 {
            problem.log_bounds[row].0
        } else {
            problem.log_bounds[row].1
        }
    });
    result.set_item("log_bounds", bounds.into_pyarray(py))?;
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

/// Parse a strict status report and its optional evidence without inventing objective, work, or convergence values.
fn solution_from_python(dictionary: &Bound<'_, PyDict>) -> PyResult<GaussianCovarianceSolution> {
    let status = dictionary
        .get_item("status")?
        .ok_or_else(|| PyValueError::new_err("Gaussian optimizer report requires status"))?;
    let status = match status.extract::<String>()?.as_str() {
        "converged" => GaussianOptimizerStatus::Converged,
        "nonconverged" => GaussianOptimizerStatus::Nonconverged,
        _ => {
            return Err(PyValueError::new_err(
                "Gaussian optimizer status must be converged or nonconverged",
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

/// Drive one synchronous Python report or generator; each yielded logarithmic vector requests the borrowed native scalar likelihood.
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
        let parameters = parameters.extract::<RealArray1>(py)?;
        let value = problem
            .objective
            .evaluate(parameters.as_array())
            .map_err(native_error)?;
        request = optimizer.call_method1(py, "send", (value,));
    }
}

/// Return a separately configured Gaussian surrogate with a safe custom optimizer for its next fit; retain its previous successful fit.
/// The callback receives copied logarithmic controls and returns a report or a generator yielding real parameter vectors.
/// Native fitting owns likelihood evaluation, bounds, multistart validation, numerical rejection, and explicit fallback policy.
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

/// Copy provider-reported status and optional numerical evidence separately from actual native objective counts.
fn solution_result<'py>(
    py: Python<'py>,
    record: &GaussianCovarianceSolution,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "status",
        match record.status {
            GaussianOptimizerStatus::Converged => "converged",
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

/// Copy complete native custom-optimizer evidence without deriving work from reports or replacing absent values with zero.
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
    let bounds = ndarray::Array2::from_shape_fn((record.log_bounds.len(), 2), |(row, column)| {
        if column == 0 {
            record.log_bounds[row].0
        } else {
            record.log_bounds[row].1
        }
    });
    result.set_item("log_bounds", bounds.into_pyarray(py))?;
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
        item.set_item("recomputed_objective", record.recomputed_objective)?;
        item.set_item("numerical_rejection", &record.numerical_rejection)?;
        trials.append(item)?;
    }
    result.set_item("trials", trials)?;
    result.set_item("accepted_start", record.accepted_start)?;
    result.set_item("actual_optimizer_calls", record.actual_optimizer_calls)?;
    result.set_item("actual_objective_calls", record.actual_objective_calls)?;
    result.set_item("validated_candidates", record.validated_candidates)?;
    Ok(result)
}

/// Register the complete safe custom Gaussian covariance optimizer configuration interface.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        with_gaussian_covariance_optimizer,
        module
    )?)?;
    Ok(())
}
