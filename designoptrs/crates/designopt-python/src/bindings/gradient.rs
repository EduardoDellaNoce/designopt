//! Bind native local gradient methods without conflating progress stops and stationarity.

use super::{RealArray1, RealArray2, callback_failure, counts_to_python, native_error};
use designopt_core::Result;
use designopt_point::gradient_methods::{
    GradientCallbacks, GradientIteration, GradientMethod, GradientOptimizationResult, LocalOptions,
    conjugate_gradient, conjugate_gradient_with_line_search, modified_newton,
    modified_newton_with_line_search, quasi_newton, quasi_newton_with_line_search,
    steepest_descent, steepest_descent_with_line_search,
};
use designopt_point::line_search::{
    BacktrackingOptions, GoldenSectionOptions, LineSearchOptions, ScalarLineSearchResult,
};
use designopt_point::{
    Gradient, Objective, ObjectiveGradient,
    differentiation::{Hessian, ObjectiveHessian},
};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Read a complete native line policy while retaining all omitted native controls.
pub(super) fn line_options(dictionary: &Bound<'_, PyDict>) -> PyResult<LineSearchOptions> {
    let kind: String = dictionary
        .get_item("kind")?
        .map(|value| value.extract())
        .transpose()?
        .unwrap_or_else(|| "golden-section".into());
    match kind.as_str() {
        "golden-section" => {
            let mut options = GoldenSectionOptions::default();
            for (key, value) in dictionary {
                let name: String = key.extract()?;
                match name.as_str() {
                    "kind" => {}
                    "max_iterations" => {
                        options.max_iterations = super::scalars::checked_extract(&value)?
                    }
                    "sectioning_relative_tolerance" => {
                        options.sectioning_relative_tolerance =
                            super::scalars::checked_extract(&value)?
                    }
                    "initial_step" => {
                        options.initial_step = super::scalars::checked_extract(&value)?
                    }
                    "initial_step_relative_factor" => {
                        options.initial_step_relative_factor =
                            super::scalars::checked_extract(&value)?
                    }
                    "bracketing_update_factor" => {
                        options.bracketing_update_factor = super::scalars::checked_extract(&value)?
                    }
                    "retain_history" => {
                        options.retain_history = super::scalars::checked_extract(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown golden-section option: {name}"
                        )));
                    }
                }
            }
            Ok(LineSearchOptions::GoldenSection(options))
        }
        "backtracking_search" => {
            let mut options = BacktrackingOptions::default();
            for (key, value) in dictionary {
                let name: String = key.extract()?;
                match name.as_str() {
                    "kind" => {}
                    "initial_step" => {
                        options.initial_step = super::scalars::checked_extract(&value)?
                    }
                    "max_iterations" => {
                        options.max_iterations = super::scalars::checked_extract(&value)?
                    }
                    "sufficient_decrease_fraction" => {
                        options.sufficient_decrease_fraction =
                            super::scalars::checked_extract(&value)?
                    }
                    "step_contraction_factor" => {
                        options.step_contraction_factor = super::scalars::checked_extract(&value)?
                    }
                    "retain_history" => {
                        options.retain_history = super::scalars::checked_extract(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown Armijo option: {name}"
                        )));
                    }
                }
            }
            Ok(LineSearchOptions::Armijo(options))
        }
        _ => Err(PyValueError::new_err(
            "line_search.kind must be golden-section or backtracking_search",
        )),
    }
}

/// Read local method controls without silently replacing the native line-search default.
fn local_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<LocalOptions> {
    local_options_onto(dictionary, LocalOptions::default())
}

/// Overlay local method controls onto the supplied defaults.
pub(super) fn local_options_onto(
    dictionary: Option<&Bound<'_, PyDict>>,
    mut options: LocalOptions,
) -> PyResult<LocalOptions> {
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "objective_tolerance" => {
                    options.objective_tolerance = super::scalars::checked_extract(&value)?
                }
                "objective_relative_tolerance" => {
                    options.objective_relative_tolerance = super::scalars::checked_extract(&value)?
                }
                "gradient_relative_points" => {
                    options.gradient_relative_points =
                        super::optimization_utilities::relative_points(&value)?
                }
                "hessian_relative_points" => {
                    options.hessian_relative_points =
                        super::optimization_utilities::relative_points(&value)?
                }
                "use_relative_step_size" => {
                    options.use_relative_step_size = super::scalars::checked_extract(&value)?
                }
                "evaluation_batch_size" => {
                    options.evaluation_batch_size = super::scalars::checked_extract(&value)?
                }
                "retain_derivative_records" => {
                    options.retain_derivative_records = super::scalars::checked_extract(&value)?
                }
                "gradient_tolerance" => {
                    options.gradient_tolerance = super::scalars::checked_extract(&value)?
                }
                "gradient_step" => {
                    options.gradient_step =
                        super::optimization_utilities::coordinate_control(&value, "gradient_step")?
                }
                "hessian_step" => {
                    options.hessian_step =
                        super::optimization_utilities::coordinate_control(&value, "hessian_step")?
                }
                "typical_x" => {
                    options.typical_x =
                        super::optimization_utilities::coordinate_control(&value, "typical_x")?
                }
                "curvature_tolerance" => {
                    options.curvature_tolerance = super::scalars::checked_extract(&value)?
                }
                "normalize_direction" => {
                    options.normalize_direction = super::scalars::checked_extract(&value)?
                }
                "line_search" => options.line_search = line_options(value.cast::<PyDict>()?)?,
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "retain_derivatives" => {
                    options.retain_derivatives = super::scalars::checked_extract(&value)?
                }
                "retain_line_search" => {
                    options.retain_line_search = super::scalars::checked_extract(&value)?
                }
                "history_stride" => {
                    options.history_stride = super::scalars::checked_extract(&value)?
                }
                "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown local gradient option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy line completion and evaluated-point evidence, preserving unevaluated proposal values as None.
pub(super) fn line_to_python<'py>(
    py: Python<'py>,
    result: &ScalarLineSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("step_size", result.step_size)?;
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item("best_objective_value", result.best_objective_value)?;
    item.set_item("best_step_size", result.best_step_size)?;
    item.set_item("best_point", result.best_point.to_owned().into_pyarray(py))?;
    item.set_item("converged", result.converged)?;
    item.set_item("budget_exhausted", result.budget_exhausted)?;
    item.set_item("n_evaluations", result.n_evaluations)?;
    let trial = |record: &designopt_point::LineSearchIteration| -> PyResult<_> {
        let trial = PyDict::new(py);
        trial.set_item("iteration", record.iteration)?;
        trial.set_item("phase", record.phase.as_str())?;
        trial.set_item("step_size", record.step_size)?;
        trial.set_item("point", record.point.to_owned().into_pyarray(py))?;
        trial.set_item("objective_value", record.objective_value)?;
        trial.set_item("working_interval", record.working_interval)?;
        Ok(trial)
    };
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(trial(record)?)?;
    }
    item.set_item("history", history)?;
    item.set_item(
        "accepted_trial",
        result.accepted_trial.as_ref().map(trial).transpose()?,
    )?;
    item.set_item(
        "last_rejected_trial",
        result.last_rejected_trial.as_ref().map(trial).transpose()?,
    )?;
    item.set_item(
        "accepted_evaluation",
        super::point_records::optional_evaluation(py, result.accepted_evaluation.as_ref())?,
    )?;
    Ok(item)
}

/// Copy distinct local direction, curvature, safeguard, and optional derivative evidence.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &GradientIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item(
        "starting_point",
        record.starting_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("point", record.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item(
        "gradient",
        record
            .gradient
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "search_direction",
        record
            .search_direction
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("step_size", record.step_size)?;
    item.set_item(
        "line_search",
        record
            .line_search
            .as_ref()
            .map(|line| line_to_python(py, line))
            .transpose()?,
    )?;
    item.set_item("step_accepted", record.step_accepted)?;
    item.set_item("descent_fallback", record.descent_fallback)?;
    item.set_item("conjugacy_coefficient", record.conjugacy_coefficient)?;
    item.set_item("effective_coefficient", record.effective_coefficient)?;
    item.set_item("restarted", record.restarted)?;
    item.set_item(
        "inverse_hessian",
        record
            .inverse_hessian
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "hessian",
        record
            .hessian
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("curvature", record.curvature)?;
    item.set_item("update_applied", record.update_applied)?;
    item.set_item("hessian_shift", record.hessian_shift)?;
    item.set_item("projected_gradient_norm", record.projected_gradient_norm)?;
    item.set_item(
        "gradient_record",
        super::point_records::derivative_record(py, record.gradient_record.as_ref())?,
    )?;
    item.set_item(
        "hessian_record",
        super::point_records::derivative_record(py, record.hessian_record.as_ref())?,
    )?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Copy a bounded local endpoint and its independently verified stationarity signal.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: GradientOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "method",
        match result.method {
            GradientMethod::SteepestDescent => "steepest-descent",
            GradientMethod::ConjugateGradient => "conjugate-gradient",
            GradientMethod::QuasiNewton => "quasi-newton",
            GradientMethod::ModifiedNewton => "modified-newton",
        },
    )?;
    item.set_item("point", result.point.into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item("initial_point", result.initial_point.into_pyarray(py))?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("projected_gradient_norm", result.projected_gradient_norm)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Run one explicitly selected native local gradient method inside PointBounds or DesignBox.
///
/// Method selects steepest-descent, conjugate-gradient, quasi-newton, or
/// modified-newton. Scalar, gradient, and optional Hessian callbacks receive owned
/// points. Derivatives return finite matching arrays directly, or generators
/// yielding bounded points and receiving actual counted scalar observations.
/// The generator returns its derivative array. Conjugacy receives owned current
/// and previous projected gradients. Convergence
/// receives previous scalar, current scalar, and iteration; True requests a
/// stationarity check. Progress receives an owned iteration and True requests a
/// stop. Original callback exceptions propagate unchanged. Options retain native
/// defaults, including golden-section line search. Only verified projected
/// stationarity gives converged; progress without stationarity can give stalled.
/// Optional line_search receives owned point, direction, and maximum step. Return
/// a selection dictionary, or yield owned probe vectors from a generator. Each
/// yield receives a counted objective scalar through send. Return a dictionary
/// with step_size, converged, and optional iterations. Native code independently
/// rejects a false converged flag and reuses the last matching accepted observation.
/// With vectorized=True the objective receives one 2-D array of design rows per call and
/// returns a 1-D array with one value per row; complete batches then form one call.
#[pyfunction(signature = (method, objective, initial_point, bounds, *, options=None, gradient=None, hessian=None, convergence=None, progress=None, conjugacy_coefficient=None, line_search=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword callbacks expose each distinct native mathematical control."
)]
fn optimize_gradient<'py>(
    py: Python<'py>,
    method: &str,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    hessian: Option<Bound<'py, PyAny>>,
    convergence: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    conjugacy_coefficient: Option<Bound<'py, PyAny>>,
    line_search: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let selected = match method {
        "steepest-descent" => GradientMethod::SteepestDescent,
        "conjugate-gradient" => GradientMethod::ConjugateGradient,
        "quasi-newton" => GradientMethod::QuasiNewton,
        "modified-newton" => GradientMethod::ModifiedNewton,
        _ => {
            return Err(PyValueError::new_err(
                "unknown native local gradient method",
            ));
        }
    };
    if hessian.is_some() && selected != GradientMethod::ModifiedNewton {
        return Err(PyValueError::new_err(
            "hessian requires method=modified-newton",
        ));
    }
    if conjugacy_coefficient.is_some() && selected != GradientMethod::ConjugateGradient {
        return Err(PyValueError::new_err(
            "conjugacy_coefficient requires method=conjugate-gradient",
        ));
    }
    let settings = local_options(options)?;
    let bounds = super::extract_point_bounds(bounds)?;
    let errors = RefCell::new(None);
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                gradient
                    .as_ref()
                    .expect("gradient adapter is used only when supplied"),
                objective,
                point,
                &bounds,
                &errors,
            )?;
            match value.extract::<RealArray1>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    let mut second_derivative = ObjectiveHessian::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                hessian
                    .as_ref()
                    .expect("Hessian adapter is used only when supplied"),
                objective,
                point,
                &bounds,
                &errors,
            )?;
            match value.extract::<RealArray2>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    // The host callback keeps its arguments `(previous, next, iteration)` until the binding exposes the state.
    let mut stop_rule = |state: &designopt_point::ConvergenceState<'_>| {
        let result = convergence
            .as_ref()
            .expect("convergence adapter is used only when supplied")
            .call1((
                state.starting_objective_value,
                state.objective_value,
                state.iteration,
            ))
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut observer = |record: &GradientIteration| {
        let result = iteration_to_python(py, record)
            .and_then(|item| {
                progress
                    .as_ref()
                    .expect("progress adapter is used only when supplied")
                    .call1((item,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut coefficient = |current: ArrayView1<'_, f64>, previous: ArrayView1<'_, f64>| {
        let result = conjugacy_coefficient
            .as_ref()
            .expect("conjugacy adapter is used only when supplied")
            .call1((
                current.to_owned().into_pyarray(py),
                previous.to_owned().into_pyarray(py),
            ))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let callbacks = GradientCallbacks {
        gradient: if gradient.is_some() {
            Some(&mut derivative as &mut dyn Gradient)
        } else {
            None
        },
        convergence: if convergence.is_some() {
            Some(&mut stop_rule)
        } else {
            None
        },
        progress: if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    };
    let mut custom_line = |objective: &mut dyn designopt_point::Objective,
                           point: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>,
                           maximum_step: f64| {
        super::line_search::custom_search(
            py,
            line_search
                .as_ref()
                .expect("custom adapter is used only when supplied"),
            objective,
            point,
            direction,
            maximum_step,
            &bounds,
            &errors,
        )
    };
    let result = if line_search.is_some() {
        match selected {
            GradientMethod::SteepestDescent => steepest_descent_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
                &mut custom_line,
            ),
            GradientMethod::ConjugateGradient => conjugate_gradient_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
                if conjugacy_coefficient.is_some() {
                    Some(&mut coefficient)
                } else {
                    None
                },
                &mut custom_line,
            ),
            GradientMethod::QuasiNewton => quasi_newton_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
                &mut custom_line,
            ),
            GradientMethod::ModifiedNewton => modified_newton_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
                if hessian.is_some() {
                    Some(&mut second_derivative as &mut dyn Hessian)
                } else {
                    None
                },
                &mut custom_line,
            ),
        }
    } else {
        match selected {
            GradientMethod::SteepestDescent => steepest_descent(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
            ),
            GradientMethod::ConjugateGradient => conjugate_gradient(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
                if conjugacy_coefficient.is_some() {
                    Some(&mut coefficient)
                } else {
                    None
                },
            ),
            GradientMethod::QuasiNewton => quasi_newton(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
            ),
            GradientMethod::ModifiedNewton => modified_newton(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &settings,
                callbacks,
                if hessian.is_some() {
                    Some(&mut second_derivative as &mut dyn Hessian)
                } else {
                    None
                },
            ),
        }
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, result.map_err(native_error)?)
}

/// Register the explicit native gradient-method selection interface.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_gradient, module)?)?;
    Ok(())
}
