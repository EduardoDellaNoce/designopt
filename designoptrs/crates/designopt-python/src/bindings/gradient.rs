//! Local gradient methods inside bounds, with their line searches.

use super::point_records;
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::Result;
use designopt_point::constrained::ConstraintCallback;
use designopt_point::gradient_methods::{
    ConjugateGradientBeta, ConjugateGradientOptions, ConjugateGradientRestart, GradientCallbacks,
    GradientIteration, GradientMethod, GradientMethodHooks, GradientMethodOptions,
    GradientOptimizationResult, LocalOptions, ModifiedNewtonOptions, QuasiNewtonOptions,
    QuasiNewtonUpdate, conjugate_gradient, conjugate_gradient_with_line_search,
    gradient_method_with_constraints, modified_newton, modified_newton_with_line_search,
    quasi_newton, quasi_newton_with_line_search, steepest_descent,
    steepest_descent_with_line_search,
};
use designopt_point::line_search::{
    BacktrackingOptions, GoldenSectionOptions, LineSearch, LineSearchOptions,
    ScalarLineSearchResult,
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
use std::rc::Rc;

/// Canonical line-search kinds of [`line_options`].
const LINE_SEARCH_KINDS: &[&str] = &[
    "golden-section",
    "backtracking-search",
    "strong-wolfe-search",
    "approximate-wolfe-search",
];

/// Read a line-search dictionary: `kind` (golden section, backtracking or a Wolfe search) and its controls.
///
/// An omitted control keeps its default. An unknown key raises `ValueError`.
pub(super) fn line_options(dictionary: &Bound<'_, PyDict>) -> PyResult<LineSearchOptions> {
    let kind: String = dictionary
        .get_item("kind")?
        .map(|value| value.extract())
        .transpose()?
        .unwrap_or_else(|| "golden-section".into());
    match designopt_core::choice!(kind.as_str(), LINE_SEARCH_KINDS) {
        Some("golden-section") => {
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
        Some("backtracking-search") => {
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
        Some(kind @ ("strong-wolfe-search" | "approximate-wolfe-search")) => {
            let mut controls = designopt_point::line_search::ApproximateWolfeOptions::default();
            for (key, value) in dictionary {
                let name: String = key.extract()?;
                match name.as_str() {
                    "kind" => {}
                    "sufficient_decrease_fraction" => {
                        controls.sufficient_decrease_fraction =
                            super::scalars::checked_extract(&value)?
                    }
                    "curvature_fraction" => {
                        controls.curvature_fraction = super::scalars::checked_extract(&value)?
                    }
                    "initial_step" => {
                        controls.initial_step = super::scalars::checked_extract(&value)?
                    }
                    "max_iterations" => {
                        controls.max_iterations = super::scalars::checked_extract(&value)?
                    }
                    "retain_history" => {
                        controls.retain_history = super::scalars::checked_extract(&value)?
                    }
                    "relative_value_tolerance" if kind == "approximate-wolfe-search" => {
                        controls.relative_value_tolerance = super::scalars::checked_extract(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown {kind} option: {name}"
                        )));
                    }
                }
            }
            if kind == "approximate-wolfe-search" {
                Ok(LineSearchOptions::ApproximateWolfe(controls))
            } else {
                Ok(LineSearchOptions::StrongWolfe(
                    designopt_point::line_search::StrongWolfeOptions {
                        initial_step: controls.initial_step,
                        max_iterations: controls.max_iterations,
                        retain_history: controls.retain_history,
                        sufficient_decrease_fraction: controls.sufficient_decrease_fraction,
                        curvature_fraction: controls.curvature_fraction,
                    },
                ))
            }
        }
        _ => Err(PyValueError::new_err(
            designopt_core::choice_names::unknown_choice(
                "line_search.kind",
                &kind,
                LINE_SEARCH_KINDS,
            ),
        )),
    }
}

/// Return the default options of one canonical local gradient method name.
pub(super) fn default_method_options(method: &str) -> GradientMethodOptions {
    match method {
        "steepest-descent" => GradientMethodOptions::SteepestDescent(LocalOptions::default()),
        "conjugate-gradient" => {
            GradientMethodOptions::ConjugateGradient(ConjugateGradientOptions::default())
        }
        "quasi-newton" => GradientMethodOptions::QuasiNewton(QuasiNewtonOptions::default()),
        _ => GradientMethodOptions::ModifiedNewton(ModifiedNewtonOptions::default()),
    }
}

/// Overlay the options of one local gradient method onto the supplied defaults.
///
/// The `LocalOptions` keys apply to every method. `hessian_step`, `hessian_relative_points`, and
/// `hessian_differences` apply only to modified Newton. Only quasi-Newton takes
/// `curvature_tolerance`, `update` and `inverse_update_form`. Other methods raise `ValueError`.
/// Only conjugate gradient takes `beta` and `restart`. An omitted `line_search` keeps golden section.
pub(super) fn method_options_onto(
    dictionary: Option<&Bound<'_, PyDict>>,
    mut options: GradientMethodOptions,
) -> PyResult<GradientMethodOptions> {
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match (&mut options, name.as_str()) {
            (GradientMethodOptions::QuasiNewton(options), "curvature_tolerance") => {
                options.curvature_tolerance = super::scalars::checked_extract(&value)?
            }
            (GradientMethodOptions::ConjugateGradient(options), "beta") => {
                let choice: String = value.extract()?;
                options.beta = ConjugateGradientBeta::from_name(&choice).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "beta",
                        &choice,
                        &ConjugateGradientBeta::ALL.map(ConjugateGradientBeta::as_str),
                    ))
                })?;
            }
            (GradientMethodOptions::ConjugateGradient(options), "restart") => {
                let choice: String = value.extract()?;
                options.restart =
                    ConjugateGradientRestart::from_name(&choice).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "restart",
                            &choice,
                            &ConjugateGradientRestart::ALL.map(ConjugateGradientRestart::as_str),
                        ))
                    })?;
            }
            (_, "beta" | "restart") => {
                return Err(PyValueError::new_err(format!(
                    "{name} requires method=conjugate-gradient"
                )));
            }
            (GradientMethodOptions::QuasiNewton(options), "update") => {
                let choice: String = value.extract()?;
                options.update = QuasiNewtonUpdate::from_name(&choice).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "update",
                        &choice,
                        &QuasiNewtonUpdate::ALL.map(QuasiNewtonUpdate::as_str),
                    ))
                })?;
            }
            (GradientMethodOptions::QuasiNewton(options), "inverse_update_form") => {
                options.inverse_update_form =
                    Some(super::optimization_utilities::inverse_update_form(
                        &value.extract::<String>()?,
                        "inverse_update_form",
                    )?);
            }
            (GradientMethodOptions::ModifiedNewton(options), "hessian_step") => {
                options.hessian_step =
                    super::optimization_utilities::coordinate_control(&value, "hessian_step")?
            }
            (GradientMethodOptions::ModifiedNewton(options), "hessian_relative_points") => {
                options.hessian_relative_points =
                    super::optimization_utilities::relative_points(&value)?
            }
            (GradientMethodOptions::ModifiedNewton(options), "hessian_differences") => {
                options.hessian_differences =
                    super::optimization_utilities::hessian_differences(&value)?
            }
            (_, "curvature_tolerance" | "update" | "inverse_update_form") => {
                return Err(PyValueError::new_err(format!(
                    "{name} requires method=quasi-newton"
                )));
            }
            (_, "hessian_step" | "hessian_relative_points" | "hessian_differences") => {
                return Err(PyValueError::new_err(format!(
                    "{name} requires method=modified-newton"
                )));
            }
            (options, _) => local_option(options.local_mut(), &name, &value)?,
        }
    }
    Ok(options)
}

/// Read one option that every local gradient method reads.
fn local_option(options: &mut LocalOptions, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    match name {
        "max_iterations" => options.max_iterations = super::scalars::checked_extract(value)?,
        "max_evaluations" => options.max_evaluations = super::scalars::checked_extract(value)?,
        "objective_tolerance" => {
            options.objective_tolerance = super::scalars::checked_extract(value)?
        }
        "objective_relative_tolerance" => {
            options.objective_relative_tolerance = super::scalars::checked_extract(value)?
        }
        "gradient_relative_points" => {
            options.gradient_relative_points =
                super::optimization_utilities::relative_points(value)?
        }
        "use_relative_step_size" => {
            options.use_relative_step_size = super::scalars::checked_extract(value)?
        }
        "evaluation_batch_size" => {
            options.evaluation_batch_size = super::scalars::checked_extract(value)?
        }
        "retain_derivative_records" => {
            options.retain_derivative_records = super::scalars::checked_extract(value)?
        }
        "gradient_tolerance" => {
            options.gradient_tolerance = super::scalars::checked_extract(value)?
        }
        "gradient_step" => {
            options.gradient_step =
                super::optimization_utilities::coordinate_control(value, "gradient_step")?
        }
        "typical_x" => {
            options.typical_x =
                super::optimization_utilities::coordinate_control(value, "typical_x")?
        }
        "normalize_direction" => {
            options.normalize_direction = super::scalars::checked_extract(value)?
        }
        "line_search" => options.line_search = line_options(value.cast::<PyDict>()?)?,
        "retain_history" => options.retain_history = super::scalars::checked_extract(value)?,
        "retain_derivatives" => {
            options.retain_derivatives = super::scalars::checked_extract(value)?
        }
        "retain_line_search" => {
            options.retain_line_search = super::scalars::checked_extract(value)?
        }
        "history_stride" => options.history_stride = super::scalars::checked_extract(value)?,
        "history_limit" => options.history_limit = super::scalars::checked_extract(value)?,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown local gradient option: {name}"
            )));
        }
    }
    Ok(())
}

/// Copy a line-search result; the value of a proposal that was not evaluated stays None.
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
    item.set_item("n_gradient_evaluations", result.n_gradient_evaluations)?;
    item.set_item(
        "wolfe_options",
        result
            .wolfe_options
            .as_ref()
            .map(|settings| point_records::record(py, settings, &[]))
            .transpose()?,
    )?;
    item.set_item(
        "acceptance_condition",
        result.acceptance_condition.map(|reason| reason.as_str()),
    )?;
    let trial =
        |record: &designopt_point::LineSearchIteration| point_records::line_trial(py, record);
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

/// Copy one iteration record: direction, curvature, safeguards, and optional derivatives.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &GradientIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, record, &["line_search"])?;
    item.set_item(
        "line_search",
        record
            .line_search
            .as_ref()
            .map(|line| line_to_python(py, line))
            .transpose()?,
    )?;
    point_records::move_before(item, &["gradient_record", "hessian_record"], "counts")
}

/// Copy a local method result and its stationarity status.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: GradientOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    point_records::with_history(py, &result, &result.history, iteration_to_python)
}

/// The local gradient method names, matched under the rule of `designopt_core::choice_names`.
const LOCAL_GRADIENT_METHOD_NAMES: &[&str] = &[
    "steepest-descent",
    "conjugate-gradient",
    "quasi-newton",
    "modified-newton",
];

/// Minimize `objective` from `initial_point` inside `bounds` with a local gradient method.
///
/// `bounds` is a `PointBounds` or a `DesignBox`. Only a verified projected stationarity gives the status
/// "converged"; progress without stationarity can give "stalled". Each callback receives copies, and its
/// exception propagates unchanged.
///
/// Parameters:
/// - `method`: "steepest-descent", "conjugate-gradient", "quasi-newton", or "modified-newton".
/// - `options`: a dict over the defaults: `max_iterations` 100, `max_evaluations` None (it counts objective
///   and constraint rows), `objective_tolerance` 1e-6, `objective_relative_tolerance` 0.0,
///   `gradient_tolerance` 1e-6, `gradient_step` 6.06e-6, `typical_x` 1.0, `use_relative_step_size` True,
///   `gradient_relative_points` None (the default stencil), `evaluation_batch_size` None,
///   `retain_derivative_records` False, `normalize_direction` False, `line_search` (a dict with `kind`
///   "golden-section", the default, "backtracking-search", "strong-wolfe-search" or "approximate-wolfe-search"), `retain_history`, `retain_derivatives`, and
///   `retain_line_search` True, `history_stride` 1, `history_limit` None, and `evaluation` (the merit, see
///   `constraints`). "quasi-newton" reads `curvature_tolerance` 1e-12, `update` ("bfgs" by default
///   or "dfp") and `inverse_update_form` ("product" or "rank-two"). Omitting the form selects
///   rank-two for BFGS and product for DFP. "modified-newton" also reads
///   `hessian_step` 1e-4, `hessian_relative_points` None (the default stencil), and `hessian_differences`
///   "objective-four-probe" ("objective-two-probe" or "gradient-differences"; see the native
///   `HessianDifferences`).
/// - `gradient`, `hessian` ("modified-newton" only): return a finite array of matching shape, or a generator
///   that yields points inside the bounds, receives each counted objective value, and returns the array.
/// - `convergence(state)`: receives a dict with `iteration`, `point`, `starting_point`, `objective_value`,
///   `starting_objective_value`, `tolerance`, and `constraints` (ConstraintResiduals or None); True requests a
///   stationarity check.
/// - `progress(iteration)`: receives an iteration record; True requests a stop.
/// - "conjugate-gradient" also accepts `options["beta"]` ("fletcher-reeves" by default,
///   "polak-ribiere-plus", "hestenes-stiefel", "dai-yuan" or "hager-zhang") and `options["restart"]`
///   ("none" by default or "powell"). Each iteration reports `line_search_name` even without a trace.
/// - `conjugacy_coefficient(current_gradient, previous_gradient, previous_direction)` replaces
///   the default formula for conjugate gradient. It receives projected gradients and the previous
///   unnormalized direction. Both previous vectors start at zero. Return a finite real number.
/// - `line_search(point, direction, maximum_step)`: returns `{step_size, converged, iterations=None}`, or is
///   a generator that yields probe points, receives each counted objective value, and returns that dict. The
///   generator can yield ("trial_gradient", point) to receive a counted gradient. The
///   native code rejects a false `converged` flag and reuses the last matching observation.
/// - `vectorized`: when True, `objective` receives a 2-D array of design rows and returns one value per row.
/// - `constraints`: returns ConstraintResiduals (one per row when vectorized). The method then minimizes the
///   merit of `options["evaluation"]` (`penalty_constant`, penalty and barrier callables, Lagrange
///   multipliers, merit weights; the default merit is the objective). `objective_value` and the records then
///   report the merit; `feasible`, `success`, `status`, and `constraint_violation` come from the residuals
///   and the optional `inequality_tolerances` and `equality_tolerances`.
///
/// Raises `ValueError` for an unknown method or option, a method-specific option, `hessian`, or
/// `conjugacy_coefficient` with another method, and tolerances or `evaluation` without `constraints`.
#[pyfunction(signature = (method, objective, initial_point, bounds, *, options=None, gradient=None, hessian=None, convergence=None, progress=None, conjugacy_coefficient=None, line_search=None, vectorized=false, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None))]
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
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
) -> PyResult<Bound<'py, PyDict>> {
    let Some(canonical) = designopt_core::choice!(method, LOCAL_GRADIENT_METHOD_NAMES) else {
        return Err(PyValueError::new_err(
            designopt_core::choice_names::unknown_choice(
                "local gradient method",
                method,
                LOCAL_GRADIENT_METHOD_NAMES,
            ),
        ));
    };
    let (options, evaluation) = super::constrained::split_evaluation(options)?;
    let settings = method_options_onto(options.as_ref(), default_method_options(canonical))?;
    let selected = settings.method();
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
    let bounds = super::extract_point_bounds(bounds)?;
    let errors = Rc::new(RefCell::new(None));
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints
        .as_ref()
        .map(|callable| super::point::PythonConstraints {
            py,
            callable,
            errors: &errors,
            vectorized,
        });
    let (mut native_constraints, evaluation) = super::constrained::gradient_constraints(
        residuals
            .as_mut()
            .map(|residuals| residuals as &mut dyn ConstraintCallback),
        inequality_tolerances,
        equality_tolerances,
        nonfinite_policy,
        evaluation.as_ref(),
        errors.clone(),
    )?;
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
    // The Python callback receives one copied `ConvergenceState` record and returns a stop request.
    let mut stop_rule = |state: &designopt_point::ConvergenceState<'_>| {
        let result = super::point_records::convergence_state(py, state)
            .and_then(|record| {
                convergence
                    .as_ref()
                    .expect("convergence adapter is used only when supplied")
                    .call1((record,))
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
    // Native line-search callbacks are anonymous. Keep the callable name on both Python paths.
    let custom_name = if selected == GradientMethod::ConjugateGradient
        && let Some(callback) = line_search.as_ref()
    {
        let partial = py.import("functools")?.getattr("partial")?;
        let function = if callback.is_instance(&partial)? {
            callback.getattr("func")?
        } else {
            callback.clone()
        };
        Some(if function.hasattr("__name__")? {
            function.getattr("__name__")?.extract::<String>()?
        } else {
            function.get_type().name()?.to_string()
        })
    } else {
        None
    };
    let mut observer = |record: &GradientIteration| {
        let result = iteration_to_python(py, record)
            .and_then(|item| {
                if let Some(name) = &custom_name {
                    item.set_item("line_search_name", name)?;
                }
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
    let mut coefficient = |current: ArrayView1<'_, f64>,
                           previous: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>| {
        let result = conjugacy_coefficient
            .as_ref()
            .expect("conjugacy adapter is used only when supplied")
            .call1((
                current.to_owned().into_pyarray(py),
                previous.to_owned().into_pyarray(py),
                direction.to_owned().into_pyarray(py),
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
    let mut custom_line = |objective: &mut dyn designopt_point::line_search::LineTrials,
                           point: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>,
                           maximum_step: f64| {
        super::line_search::custom_search(
            py,
            line_search
                .as_ref()
                .expect("custom adapter is used only when supplied"),
            super::line_search::Probes::Smooth(objective),
            point,
            direction,
            maximum_step,
            &bounds,
            &errors,
        )
    };
    let result = if let Some(native_constraints) = native_constraints.as_mut() {
        gradient_method_with_constraints(
            &settings,
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            native_constraints,
            &evaluation,
            callbacks,
            GradientMethodHooks {
                hessian: if hessian.is_some() {
                    Some(&mut second_derivative as &mut dyn Hessian)
                } else {
                    None
                },
                conjugacy_coefficient: if conjugacy_coefficient.is_some() {
                    Some(&mut coefficient)
                } else {
                    None
                },
                line_search: if line_search.is_some() {
                    Some(&mut custom_line as &mut dyn LineSearch)
                } else {
                    None
                },
            },
        )
    } else if line_search.is_some() {
        match &settings {
            GradientMethodOptions::SteepestDescent(options) => steepest_descent_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
                callbacks,
                &mut custom_line,
            ),
            GradientMethodOptions::ConjugateGradient(options) => {
                conjugate_gradient_with_line_search(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    options,
                    callbacks,
                    if conjugacy_coefficient.is_some() {
                        Some(&mut coefficient)
                    } else {
                        None
                    },
                    &mut custom_line,
                )
            }
            GradientMethodOptions::QuasiNewton(options) => quasi_newton_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
                callbacks,
                &mut custom_line,
            ),
            GradientMethodOptions::ModifiedNewton(options) => modified_newton_with_line_search(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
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
        match &settings {
            GradientMethodOptions::SteepestDescent(options) => steepest_descent(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
                callbacks,
            ),
            GradientMethodOptions::ConjugateGradient(options) => conjugate_gradient(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
                callbacks,
                if conjugacy_coefficient.is_some() {
                    Some(&mut coefficient)
                } else {
                    None
                },
            ),
            GradientMethodOptions::QuasiNewton(options) => quasi_newton(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
                callbacks,
            ),
            GradientMethodOptions::ModifiedNewton(options) => modified_newton(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                options,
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
    let item = result_to_python(py, result.map_err(native_error)?)?;
    if let Some(name) = &custom_name {
        for step in item
            .get_item("history")?
            .expect("gradient history")
            .try_iter()?
        {
            step?.set_item("line_search_name", name)?;
        }
    }
    Ok(item)
}

/// Register the local gradient method binding.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_gradient, module)?)?;
    Ok(())
}
