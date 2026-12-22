//! Expose bounded line-search Newton steps and their inner solve evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::local_methods::{call_product, product_difference};
use super::optimization_utilities::{coordinate_control, relative_points};
use super::scalars::checked_extract;
use super::{RealArray1, callback_failure, native_error, point_records};
use designopt_core::choice_names::unknown_choice;
use designopt_point::constrained::ConstraintCallback;
use designopt_point::line_search::{LineSearch, LineTrials};
use designopt_point::truncated_newton::*;
use designopt_point::{
    FirstDerivativeStencil, Gradient, HessianVectorFunction, Objective, ObjectiveGradient,
};
use ndarray::ArrayView1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;
use std::rc::Rc;

/// Map the public stencil names to the bound-aware gradient formulas.
pub(super) fn first_derivative_stencil(
    value: &Bound<'_, PyAny>,
) -> PyResult<FirstDerivativeStencil> {
    const NAMES: &[&str] = &["three-point", "two-point"];
    let name = value.extract::<&str>()?;
    match designopt_core::choice!(name, NAMES) {
        Some("three-point") => Ok(FirstDerivativeStencil::Central),
        Some("two-point") => Ok(FirstDerivativeStencil::Forward),
        _ => Err(PyValueError::new_err(unknown_choice(
            "first_derivative_stencil",
            name,
            NAMES,
        ))),
    }
}

pub(super) fn options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<TruncatedNewtonOptions> {
    let mut settings = TruncatedNewtonOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(settings);
    };
    for (key, value) in dictionary {
        let field = key.extract::<&str>()?;
        match field {
            "max_iterations" => settings.max_iterations = checked_extract(&value)?,
            "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
            "gradient_tolerance" => settings.gradient_tolerance = checked_extract(&value)?,
            "max_inner_iterations" => settings.max_inner_iterations = checked_extract(&value)?,
            "use_relative_step_size" => settings.use_relative_step_size = checked_extract(&value)?,
            "evaluation_batch_size" => settings.evaluation_batch_size = checked_extract(&value)?,
            "retain_derivatives" => settings.retain_derivatives = checked_extract(&value)?,
            "retain_derivative_records" => {
                settings.retain_derivative_records = checked_extract(&value)?
            }
            "retain_line_search" => settings.retain_line_search = checked_extract(&value)?,
            "retain_evaluations" => settings.retain_evaluations = checked_extract(&value)?,
            "history_stride" => settings.history_stride = checked_extract(&value)?,
            "history_limit" => settings.history_limit = checked_extract(&value)?,
            "gradient_step" => settings.gradient_step = coordinate_control(&value, field)?,
            "typical_x" => settings.typical_x = coordinate_control(&value, field)?,
            "gradient_relative_points" => {
                settings.gradient_relative_points = relative_points(&value)?
            }
            "first_derivative_stencil" => {
                settings.first_derivative_stencil = first_derivative_stencil(&value)?
            }
            "line_search" => {
                settings.line_search = super::gradient::line_options(value.cast::<PyDict>()?)?
            }
            "hessian_vector_difference" => {
                settings.hessian_vector_difference = value
                    .extract::<Option<String>>()?
                    .as_deref()
                    .map(|name| product_difference(field, name))
                    .transpose()?;
            }
            "forcing" => {
                let name = value.extract::<&str>()?;
                settings.forcing = TruncatedNewtonForcing::from_name(name).ok_or_else(|| {
                    PyValueError::new_err(unknown_choice(
                        field,
                        name,
                        &TruncatedNewtonForcing::ALL.map(TruncatedNewtonForcing::as_str),
                    ))
                })?;
            }
            "preconditioner" => {
                let name = value.extract::<&str>()?;
                settings.preconditioner = TruncatedNewtonPreconditioner::from_name(name)
                    .ok_or_else(|| {
                        PyValueError::new_err(unknown_choice(
                            field,
                            name,
                            &TruncatedNewtonPreconditioner::ALL
                                .map(TruncatedNewtonPreconditioner::as_str),
                        ))
                    })?;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown TruncatedNewtonOptions option: {field}"
                )));
            }
        }
    }
    Ok(settings)
}

fn iteration<'py>(
    py: Python<'py>,
    step: &TruncatedNewtonIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, step, &["evaluation", "line_search"])?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, step.evaluation.as_ref())?,
    )?;
    item.set_item(
        "line_search",
        step.line_search
            .as_ref()
            .map(|line| super::gradient::line_to_python(py, line))
            .transpose()?,
    )?;
    Ok(item)
}

pub(super) fn result<'py>(
    py: Python<'py>,
    value: &TruncatedNewtonResult,
) -> PyResult<Bound<'py, PyDict>> {
    point_records::with_history(py, value, &value.history, iteration)
}

/// Minimize a smooth bounded merit by truncated Newton steps.
///
/// The inner conjugate gradient solve uses Hessian-vector products. Supply
/// `hessian_vector_function(point, vector)` or let the solver difference gradients.
/// With constraints, both derivatives must include the terms of `options["evaluation"]`.
/// A vectorized objective and constraints receive one design per row.
/// The gradient and product callbacks receive vectors.
///
/// `forcing` selects "superlinear" (default), "quadratic" or "constant".
/// `max_inner_iterations` defaults to the design dimension. Diagonal preconditioning
/// costs one extra product per free variable. Armijo backtracking is the default.
/// Set `options["line_search"]["kind"]` for Wolfe tests or supply a custom
/// `line_search` as in `optimize_gradient`. A true progress reply stops the run.
///
/// Return projected-gradient evidence, work counts and retained searches.
/// Each search reports `inner_iterations`, `inner_exit` and `hessian_vector_products`.
/// Stationarity of the merit can hold at a saddle. Residuals decide feasibility.
#[pyfunction(name = "truncated_newton", signature = (objective, initial_point, bounds, *, options=None, gradient=None, hessian_vector_function=None, line_search=None, progress=None, vectorized=false, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None))]
#[allow(clippy::too_many_arguments)]
fn py_truncated_newton<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    hessian_vector_function: Option<Bound<'py, PyAny>>,
    line_search: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let (dictionary, evaluation) = super::constrained::split_evaluation(options)?;
    let settings = self::options(dictionary.as_ref())?;
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("gradient", gradient.as_ref()),
        ("hessian_vector_function", hessian_vector_function.as_ref()),
        ("line_search", line_search.as_ref()),
        ("progress", progress.as_ref()),
        ("constraints", constraints.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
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
                gradient.as_ref().expect("supplied gradient"),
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
    let mut apply = |x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
        call_product(
            py,
            hessian_vector_function.as_ref().expect("supplied product"),
            x,
            v,
            &errors,
        )
    };
    let mut search = |trials: &mut dyn LineTrials,
                      point: ArrayView1<'_, f64>,
                      direction: ArrayView1<'_, f64>,
                      maximum: f64| {
        super::line_search::custom_search(
            py,
            line_search.as_ref().expect("supplied search"),
            super::line_search::Probes::Smooth(trials),
            point,
            direction,
            maximum,
            &bounds,
            &errors,
        )
    };
    let mut observer = |step: &TruncatedNewtonIteration| {
        let reply = iteration(py, step)
            .and_then(|item| progress.as_ref().expect("supplied progress").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let derivative = gradient
        .as_ref()
        .map(|_| &mut derivative as &mut dyn Gradient);
    let apply = hessian_vector_function
        .as_ref()
        .map(|_| &mut apply as &mut HessianVectorFunction<'_>);
    let search = line_search
        .as_ref()
        .map(|_| &mut search as &mut dyn LineSearch);
    let observer = progress
        .as_ref()
        .map(|_| &mut observer as &mut TruncatedNewtonProgressCallback<'_>);
    let outcome = match native_constraints.as_mut() {
        Some(constraints) => truncated_newton_with_constraints(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            constraints,
            &settings,
            &evaluation,
            derivative,
            apply,
            search,
            observer,
        ),
        None => truncated_newton(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            &settings,
            derivative,
            apply,
            search,
            observer,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result(py, &outcome.map_err(native_error)?)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_truncated_newton, module)?)
}
