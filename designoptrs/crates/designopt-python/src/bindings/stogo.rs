//! Bind stochastic global optimization (StoGO) with counted gradient probes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use super::constrained::PyConstraintResiduals;
use super::optimization_utilities::coordinate_control;
use super::point::PythonObjective;
use super::scalars::checked_extract;
use super::{
    PyPointBounds, RealArray1, callback_failure, counts_to_python, native_error, point_records,
};
use designopt_point::stogo::{
    StogoIteration, StogoOptions, StogoProgressCallback, StogoResult, stogo,
};
use designopt_point::workflow::{PointProblem, PointSolver};
use designopt_point::{Gradient, Objective, ObjectiveGradient};
use ndarray::ArrayView1;
use numpy::ToPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Direct calls and workflow phases share the box search controls.
pub(super) fn options_from_python(options: Option<&Bound<'_, PyDict>>) -> PyResult<StogoOptions> {
    let mut controls = StogoOptions::default();
    let Some(options) = options else {
        return Ok(controls);
    };
    for (key, value) in options {
        match key.extract::<&str>()? {
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "starts_per_box" => controls.starts_per_box = checked_extract(&value)?,
            "local_max_iterations" => controls.local_max_iterations = checked_extract(&value)?,
            "gradient_tolerance" => controls.gradient_tolerance = checked_extract(&value)?,
            "gradient_step" => {
                controls.gradient_step = coordinate_control(&value, "gradient_step")?
            }
            "seed" => controls.seed = checked_extract(&value)?,
            "retain_history" => controls.retain_history = checked_extract(&value)?,
            "history_stride" => controls.history_stride = checked_extract(&value)?,
            "history_limit" => controls.history_limit = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown StogoOptions option: {name}"
                )));
            }
        }
    }
    Ok(controls)
}

/// Keep the same typed bounds in progress and history.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &StogoIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, record, &["bounds"])?;
    item.set_item(
        "bounds",
        PyPointBounds {
            inner: record.bounds.clone(),
        },
    )?;
    Ok(item)
}

/// Keep every local result in call order, independent of box history thinning.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &StogoResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item("initial_point", result.initial_point.to_pyarray(py))?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item(
        "final_constraints",
        result
            .final_constraints
            .clone()
            .map(|inner| PyConstraintResiduals { inner }),
    )?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("budget_exhausted", result.budget_exhausted)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    let history = PyList::empty(py);
    for step in &result.history {
        history.append(iteration_to_python(py, step)?)?;
    }
    item.set_item("history", history)?;
    let boxes = PyList::empty(py);
    for domain in &result.local_bounds {
        boxes.append(PyPointBounds {
            inner: domain.clone(),
        })?;
    }
    item.set_item("local_bounds", boxes)?;
    // The converter needs only the local method to dispatch its retained evidence.
    let local = PointSolver::LimitedMemoryBfgs(Default::default());
    item.set_item(
        "local_runs",
        super::local_run::runs_to_python(py, &result.local_runs, Some(&local))?,
    )?;
    Ok(item)
}

/// Minimize a smooth box objective by stochastic global optimization (StoGO).
///
/// Sampled gradients rank boxes for subdivision. These estimates cannot certify
/// global optimality. Each local run keeps its own status in `local_runs`.
///
/// Parameters
/// ----------
/// objective, initial_point, bounds
///     A scalar function of one design, one finite start and a continuous
///     PointBounds or DesignBox with finite bounds and widths.
/// options
///     StogoOptions dictionary. `max_iterations` (31) counts boxes.
///     `max_evaluations` (100000) caps all objective rows, including probes.
///     `starts_per_box` (2) and `local_max_iterations` (40) are positive.
///     Fewer starts or shorter searches save work but can miss minima.
///     `gradient_tolerance` (1e-6) sets the nonnegative local stopping threshold.
///     `seed` (0) selects a repeatable native random stream.
///     `retain_history`, `history_stride` and `history_limit` select box records.
/// gradient
///     Optional gradient of one design. A generator may yield probe points
///     for counted objective evaluations. Otherwise the solver uses three-point
///     differences with positive relative `gradient_step`, scalar or per coordinate.
/// progress
///     Receives each box visit even without history. True requests a stop.
/// vectorized
///     True passes a matrix of design rows to the objective. Return a vector
///     with one scalar per row. The gradient still takes one design.
///
/// Returns the best observation, work counts, box history and local runs.
/// Invalid controls raise ValueError or TypeError. Callback exceptions propagate.
#[pyfunction(name = "stogo", signature = (objective, initial_point, bounds, *, options=None, gradient=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The scalar interface exposes independent gradient and progress callbacks."
)]
fn py_stogo<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("gradient", gradient.as_ref()),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|function| !function.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    let domain = super::extract_point_bounds(bounds)?;
    let errors = RefCell::new(None);
    let settings = options_from_python(options)?;
    let mut scalar = PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut problem = PointProblem::new(&mut scalar, domain.clone(), initial_point.as_array());
    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                gradient.as_ref().expect("supplied gradient"),
                objective,
                point,
                &domain,
                &errors,
            )?;
            match value.extract::<RealArray1>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    let mut observe = |step: &StogoIteration| {
        let reply = iteration_to_python(py, step)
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
    let gradient = gradient
        .as_ref()
        .map(|_| &mut derivative as &mut dyn Gradient);
    let progress = progress
        .as_ref()
        .map(|_| &mut observe as &mut StogoProgressCallback<'_>);
    let result = stogo(&mut problem, &settings, gradient, progress);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Register the direct box search.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_stogo, module)?)
}
