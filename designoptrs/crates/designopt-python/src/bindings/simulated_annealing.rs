//! Bind annealing blocks and preserve separate evidence for local refinements.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{RealArray1, counts_to_python, point_records};
use designopt_core::choice_names::unknown_choice;
use designopt_point::EvaluationOptions;
use designopt_point::simulated_annealing::{
    AnnealingSchedule, AnnealingVisiting, SimulatedAnnealingIteration, SimulatedAnnealingOptions,
    SimulatedAnnealingResult, simulated_annealing,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Keep exceptions from the merit policy and local solver in the same slot.
pub(super) fn options_from_python(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<SimulatedAnnealingOptions> {
    let mut settings = super::subplex::options_from_python(options, errors.clone(), read_controls)?;
    settings.local_solver = super::local_run::optional_solver_from_python(py, options, errors)?;
    Ok(settings)
}

fn read_controls(
    settings: Option<&Bound<'_, PyDict>>,
    evaluation: EvaluationOptions,
) -> PyResult<SimulatedAnnealingOptions> {
    let mut options = SimulatedAnnealingOptions {
        evaluation,
        ..Default::default()
    };
    let Some(settings) = settings else {
        return Ok(options);
    };
    for (key, value) in settings {
        match key.extract::<&str>()? {
            "visiting" => {
                let name = value.extract::<&str>()?;
                options.visiting = AnnealingVisiting::from_name(name).ok_or_else(|| {
                    PyValueError::new_err(unknown_choice(
                        "visiting",
                        name,
                        &AnnealingVisiting::ALL.map(AnnealingVisiting::as_str),
                    ))
                })?;
            }
            "schedule" => {
                let name = value.extract::<&str>()?;
                options.schedule = AnnealingSchedule::from_name(name).ok_or_else(|| {
                    PyValueError::new_err(unknown_choice(
                        "schedule",
                        name,
                        &AnnealingSchedule::ALL.map(AnnealingSchedule::as_str),
                    ))
                })?;
            }
            "initial_temperature" => options.initial_temperature = checked_extract(&value)?,
            "step_scale" => options.step_scale = checked_extract(&value)?,
            "visiting_q" => options.visiting_q = checked_extract(&value)?,
            "acceptance_q" => options.acceptance_q = checked_extract(&value)?,
            "cooling_rate" => options.cooling_rate = checked_extract(&value)?,
            "block_size" => options.block_size = checked_extract(&value)?,
            "reanneal_ratio" => options.reanneal_ratio = checked_extract(&value)?,
            "max_reanneals" => options.max_reanneals = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "seed" => options.seed = checked_extract(&value)?,
            "retain_history" => options.retain_history = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            "retain_evaluations" => options.retain_evaluations = checked_extract(&value)?,
            "local_solver" | "local_options" => continue,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown SimulatedAnnealingOptions option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// The block already contains all retained fields. Conversion needs no solver options.
fn iteration_to_python<'py>(
    py: Python<'py>,
    block: &SimulatedAnnealingIteration,
    _: &SimulatedAnnealingOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, block, &["evaluation"])?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, block.evaluation.as_ref())?,
    )?;
    Ok(item)
}

pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &SimulatedAnnealingResult,
    options: &SimulatedAnnealingOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item(
        "initial_point",
        result.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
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
    let history = PyList::empty(py);
    for block in &result.history {
        history.append(iteration_to_python(py, block, options)?)?;
    }
    item.set_item("history", history)?;
    item.set_item(
        "local_runs",
        super::local_run::runs_to_python(py, &result.local_runs, options.local_solver.as_deref())?,
    )?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    Ok(item)
}

/// Search a finite box by simulated annealing.
///
/// The current point may move uphill to leave a local minimum. The best point keeps the lowest merit.
///
/// - `initial_point` is one continuous design in `bounds` (PointBounds or DesignBox).
/// - `objective(point)` returns a scalar. Optional `constraints(point)` returns ConstraintResiduals.
///   With `vectorized=True`, callbacks receive a design matrix. Return a vector of objectives
///   or a sequence of constraint records, one per row.
/// - With constraints, `nonfinite_policy` selects "error" or "reject". The two tolerance vectors
///   set physical feasibility limits. `options.evaluation` sets the merit policy.
/// - `options` selects the visiting law (gaussian, cauchy or tsallis) and cooling schedule
///   (geometric, logarithmic or tsallis). Use a typical uphill cost for `initial_temperature`.
///   Each block has `block_size` trials. Cooling below `reanneal_ratio` times the initial
///   temperature restarts the schedule up to `max_reanneals` times.
/// - `seed` in options controls annealing. The optional `local_solver` uses its own `local_options`
///   on improvements. Its objective and constraint rows count toward `max_evaluations`.
/// - `progress(block)` receives every complete block. Return True to stop.
///
/// Return the best outer observation, counts, block history, local runs and initial generator state.
/// Invalid controls, bounds and starts raise ValueError. Callback exceptions propagate.
#[pyfunction(name = "simulated_annealing", signature = (objective, initial_point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the constraint, progress and vectorization keywords explicit."
)]
fn py_simulated_annealing<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    super::dividing_rectangles::solve_global(
        py,
        objective,
        Some(initial_point),
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        options_from_python,
        iteration_to_python,
        simulated_annealing,
        result_to_python,
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_simulated_annealing, module)?)
}
