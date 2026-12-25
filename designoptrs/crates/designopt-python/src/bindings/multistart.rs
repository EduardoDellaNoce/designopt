//! Expose multistart batches and their nested local solves.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{RealArray1, RealArrayDyn, counts_to_python, point_records};
use designopt_point::multistart::{
    MultistartIteration, MultistartOptions, MultistartResult, StartSelection, multistart,
};
use designopt_point::population::ConstraintSelection;
use numpy::ToPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Keep callbacks from both merit policies in the same error slot.
pub(super) fn options_from_python(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<MultistartOptions> {
    let mut settings = MultistartOptions {
        local_solver: Box::new(super::local_run::solver_from_python(
            py,
            options,
            "nelder-mead",
            errors,
        )?),
        ..Default::default()
    };
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<&str>()? {
                "local_solver" | "local_options" => {}
                "start_selection" => {
                    settings.start_selection = StartSelection::from_name(value.extract::<&str>()?)
                        .ok_or_else(|| {
                            PyValueError::new_err(
                                "start_selection must be all, mlsl or scatter-search",
                            )
                        })?;
                }
                "batch_size" => settings.batch_size = checked_extract(&value)?,
                "max_iterations" => settings.max_iterations = checked_extract(&value)?,
                "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
                "sigma" => settings.sigma = checked_extract(&value)?,
                "penalty_weight" => settings.penalty_weight = checked_extract(&value)?,
                "distance_factor" => settings.distance_factor = checked_extract(&value)?,
                "wait_cycle" => settings.wait_cycle = checked_extract(&value)?,
                "threshold_factor" => settings.threshold_factor = checked_extract(&value)?,
                "candidate_tolerance" => settings.candidate_tolerance = checked_extract(&value)?,
                "estimate_unseen" => settings.estimate_unseen = checked_extract(&value)?,
                "constraint_selection" => {
                    settings.constraint_selection = ConstraintSelection::from_name(
                        value.extract::<&str>()?,
                    )
                    .ok_or_else(|| {
                        PyValueError::new_err(
                            "constraint_selection must be feasible-first or scalar-merit",
                        )
                    })?;
                }
                "evaluation" => {
                    settings.evaluation =
                        super::constrained::evaluation_options(&value, errors.clone())?;
                }
                "seed" => settings.seed = checked_extract(&value)?,
                "retain_history" => settings.retain_history = checked_extract(&value)?,
                "history_stride" => settings.history_stride = checked_extract(&value)?,
                "history_limit" => settings.history_limit = checked_extract(&value)?,
                "retain_evaluations" => settings.retain_evaluations = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown MultistartOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

fn iteration_to_python<'py>(
    py: Python<'py>,
    step: &MultistartIteration,
    _: &MultistartOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, step, &["evaluation"])?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, step.evaluation.as_ref())?,
    )?;
    Ok(item)
}

/// Link each candidate to its local run without copying the nested history.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &MultistartResult,
    options: &MultistartOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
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
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("initial_point", result.initial_point.to_pyarray(py))?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    let history = PyList::empty(py);
    for step in &result.history {
        history.append(iteration_to_python(py, step, options)?)?;
    }
    item.set_item("history", history)?;
    let runs =
        super::local_run::runs_to_python(py, &result.local_runs, Some(&options.local_solver))?;
    let candidates = PyList::empty(py);
    for &index in &result.candidate_indices {
        candidates.append(runs.get_item(index)?)?;
    }
    item.set_item("local_runs", runs)?;
    item.set_item("candidate_indices", &result.candidate_indices)?;
    item.set_item("candidates", candidates)?;
    item.set_item("estimated_unseen_minima", result.estimated_unseen_minima)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(item)
}

/// Minimize a scalar objective with local searches from selected samples in a finite box.
///
/// Multi-level single linkage (mlsl) suppresses starts near better samples.
/// Scatter search filters starts by merit and distance. Screening saves work but can miss minima.
///
/// - `initial_design` is one point or a matrix of rows in `bounds` (PointBounds or DesignBox).
/// - `objective(point)` returns a scalar. Optional `constraints(point)` returns ConstraintResiduals.
///   With `vectorized=True`, each callback accepts a matrix and returns one result per row.
/// - `options` sets `start_selection` ("all", "mlsl" or "scatter-search"), `local_solver`
///   ("nelder-mead") and `local_options`. The first batch includes all initial rows.
/// - `batch_size` (8), `max_iterations` (4 batches), `max_evaluations` (100000 objective
///   and constraint rows) and `seed` (0) control sampling. Each run reserves an outer endpoint score.
/// - `sigma` (4) scales the linkage volume. Scatter search uses `penalty_weight` (1000),
///   `distance_factor` (0.75), `wait_cycle` (20) and `threshold_factor` (0.2).
/// - `constraint_selection` defaults to "feasible-first". Use "scalar-merit" for penalty terms in `evaluation`.
/// - `retain_history` (True), `history_stride` (1), `history_limit` (None) and `retain_evaluations`
///   (False) control batch records. `progress(batch)` returns True to stop after a batch.
///
/// Return the outer incumbent, counts and all local runs. `candidates` references the runs
/// selected by zero-based `candidate_indices`. Their endpoints differ by more than
/// `candidate_tolerance` (1e-6 design units). With "all", `estimate_unseen` (False)
/// estimates unseen minima from uniform draws. No limit certifies a global minimum.
/// Invalid options, bounds and starts raise ValueError. Callback exceptions propagate.
#[pyfunction(name = "multistart", signature = (objective, initial_design, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the constraint, progress and vectorization keywords explicit."
)]
fn py_multistart<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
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
        Some(initial_design),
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
        multistart,
        result_to_python,
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_multistart, module)?)
}
