//! Expose triangulation records and the local evidence of each graph minimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{RealArray1, RealArrayDyn, counts_to_python, point_records};
use designopt_point::population::ConstraintSelection;
use designopt_point::simplicial_homology_global_optimization::{
    SimplicialHomologyIteration, SimplicialHomologyOptions, SimplicialHomologyResult,
    simplicial_homology_global_optimization,
};
use numpy::ToPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Keep callbacks from both merit policies in the same error slot.
pub(super) fn options_from_python(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<SimplicialHomologyOptions> {
    let mut settings = SimplicialHomologyOptions {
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
                "initial_subdivisions" => settings.initial_subdivisions = checked_extract(&value)?,
                "stable_iterations" => settings.stable_iterations = checked_extract(&value)?,
                "max_iterations" => settings.max_iterations = checked_extract(&value)?,
                "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
                "candidate_tolerance" => settings.candidate_tolerance = checked_extract(&value)?,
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
                "retain_history" => settings.retain_history = checked_extract(&value)?,
                "history_stride" => settings.history_stride = checked_extract(&value)?,
                "history_limit" => settings.history_limit = checked_extract(&value)?,
                "retain_evaluations" => settings.retain_evaluations = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown SimplicialHomologyOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

fn iteration_to_python<'py>(
    py: Python<'py>,
    step: &SimplicialHomologyIteration,
    _: &SimplicialHomologyOptions,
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
    result: &SimplicialHomologyResult,
    options: &SimplicialHomologyOptions,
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
    item.set_item("budget_exhausted", result.budget_exhausted)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("initial_point", result.initial_point.to_pyarray(py))?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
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
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(item)
}

/// Search a finite continuous box by refining a triangulation.
///
/// Vertices ranked strictly better than every neighbor start local solves.
/// An empty pool starts one solve at the best finite vertex.
/// Refinement reuses vertex observations and assumes deterministic callbacks.
///
/// - `initial_design` is one vector or a matrix with one design per row.
///   The grid starts at the lower corner of `bounds` (PointBounds or DesignBox).
///   Without observations, the result uses the projected first row or the lower corner.
/// - `objective(point)` returns a scalar. Optional `constraints(point)` returns ConstraintResiduals.
///   With `vectorized=True`, each callback receives a matrix and returns one result per row.
/// - The tolerance vectors set physical feasibility limits. With constraints,
///   `nonfinite_policy` selects "error" or "reject".
/// - In `options`, `initial_subdivisions` sets intervals per free coordinate (2 by default).
///   Each grid doubles this count. `max_iterations` limits grids (6).
///   `stable_iterations` stops after an unchanged pool size across this many refinements (2).
///   None disables this stop. A smaller count can miss narrow basins.
/// - `local_solver` defaults to "nelder-mead" with its own `local_options`.
///   `max_evaluations` limits combined objective and constraint rows (100000),
///   including local runs and fresh endpoint observations.
/// - `constraint_selection` defaults to "feasible-first". Use "scalar-merit" for penalty terms in `evaluation`.
/// - `retain_history` (True), `history_stride` (1), `history_limit` (None) and `retain_evaluations`
///   (False) control grid records. Return True from `progress(grid)` to stop after a completed grid.
///
/// Return the best outer observation, counts, history and all local runs.
/// `candidates` references the runs selected by zero-based `candidate_indices`.
/// Their endpoints differ by more than `candidate_tolerance` (1e-6 design units).
/// A stable pool size does not certify global optimality.
/// Invalid controls raise ValueError or TypeError. Callback exceptions propagate.
#[pyfunction(name = "simplicial_homology_global_optimization", signature = (objective, initial_design, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the constraint, progress and vectorization keywords explicit."
)]
fn py_simplicial_homology_global_optimization<'py>(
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
        simplicial_homology_global_optimization,
        result_to_python,
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        py_simplicial_homology_global_optimization,
        module
    )?)
}
