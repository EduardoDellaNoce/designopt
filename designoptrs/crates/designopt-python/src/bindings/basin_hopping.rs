//! Bind basin hopping with independent local and outer merit policies.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{RealArray1, counts_to_python, point_records};
use designopt_point::basin_hopping::{
    BasinHoppingIteration, BasinHoppingOptions, BasinHoppingResult, basin_hopping,
};
use designopt_point::population::ConstraintSelection;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;
use std::rc::Rc;

/// Standalone and workflow calls share the nested solver and merit callback adapters.
pub(super) fn options_from_python(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<BasinHoppingOptions> {
    let Some(options) = options else {
        return Ok(BasinHoppingOptions::default());
    };
    let mut controls = BasinHoppingOptions {
        local_solver: Box::new(super::local_run::solver_from_python(
            py,
            Some(options),
            "limited-memory-bfgs",
            errors,
        )?),
        ..Default::default()
    };
    for (key, value) in options {
        match key.extract::<&str>()? {
            "local_solver" | "local_options" => {}
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "step_size" => controls.step_size = checked_extract(&value)?,
            "temperature" => controls.temperature = checked_extract(&value)?,
            "target_acceptance_rate" => controls.target_acceptance_rate = checked_extract(&value)?,
            "adaptation_interval" => controls.adaptation_interval = checked_extract(&value)?,
            "step_factor" => controls.step_factor = checked_extract(&value)?,
            "constraint_selection" => {
                controls.constraint_selection =
                    ConstraintSelection::from_name(value.extract::<&str>()?).ok_or_else(|| {
                        PyValueError::new_err(
                            "constraint_selection must be feasible-first or scalar-merit",
                        )
                    })?;
            }
            "evaluation" => {
                if !value.is_none() {
                    controls.evaluation =
                        super::constrained::evaluation_options(&value, errors.clone())?;
                }
            }
            "seed" => controls.seed = checked_extract(&value)?,
            "retain_evaluations" => controls.retain_evaluations = checked_extract(&value)?,
            "retain_history" => controls.retain_history = checked_extract(&value)?,
            "history_stride" => controls.history_stride = checked_extract(&value)?,
            "history_limit" => controls.history_limit = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown BasinHoppingOptions option: {name}"
                )));
            }
        }
    }
    Ok(controls)
}

/// Copy the current endpoint and the decision that selected it. Hop evidence is independent of local options.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &BasinHoppingIteration,
    _options: &BasinHoppingOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = point_records::record(py, record, &["evaluation"])?;
    fields.set_item(
        "evaluation",
        point_records::optional_evaluation(py, record.evaluation.as_ref())?,
    )?;
    Ok(fields)
}

/// Keep one Python record per local solve, including the run that supplied the best endpoint.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &BasinHoppingResult,
    options: &BasinHoppingOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    fields.set_item("point", result.point.clone().into_pyarray(py))?;
    fields.set_item("objective_value", result.objective_value)?;
    fields.set_item(
        "initial_point",
        result.initial_point.clone().into_pyarray(py),
    )?;
    fields.set_item("initial_objective_value", result.initial_objective_value)?;
    fields.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    fields.set_item("status", result.status.as_str())?;
    fields.set_item("solver_status", result.solver_status.as_str())?;
    fields.set_item("success", result.success)?;
    fields.set_item("feasible", result.feasible)?;
    fields.set_item("constraint_violation", result.constraint_violation)?;
    fields.set_item("message", &result.message)?;
    fields.set_item("n_iterations", result.n_iterations)?;
    fields.set_item("counts", counts_to_python(py, &result.counts)?)?;
    fields.set_item("elapsed_seconds", result.elapsed_seconds)?;
    fields.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    let history = PyList::empty(py);
    for hop in &result.history {
        history.append(iteration_to_python(py, hop, options)?)?;
    }
    fields.set_item("history", history)?;
    let runs =
        super::local_run::runs_to_python(py, &result.local_runs, Some(&options.local_solver))?;
    let best = result
        .best_run_index
        .map(|index| runs.get_item(index))
        .transpose()?;
    fields.set_item("local_runs", runs)?;
    fields.set_item("best_run_index", result.best_run_index)?;
    fields.set_item("best_run", best)?;
    Ok(fields)
}

/// Search for lower minima by perturbing and locally minimizing a design.
///
/// Each hop adds an independent uniform displacement to each coordinate of the
/// current endpoint. When comparing costs, the Metropolis test accepts an increase
/// d with probability exp(-d / temperature). Zero temperature rejects increases.
///
/// - `initial_point` is one finite design. The search clips it to `bounds`
///   (PointBounds or DesignBox). The local solver must support these bounds.
/// - `objective(point)` returns one scalar. Optional `constraints(point)` returns
///   ConstraintResiduals. With `vectorized=True` both receive a matrix of design
///   rows and return one scalar or residual record per row.
/// - `inequality_tolerances` and `equality_tolerances` set physical constraint
///   tolerances. With constraints, `nonfinite_policy` selects "error" or "reject".
/// - `options` accepts `local_solver` ("limited-memory-bfgs") and its `local_options`.
///   `max_iterations` (100) counts hops after the first solve. `max_evaluations`
///   (100000) counts all objective and constraint rows. Each local solve leaves
///   room for one outer score.
/// - Set the positive displacement half-width `step_size` (0.5), nonnegative
///   `temperature` (1) and unsigned 64-bit `seed` (0). Every `adaptation_interval`
///   hops (10), acceptance above `target_acceptance_rate` (0.5) divides the
///   step by `step_factor` (0.9). Lower rates multiply it by that factor.
///   Both fractions lie strictly between 0 and 1.
/// - `constraint_selection` ("feasible-first") compares constraint excess first.
///   Use "scalar-merit" to compare costs alone and include `evaluation` terms.
/// - `retain_history` (True), `history_stride` (1), `history_limit` (None) and
///   `retain_evaluations` (False) control hop evidence. `progress(hop)` can
///   return True after any completed hop to stop the search.
///
/// Returns the best outer observation and all local runs. The zero-based
/// `best_run_index` and `best_run` are None without a scored local endpoint.
/// Local convergence gives no global guarantee. Invalid controls raise
/// ValueError or TypeError. Callback exceptions propagate.
#[pyfunction(name = "basin_hopping", signature = (objective, initial_point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The scalar methods expose independent callbacks, tolerances and solver controls."
)]
fn py_basin_hopping<'py>(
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
        basin_hopping,
        result_to_python,
    )
}

/// Register the basin hopping solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_basin_hopping, module)?)?;
    Ok(())
}
