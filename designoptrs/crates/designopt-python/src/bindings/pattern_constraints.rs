//! Bind native feasibility-first coordinate polling without replacing physical residual evidence.

use super::constrained::PyConstraintResiduals;
use super::{PyDesignBox, RealArray1, callback_failure, counts_to_python, native_error};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::*;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Read constrained pattern-search controls: `search` (the `pattern_search` options) and `skip_ruled_out_constraints`.
///
/// Input: None or a dictionary with those keys. Output: the native `ConstrainedPatternSearchOptions`, with
/// the native defaults for omitted keys. Unknown keys raise ValueError.
pub(super) fn options_from_python(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<ConstrainedPatternSearchOptions> {
    let mut settings = ConstrainedPatternSearchOptions::default();
    if let Some(dictionary) = options {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "search" => {
                    settings.search = super::pattern::options_from_python(
                        Some(value.cast::<PyDict>()?),
                        settings.search,
                    )?
                }
                "skip_ruled_out_constraints" => {
                    settings.skip_ruled_out_constraints = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown constrained pattern-search option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Copy every original-model ConstrainedPollEvaluation field with owned arrays and exact native counts.
/// A candidate whose constraint row `skip_ruled_out_constraints` skipped has constraints,
/// violation, and feasible set to None.
fn poll_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedPollEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", record.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item(
        "constraints",
        record
            .constraints
            .as_ref()
            .map(|residuals| PyConstraintResiduals {
                inner: residuals.clone(),
            }),
    )?;
    item.set_item("violation", record.violation)?;
    item.set_item("feasible", record.feasible)?;
    item.set_item("accepted", record.accepted)?;
    Ok(item)
}

/// Copy every original-model ConstrainedPatternSearchIteration field with owned arrays and exact native counts.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedPatternSearchIteration,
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
        "constraints",
        PyConstraintResiduals {
            inner: record.constraints.clone(),
        },
    )?;
    item.set_item("violation", record.violation)?;
    item.set_item("feasible", record.feasible)?;
    item.set_item("mesh_size", record.mesh_size)?;
    item.set_item("next_mesh_size", record.next_mesh_size)?;
    item.set_item("poll_complete", record.poll_complete)?;
    item.set_item("n_poll_evaluations", record.n_poll_evaluations)?;
    let poll_evaluations = PyList::empty(py);
    for value in &record.poll_evaluations {
        poll_evaluations.append(poll_to_python(py, value)?)?;
    }
    item.set_item("poll_evaluations", poll_evaluations)?;
    item.set_item("accepted", record.accepted)?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Copy every original-model ConstrainedPatternSearchResult field with owned arrays and exact native counts.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedPatternSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", record.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item(
        "initial_point",
        record.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", record.initial_objective_value)?;
    item.set_item(
        "initial_constraints",
        record
            .initial_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item(
        "final_constraints",
        record
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("violation", record.violation)?;
    item.set_item("constraint_violation", record.constraint_violation)?;
    item.set_item("status", record.status.as_str())?;
    item.set_item("solver_status", record.solver_status.as_str())?;
    item.set_item("success", record.success)?;
    item.set_item("feasible", record.feasible)?;
    item.set_item("message", &record.message)?;
    item.set_item("n_iterations", record.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("rejected_evaluations", record.rejected_evaluations)?;
    item.set_item("final_mesh_size", record.final_mesh_size)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    let history = PyList::empty(py);
    for value in &record.history {
        history.append(iteration_to_python(py, value)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Minimize an original scalar with feasibility-first coordinate polls and one total callback-row budget.
///
/// Objective receives an owned finite point and returns a real scalar; positive
/// infinity rejects a design. Constraints returns ConstraintResiduals with lengths
/// defined by tolerance vectors. Options contain search controls; search.max_evaluations
/// caps objective plus combined residual callback rows. Progress observes copied physical poll evidence
/// and returns a Boolean stop. Return retained original values, signed residuals,
/// exact paired work, rejection count, geometric status, and optional history.
/// Native comparison prefers physical feasibility and then scalar improvement.
/// Among infeasible candidates it reduces tolerance-adjusted violation first.
/// Geometric convergence does not establish stationarity or global optimality.
/// Returned residuals describe retained observations; no fresh final pair is implied.
/// Objective admission precedes residual admission. A later denial keeps charged objective rows.
/// Missing initial residual evidence returns feasible=None. solver_status preserves the loop stop.
/// With vectorized=True the objective and constraints receive one 2-D array of design rows per
/// call; the objective returns one value per row and the constraints return a sequence with one
/// ConstraintResiduals per row. Only a complete poll (`complete_poll=True`) is one call per channel;
/// the default first-improvement poll passes one row per call.
#[pyfunction(name = "pattern_search_with_constraints", signature = (objective, initial_point, bounds, constraints, *, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Physical residuals, domain, search controls, and progress are separate inputs."
)]
fn py_pattern_search_with_constraints<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &PyDesignBox,
    constraints: Bound<'py, PyAny>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = options_from_python(options)?;
    let errors = RefCell::new(None);
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = super::point::PythonConstraints {
        py,
        callable: &constraints,
        errors: &errors,
        vectorized,
    };
    let mut nonlinear = super::constrained::apply_nonfinite_policy(
        NonlinearConstraints::with_optional_tolerances(
            &mut residuals,
            inequality_tolerances.map(|array| array.0),
            equality_tolerances.map(|array| array.0),
        )
        .map_err(native_error)?,
        nonfinite_policy,
    )?;
    let mut observer = |record: &ConstrainedPatternSearchIteration| {
        let result = iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = pattern_search_with_constraints(
        &mut scalar,
        initial_point.as_array(),
        &bounds.inner,
        &mut nonlinear,
        &settings,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Register complete native feasibility-first constrained coordinate polling.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        py_pattern_search_with_constraints,
        module
    )?)?;
    Ok(())
}
