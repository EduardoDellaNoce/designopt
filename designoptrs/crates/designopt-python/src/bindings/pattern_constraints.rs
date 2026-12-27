//! Pattern search with nonlinear constraints and optional progressive barrier.

use super::constrained::PyConstraintResiduals;
use super::point_records;
use super::{PyDesignBox, RealArray1, callback_failure, native_error};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Read constrained pattern-search controls: `search` (the `pattern_search` options) and
/// `skip_ruled_out_constraints`.
///
/// Input: None or a dictionary with those keys. Output: the `ConstrainedPatternSearchOptions`, with the
/// defaults for omitted keys. An unknown key raises `ValueError`.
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

/// Copy one evaluated poll candidate.
///
/// A candidate whose constraint row `skip_ruled_out_constraints` skipped has `constraints`, `violation`, and
/// `feasible` set to None.
fn poll_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedPollEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, record, &["constraints"])?;
    item.set_item(
        "constraints",
        record
            .constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    Ok(item)
}

/// Copy one constrained poll iteration.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedPatternSearchIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, record, &["constraints", "poll_evaluations"])?;
    item.set_item(
        "constraints",
        PyConstraintResiduals {
            inner: record.constraints.clone(),
        },
    )?;
    let poll_evaluations = PyList::empty(py);
    for value in &record.poll_evaluations {
        poll_evaluations.append(poll_to_python(py, value)?)?;
    }
    item.set_item("poll_evaluations", poll_evaluations)?;
    Ok(item)
}

/// Copy a constrained pattern search result.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedPatternSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(
        py,
        record,
        &["initial_constraints", "final_constraints", "history"],
    )?;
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
    let history = PyList::empty(py);
    for value in &record.history {
        history.append(iteration_to_python(py, value)?)?;
    }
    item.set_item("history", history)?;
    point_records::move_before(item, &["constraint_violation"], "status")
}

/// Minimize `objective` inside a finite box subject to `constraints`, by pattern search.
///
/// By default, `search["constraint_handling"]` is `current`. This favors feasibility, then lower
/// objective among feasible designs or lower violation among infeasible designs. With
/// `progressive-barrier`, polls also test an infeasible center within a decreasing violation limit.
/// The barrier needs all constraint rows. Each record reports the limit `h_max` and the
/// `infeasible_point` after the poll. The result favors the feasible design when available.
///
/// Parameters:
/// - `objective(point)`: receives a copy of a finite point and returns a real value; +inf rejects the design.
/// - `constraints(point)`: returns ConstraintResiduals; the tolerance vectors set the residual lengths.
/// - `options`: `search` (the `pattern_search` options; `search["max_evaluations"]` counts objective and
///   constraint rows together) and `skip_ruled_out_constraints` (default False).
///   With `search["reuse_poll_values"]`, only complete objective and constraint pairs can be reused.
/// - `progress(iteration)`: receives a copy of each poll iteration; True requests a stop.
/// - `vectorized`: when True, both callbacks receive a 2-D array of design rows; `objective` returns one value
///   per row and `constraints` returns one ConstraintResiduals per row. A complete poll batches new rows.
///   A first-improvement poll passes one row per call.
///
/// The objective is evaluated before the residuals; when the residual call is then denied, the objective
/// rows stay counted. Returns a dict with the kept objective values and signed residuals (from the kept
/// evaluations, not a new final evaluation), the counts, the rejection count, the status, `solver_status`
/// (the stop of the loop), and the optional history. Without residuals at the initial point, `feasible` is
/// None.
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

/// Register the constrained pattern search binding.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        py_pattern_search_with_constraints,
        module
    )?)?;
    Ok(())
}
