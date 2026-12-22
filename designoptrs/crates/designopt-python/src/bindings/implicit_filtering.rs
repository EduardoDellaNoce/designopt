//! Bind implicit filtering and its stencil observations to Python.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{RealArray1, point_records};
use designopt_point::EvaluationOptions;
use designopt_point::implicit_filtering::{
    ImplicitFilteringIteration, ImplicitFilteringOptions, ImplicitFilteringResult,
    implicit_filtering,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;
use std::rc::Rc;

/// Read scalar controls after the shared adapter has bound the merit callbacks.
fn read_options(
    dictionary: Option<&Bound<'_, PyDict>>,
    evaluation: EvaluationOptions,
) -> PyResult<ImplicitFilteringOptions> {
    let mut options = ImplicitFilteringOptions {
        evaluation,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "initial_scale" => options.initial_scale = checked_extract(&value)?,
                "minimum_scale" => options.minimum_scale = checked_extract(&value)?,
                "max_backtracks" => options.max_backtracks = checked_extract(&value)?,
                "max_iterations" => options.max_iterations = checked_extract(&value)?,
                "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "history_stride" => options.history_stride = checked_extract(&value)?,
                "history_limit" => options.history_limit = checked_extract(&value)?,
                "retain_stencil" => options.retain_stencil = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown ImplicitFilteringOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read the same controls for the solve workflow, including its merit policy.
pub(super) fn options_from_python(
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<ImplicitFilteringOptions> {
    super::subplex::options_from_python(options, errors.clone(), read_options)
}

/// Copy the completed iteration before calling the progress hook.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &ImplicitFilteringIteration,
) -> PyResult<Bound<'py, PyDict>> {
    point_records::record(py, record, &[])
}

/// Return the accepted residuals as a ConstraintResiduals instance when available.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &ImplicitFilteringResult,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = point_records::record(py, result, &["final_constraints"])?;
    fields.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    Ok(fields)
}

/// Minimize a scalar merit in a finite box by implicit filtering.
///
/// The stencil probes each free coordinate in both directions. Its initial step
/// is 0.125 of each bound width. Each unsuccessful stencil halves the step.
/// Convergence requires a feasible center and an unsuccessful complete stencil
/// at the minimum scale. This does not certify stationarity.
///
/// - `initial_point` is one finite design. The solver clips it to `bounds`
///   (PointBounds or DesignBox).
/// - `objective(point)` returns one scalar. Optional `constraints(point)` returns
///   `ConstraintResiduals`. With `vectorized=True` both receive a matrix of design
///   rows and return one scalar or residual record per row.
/// - `inequality_tolerances` and `equality_tolerances` set physical constraint
///   tolerances. Omitting both gives 1e-6 for all residuals. With constraints,
///   `nonfinite_policy` selects "error" or "reject".
/// - `options` accepts `initial_scale`, `minimum_scale` (1e-6), `max_backtracks` (10),
///   `max_iterations` (500), `max_evaluations` (10000 objective and constraint rows),
///   `evaluation` (constraint merit terms), `retain_history` (True), `history_stride` (1),
///   `history_limit` (None) and `retain_stencil` (False).
/// - `progress(iteration)` sees each completed iteration. True requests a stop.
///
/// Returns the accepted point, merit, constraint witness, counts and selected history.
/// Retained stencils include the probe rows and their merits. Invalid controls raise
/// `ValueError` or `TypeError`. Callback exceptions propagate.
#[pyfunction(name = "implicit_filtering", signature = (objective, initial_point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The scalar methods expose independent callbacks, tolerances and solver controls."
)]
fn py_implicit_filtering<'py>(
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
    let result = super::subplex::solve(
        py,
        objective,
        initial_point,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        read_options,
        iteration_to_python,
        implicit_filtering,
    )?;
    result_to_python(py, &result)
}

/// Register the implicit filtering solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_implicit_filtering, module)?)?;
    Ok(())
}
