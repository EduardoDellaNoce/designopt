//! Bounded Powell cycles with Brent traces and the accepted observation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{RealArray1, line_search, point_records, subplex};
use designopt_point::EvaluationOptions;
use designopt_point::powell_conjugate_directions::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(super) fn read_options(
    options: Option<&Bound<'_, PyDict>>,
    errors: &std::rc::Rc<std::cell::RefCell<Option<PyErr>>>,
) -> PyResult<PowellConjugateDirectionsOptions> {
    subplex::options_from_python(options, errors.clone(), options_reader)
}

fn options_reader(
    dictionary: Option<&Bound<'_, PyDict>>,
    evaluation: EvaluationOptions,
) -> PyResult<PowellConjugateDirectionsOptions> {
    let mut settings = PowellConjugateDirectionsOptions {
        evaluation,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => settings.max_iterations = checked_extract(&value)?,
                "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
                "objective_tolerance" => settings.objective_tolerance = checked_extract(&value)?,
                "line_search" => {
                    settings.line_search =
                        line_search::brent_options(Some(value.cast::<PyDict>()?))?
                }
                "history_stride" => settings.history_stride = checked_extract(&value)?,
                "history_limit" => settings.history_limit = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown PowellConjugateDirectionsOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

fn iteration<'py>(
    py: Python<'py>,
    cycle: &PowellConjugateDirectionsIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, cycle, &["evaluation", "line_searches"])?;
    item.set_item(
        "evaluation",
        point_records::objective_evaluation(py, &cycle.evaluation)?,
    )?;
    let lines = PyList::empty(py);
    for line in &cycle.line_searches {
        lines.append(line_search::brent_result(py, line)?)?;
    }
    item.set_item("line_searches", lines)?;
    Ok(item)
}

pub(super) fn result<'py>(
    py: Python<'py>,
    value: &PowellConjugateDirectionsResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["history", "final_constraints"])?;
    item.set_item(
        "final_constraints",
        value
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    let history = PyList::empty(py);
    for cycle in &value.history {
        history.append(iteration(py, cycle)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Minimize a scalar merit inside finite bounds with Powell's conjugate directions.
///
/// The objective receives a design vector. With vectorized=True, callbacks receive rows
/// of designs and return one scalar or constraint record per row. Only the box restricts
/// motion. Nonlinear constraints qualify the accepted design and can affect the merit
/// through options.evaluation. Use options.line_search for Brent controls.
/// The default limits are 500 cycles and 10,000 objective and constraint rows combined.
/// Progress receives each completed cycle. Return True to stop before the convergence test.
/// A merit change below objective_tolerance (default 1e-10) over a complete cycle
/// measures progress without proving stationarity.
#[pyfunction(name = "powell_conjugate_directions", signature = (objective, initial_point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(clippy::too_many_arguments)]
fn py_powell<'py>(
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
    #[pyo3(from_py_with = super::scalars::checked_extract)] vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let run = subplex::solve(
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
        options_reader,
        iteration,
        powell_conjugate_directions,
    )?;
    result(py, &run)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_powell, module)?)?;
    Ok(())
}
