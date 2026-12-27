//! Read local solver settings and return each start with its native solve evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::LocalRunRecord;
use designopt_point::workflow::PointSolver;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;
use std::rc::Rc;

/// Read the nested fields after the outer solver has checked its option keys.
fn read_solver(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    default_name: Option<&str>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Option<PointSolver>> {
    let field = |key: &str| match options {
        Some(record) => record.get_item(key),
        None => Ok(None),
    };
    let name = match field("local_solver")? {
        None => default_name.map(str::to_owned),
        Some(value) if value.is_none() => None,
        Some(value) => Some(value.extract::<String>()?),
    };
    let local_options = field("local_options")?.filter(|value| !value.is_none());
    let Some(name) = name else {
        if local_options.is_some() {
            return Err(PyValueError::new_err("local_options requires local_solver"));
        }
        return Ok(None);
    };
    // Reject another outer method before following a potentially recursive dictionary.
    if !PointSolver::from_name(&name).is_some_and(|solver| solver.is_local()) {
        return Err(PyValueError::new_err(format!(
            "local_solver must name a local scalar solver, got {name:?}"
        )));
    }
    let settings = local_options
        .as_ref()
        .map(|value| value.cast::<PyDict>())
        .transpose()?;
    super::workflow::point_solver(py, &name, settings, errors).map(Some)
}

/// Select the outer method's default solver when the caller omits its name.
pub(super) fn solver_from_python(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    default_name: &str,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<PointSolver> {
    read_solver(py, options, Some(default_name), errors)?
        .ok_or_else(|| PyValueError::new_err("local_solver is required"))
}

/// Keep local polishing disabled when the caller omits the solver.
pub(super) fn optional_solver_from_python(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Option<Box<PointSolver>>> {
    Ok(read_solver(py, options, None, errors)?.map(Box::new))
}

/// Preserve start order so that candidate and best-run indices select the same records.
pub(super) fn runs_to_python<'py>(
    py: Python<'py>,
    runs: &[LocalRunRecord],
    solver: Option<&PointSolver>,
) -> PyResult<Bound<'py, PyList>> {
    let records = PyList::empty(py);
    for run in runs {
        let solver = solver.ok_or_else(|| PyValueError::new_err("local run has no solver"))?;
        let record = PyDict::new(py);
        record.set_item("start", run.start.to_owned().into_pyarray(py))?;
        record.set_item(
            "result",
            super::workflow::solve_result_to_python(py, &run.result, solver, None)?,
        )?;
        record.set_item("counts", super::counts_to_python(py, &run.counts)?)?;
        records.append(record)?;
    }
    Ok(records)
}
