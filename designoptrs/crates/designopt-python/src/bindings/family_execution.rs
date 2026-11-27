//! Native family preparation and owned generator solver requests with independent final verification.

use super::family::{PyAssignmentScheme, linear_rows};
use super::regions::to_python;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::Result;
use designopt_sso::family::*;
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::RngCore;
use std::{cell::RefCell, collections::BTreeMap};

/// Retain the first Python protocol failure without changing native evaluation errors.
fn optimizer_step<T>(value: PyResult<T>, errors: &RefCell<Option<PyErr>>) -> Result<T> {
    match value {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Parse an optional custom proposal and reported evidence. Native code qualifies the proposal independently.
fn optimizer_report(value: &Bound<'_, PyAny>) -> PyResult<ContinuousOptimizerOutput> {
    let mut output = ContinuousOptimizerOutput::default();
    if value.is_none() {
        return Ok(output);
    }
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "proposal" => {
                output.proposal = if value.is_none() {
                    None
                } else {
                    Some(value.extract::<RealArray1>()?.0)
                }
            }
            "reported_iterations" => output.reported_iterations = checked_extract(&value)?,
            "detail" => output.detail = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown family optimizer report field: {name}"
                )));
            }
        }
    }
    Ok(output)
}

/// Run a Python generator with copied requests and authoritative native trial feedback.
/// Yielded matrices request finite in-box design rows. No borrowed evaluator escapes to Python.
pub(super) struct PythonOptimizer<'py, 'errors> {
    pub(super) py: Python<'py>,
    pub(super) callback: Bound<'py, PyAny>,
    pub(super) errors: &'errors RefCell<Option<PyErr>>,
    pub(super) callback_options: Option<Bound<'py, PyDict>>,
}
impl FamilyContinuousOptimizer for PythonOptimizer<'_, '_> {
    /// Evaluate yielded rows through native budgets, then validate any returned proposal through native workflow code.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        rng: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        let py = self.py;
        let setup = (|| -> PyResult<_> {
            let inputs = PyDict::new(py);
            inputs.set_item(
                "bounds",
                PyDesignBox {
                    inner: request.bounds.clone(),
                },
            )?;
            let starts = PyList::empty(py);
            for start in request.initial_designs {
                starts.append(start.to_owned().into_pyarray(py))?;
            }
            inputs.set_item("initial_designs", starts)?;
            inputs.set_item("options", to_python(py, request.options)?)?;
            inputs.set_item("feasibility_tolerance", request.feasibility_tolerance)?;
            self.callback
                .call((inputs, rng.next_u64()), self.callback_options.as_ref())
        })();
        let generator = optimizer_step(setup, self.errors)?;
        if generator.is_none() || generator.is_instance_of::<PyDict>() {
            return optimizer_step(optimizer_report(&generator), self.errors);
        }
        let mut next = generator.call_method0("__next__");
        loop {
            let query = match next {
                Ok(query) => query,
                Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                    let report = optimizer_step(error.value(py).getattr("value"), self.errors)?;
                    return optimizer_step(optimizer_report(&report), self.errors);
                }
                Err(error) => return callback_failure(self.errors, error),
            };
            let queries = match query.extract::<RealArray2>() {
                Ok(queries) => queries,
                Err(error) => {
                    let _ = generator.call_method0("close");
                    return callback_failure(self.errors, error);
                }
            };
            if queries.0.nrows() == 0 {
                let _ = generator.call_method0("close");
                return callback_failure(
                    self.errors,
                    PyValueError::new_err(
                        "family optimizer queries require at least one design row",
                    ),
                );
            }
            let feedback = PyList::empty(py);
            for row in queries.0.rows() {
                let trial = match evaluate(row) {
                    Ok(Some(trial)) => trial,
                    Ok(None) => {
                        optimizer_step(generator.call_method0("close"), self.errors)?;
                        return Ok(ContinuousOptimizerOutput::default());
                    }
                    Err(error) => {
                        let _ = generator.call_method0("close");
                        return Err(error);
                    }
                };
                let copied = optimizer_step(to_python(py, &trial), self.errors)?;
                optimizer_step(feedback.append(copied), self.errors)?;
            }
            next = generator.call_method1("send", (feedback,));
        }
    }
}

/// Parse the final report of a caller outer assignment search.
///
/// Input: a dictionary with `assignment_values` (the selected reduced or full labels, nonnegative integers) and
/// the optional `output` (text or None). Native code decodes and checks the labels. Unknown keys raise ValueError.
fn metaheuristic_report(value: &Bound<'_, PyAny>) -> PyResult<AssignmentMetaheuristicResult> {
    let mut report = AssignmentMetaheuristicResult::default();
    let mut selected = false;
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "assignment_values" => {
                report.assignment_values = checked_extract(&value)?;
                selected = true;
            }
            "output" => report.output = value.extract()?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown family metaheuristic report field: {name}"
                )));
            }
        }
    }
    if !selected {
        return Err(PyValueError::new_err(
            "family metaheuristic report requires assignment_values",
        ));
    }
    Ok(report)
}

/// Run a Python outer assignment search as a generator over integer label vectors.
///
/// The callable receives the label bounds `(lower_bounds, upper_bounds)` (lists of `n - 1` integers for `n`
/// products) and the optional keyword options. It returns a report dictionary at once, or a generator that
/// yields one label vector at a time and receives the native cost of its assignment through `send`: the
/// verified finite cost, or `+inf` without a verified design or after a budget or cancellation stop. The
/// generator returns the report `{"assignment_values": labels, "output": text}`. Native code owns the memo,
/// the budget, and the decoding of the labels; a native objective error closes the generator and ends the call.
pub(super) struct PythonMetaheuristic<'py, 'errors> {
    pub(super) py: Python<'py>,
    pub(super) callback: Bound<'py, PyAny>,
    pub(super) errors: &'errors RefCell<Option<PyErr>>,
    pub(super) callback_options: Option<Bound<'py, PyDict>>,
}

impl AssignmentMetaheuristic for PythonMetaheuristic<'_, '_> {
    /// Drive the Python generator: each yielded label vector costs one native objective call.
    fn search(
        &mut self,
        objective: &mut dyn FnMut(&[usize]) -> Result<f64>,
        lower_bounds: &[usize],
        upper_bounds: &[usize],
    ) -> Result<AssignmentMetaheuristicResult> {
        let py = self.py;
        let started = self.callback.call(
            (lower_bounds.to_vec(), upper_bounds.to_vec()),
            self.callback_options.as_ref(),
        );
        let generator = optimizer_step(started, self.errors)?;
        if generator.is_instance_of::<PyDict>() {
            return optimizer_step(metaheuristic_report(&generator), self.errors);
        }
        let mut next = generator.call_method0("__next__");
        loop {
            let query = match next {
                Ok(query) => query,
                Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                    let report = optimizer_step(error.value(py).getattr("value"), self.errors)?;
                    return optimizer_step(metaheuristic_report(&report), self.errors);
                }
                Err(error) => return callback_failure(self.errors, error),
            };
            let labels = match checked_extract::<Vec<usize>>(&query) {
                Ok(labels) => labels,
                Err(error) => {
                    let _ = generator.call_method0("close");
                    return callback_failure(self.errors, error);
                }
            };
            let cost = match objective(&labels) {
                Ok(cost) => cost,
                Err(error) => {
                    let _ = generator.call_method0("close");
                    return Err(error);
                }
            };
            next = generator.call_method1("send", (cost,));
        }
    }
}

/// Parse canonical prepared assignments with optional checked bounds, finite starts, and hard linear rows.
///
/// Input: None or a sequence of mappings, each with `assignment` (an `AssignmentScheme` or canonical labels) and the
/// optional `bounds` (`DesignBox` or None), `initial_design` (vector or None), `linear_inequalities`, and
/// `linear_equalities` (`{matrix, rhs}` or None; `linear_rows`). Every field acts on the packed design of the
/// assignment, so the linear rows have one column per packed coordinate. Native code resolves the dimensions and
/// checks the rows before any solve. Output: the prepared map keyed by assignment. Errors: `ValueError` for a
/// missing assignment, an unknown field (`unknown prepared family field: <name>`), or a repeated assignment.
pub(super) fn prepared_assignments(
    values: Option<&Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<AssignmentScheme, PreparedFamilyAssignment>> {
    let mut output = BTreeMap::new();
    if let Some(values) = values {
        for item in values.try_iter()? {
            let item = item?;
            let dictionary = item.cast::<PyDict>()?;
            let assignment = dictionary.get_item("assignment")?.ok_or_else(|| {
                PyValueError::new_err("prepared family input requires assignment")
            })?;
            let assignment = if assignment.is_instance_of::<PyAssignmentScheme>() {
                assignment
                    .extract::<PyRef<'_, PyAssignmentScheme>>()?
                    .inner
                    .clone()
            } else {
                AssignmentScheme::new(checked_extract(&assignment)?).map_err(native_error)?
            };
            let mut prepared = PreparedFamilyAssignment::default();
            for (key, value) in dictionary {
                match key.extract::<String>()?.as_str() {
                    "assignment" => {}
                    "bounds" => {
                        prepared.bounds = if value.is_none() {
                            None
                        } else {
                            Some(value.extract::<PyRef<'_, PyDesignBox>>()?.inner.clone())
                        }
                    }
                    "initial_design" => {
                        prepared.initial_design = if value.is_none() {
                            None
                        } else {
                            Some(value.extract::<RealArray1>()?.0)
                        }
                    }
                    "linear_inequalities" => {
                        prepared.linear_inequalities = linear_rows(&value, "linear_inequalities")?
                            .map(|(matrix, rhs)| LinearInequalities { matrix, rhs })
                    }
                    "linear_equalities" => {
                        prepared.linear_equalities = linear_rows(&value, "linear_equalities")?
                            .map(|(matrix, rhs)| LinearEqualities { matrix, rhs })
                    }
                    name => {
                        return Err(PyValueError::new_err(format!(
                            "unknown prepared family field: {name}"
                        )));
                    }
                }
            }
            if output.insert(assignment, prepared).is_some() {
                return Err(PyValueError::new_err(
                    "prepared family assignments must be unique",
                ));
            }
        }
    }
    Ok(output)
}
