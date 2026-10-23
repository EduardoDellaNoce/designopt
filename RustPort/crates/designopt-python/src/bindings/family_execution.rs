//! Native family preparation, persistent evidence, and owned generator optimizer requests.

use super::family::PyAssignmentScheme;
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

/// Reuse native verified family answers under an explicit caller-owned problem revision.
/// Cache hits reuse earlier heuristic answers and consume no new objective work.
#[pyclass(name = "FamilySearchCache", unsendable, module = "designopt_rust")]
pub(super) struct PyFamilySearchCache {
    pub(super) inner: FamilySearchCache,
}
#[pymethods]
impl PyFamilySearchCache {
    /// Construct an empty native cache with zero cumulative work and invalidations.
    #[new]
    fn new() -> Self {
        Self {
            inner: FamilySearchCache::default(),
        }
    }
    /// Return the number of retained conclusive common-design and assignment answers.
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    /// Return cumulative actual native work across cache invocations, including earlier problem bindings.
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, self.inner.diagnostics())
    }
    /// Return automatic problem and prepared-assignment invalidations; explicit reset does not increment this count.
    #[getter]
    fn invalidations(&self) -> usize {
        self.inner.invalidations()
    }
    /// Discard answers and their binding while retaining cumulative work and invalidation evidence.
    fn reset(&mut self) {
        self.inner.reset();
    }
}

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
            self.callback.call1((inputs, rng.next_u64()))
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

/// Parse canonical prepared assignments with optional checked bounds and finite starts; native code resolves their dimensions.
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

/// Register native persistent family evidence without replacing existing workflow exports.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFamilySearchCache>()?;
    Ok(())
}
