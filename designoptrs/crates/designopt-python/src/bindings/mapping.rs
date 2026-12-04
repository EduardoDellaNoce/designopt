//! Mapping responses, design evaluators built from Python response models, and fixed-variable expansion.

use super::conversion::policy_from_python;
use super::{PyDesignEvaluation, RealArray2, callback_failure, native_error};
use designopt_core::{
    BottomUpMapping, DesignEvaluator, FixedVariableMapping, MappedDesignEvaluator, MappingResponse,
    Result,
};
use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::{cell::RefCell, rc::Rc};

/// The response measures of a batch of designs, before conversion to deficits.
///
/// Both matrices have one row per design. They contain no NaN and can contain signed infinity. A missing
/// physical feasibility group has zero columns. The properties return new float64 arrays.
#[pyclass(name = "MappingResponse", frozen, module = "designoptrs")]
pub(super) struct PyMappingResponse {
    pub(super) inner: MappingResponse,
}

#[pymethods]
impl PyMappingResponse {
    /// Create a response from a performance measure matrix and an optional physical feasibility measure matrix.
    ///
    /// Both matrices have the same rows.
    #[new]
    #[pyo3(signature = (performance_measure, physical_feasibility_measure=None))]
    fn new(
        performance_measure: RealArray2,
        physical_feasibility_measure: Option<RealArray2>,
    ) -> PyResult<Self> {
        let performance = performance_measure.0;
        let physical = physical_feasibility_measure
            .map(|array| array.0)
            .unwrap_or_else(|| Array2::zeros((performance.nrows(), 0)));
        Ok(Self {
            inner: MappingResponse::new(performance, physical).map_err(native_error)?,
        })
    }

    /// Return a copy of the performance measures, one row per design.
    #[getter]
    fn performance_measure<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.performance_measure().to_owned().into_pyarray(py)
    }

    /// Return a copy of the physical feasibility measures, one row per design.
    #[getter]
    fn physical_feasibility_measure<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner
            .physical_feasibility_measure()
            .to_owned()
            .into_pyarray(py)
    }

    /// Return the number of designs (rows).
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }
}

/// A Python response model with an optional fixed-variable expansion of its input rows.
struct PythonMapping {
    callback: Py<PyAny>,
    fixed: Option<FixedVariableMapping<()>>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl BottomUpMapping for PythonMapping {
    /// Insert the fixed coordinates, call the Python model with a copy of the rows, and copy its response.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let full = match &self.fixed {
            Some(fixed) => fixed.expand(samples)?,
            None => samples.to_owned(),
        };
        let result = Python::attach(|py| {
            let response = self.callback.bind(py).call1((full.into_pyarray(py),))?;
            let response = response.extract::<PyRef<'_, PyMappingResponse>>()?;
            Ok(response.inner.clone())
        });
        match result {
            Ok(response) => Ok(response),
            Err(error) => callback_failure(&self.errors, error),
        }
    }
}

/// A design evaluator that calls a Python response model and converts its measures to deficits.
///
/// `mapping(designs)` returns a `MappingResponse`. The policies take the options of `measure_to_deficit`.
/// A measure of +inf stays a deficit of +inf, so the model can reject a design. Use the object only on the
/// Python thread that created it.
#[pyclass(name = "MappedDesignEvaluator", unsendable, module = "designoptrs")]
struct PyMappedDesignEvaluator {
    inner: MappedDesignEvaluator<PythonMapping>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PyMappedDesignEvaluator {
    /// Create the evaluator from `mapping` and one deficit policy per measure group.
    ///
    /// `fixed_coordinates` lists one entry per full coordinate: None for a free input column, or a finite fixed
    /// value. `retain_diagnostics` (default False) keeps the counts of successful calls, the elapsed time, and
    /// the last response. A policy that normalizes with the observed measure raises `ValueError`, because the
    /// scale would then depend on the batch.
    #[new]
    #[pyo3(signature = (mapping, *, performance_policy=None, physical_policy=None, fixed_coordinates=None, retain_diagnostics=false))]
    fn new(
        mapping: Py<PyAny>,
        performance_policy: Option<&Bound<'_, PyDict>>,
        physical_policy: Option<&Bound<'_, PyDict>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] fixed_coordinates: Option<
            Vec<Option<f64>>,
        >,
        #[pyo3(from_py_with = super::scalars::checked_extract)] retain_diagnostics: bool,
    ) -> PyResult<Self> {
        let errors = Rc::new(RefCell::new(None));
        let fixed = fixed_coordinates
            .map(|coordinates| FixedVariableMapping::new((), coordinates))
            .transpose()
            .map_err(native_error)?;
        let mapping = PythonMapping {
            callback: mapping,
            fixed,
            errors: errors.clone(),
        };
        let mut inner = MappedDesignEvaluator::new(
            mapping,
            policy_from_python(performance_policy)?,
            policy_from_python(physical_policy)?,
        )
        .map_err(native_error)?;
        inner.set_diagnostics(retain_diagnostics);
        Ok(Self { inner, errors })
    }

    /// Return the `DesignEvaluation` (signed deficits) of finite design rows.
    fn __call__(&mut self, samples: RealArray2) -> PyResult<PyDesignEvaluation> {
        let result = self.inner.evaluate(samples.as_array());
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        Ok(PyDesignEvaluation {
            inner: result.map_err(native_error)?,
        })
    }

    /// Start new diagnostics when `enabled` is True, or clear them when it is False.
    fn set_diagnostics(
        &mut self,
        #[pyo3(from_py_with = super::scalars::checked_extract)] enabled: bool,
    ) {
        self.inner.set_diagnostics(enabled);
    }

    /// Return the diagnostics dict, or None when the diagnostics are disabled.
    ///
    /// The keys are `evaluations`, `samples`, `elapsed_seconds`, and `last_response`.
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .diagnostics()
            .map(|record| {
                let dictionary = PyDict::new(py);
                dictionary.set_item("evaluations", record.evaluations)?;
                dictionary.set_item("samples", record.samples)?;
                dictionary.set_item("elapsed_seconds", record.elapsed_seconds)?;
                dictionary.set_item(
                    "last_response",
                    record
                        .last_response
                        .as_ref()
                        .map(|inner| PyMappingResponse {
                            inner: inner.clone(),
                        }),
                )?;
                Ok(dictionary)
            })
            .transpose()
    }
}

/// Return full design rows: the reduced `samples` with the fixed coordinates inserted.
///
/// `fixed_coordinates` lists one entry per full coordinate: None takes the next column of `samples`, and a
/// finite value fixes the coordinate. When every coordinate is fixed, `samples` has zero columns. A column
/// count that does not match raises `ValueError`.
#[pyfunction]
fn expand_fixed_variables<'py>(
    py: Python<'py>,
    samples: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] coordinates: Vec<Option<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mapping = FixedVariableMapping::new((), coordinates).map_err(native_error)?;
    Ok(mapping
        .expand(samples.as_array())
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Register the mapping bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMappingResponse>()?;
    module.add_class::<PyMappedDesignEvaluator>()?;
    module.add_function(wrap_pyfunction!(expand_fixed_variables, module)?)?;
    Ok(())
}
