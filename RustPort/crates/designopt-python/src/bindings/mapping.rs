//! Compose Python response models through native fixed-variable and deficit adapters.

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

/// Row-aligned physical response measures before requirement conversion.
///
/// Both matrices exclude NaN and preserve signed infinity. A missing physical
/// group has zero columns. Properties return new independent float64 arrays.
#[pyclass(name = "MappingResponse", frozen, module = "designopt_rust")]
pub(super) struct PyMappingResponse {
    pub(super) inner: MappingResponse,
}

#[pymethods]
impl PyMappingResponse {
    /// Copy performance and optional physical response matrices with matching rows.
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

    /// Return copied sample-by-response performance measures.
    #[getter]
    fn performance_measure<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.performance_measure().to_owned().into_pyarray(py)
    }

    /// Return copied sample-by-response physical feasibility measures.
    #[getter]
    fn physical_feasibility_measure<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner
            .physical_feasibility_measure()
            .to_owned()
            .into_pyarray(py)
    }

    /// Return the shared number of response rows.
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }
}

/// Own a Python model and optional native fixed-coordinate expansion.
struct PythonMapping {
    callback: Py<PyAny>,
    fixed: Option<FixedVariableMapping<()>>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl BottomUpMapping for PythonMapping {
    /// Expand fixed coordinates natively, call Python with owned rows, and copy its response.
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

/// Convert a mutable physical response model to a callable design evaluator.
///
/// Mapping returns MappingResponse. Policies use measure_to_deficit controls.
/// Optional fixed_coordinates lists one entry per full coordinate: None consumes
/// one free input column; a finite value inserts that coordinate. Optional
/// diagnostics retain successful counts, elapsed time, and the latest response.
/// Observed-scale normalization is rejected because scales must remain independent
/// of stochastic batches. Raw positive infinity retains explicit model rejection.
/// This adapter is thread-affine and must be used on its creating Python thread.
#[pyclass(name = "MappedDesignEvaluator", unsendable, module = "designopt_rust")]
struct PyMappedDesignEvaluator {
    inner: MappedDesignEvaluator<PythonMapping>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PyMappedDesignEvaluator {
    /// Construct a native evaluator from a Python mapping and separate group policies.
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

    /// Return checked signed deficits for finite sample rows through the native adapter.
    fn __call__(&mut self, samples: RealArray2) -> PyResult<PyDesignEvaluation> {
        let result = self.inner.evaluate(samples.as_array());
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        Ok(PyDesignEvaluation {
            inner: result.map_err(native_error)?,
        })
    }

    /// Enable fresh successful-call diagnostics, or clear diagnostics when disabled.
    fn set_diagnostics(
        &mut self,
        #[pyo3(from_py_with = super::scalars::checked_extract)] enabled: bool,
    ) {
        self.inner.set_diagnostics(enabled);
    }

    /// Return copied diagnostics, or None when retention is disabled.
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

/// Insert finite prescribed coordinates into reduced sample rows using native mapping.
///
/// Each None consumes one free input column. Each finite value fixes a full
/// coordinate. All-fixed configurations accept zero input columns. Return a
/// new finite full-coordinate matrix or reject mismatched dimensions.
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

/// Register native mapping records, callable conversion, and fixed-coordinate expansion.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMappingResponse>()?;
    module.add_class::<PyMappedDesignEvaluator>()?;
    module.add_function(wrap_pyfunction!(expand_fixed_variables, module)?)?;
    Ok(())
}
