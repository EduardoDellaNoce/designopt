//! Fixed-variable mappings and continuous (functional) variable mappings from design rows to model inputs.

use super::core_evaluation::{callback_array, node_counts};
use super::geometry::{PyFunctionalVariable, PyInterpolationCurve, interpolation_method};
use super::mapping::PyMappingResponse;
use super::scalars::checked_extract;
use super::{BooleanArray1, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{
    ContinuousMappingOptions, ContinuousVariableMapping, ContinuousVariableMappingWithFactory,
    FixedVariableMapping, FunctionalCurve,
};
use ndarray::{ArrayView1, IxDyn};
use numpy::{IntoPyArray, PyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use std::{cell::RefCell, rc::Rc};

/// Raise `TypeError` when an optional model or factory is not callable.
fn require_callable(py: Python<'_>, callback: Option<&Py<PyAny>>, name: &str) -> PyResult<()> {
    if callback.is_some_and(|callback| !callback.bind(py).is_callable()) {
        return Err(PyTypeError::new_err(format!("{name} must be callable")));
    }
    Ok(())
}

/// A mapping from reduced design rows (the free coordinates) to full designs with prescribed fixed coordinates.
///
/// When every coordinate is fixed, the reduced rows have zero columns. The optional `mapping(full_designs)`
/// model returns a `MappingResponse`; calling the object expands the rows and calls it.
#[pyclass(name = "FixedVariableMapping", unsendable, module = "designoptrs")]
struct PyFixedVariableMapping {
    inner: FixedVariableMapping<()>,
    mapping: Option<Py<PyAny>>,
}

#[pymethods]
impl PyFixedVariableMapping {
    /// Create the mapping from a nonempty list with one entry per full coordinate.
    ///
    /// Each entry is None for a free coordinate, or the finite fixed value of the coordinate.
    #[new]
    #[pyo3(signature=(coordinates, *, mapping=None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with=checked_extract)] coordinates: Vec<Option<f64>>,
        mapping: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        require_callable(py, mapping.as_ref(), "mapping")?;
        Ok(Self {
            inner: FixedVariableMapping::new((), coordinates).map_err(native_error)?,
            mapping,
        })
    }

    /// Create the mapping from a Boolean mask of the fixed coordinates and one finite value per True entry.
    #[classmethod]
    #[pyo3(signature=(is_fixed, fixed_values, *, mapping=None))]
    fn from_mask(
        _class: &Bound<'_, PyType>,
        py: Python<'_>,
        is_fixed: BooleanArray1,
        fixed_values: RealArray1,
        mapping: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        require_callable(py, mapping.as_ref(), "mapping")?;
        Ok(Self {
            inner: FixedVariableMapping::from_mask((), is_fixed.0.view(), fixed_values.as_array())
                .map_err(native_error)?,
            mapping,
        })
    }

    /// Return the number of free coordinates, the column count of the reduced rows.
    #[getter]
    fn free_dimension(&self) -> usize {
        self.inner.free_dimension()
    }

    /// Return the zero-based full indices of the free coordinates, in increasing order.
    #[getter]
    fn free_indices(&self) -> Vec<usize> {
        self.inner.free_indices()
    }

    /// Return the full designs of finite reduced rows, with the fixed values inserted.
    fn expand<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .expand(samples.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Remove the fixed coordinates from two finite full-width bound vectors.
    ///
    /// The method checks neither the bound order nor that the fixed values lie inside the bounds.
    #[allow(
        clippy::type_complexity,
        reason = "Return the native lower/upper vector pair directly."
    )]
    fn reduce_bounds<'py>(
        &self,
        py: Python<'py>,
        lower: RealArray1,
        upper: RealArray1,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (lower, upper) = self
            .inner
            .reduce_bounds(lower.as_array(), upper.as_array())
            .map_err(native_error)?;
        Ok((lower.into_pyarray(py), upper.into_pyarray(py)))
    }

    /// Reduce optional full-design vectors to the free coordinates and remap the component index groups.
    ///
    /// The groups keep their order, repetitions, and empty groups. An absent or empty vector stays None; a
    /// supplied vector becomes an empty vector when every coordinate is fixed.
    #[pyo3(signature=(*, lower_bound=None, upper_bound=None, initial_design=None, component_indices=None))]
    fn transform_design_data<'py>(
        &self,
        py: Python<'py>,
        lower_bound: Option<RealArray1>,
        upper_bound: Option<RealArray1>,
        initial_design: Option<RealArray1>,
        #[pyo3(from_py_with=checked_extract)] component_indices: Option<Vec<Vec<usize>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let record = self
            .inner
            .transform_design_data(
                lower_bound.as_ref().map(|value| value.as_array()),
                upper_bound.as_ref().map(|value| value.as_array()),
                initial_design.as_ref().map(|value| value.as_array()),
                &component_indices.unwrap_or_default(),
            )
            .map_err(native_error)?;
        let result = PyDict::new(py);
        result.set_item(
            "lower_bound",
            record.lower_bound.map(|value| value.into_pyarray(py)),
        )?;
        result.set_item(
            "upper_bound",
            record.upper_bound.map(|value| value.into_pyarray(py)),
        )?;
        result.set_item(
            "initial_design",
            record.initial_design.map(|value| value.into_pyarray(py)),
        )?;
        result.set_item("component_indices", record.component_indices)?;
        Ok(result)
    }

    /// Expand the reduced rows, call `mapping` with the full designs, and return its `MappingResponse`.
    ///
    /// The response must have one row per design.
    fn __call__(&self, py: Python<'_>, samples: RealArray2) -> PyResult<PyMappingResponse> {
        let mapping = self.mapping.as_ref().ok_or_else(|| {
            PyValueError::new_err("calling this adapter requires a mapping callback")
        })?;
        let full = self
            .inner
            .expand(samples.as_array())
            .map_err(native_error)?;
        let response = mapping.call1(py, (full.into_pyarray(py),))?;
        response_for_rows(response.bind(py), samples.0.nrows())
    }
}

/// Copy a `MappingResponse` and check that it has one row per design; infinite values keep their meaning.
fn response_for_rows(value: &Bound<'_, PyAny>, rows: usize) -> PyResult<PyMappingResponse> {
    let response = value.extract::<PyRef<'_, PyMappingResponse>>()?;
    if response.inner.n_samples() != rows {
        return Err(native_error(designopt_core::DesignOptError::Evaluation(
            "mapping must return one MappingResponse row per input design".into(),
        )));
    }
    Ok(PyMappingResponse {
        inner: response.inner.clone(),
    })
}

type PythonFactory = Box<
    dyn for<'a, 'b> FnMut(
        ArrayView1<'a, f64>,
        ArrayView1<'b, f64>,
    ) -> designopt_core::Result<FunctionalCurve<'static>>,
>;
type CustomMapping =
    ContinuousVariableMappingWithFactory<(), PythonFactory, FunctionalCurve<'static>>;

/// A curve that a custom interpolator factory built; the factory decides the shapes and the extrapolation.
#[pyclass(name = "FunctionalCurve", unsendable, module = "designoptrs")]
struct PyFunctionalCurve {
    inner: FunctionalCurve<'static>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PyFunctionalCurve {
    /// Evaluate the curve at a real query array or scalar and return a copy of the output.
    ///
    /// The exception of the curve propagates unchanged. The curve decides the shape and finiteness rules.
    fn __call__<'py>(
        &mut self,
        py: Python<'py>,
        queries: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray<f64, IxDyn>>> {
        let queries = callback_array(queries)?;
        self.errors.borrow_mut().take();
        let result = (self.inner)(queries.view());
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        Ok(result.map_err(native_error)?.into_pyarray(py))
    }
}

/// Adapt a Python interpolator factory `factory(locations, values) -> curve` as a native factory.
fn python_factory(factory: Py<PyAny>, errors: Rc<RefCell<Option<PyErr>>>) -> PythonFactory {
    Box::new(move |locations, values| {
        let result = Python::attach(|py| {
            let curve = factory.call1(
                py,
                (
                    locations.to_owned().into_pyarray(py),
                    values.to_owned().into_pyarray(py),
                ),
            )?;
            require_callable(py, Some(&curve), "interpolator_factory result")?;
            Ok(curve)
        });
        let curve = match result {
            Ok(curve) => curve,
            Err(error) => return callback_failure(&errors, error),
        };
        let curve_errors = errors.clone();
        let rule: FunctionalCurve<'static> = Box::new(move |queries| {
            let result = Python::attach(|py| {
                let value = curve.call1(py, (queries.to_owned().into_pyarray(py),))?;
                callback_array(value.bind(py))
            });
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&curve_errors, error),
            }
        });
        Ok(rule)
    })
}

enum FunctionalMapping {
    Builtin(ContinuousVariableMapping<()>),
    Custom(CustomMapping),
}

/// A mapping from design rows to functional variables (curves), optionally followed by a Python system model.
///
/// A design row concatenates the free nodal values of the variables, in variable order. Fixed support points
/// replace coincident free nodes before reconstruction. Calling the object builds the curves and calls
/// `mapping(curves)`, which returns a `MappingResponse`.
#[pyclass(name = "ContinuousVariableMapping", unsendable, module = "designoptrs")]
struct PyContinuousVariableMapping {
    inner: FunctionalMapping,
    mapping: Option<Py<PyAny>>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl PyContinuousVariableMapping {
    /// Wrap a native mapping with the optional model and the optional custom factory.
    fn from_native(
        py: Python<'_>,
        inner: ContinuousVariableMapping<()>,
        mapping: Option<Py<PyAny>>,
        factory: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        require_callable(py, mapping.as_ref(), "mapping")?;
        require_callable(py, factory.as_ref(), "interpolator_factory")?;
        let errors = Rc::new(RefCell::new(None));
        let inner = match factory {
            Some(factory) => FunctionalMapping::Custom(
                inner
                    .with_interpolator_factory(python_factory(factory, errors.clone()))
                    .map_err(native_error)?,
            ),
            None => FunctionalMapping::Builtin(inner),
        };
        Ok(Self {
            inner,
            mapping,
            errors,
        })
    }

    /// Build the Python curves of each finite design row.
    fn curves(&mut self, py: Python<'_>, samples: &RealArray2) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.errors.borrow_mut().take();
        let result = match &mut self.inner {
            FunctionalMapping::Builtin(mapping) => mapping
                .build_functions(samples.as_array())
                .map_err(native_error)
                .and_then(|rows| {
                    rows.into_iter()
                        .map(|row| {
                            row.into_iter()
                                .map(|inner| {
                                    Py::new(py, PyInterpolationCurve { inner }).map(Py::into_any)
                                })
                                .collect()
                        })
                        .collect()
                }),
            FunctionalMapping::Custom(mapping) => mapping
                .build_functions(samples.as_array())
                .map_err(native_error)
                .and_then(|rows| {
                    rows.into_iter()
                        .map(|row| {
                            row.into_iter()
                                .map(|inner| {
                                    Py::new(
                                        py,
                                        PyFunctionalCurve {
                                            inner,
                                            errors: self.errors.clone(),
                                        },
                                    )
                                    .map(Py::into_any)
                                })
                                .collect()
                        })
                        .collect()
                }),
        };
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        result
    }
}

/// Read the options of `from_design_spaces`.
///
/// An unknown key raises `ValueError`, and an absent fixed support matrix stays None.
fn setup_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ContinuousMappingOptions> {
    let mut options = ContinuousMappingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "number_of_free_interpolation_nodes" => {
                    options.number_of_free_interpolation_nodes = node_counts(&value)?
                }
                // Explicit free node coordinates, one strictly increasing vector per functional variable.
                "free_interpolation_nodes" => {
                    options.free_interpolation_nodes = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .try_iter()?
                                .map(|nodes| Ok(nodes?.extract::<RealArray1>()?.0))
                                .collect::<PyResult<Vec<_>>>()?,
                        )
                    }
                }
                "fixed_point_locations" => {
                    options.fixed_point_locations = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray2>()?.0)
                    }
                }
                "fixed_point_values" => {
                    options.fixed_point_values = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray2>()?.0)
                    }
                }
                "component_indices" => options.component_indices = checked_extract(&value)?,
                "interpolation_method" => {
                    options.interpolation_method =
                        interpolation_method(&value.extract::<String>()?)?
                }
                "extrapolate" => options.extrapolate = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown continuous mapping setup option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

#[pymethods]
impl PyContinuousVariableMapping {
    /// Create the mapping from `FunctionalVariable` records and an optional system model `mapping`.
    ///
    /// `method` and `extrapolate` set the native interpolation. A custom `interpolator_factory` sets its own
    /// interpolation and extrapolation, so `method` and `extrapolate` must then be omitted.
    #[new]
    #[pyo3(signature=(variables, *, mapping=None, method=None, extrapolate=None, interpolator_factory=None))]
    fn new(
        py: Python<'_>,
        variables: Vec<PyRef<'_, PyFunctionalVariable>>,
        mapping: Option<Py<PyAny>>,
        method: Option<&str>,
        #[pyo3(from_py_with=checked_extract)] extrapolate: Option<bool>,
        interpolator_factory: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if interpolator_factory.is_some() && (method.is_some() || extrapolate.is_some()) {
            return Err(PyValueError::new_err(
                "custom factories own interpolation policy; omit method and extrapolate",
            ));
        }
        let mut inner = ContinuousVariableMapping::new(
            (),
            variables
                .iter()
                .map(|variable| variable.inner.clone())
                .collect(),
        )
        .map_err(native_error)?;
        inner.set_method(interpolation_method(method.unwrap_or("pchip"))?);
        inner.set_extrapolate(extrapolate.unwrap_or(true));
        Self::from_native(py, inner, mapping, interpolator_factory)
    }

    /// Create the mapping and the expanded design data from the bounds of each functional variable.
    ///
    /// Each variable has two-row location bounds and value bounds. The location bounds are finite and strictly
    /// increasing; the value bounds can be infinite; the initial values are finite and inside the bounds. Fixed
    /// points replace coincident nodes, and a NaN fixed location marks a missing point. Returns the mapping and
    /// copies of the expanded bounds, initial design, and component groups.
    #[classmethod]
    #[pyo3(signature=(base_variable_bounds, functional_bounds, initial_design, *, mapping=None, options=None, interpolator_factory=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Expose native setup data and separate optional callbacks explicitly."
    )]
    fn from_design_spaces<'py>(
        _class: &Bound<'_, PyType>,
        py: Python<'py>,
        base_variable_bounds: RealArray2,
        functional_bounds: RealArray2,
        initial_design: RealArray1,
        mapping: Option<Py<PyAny>>,
        options: Option<&Bound<'py, PyDict>>,
        interpolator_factory: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if interpolator_factory.is_some()
            && let Some(options) = options
            && (options.contains("interpolation_method")? || options.contains("extrapolate")?)
        {
            return Err(PyValueError::new_err(
                "custom factories own interpolation policy; omit interpolation_method and extrapolate",
            ));
        }
        let options = setup_options(options)?;
        let record = ContinuousVariableMapping::from_design_spaces(
            (),
            base_variable_bounds.as_array(),
            functional_bounds.as_array(),
            initial_design.as_array(),
            &options,
        )
        .map_err(native_error)?;
        let mapping = Self::from_native(py, record.mapping, mapping, interpolator_factory)?;
        let result = PyDict::new(py);
        result.set_item("mapping", mapping)?;
        result.set_item(
            "functional_bounds",
            record.functional_bounds.into_pyarray(py),
        )?;
        result.set_item("initial_design", record.initial_design.into_pyarray(py))?;
        result.set_item("component_indices", record.component_indices)?;
        Ok(result)
    }

    /// Return the design width: the free nodal values after fixed support points remove coincident nodes.
    #[getter]
    fn n_discrete_values(&self) -> usize {
        match &self.inner {
            FunctionalMapping::Builtin(mapping) => mapping.n_discrete_values(),
            FunctionalMapping::Custom(mapping) => mapping.n_discrete_values(),
        }
    }

    /// Set the native interpolation to "pchip" or "linear"; a mapping with a custom factory raises `ValueError`.
    fn set_method(&mut self, method: &str) -> PyResult<()> {
        match &mut self.inner {
            FunctionalMapping::Builtin(mapping) => {
                mapping.set_method(interpolation_method(method)?);
                Ok(())
            }
            FunctionalMapping::Custom(_) => Err(PyValueError::new_err(
                "custom factories own interpolation policy",
            )),
        }
    }

    /// Allow or forbid native extrapolation beyond the support.
    ///
    /// A curve with one point stays constant everywhere.
    fn set_extrapolate(
        &mut self,
        #[pyo3(from_py_with=checked_extract)] enabled: bool,
    ) -> PyResult<()> {
        match &mut self.inner {
            FunctionalMapping::Builtin(mapping) => {
                mapping.set_extrapolate(enabled);
                Ok(())
            }
            FunctionalMapping::Custom(_) => Err(PyValueError::new_err(
                "custom factories own extrapolation policy",
            )),
        }
    }

    /// Return one list of curves per finite design row; an empty batch makes no factory call.
    fn build_functions(
        &mut self,
        py: Python<'_>,
        samples: RealArray2,
    ) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.curves(py, &samples)
    }

    /// Build the curves, call `mapping`, and require a `MappingResponse` with one row per design.
    fn __call__(&mut self, py: Python<'_>, samples: RealArray2) -> PyResult<PyMappingResponse> {
        if self.mapping.is_none() {
            return Err(PyValueError::new_err(
                "calling this adapter requires a mapping callback",
            ));
        }
        let functions = self.curves(py, &samples)?;
        let response = self
            .mapping
            .as_ref()
            .expect("the mapping was checked before curve construction")
            .call1(py, (functions,))?;
        response_for_rows(response.bind(py), samples.0.nrows())
    }
}

/// Register the fixed-variable and functional mapping bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFixedVariableMapping>()?;
    module.add_class::<PyFunctionalCurve>()?;
    module.add_class::<PyContinuousVariableMapping>()?;
    Ok(())
}
