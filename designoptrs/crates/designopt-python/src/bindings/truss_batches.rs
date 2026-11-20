//! Native parametric tube and movable-node truss batches with explicit row rejection.

use super::scalars::checked_extract;
use super::truss::{condition_method, result_to_python, truss_error};
use super::{RealArray1, RealArray2, RealArrayDyn};
use designopt_core::parallel::WorkerCount;
use designopt_truss::{
    ElementValues, MaterialFeasibilityEstimator, MovableNodeProperties, SampleElementValues,
    TrussAnalysisResult, TrussApplicationDefinition, TrussError, TrussEvaluationOptions,
    TrussMappingResult, evaluate_movable_node_truss_with_options,
    evaluate_truss_bar_properties_fixed_material_with_options,
    evaluate_truss_bar_properties_with_options, two_bar_definition,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Checked shared geometry, supports, loads, and connectivity for parametric native truss evaluations.
/// Position NaNs identify movable coordinates. Support NaNs identify free displacement coordinates.
/// Connectivity contains distinct zero-based endpoint pairs. Use consistent engineering units throughout.
#[pyclass(name = "TrussApplicationDefinition", frozen, module = "designoptrs")]
struct PyApplicationDefinition {
    inner: TrussApplicationDefinition,
}

#[pymethods]
impl PyApplicationDefinition {
    /// Copy matching nodal arrays and validate finite loads, support markers, and integer element endpoints.
    #[new]
    fn new(
        node_positions: RealArray2,
        prescribed_displacements: RealArray2,
        node_forces: RealArray2,
        #[pyo3(from_py_with = checked_extract)] connectivity: Vec<[usize; 2]>,
    ) -> PyResult<Self> {
        let endpoints = Array2::from_shape_vec(
            (connectivity.len(), 2),
            connectivity.into_iter().flatten().collect(),
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner: TrussApplicationDefinition::new(
                node_positions.0,
                prescribed_displacements.0,
                node_forces.0,
                endpoints,
            )
            .map_err(truss_error)?,
        })
    }

    /// Return an owned Cartesian coordinate matrix; NaNs preserve movable-coordinate markers.
    #[getter]
    fn node_positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.node_positions().to_owned().into_pyarray(py)
    }
    /// Return owned finite prescribed displacements and NaN free-coordinate markers.
    #[getter]
    fn prescribed_displacements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner
            .prescribed_displacements()
            .to_owned()
            .into_pyarray(py)
    }
    /// Return owned finite nodal loads in the definition's coordinate order.
    #[getter]
    fn node_forces<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.node_forces().to_owned().into_pyarray(py)
    }
    /// Return owned zero-based integer endpoint pairs with shape (elements, 2).
    #[getter]
    fn connectivity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        self.inner.connectivity().to_owned().into_pyarray(py)
    }
}

/// Parse native fixed properties with scalar, per-element, or sample-by-element layout.
/// Scalar properties use strict real extraction. Boolean arrays follow the documented numeric-array contract.
fn sample_elements(value: &Bound<'_, PyAny>, name: &str) -> PyResult<SampleElementValues> {
    let values = value.extract::<RealArrayDyn>()?;
    match values.0.ndim() {
        0 => Ok(SampleElementValues::Scalar(checked_extract(value)?)),
        1 => Ok(SampleElementValues::PerElement(
            values
                .0
                .into_dimensionality()
                .expect("checked one-dimensional array"),
        )),
        2 => Ok(SampleElementValues::PerDesign(
            values
                .0
                .into_dimensionality()
                .expect("checked two-dimensional array"),
        )),
        _ => Err(PyValueError::new_err(format!(
            "{name} requires a real scalar, element vector, or sample-by-element matrix"
        ))),
    }
}

/// Restrict movable-node properties to native scalar or per-element forms without changing scalar validation.
fn fixed_elements(value: &Bound<'_, PyAny>, name: &str) -> PyResult<ElementValues> {
    match sample_elements(value, name)? {
        SampleElementValues::Scalar(value) => Ok(ElementValues::Scalar(value)),
        SampleElementValues::PerElement(value) => Ok(ElementValues::PerElement(value)),
        SampleElementValues::PerDesign(_) => Err(PyValueError::new_err(format!(
            "{name} requires a scalar or per-element vector"
        ))),
    }
}

/// Invoke a mutable Python material model on owned modulus/density vectors and retain its original exception.
struct PythonMaterial<'a, 'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}
impl MaterialFeasibilityEstimator for PythonMaterial<'_, '_> {
    /// Return copied element-aligned material deficits; native code validates their finite domain and length.
    fn estimate(
        &mut self,
        modulus: ArrayView1<'_, f64>,
        density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        match self
            .callback
            .call1((
                modulus.to_owned().into_pyarray(self.py),
                density.to_owned().into_pyarray(self.py),
            ))
            .and_then(|value| Ok(value.extract::<RealArray1>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => {
                if self.errors.borrow().is_none() {
                    *self.errors.borrow_mut() = Some(error);
                }
                Err(TrussError::Numerical(
                    "Python material callback raised an exception".into(),
                ))
            }
        }
    }
}

/// Invoke a mutable Python batch material model once per evaluated batch and retain its original exception.
/// It receives owned sample-by-element modulus and density matrices and returns a sample-by-element deficit matrix.
/// Native code checks the returned shape and that every deficit is finite.
struct PythonMaterialBatch<'a, 'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}
impl MaterialFeasibilityEstimator for PythonMaterialBatch<'_, '_> {
    /// Answer one design row as a single-row batch and return its deficit row.
    fn estimate(
        &mut self,
        modulus: ArrayView1<'_, f64>,
        density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        let deficits =
            self.estimate_batch(modulus.insert_axis(Axis(0)), density.insert_axis(Axis(0)))?;
        if deficits.nrows() != 1 {
            return Err(TrussError::InvalidInput(
                "material estimator batch must return one finite deficit per sample and element"
                    .into(),
            ));
        }
        Ok(deficits.row(0).to_owned())
    }
    /// Pass both owned matrices in one Python call and copy the returned real matrix.
    fn estimate_batch(
        &mut self,
        modulus: ArrayView2<'_, f64>,
        density: ArrayView2<'_, f64>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        match self
            .callback
            .call1((
                modulus.to_owned().into_pyarray(self.py),
                density.to_owned().into_pyarray(self.py),
            ))
            .and_then(|value| Ok(value.extract::<RealArray2>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => {
                if self.errors.borrow().is_none() {
                    *self.errors.borrow_mut() = Some(error);
                }
                Err(TrussError::Numerical(
                    "Python material callback raised an exception".into(),
                ))
            }
        }
    }
}

/// Select the optional per-row or batch Python material callback. Supplying both raises ValueError.
fn python_material<'a, 'py>(
    py: Python<'py>,
    per_row: Option<Bound<'py, PyAny>>,
    batch: Option<Bound<'py, PyAny>>,
    errors: &'a RefCell<Option<PyErr>>,
) -> PyResult<Option<Box<dyn MaterialFeasibilityEstimator + 'a>>>
where
    'py: 'a,
{
    Ok(match (per_row, batch) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "supply material_feasibility_estimator or material_feasibility_estimator_batch, not both",
            ));
        }
        (Some(callback), None) => Some(Box::new(PythonMaterial {
            py,
            callback,
            errors,
        })),
        (None, Some(callback)) => Some(Box::new(PythonMaterialBatch {
            py,
            callback,
            errors,
        })),
        (None, None) => None,
    })
}

/// Copy native engineering measures, structural/material deficits, column names, and optional per-row response evidence.
fn mapping_to_python<'py>(
    py: Python<'py>,
    result: TrussMappingResult,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("performance", result.performance.into_pyarray(py))?;
    output.set_item(
        "physical_feasibility",
        result.physical_feasibility.into_pyarray(py),
    )?;
    output.set_item("performance_names", result.performance_names)?;
    let diagnostics = result
        .diagnostics
        .map(|value| -> PyResult<_> {
            let item = PyDict::new(py);
            item.set_item("elapsed_seconds", value.elapsed_seconds)?;
            item.set_item("rejection_reasons", value.rejection_reasons)?;
            let responses = PyList::empty(py);
            for response in value.responses {
                responses.append(
                    response
                        .map(|value| result_to_python(py, value))
                        .transpose()?,
                )?;
            }
            item.set_item("responses", responses)?;
            Ok(item)
        })
        .transpose()?;
    output.set_item("diagnostics", diagnostics)?;
    Ok(output)
}

/// Return the batch options for diagnostic retention, the number of row-solve threads, and the
/// condition method of every row solve.
/// `workers` must be at least one; zero raises ValueError. `method` is `exact` or
/// `hager-higham-estimate`; other text raises ValueError.
fn evaluation_options(
    keep_diagnostics: bool,
    workers: usize,
    method: &str,
) -> PyResult<TrussEvaluationOptions> {
    Ok(TrussEvaluationOptions {
        keep_diagnostics,
        workers: WorkerCount::new(workers)
            .ok_or_else(|| PyValueError::new_err("workers must be at least one"))?,
        condition_method: condition_method(method)?,
        ..Default::default()
    })
}

/// Return the native planar two-bar teaching definition under a finite vertical load.
/// Fixed nodes are (0,0) and (0,1); the free node is (1,0.5). Negative load acts downward.
#[pyfunction(name = "two_bar_definition")]
fn py_two_bar(
    #[pyo3(from_py_with = checked_extract)] load: f64,
) -> PyResult<PyApplicationDefinition> {
    Ok(PyApplicationDefinition {
        inner: two_bar_definition(load).map_err(truss_error)?,
    })
}

/// Evaluate positive radius/thickness/modulus/density/yield-strength blocks in native truss batches.
/// Designs have shape (samples, 5*elements). Each element contributes five consecutive columns.
/// Return displacement, mass, absolute stress/yield ratios, and compression/Euler-load ratios.
/// Physical columns retain thickness-radius, optional material deficits, and structural rejection.
/// Rejected rows contain positive infinity. Arithmetic failures raise errors; they never become design rejection.
/// `material_feasibility_estimator(modulus_row, density_row)` is called once per design row.
/// `material_feasibility_estimator_batch(modulus, density)` is called once per batch with sample-by-element
/// matrices and returns a sample-by-element deficit matrix. Supply at most one of them.
/// `workers` is the number of threads that solve the design rows (default 1, the serial loop).
/// The result does not depend on it. Material callbacks always run on the calling thread.
/// `condition_method` is that of `analyze_truss` (default `exact`) and applies to every row solve.
#[pyfunction(name = "evaluate_truss_bar_properties", signature = (designs, definition, *, material_feasibility_estimator=None, material_feasibility_estimator_batch=None, keep_diagnostics=false, workers=1, condition_method="exact"))]
#[allow(
    clippy::too_many_arguments,
    reason = "The two material callback forms and the solve controls are independent keywords."
)]
fn py_bar_properties<'py>(
    py: Python<'py>,
    designs: RealArray2,
    definition: &PyApplicationDefinition,
    material_feasibility_estimator: Option<Bound<'py, PyAny>>,
    material_feasibility_estimator_batch: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] keep_diagnostics: bool,
    #[pyo3(from_py_with = checked_extract)] workers: usize,
    condition_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = evaluation_options(keep_diagnostics, workers, condition_method)?;
    let errors = RefCell::new(None);
    let mut estimator = python_material(
        py,
        material_feasibility_estimator,
        material_feasibility_estimator_batch,
        &errors,
    )?;
    let result = evaluate_truss_bar_properties_with_options(
        designs.as_array(),
        &definition.inner,
        estimator
            .as_mut()
            .map(|value| &mut **value as &mut dyn MaterialFeasibilityEstimator),
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    mapping_to_python(py, result.map_err(truss_error)?)
}

/// Evaluate positive radius/thickness/modulus blocks with fixed positive density and yield-strength properties.
/// Designs have shape (samples, 3*elements). Fixed properties accept scalar, element-vector, or sample-element matrix layout.
/// Return the same native measures and physical deficits as evaluate_truss_bar_properties, including empty-batch validation.
/// The material callback forms, `workers`, and `condition_method` are those of evaluate_truss_bar_properties.
#[pyfunction(name = "evaluate_truss_bar_properties_fixed_material", signature = (designs, definition, density, yield_strength, *, material_feasibility_estimator=None, material_feasibility_estimator_batch=None, keep_diagnostics=false, workers=1, condition_method="exact"))]
#[allow(
    clippy::too_many_arguments,
    reason = "Fixed material properties and the two material callback forms are independent keywords."
)]
fn py_fixed_material<'py>(
    py: Python<'py>,
    designs: RealArray2,
    definition: &PyApplicationDefinition,
    density: &Bound<'py, PyAny>,
    yield_strength: &Bound<'py, PyAny>,
    material_feasibility_estimator: Option<Bound<'py, PyAny>>,
    material_feasibility_estimator_batch: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] keep_diagnostics: bool,
    #[pyo3(from_py_with = checked_extract)] workers: usize,
    condition_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = evaluation_options(keep_diagnostics, workers, condition_method)?;
    let density = sample_elements(density, "density")?;
    let strength = sample_elements(yield_strength, "yield_strength")?;
    let errors = RefCell::new(None);
    let mut estimator = python_material(
        py,
        material_feasibility_estimator,
        material_feasibility_estimator_batch,
        &errors,
    )?;
    let result = evaluate_truss_bar_properties_fixed_material_with_options(
        designs.as_array(),
        &definition.inner,
        density,
        strength,
        estimator
            .as_mut()
            .map(|value| &mut **value as &mut dyn MaterialFeasibilityEstimator),
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    mapping_to_python(py, result.map_err(truss_error)?)
}

/// Replace NaN position coordinates in node-row order and evaluate each native movable-node truss independently.
/// Designs contain one finite column per movable coordinate. Areas/moduli and optional properties are positive scalar/element vectors.
/// Return load-direction displacement, optional mass, absolute stresses, optional buckling ratios, and structural rejection deficits.
/// Collapsed/nonrigid rows reject independently. Euler ratios assume straight elastic bars with pinned ends.
/// The batch takes no callback, so the structural analysis runs without the GIL and other Python threads can run.
/// `workers` is the number of threads that solve the design rows (default 1). The result does not depend on it.
/// `condition_method` is that of `analyze_truss` (default `exact`) and applies to every row solve.
#[pyfunction(name = "evaluate_movable_node_truss", signature = (designs, definition, cross_section_areas, young_moduli, *, density=None, moments_of_inertia=None, keep_diagnostics=false, workers=1, condition_method="exact"))]
#[allow(
    clippy::too_many_arguments,
    reason = "Separate material properties control distinct engineering measures."
)]
fn py_movable<'py>(
    py: Python<'py>,
    designs: RealArray2,
    definition: &PyApplicationDefinition,
    cross_section_areas: &Bound<'py, PyAny>,
    young_moduli: &Bound<'py, PyAny>,
    density: Option<&Bound<'py, PyAny>>,
    moments_of_inertia: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] keep_diagnostics: bool,
    #[pyo3(from_py_with = checked_extract)] workers: usize,
    condition_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = evaluation_options(keep_diagnostics, workers, condition_method)?;
    let mut properties = MovableNodeProperties::new(
        fixed_elements(cross_section_areas, "cross_section_areas")?,
        fixed_elements(young_moduli, "young_moduli")?,
    );
    properties.density = density
        .map(|value| fixed_elements(value, "density"))
        .transpose()?;
    properties.moments_of_inertia = moments_of_inertia
        .map(|value| fixed_elements(value, "moments_of_inertia"))
        .transpose()?;
    let result = py.detach(|| {
        evaluate_movable_node_truss_with_options(
            designs.as_array(),
            &definition.inner,
            &properties,
            &options,
        )
    });
    mapping_to_python(py, result.map_err(truss_error)?)
}

/// Register checked application definitions and complete native tube/movable-node batch interfaces.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyApplicationDefinition>()?;
    module.add_function(wrap_pyfunction!(py_two_bar, module)?)?;
    module.add_function(wrap_pyfunction!(py_bar_properties, module)?)?;
    module.add_function(wrap_pyfunction!(py_fixed_material, module)?)?;
    module.add_function(wrap_pyfunction!(py_movable, module)?)?;
    module.add_function(wrap_pyfunction!(truss_performance_names, module)?)?;
    Ok(())
}

/// Return complete native displacement, mass, element stress, and buckling column names without evaluating designs.
/// Movable-node results omit mass/buckling names when their optional properties are absent; their result names remain authoritative.
#[pyfunction(signature = (definition, *, normalized_stress=true))]
fn truss_performance_names(
    definition: &PyApplicationDefinition,
    #[pyo3(from_py_with = checked_extract)] normalized_stress: bool,
) -> Vec<String> {
    designopt_truss::truss_performance_names(&definition.inner, normalized_stress)
}
