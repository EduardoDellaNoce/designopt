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
use pyo3::types::{PyDict, PyList, PyTuple};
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
    /// Return copied element-aligned material deficits; native code validates their length; nonfinite values follow nonfinite_material_policy.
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
/// Native code checks the returned shape; NaN and infinite deficits follow `nonfinite_material_policy`.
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

/// Return the batch options for diagnostic retention, the number of row-solve threads, the condition method
/// of every row solve, and the policy for nonfinite material values.
/// `workers` must be at least one; zero raises ValueError. `method` is `exact` or
/// `hager-higham-estimate`; other text raises ValueError. `policy` is `raise` (an input error for a NaN or
/// infinite material score or property value) or `reject` (NaN and positive infinity mark the design
/// physically infeasible; negative infinity stays satisfied); other text raises ValueError.
fn evaluation_options(
    keep_diagnostics: bool,
    workers: usize,
    method: &str,
    policy: &str,
) -> PyResult<TrussEvaluationOptions> {
    Ok(TrussEvaluationOptions {
        keep_diagnostics,
        workers: WorkerCount::new(workers)
            .ok_or_else(|| PyValueError::new_err("workers must be at least one"))?,
        condition_method: condition_method(method)?,
        nonfinite_material_policy: designopt_truss::NonfiniteMaterialPolicy::from_name(policy)
            .map_err(truss_error)?,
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
/// A failed batch raises the error of the first failed row in row order, for any worker count.
/// Shared geometry rejection raises TrussDesignRejected; numerical range failures raise RuntimeError.
/// `condition_method` is that of `analyze_truss` (default `exact`) and applies to every row solve.
/// `nonfinite_material_policy` is `raise` (default) or `reject` for NaN or infinite material scores.
#[pyfunction(name = "evaluate_truss_bar_properties", signature = (designs, definition, *, material_feasibility_estimator=None, material_feasibility_estimator_batch=None, keep_diagnostics=false, workers=1, condition_method="exact", nonfinite_material_policy="raise"))]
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
    nonfinite_material_policy: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = evaluation_options(
        keep_diagnostics,
        workers,
        condition_method,
        nonfinite_material_policy,
    )?;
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
/// The material callback forms, `workers`, `condition_method`, and `nonfinite_material_policy` are those of
/// evaluate_truss_bar_properties.
#[pyfunction(name = "evaluate_truss_bar_properties_fixed_material", signature = (designs, definition, density, yield_strength, *, material_feasibility_estimator=None, material_feasibility_estimator_batch=None, keep_diagnostics=false, workers=1, condition_method="exact", nonfinite_material_policy="raise"))]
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
    nonfinite_material_policy: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = evaluation_options(
        keep_diagnostics,
        workers,
        condition_method,
        nonfinite_material_policy,
    )?;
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
    let options = evaluation_options(keep_diagnostics, workers, condition_method, "raise")?;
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

/// Call one Python material relation with the sample-by-element modulus matrix of a batch.
///
/// The callback returns a real matrix of the same shape. The first Python exception is kept and raised after the
/// native call; the native evaluation then stops with a numerical error.
struct PythonModulus<'a, 'py> {
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl designopt_truss::ModulusFunction for PythonModulus<'_, '_> {
    /// Pass an owned modulus matrix and copy the returned property matrix.
    fn evaluate(
        &mut self,
        modulus: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_truss::TrussAnalysisResult<ndarray::Array2<f64>> {
        let py = self.callback.py();
        match self
            .callback
            .call1((modulus.to_owned().into_pyarray(py),))
            .and_then(|value| Ok(value.extract::<RealArray2>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => {
                if self.errors.borrow().is_none() {
                    *self.errors.borrow_mut() = Some(error);
                }
                Err(TrussError::Numerical(
                    "Python material relation raised an exception".into(),
                ))
            }
        }
    }
}

/// Hold either fixed property values or a Python material relation until the native call borrows it.
enum PropertySource<'a, 'py> {
    Values(SampleElementValues),
    Relation(PythonModulus<'a, 'py>),
}

impl<'a, 'py> PropertySource<'a, 'py> {
    /// Read a callable as a material relation of the modulus, or fixed scalar, element, or sample-element values.
    fn read(
        value: &Bound<'py, PyAny>,
        name: &str,
        errors: &'a RefCell<Option<PyErr>>,
    ) -> PyResult<Self> {
        if value.is_callable() {
            Ok(Self::Relation(PythonModulus {
                callback: value.clone(),
                errors,
            }))
        } else {
            Ok(Self::Values(sample_elements(value, name)?))
        }
    }

    /// Lend the property to one native evaluation.
    fn property(&mut self) -> designopt_truss::MaterialProperty<'_> {
        match self {
            Self::Values(values) => designopt_truss::MaterialProperty::Values(values.clone()),
            Self::Relation(relation) => designopt_truss::MaterialProperty::OfModulus(relation),
        }
    }
}

/// Evaluate tube bars with variable materials together with movable node coordinates.
///
/// Each design row holds radius, thickness, and Young's modulus of every element in connectivity order, then the
/// movable coordinates (NaN coordinates of the definition, node rows first). `density`, `yield_strength`, and the
/// optional `poisson_ratio` are fixed values (scalar, per element, or per design) or callables
/// `f(modulus) -> property` that receive the sample-by-element modulus matrix once per nonempty batch. A Poisson
/// ratio adds one local buckling ratio per element. Other inputs follow evaluate_truss_bar_properties.
#[pyfunction(name = "evaluate_truss_bar_properties_movable_nodes", signature = (designs, definition, *, density, yield_strength, poisson_ratio=None, material_feasibility_estimator=None, material_feasibility_estimator_batch=None, keep_diagnostics=false, workers=1, condition_method="exact", nonfinite_material_policy="raise"))]
#[allow(
    clippy::too_many_arguments,
    reason = "Material properties, callbacks, and solve controls are independent keywords."
)]
fn py_bar_properties_movable_nodes<'py>(
    py: Python<'py>,
    designs: RealArray2,
    definition: &PyApplicationDefinition,
    density: &Bound<'py, PyAny>,
    yield_strength: &Bound<'py, PyAny>,
    poisson_ratio: Option<&Bound<'py, PyAny>>,
    material_feasibility_estimator: Option<Bound<'py, PyAny>>,
    material_feasibility_estimator_batch: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] keep_diagnostics: bool,
    #[pyo3(from_py_with = checked_extract)] workers: usize,
    condition_method: &str,
    nonfinite_material_policy: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = evaluation_options(
        keep_diagnostics,
        workers,
        condition_method,
        nonfinite_material_policy,
    )?;
    let errors = RefCell::new(None);
    let mut density = PropertySource::read(density, "density", &errors)?;
    let mut strength = PropertySource::read(yield_strength, "yield_strength", &errors)?;
    let mut poisson = poisson_ratio
        .map(|value| PropertySource::read(value, "poisson_ratio", &errors))
        .transpose()?;
    let mut estimator = python_material(
        py,
        material_feasibility_estimator,
        material_feasibility_estimator_batch,
        &errors,
    )?;
    let mut material = designopt_truss::TubeMaterial {
        density: density.property(),
        yield_strength: strength.property(),
        poisson_ratio: poisson.as_mut().map(PropertySource::property),
    };
    let result = designopt_truss::evaluate_truss_bar_properties_movable_nodes_with_options(
        designs.as_array(),
        &definition.inner,
        &mut material,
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

/// Return the area, second moment of area, and wall deficit of hollow circular sections.
///
/// `radius` and `thickness` are real arrays of one shape (scalars included). The result arrays have that shape.
/// `area = pi*t*(2*r - t)` and `moment_of_inertia = area*(r*r + (r - t)*(r - t))/4` are NaN where the section is
/// invalid; `geometry_deficit = t - r` is at most zero for a valid section and positive infinity for a radius or
/// thickness that is not positive and finite.
#[pyfunction(name = "tube_section_properties")]
fn py_tube_section_properties<'py>(
    py: Python<'py>,
    radius: super::RealArrayDyn,
    thickness: super::RealArrayDyn,
) -> PyResult<Bound<'py, PyDict>> {
    let section = designopt_truss::tube_section_properties(radius.0.view(), thickness.0.view())
        .map_err(truss_error)?;
    let output = PyDict::new(py);
    output.set_item("area", section.area.into_pyarray(py))?;
    output.set_item(
        "moment_of_inertia",
        section.moment_of_inertia.into_pyarray(py),
    )?;
    output.set_item(
        "geometry_deficit",
        section.geometry_deficit.into_pyarray(py),
    )?;
    Ok(output)
}

/// Copy an optional design space into a Python design box.
fn optional_box(bounds: &Option<designopt_core::DesignBox>) -> Option<super::PyDesignBox> {
    bounds.as_ref().map(|inner| super::PyDesignBox {
        inner: inner.clone(),
    })
}

/// Return one library truss topology: the definition with NaN at the movable coordinates, its start and design
/// space (None without movable coordinates), a figure size factor, and an optional camera position.
#[pyfunction(name = "truss_topology")]
fn py_truss_topology<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let topology = designopt_truss::truss_topology(
        designopt_truss::TrussTopologyName::from_name(name).map_err(truss_error)?,
    );
    let output = PyDict::new(py);
    output.set_item("name", topology.name.name())?;
    output.set_item(
        "definition",
        PyApplicationDefinition {
            inner: topology.definition,
        },
    )?;
    output.set_item("initial_design", topology.initial_design.into_pyarray(py))?;
    output.set_item("design_space", optional_box(&topology.design_space))?;
    output.set_item("figure_size_multiplier", topology.figure_size_multiplier)?;
    output.set_item("camera_position", topology.camera_position)?;
    Ok(output)
}

/// Return one fixed-node topology of the bar-property teaching study with its SSO settings.
#[pyfunction(name = "bar_property_truss_study")]
fn py_bar_property_study<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let study = designopt_truss::bar_property_truss_study(
        designopt_truss::BarPropertyTrussStudyName::from_name(name).map_err(truss_error)?,
    );
    let output = PyDict::new(py);
    output.set_item("name", study.name.name())?;
    output.set_item(
        "definition",
        PyApplicationDefinition {
            inner: study.definition,
        },
    )?;
    output.set_item(
        "maximum_iterations_per_phase",
        study.maximum_iterations_per_phase,
    )?;
    output.set_item("growth_rate", study.growth_rate)?;
    output.set_item("trimming_passes", study.trimming_passes)?;
    Ok(output)
}

/// Return one movable-node topology of the movable-node teaching studies with its bar properties, units,
/// design spaces, and SSO settings.
#[pyfunction(name = "movable_node_truss_study")]
fn py_movable_node_study<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let study = designopt_truss::movable_node_truss_study(
        designopt_truss::MovableNodeTrussStudyName::from_name(name).map_err(truss_error)?,
    );
    let output = PyDict::new(py);
    output.set_item("name", study.name.name())?;
    output.set_item(
        "definition",
        PyApplicationDefinition {
            inner: study.definition,
        },
    )?;
    output.set_item("cross_section_area", study.cross_section_area)?;
    output.set_item("young_modulus", study.young_modulus)?;
    output.set_item("density", study.density)?;
    output.set_item("units", super::regions::to_python(py, &study.units)?)?;
    output.set_item("initial_design", study.initial_design.into_pyarray(py))?;
    output.set_item(
        "displacement_design_space",
        super::PyDesignBox {
            inner: study.displacement_design_space,
        },
    )?;
    output.set_item(
        "mass_design_space",
        super::PyDesignBox {
            inner: study.mass_design_space,
        },
    )?;
    output.set_item("number_samples", study.number_samples)?;
    output.set_item(
        "displacement_maximum_iterations_per_phase",
        study.displacement_maximum_iterations_per_phase,
    )?;
    output.set_item(
        "mass_maximum_iterations_per_phase",
        study.mass_maximum_iterations_per_phase,
    )?;
    output.set_item(
        "displacement_and_mass_maximum_iterations_per_phase",
        study.displacement_and_mass_maximum_iterations_per_phase,
    )?;
    output.set_item("displacement_growth_rate", study.displacement_growth_rate)?;
    output.set_item("mass_growth_rate", study.mass_growth_rate)?;
    output.set_item("trimming_passes", study.trimming_passes)?;
    output.set_item("random_truss_count", study.random_truss_count)?;
    output.set_item("camera_position", study.camera_position)?;
    output.set_item("figure_size_multiplier", study.figure_size_multiplier)?;
    Ok(output)
}

/// Return one complete node geometry per design of a movable-node truss.
///
/// Inputs: `designs`, shape `(n_samples, n_movable)`, finite, where `n_movable` is the number of
/// NaN entries of `definition.node_positions` (both counts can be zero), and the definition.
/// Output: a new float64 array of shape `(n_samples, n_nodes, n_dimensions)`: the base geometry
/// with its NaN entries replaced by each design in row-major order (node rows first, then the
/// coordinate columns of a row), the fill rule of the movable-node evaluators. Fixed coordinates
/// are copied unchanged. Errors (`ValueError`): another column count or a nonfinite design value.
#[pyfunction(name = "movable_node_positions", signature = (designs, definition))]
fn py_movable_node_positions<'py>(
    py: Python<'py>,
    designs: RealArray2,
    definition: &PyApplicationDefinition,
) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
    Ok(
        designopt_truss::movable_node_positions(designs.as_array(), &definition.inner)
            .map_err(truss_error)?
            .into_pyarray(py),
    )
}

/// Register checked application definitions and complete native tube/movable-node batch interfaces.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyApplicationDefinition>()?;
    module.add_function(wrap_pyfunction!(py_movable_node_positions, module)?)?;
    module.add_function(wrap_pyfunction!(py_two_bar, module)?)?;
    module.add_function(wrap_pyfunction!(py_bar_properties, module)?)?;
    module.add_function(wrap_pyfunction!(py_fixed_material, module)?)?;
    module.add_function(wrap_pyfunction!(py_movable, module)?)?;
    module.add_function(wrap_pyfunction!(truss_performance_names, module)?)?;
    module.add_function(wrap_pyfunction!(py_bar_properties_movable_nodes, module)?)?;
    module.add_function(wrap_pyfunction!(py_tube_section_properties, module)?)?;
    module.add_function(wrap_pyfunction!(py_truss_topology, module)?)?;
    module.add_function(wrap_pyfunction!(py_bar_property_study, module)?)?;
    module.add_function(wrap_pyfunction!(py_movable_node_study, module)?)?;
    let names = |values: Vec<&'static str>| PyTuple::new(module.py(), values);
    module.add(
        "TRUSS_TOPOLOGY_NAMES",
        names(
            designopt_truss::TrussTopologyName::ALL
                .iter()
                .map(|name| name.name())
                .collect(),
        )?,
    )?;
    module.add(
        "BAR_PROPERTY_TRUSS_STUDY_NAMES",
        names(
            designopt_truss::BarPropertyTrussStudyName::ALL
                .iter()
                .map(|name| name.name())
                .collect(),
        )?,
    )?;
    module.add(
        "MOVABLE_NODE_TRUSS_STUDY_NAMES",
        names(
            designopt_truss::MovableNodeTrussStudyName::ALL
                .iter()
                .map(|name| name.name())
                .collect(),
        )?,
    )?;
    Ok(())
}

/// Return complete native displacement, mass, element stress, and buckling column names without evaluating designs.
/// Movable-node results omit mass/buckling names when their optional properties are absent; their result names remain authoritative.
/// `local_buckling=True` appends one `local_buckling_ratio[e]` name per element, the columns that a Poisson ratio adds.
#[pyfunction(signature = (definition, *, normalized_stress=true, local_buckling=false))]
fn truss_performance_names(
    definition: &PyApplicationDefinition,
    #[pyo3(from_py_with = checked_extract)] normalized_stress: bool,
    #[pyo3(from_py_with = checked_extract)] local_buckling: bool,
) -> Vec<String> {
    if local_buckling {
        designopt_truss::truss_performance_names_with_local_buckling(
            &definition.inner,
            normalized_stress,
        )
    } else {
        designopt_truss::truss_performance_names(&definition.inner, normalized_stress)
    }
}
