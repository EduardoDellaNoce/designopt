//! Bind the tube and movable-node truss batch evaluators, their topology catalogues, and their row
//! rejection.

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

/// Shared geometry, supports, loads, and connectivity of a parametric truss.
///
/// Each batch evaluator fills the design values of each row into this definition. Use consistent
/// engineering units throughout.
///
/// Parameters:
/// - `node_positions` (2D array of float): shape `(nodes, dimension)`. A NaN coordinate is movable:
///   the movable-node evaluators fill it from the design row.
/// - `prescribed_displacements` (2D array of float): shape `(nodes, dimension)`. A finite value
///   fixes that displacement coordinate; NaN leaves it free.
/// - `node_forces` (2D array of float): finite, shape `(nodes, dimension)`.
/// - `connectivity` (sequence of int pairs): distinct zero-based node index pairs, one per element.
///
/// Raises `ValueError` for arrays of different shapes, a nonfinite load, or an invalid element
/// pair.
#[pyclass(name = "TrussApplicationDefinition", frozen, module = "designoptrs")]
struct PyApplicationDefinition {
    inner: TrussApplicationDefinition,
}

#[pymethods]
impl PyApplicationDefinition {
    /// Copy and check the definition.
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

    /// The node coordinates, as a new array; NaN marks a movable coordinate.
    #[getter]
    fn node_positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.node_positions().to_owned().into_pyarray(py)
    }
    /// The prescribed displacements, as a new array; NaN marks a free coordinate.
    #[getter]
    fn prescribed_displacements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner
            .prescribed_displacements()
            .to_owned()
            .into_pyarray(py)
    }
    /// The nodal loads, as a new array.
    #[getter]
    fn node_forces<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.node_forces().to_owned().into_pyarray(py)
    }
    /// The zero-based element end nodes, as a new array of shape `(elements, 2)`.
    #[getter]
    fn connectivity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        self.inner.connectivity().to_owned().into_pyarray(py)
    }
}

/// Read a fixed property: a real scalar, one value per element, or a sample-by-element matrix.
///
/// A scalar uses strict real extraction. Another number of dimensions raises `ValueError`.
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

/// Read a fixed property as a scalar or one value per element; a sample-by-element matrix raises
/// `ValueError`.
fn fixed_elements(value: &Bound<'_, PyAny>, name: &str) -> PyResult<ElementValues> {
    match sample_elements(value, name)? {
        SampleElementValues::Scalar(value) => Ok(ElementValues::Scalar(value)),
        SampleElementValues::PerElement(value) => Ok(ElementValues::PerElement(value)),
        SampleElementValues::PerDesign(_) => Err(PyValueError::new_err(format!(
            "{name} requires a scalar or per-element vector"
        ))),
    }
}

/// Call a Python per-row material model on owned modulus and density vectors and keep its first
/// exception.
struct PythonMaterial<'a, 'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}
impl MaterialFeasibilityEstimator for PythonMaterial<'_, '_> {
    /// Return the copied deficit vector; native code checks its length and applies the nonfinite
    /// material policy.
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

/// Call a Python batch material model once per evaluated batch and keep its first exception.
///
/// It receives owned sample-by-element modulus and density matrices and returns a sample-by-element
/// deficit matrix. Native code checks the shape and applies the nonfinite material policy.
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

/// Select the optional per-row or batch Python material callback. Supplying both raises
/// `ValueError`.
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

/// Copy the batch result into the result dictionary of the tube and movable-node evaluators.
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

/// Build the batch options; an invalid worker count, condition method, or policy name raises
/// `ValueError`.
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

/// Return the planar two-bar teaching definition under a vertical load.
///
/// The fixed nodes are (0, 0) and (0, 1). The free node (1, 0.5) carries the load.
///
/// Parameters:
/// - `load` (float): finite vertical load. A negative load acts downward.
///
/// Returns a `TrussApplicationDefinition`.
///
/// Raises `ValueError` for a nonfinite load.
#[pyfunction(name = "two_bar_definition")]
fn py_two_bar(
    #[pyo3(from_py_with = checked_extract)] load: f64,
) -> PyResult<PyApplicationDefinition> {
    Ok(PyApplicationDefinition {
        inner: two_bar_definition(load).map_err(truss_error)?,
    })
}

/// Evaluate tube bars whose design rows hold five properties per element.
///
/// Each element contributes five consecutive columns: radius, thickness, Young's modulus, density,
/// and yield strength. A nonpositive design value or a wall thicker than its radius rejects only
/// its row. A rejected row holds positive infinity in every performance column and in the
/// structural-rejection column. An arithmetic failure raises an error; it never becomes a rejected
/// row.
///
/// Parameters:
/// - `designs` (2D array of float): finite, shape `(samples, 5*elements)`.
/// - `definition` (`TrussApplicationDefinition`): a definition without movable coordinates.
/// - `material_feasibility_estimator` (callable or None): `f(modulus_row, density_row) ->
///   deficits`, called once per design row with 1D arrays; it returns one deficit per element.
///   Default None.
/// - `material_feasibility_estimator_batch` (callable or None): `f(modulus, density) -> deficits`,
///   called once per batch with sample-by-element matrices; it returns a sample-by-element deficit
///   matrix. Supply at most one of the two callbacks. Default None.
/// - `keep_diagnostics` (bool): also return the elapsed time, the accepted responses, and the
///   rejection reasons. Default False.
/// - `workers` (int): at least 1; the number of threads that solve the design rows. Default 1, the
///   serial loop. The result does not depend on it. Material callbacks always run on the calling
///   thread.
/// - `condition_method` (str): the condition method of `analyze_truss`, applied to every row solve.
///   Default "exact".
/// - `nonfinite_material_policy` (str): "raise" (default) raises `ValueError` for a NaN or infinite
///   callback deficit. "reject" reads NaN and positive infinity as a violated material condition of
///   that design only; negative infinity stays satisfied.
///
/// Returns a dictionary:
/// - `performance` (2D array of float): the load-direction displacement, the mass,
///   `|stress|/yield_strength` per element, and the Euler ratio `max(-N, 0)/(pi^2*E*I/L^2)` per
///   element.
/// - `physical_feasibility` (2D array of float): one wall deficit `thickness - radius` per element,
///   then one material deficit per element when a callback is given, then the structural-rejection
///   column (negative infinity for an accepted row).
/// - `performance_names` (list of str): the names of `truss_performance_names`.
/// - `diagnostics` (dict or None): with `keep_diagnostics`, `elapsed_seconds`, `responses` (the
///   `analyze_truss` dictionary per accepted row, None per rejected row), and `rejection_reasons`
///   (a string per rejected row, None per accepted row).
///
/// Raises:
/// - `ValueError` for invalid input, both callbacks, or an invalid callback result.
/// - `TrussDesignRejected` when the shared geometry has an unresolved bar length or a mechanism.
/// - `RuntimeError` for a section property, Euler load, row solve, or performance value outside the
///   floating-point range. A failed batch raises the error of the first failed row in row order,
///   for any worker count.
/// - The first exception of a material callback.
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

/// Evaluate tube bars whose design rows hold radius, thickness, and Young's modulus, with fixed
/// density and yield strength.
///
/// Parameters:
/// - `designs` (2D array of float): finite, shape `(samples, 3*elements)`.
/// - `definition` (`TrussApplicationDefinition`): a definition without movable coordinates.
/// - `density`, `yield_strength` (float, 1D array, or 2D array): positive and finite; one scalar,
///   one value per element, or a sample-by-element matrix. They are checked also for an empty
///   batch.
/// - The other parameters are those of `evaluate_truss_bar_properties`.
///
/// Returns the dictionary of `evaluate_truss_bar_properties`.
///
/// Raises the errors of `evaluate_truss_bar_properties`, and `ValueError` for an invalid density or
/// yield strength.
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

/// Evaluate trusses whose design rows choose the movable node coordinates.
///
/// Each row fills the NaN coordinates of the definition with the rule of `movable_node_positions`.
/// A collapsed node, a mechanism, or a failed equilibrium check rejects only its row. The Euler
/// ratios assume straight elastic bars with pinned ends. The batch takes no callback, so the
/// analysis runs without the GIL (global interpreter lock) and other Python threads can run.
///
/// Parameters:
/// - `designs` (2D array of float): finite, one column per NaN coordinate of
///   `definition.node_positions`.
/// - `definition` (`TrussApplicationDefinition`).
/// - `cross_section_areas`, `young_moduli` (float or 1D array of float): positive finite, one
///   scalar or one value per element.
/// - `density` (float, 1D array, or None): adds the mass column. Default None.
/// - `moments_of_inertia` (float, 1D array, or None): second moments of area; add one Euler ratio
///   per element. Default None.
/// - `keep_diagnostics`, `workers`, `condition_method`: those of `evaluate_truss_bar_properties`.
///
/// Returns the dictionary of `evaluate_truss_bar_properties`. `performance` holds the
/// load-direction displacement, the optional mass, `|stress|` per element, and the optional Euler
/// ratios. `physical_feasibility` has only the structural-rejection column.
///
/// Raises:
/// - `ValueError` for another design width, a nonfinite design value, or an invalid property.
/// - `RuntimeError` for a row solve, Euler load, or performance value outside the finite range.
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

/// Call a Python material relation with the sample-by-element modulus matrix of a batch.
///
/// The callback returns a real matrix of the same shape. The first Python exception is kept and
/// raised after the native call; the native evaluation then stops with a numerical error.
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

/// Hold either fixed property values or a Python material relation until the native call borrows
/// it.
enum PropertySource<'a, 'py> {
    Values(SampleElementValues),
    Relation(PythonModulus<'a, 'py>),
}

impl<'a, 'py> PropertySource<'a, 'py> {
    /// Read a callable as a material relation of the modulus, or fixed scalar, element, or
    /// sample-element values.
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
/// Each design row holds the radius, thickness, and Young's modulus of every element in
/// connectivity order, then the movable coordinates in the order of `movable_node_positions`. A
/// material relation of the modulus can return NaN for an undefined material, such as a modulus
/// outside its table; under the "reject" policy that row is rejected. Without movable coordinates,
/// a geometry with an unresolved bar length or a mechanism raises `TrussDesignRejected`; with
/// movable coordinates, it rejects only its row.
///
/// Parameters:
/// - `designs` (2D array of float): finite, shape `(samples, 3*elements + movable coordinates)`.
/// - `definition` (`TrussApplicationDefinition`).
/// - `density`, `yield_strength` (float, array, or callable): positive and finite fixed values (one
///   scalar, one value per element, or a sample-by-element matrix), or a callable `f(modulus) ->
///   property` that receives the sample-by-element modulus matrix once per nonempty batch and
///   returns a matrix of the same shape.
/// - `poisson_ratio` (float, array, callable, or None): the same forms, with magnitude below one.
///   It adds one local buckling ratio per element. Default None.
/// - The other parameters are those of `evaluate_truss_bar_properties`. The nonfinite material
///   policy also covers the density and yield-strength values of a callable.
///
/// Returns the dictionary of `evaluate_truss_bar_properties`, with the `local_buckling_ratio[e]`
/// columns when a Poisson ratio is given.
///
/// Raises the errors of `evaluate_truss_bar_properties`, the first exception of a material
/// relation, and `ValueError` for an invalid fixed value or a relation result of another shape.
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
/// Parameters:
/// - `radius`, `thickness` (float or array of float): outer radius and wall thickness, of one
///   shape.
///
/// Returns a dictionary of arrays of that shape:
/// - `area`: `pi*t*(2*r - t)`, NaN where the section is invalid.
/// - `moment_of_inertia`: `area*(r*r + (r - t)*(r - t))/4`, NaN where the section is invalid.
/// - `geometry_deficit`: `t - r`, at most zero for a valid section, and positive infinity for a
///   radius or thickness that is not positive and finite.
///
/// Raises `ValueError` for arrays of different shapes, and `RuntimeError` for a valid section whose
/// area or second moment of area is outside the positive floating-point range.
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

/// Return one library truss topology.
///
/// Parameters:
/// - `name` (str): one of `TRUSS_TOPOLOGY_NAMES`.
///
/// Returns a dictionary: `name`, `definition` (`TrussApplicationDefinition` with NaN at the movable
/// coordinates), `initial_design` (1D array), `design_space` (`DesignBox`, or None without movable
/// coordinates), `figure_size_multiplier` (float), and `camera_position` (or None).
///
/// Raises `ValueError` for an unknown name.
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
///
/// Parameters:
/// - `name` (str): one of `BAR_PROPERTY_TRUSS_STUDY_NAMES`.
///
/// Returns a dictionary: `name`, `definition`, `maximum_iterations_per_phase`, `growth_rate`, and
/// `trimming_passes`.
///
/// Raises `ValueError` for an unknown name.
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

/// Return one topology of the movable-node teaching studies with its bar properties, units, design
/// spaces, and SSO settings.
///
/// Parameters:
/// - `name` (str): one of `MOVABLE_NODE_TRUSS_STUDY_NAMES`.
///
/// Returns a dictionary: `name`, `definition`, `cross_section_area`, `young_modulus`, `density`,
/// `units`, `initial_design`, `displacement_design_space` and `mass_design_space` (`DesignBox`),
/// `number_samples`, the maximum iterations per phase of the displacement, mass, and combined
/// studies, `displacement_growth_rate`, `mass_growth_rate`, `trimming_passes`,
/// `random_truss_count`, `camera_position`, and `figure_size_multiplier`.
///
/// Raises `ValueError` for an unknown name.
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
/// The design values replace the NaN entries of the base geometry in row-major order: node rows
/// first, then the coordinate columns of a row. The movable-node evaluators use this fill rule.
/// Fixed coordinates are copied unchanged.
///
/// Parameters:
/// - `designs` (2D array of float): finite, shape `(samples, movable)`, where `movable` is the
///   number of NaN entries of `definition.node_positions`. Both counts can be zero.
/// - `definition` (`TrussApplicationDefinition`).
///
/// Returns a new float64 array of shape `(samples, nodes, dimension)`.
///
/// Raises `ValueError` for another column count or a nonfinite design value.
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

/// Register the definition class, the batch evaluators, the topology catalogues, and their name
/// tuples.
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

/// Return the performance column names of the tube evaluators without evaluating designs.
///
/// The names are `displacement_in_load_direction`, `mass`, `stress[e]` (or
/// `stress_to_yield_ratio[e]`) per element, and `buckling_ratio[e]` per element. A movable-node
/// result omits the mass and buckling names when their optional properties are absent; its own
/// `performance_names` is authoritative.
///
/// Parameters:
/// - `definition` (`TrussApplicationDefinition`).
/// - `normalized_stress` (bool): name the stress columns `stress_to_yield_ratio[e]`. Default True.
/// - `local_buckling` (bool): append one `local_buckling_ratio[e]` name per element, the columns
///   that a Poisson ratio adds. Default False.
///
/// Returns a list of str.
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
