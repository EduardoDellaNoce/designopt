//! Bind `TrussModel`, `TrussGeometry`, and the sparse linear analysis of pin-jointed trusses.

use super::{RealArray2, RealArrayDyn};
use designopt_truss::{
    ConditionMethod, ElementValues, TrussAnalysisOptions, TrussError, TrussGeometry, TrussModel,
    TrussResult, analyze_truss_with_options, prepare_truss_geometry,
};
use ndarray::Array2;
use numpy::{AllowTypeChange, IntoPyArray, PyArray2, PyArrayLike2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pyo3::create_exception!(
    designoptrs,
    TrussDesignRejected,
    PyRuntimeError,
    "Raised when a truss design has no accepted mechanical response: a mechanism, an unresolved bar length, a stiffness that rounding decides, or failed equilibrium."
);

/// Map a truss error: invalid input to `ValueError`, arithmetic to `RuntimeError`, and design
/// rejection to `TrussDesignRejected`.
pub(super) fn truss_error(error: TrussError) -> PyErr {
    match error {
        TrussError::InvalidInput(message) => PyValueError::new_err(message),
        TrussError::Numerical(message) => PyRuntimeError::new_err(message),
        TrussError::DesignRejected(message) => TrussDesignRejected::new_err(message),
    }
}

/// A matrix of zero-based integer node indices; real values are not truncated.
struct IndexArray2(Array2<usize>);

impl<'a, 'py> FromPyObject<'a, 'py> for IndexArray2 {
    type Error = PyErr;

    /// Reject non-integer connectivity before the indices are copied.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let raw = PyModule::import(value.py(), "numpy")?.call_method1("asarray", (value,))?;
        let kind: String = raw.getattr("dtype")?.getattr("kind")?.extract()?;
        if !matches!(kind.as_str(), "i" | "u") {
            return Err(PyTypeError::new_err(
                "connectivity must contain integer node indices",
            ));
        }
        let array: PyArrayLike2<'py, usize, AllowTypeChange> = raw.extract()?;
        Ok(Self(array.as_array().to_owned()))
    }
}

/// Read an element property: a scalar for every element, or one value per element.
fn element_values(array: RealArrayDyn, name: &str) -> PyResult<ElementValues> {
    match array.0.ndim() {
        0 => Ok(ElementValues::Scalar(
            *array.0.first().expect("a scalar has one entry"),
        )),
        1 => Ok(ElementValues::PerElement(ndarray::Array1::from_iter(
            array.0.iter().copied(),
        ))),
        _ => Err(PyValueError::new_err(format!(
            "{name} must be a scalar or one-dimensional array"
        ))),
    }
}

/// A pin-jointed truss with small displacements: geometry, material, loads, and supports.
///
/// Use consistent engineering units throughout the model.
///
/// Parameters:
/// - `node_positions` (2D array of float): finite, shape `(nodes, dimension)`.
/// - `connectivity` (2D array of int): zero-based node indices, shape `(elements, 2)`.
/// - `cross_section_areas`, `young_moduli` (float or 1D array of float): positive finite, one
///   scalar for every element or one value per element.
/// - `node_forces` (2D array of float): finite, shape `(nodes, dimension)`.
/// - `prescribed_displacements` (2D array of float): shape `(nodes, dimension)`; a finite value
///   fixes that coordinate, and NaN leaves it free.
///
/// Raises `ValueError` for invalid input.
#[pyclass(name = "TrussModel", frozen, module = "designoptrs")]
struct PyTrussModel {
    inner: TrussModel,
}

#[pymethods]
impl PyTrussModel {
    /// Copy and check the model.
    #[new]
    fn new(
        node_positions: RealArray2,
        connectivity: IndexArray2,
        cross_section_areas: RealArrayDyn,
        young_moduli: RealArrayDyn,
        node_forces: RealArray2,
        prescribed_displacements: RealArray2,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: TrussModel::new(
                node_positions.0,
                connectivity.0,
                element_values(cross_section_areas, "cross_section_areas")?,
                element_values(young_moduli, "young_moduli")?,
                node_forces.0,
                prescribed_displacements.0,
            )
            .map_err(truss_error)?,
        })
    }

    /// The node coordinates, as a new array.
    #[getter]
    fn node_positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.node_positions().to_owned().into_pyarray(py)
    }

    /// The zero-based element end nodes, as a new array.
    #[getter]
    fn connectivity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        self.inner.connectivity().to_owned().into_pyarray(py)
    }

    /// Return a model with the same geometry and supports and new properties and node forces.
    fn with_properties_and_loads(
        &self,
        cross_section_areas: RealArrayDyn,
        young_moduli: RealArrayDyn,
        node_forces: RealArray2,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .with_properties_and_loads(
                    element_values(cross_section_areas, "cross_section_areas")?,
                    element_values(young_moduli, "young_moduli")?,
                    node_forces.0,
                )
                .map_err(truss_error)?,
        })
    }
}

/// Prepared geometry and support-rigidity record of a truss model, for repeated analyses.
///
/// Each analysis builds the material stiffness again; the preparation keeps no factorization.
#[pyclass(name = "TrussGeometry", frozen, module = "designoptrs")]
struct PyTrussGeometry {
    inner: TrussGeometry,
}

/// Prepare the sparse geometry and the support-rigidity record of one model.
#[pyfunction(name = "prepare_truss_geometry")]
fn py_prepare(model: &PyTrussModel) -> PyResult<PyTrussGeometry> {
    Ok(PyTrussGeometry {
        inner: prepare_truss_geometry(&model.inner).map_err(truss_error)?,
    })
}

/// Copy the mechanical response, the conditioning record, and the optional equilibrium diagnostics.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: TrussResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("displacements", result.displacements.into_pyarray(py))?;
    dictionary.set_item("reactions", result.reactions.into_pyarray(py))?;
    dictionary.set_item("axial_force", result.axial_force.into_pyarray(py))?;
    dictionary.set_item("strain", result.strain.into_pyarray(py))?;
    dictionary.set_item("stress", result.stress.into_pyarray(py))?;
    dictionary.set_item("conditioning_estimate", result.conditioning_estimate)?;
    dictionary.set_item("conditioning_warning", result.conditioning_warning)?;
    dictionary.set_item("condition_method", result.condition_method.name())?;
    dictionary.set_item(
        "equilibrium_backward_error",
        result.equilibrium_backward_error,
    )?;
    let diagnostics = result
        .diagnostics
        .map(|record| -> PyResult<_> {
            let item = PyDict::new(py);
            item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            item.set_item("stiffness_nonzeros", record.stiffness_nonzeros)?;
            item.set_item("stiffness_backward_error", record.stiffness_backward_error)?;
            item.set_item(
                "recovered_force_backward_error",
                record.recovered_force_backward_error,
            )?;
            item.set_item("rigidity_reused", record.rigidity_reused)?;
            let rigidity = PyDict::new(py);
            rigidity.set_item("free_coordinates", record.rigidity.free_coordinates)?;
            rigidity.set_item(
                "minimum_scaled_qr_diagonal",
                record.rigidity.minimum_scaled_qr_diagonal,
            )?;
            rigidity.set_item(
                "largest_rank_tolerance",
                record.rigidity.largest_rank_tolerance,
            )?;
            rigidity.set_item(
                "compatibility_nonzeros",
                record.rigidity.compatibility_nonzeros,
            )?;
            item.set_item("rigidity", rigidity)?;
            Ok(item)
        })
        .transpose()?;
    dictionary.set_item("diagnostics", diagnostics)?;
    Ok(dictionary)
}

/// Read a condition method name: "exact" or "hager-higham-estimate"; other text raises
/// `ValueError`.
pub(super) fn condition_method(name: &str) -> PyResult<ConditionMethod> {
    ConditionMethod::from_name(name).map_err(truss_error)
}

/// Solve the supported linear equilibrium of a truss with sparse matrices.
///
/// The model assumes pin joints, small displacements, and axial linear elasticity.
///
/// Parameters:
/// - `model` (`TrussModel`): the truss.
/// - `geometry` (`TrussGeometry` or None): a prepared geometry; its positions and connectivity must
///   match the model.
/// - `keep_diagnostics` (bool): also return the equilibrium diagnostics. Default False.
/// - `condition_method` (str): "exact" (default) or "hager-higham-estimate". The estimate needs at
///   most 10 solves per condition number. It is a lower bound, so the rank rejection and the
///   warning can differ near their thresholds.
///
/// Returns: a dictionary with the finite displacements, reactions, element forces (tension
/// positive), strains, stresses, the conditioning record, `condition_method`, and the optional
/// diagnostics.
///
/// Raises:
/// - `TrussDesignRejected`: the geometry or the supports are not rigid.
/// - `ValueError`: invalid input.
/// - `RuntimeError`: an arithmetic failure.
#[pyfunction(name = "analyze_truss", signature = (model, geometry=None, *, keep_diagnostics=false, condition_method="exact"))]
fn py_analyze<'py>(
    py: Python<'py>,
    model: &PyTrussModel,
    geometry: Option<&PyTrussGeometry>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] keep_diagnostics: bool,
    condition_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = TrussAnalysisOptions {
        keep_diagnostics,
        condition_method: self::condition_method(condition_method)?,
    };
    let result =
        analyze_truss_with_options(&model.inner, geometry.map(|value| &value.inner), &options)
            .map_err(truss_error)?;
    result_to_python(py, result)
}

/// Register the truss model, the preparation, the analysis, and `TrussDesignRejected`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTrussModel>()?;
    module.add_class::<PyTrussGeometry>()?;
    module.add(
        "TrussDesignRejected",
        module.py().get_type::<TrussDesignRejected>(),
    )?;
    module.add_function(wrap_pyfunction!(py_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(py_analyze, module)?)?;
    Ok(())
}
