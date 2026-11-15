//! Expose checked sparse structural analysis without conflating rejection and arithmetic failure.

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

pyo3::create_exception!(designoptrs, TrussDesignRejected, PyRuntimeError);

/// Preserve physical rejection as a separate exception from input and arithmetic failures.
pub(super) fn truss_error(error: TrussError) -> PyErr {
    match error {
        TrussError::InvalidInput(message) => PyValueError::new_err(message),
        TrussError::Numerical(message) => PyRuntimeError::new_err(message),
        TrussError::DesignRejected(message) => TrussDesignRejected::new_err(message),
    }
}

/// Own a matrix of zero-based integer node indices without truncating real values.
struct IndexArray2(Array2<usize>);

impl<'a, 'py> FromPyObject<'a, 'py> for IndexArray2 {
    type Error = PyErr;

    /// Reject noninteger connectivity before copying indices into native storage.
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

/// Preserve scalar broadcasting separately from one-value-per-element property vectors.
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

/// Finite pin-jointed small-displacement truss geometry, material, loads, and supports.
///
/// Positions, forces, and prescribed displacements have shape (nodes, dimension).
/// Connectivity has shape (elements, 2) and uses zero-based integer indices.
/// Areas and moduli are positive finite scalars or per-element vectors.
/// Finite prescribed displacements fix coordinates; NaN marks free coordinates.
/// Use consistent engineering units throughout the model.
#[pyclass(name = "TrussModel", frozen, module = "designoptrs")]
struct PyTrussModel {
    inner: TrussModel,
}

#[pymethods]
impl PyTrussModel {
    /// Copy and validate geometry, positive properties, finite loads, and numeric supports.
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

    /// Return copied Cartesian node coordinates.
    #[getter]
    fn node_positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.node_positions().to_owned().into_pyarray(py)
    }

    /// Return copied zero-based element endpoint pairs.
    #[getter]
    fn connectivity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        self.inner.connectivity().to_owned().into_pyarray(py)
    }

    /// Reuse geometry and supports with new positive properties and finite nodal forces.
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

/// Prepared immutable geometry and support-rigidity evidence for matching truss models.
///
/// Each analysis rebuilds material stiffness. Preparation does not cache its factorization.
#[pyclass(name = "TrussGeometry", frozen, module = "designoptrs")]
struct PyTrussGeometry {
    inner: TrussGeometry,
}

/// Prepare native sparse geometric and support-rigidity evidence for one checked model.
#[pyfunction(name = "prepare_truss_geometry")]
fn py_prepare(model: &PyTrussModel) -> PyResult<PyTrussGeometry> {
    Ok(PyTrussGeometry {
        inner: prepare_truss_geometry(&model.inner).map_err(truss_error)?,
    })
}

/// Copy mechanical response, conditioning interpretation, and optional equilibrium diagnostics.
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

/// Read a condition method name: exact or hager-higham-estimate. Other text raises ValueError.
pub(super) fn condition_method(name: &str) -> PyResult<ConditionMethod> {
    ConditionMethod::from_name(name).map_err(truss_error)
}

/// Solve native sparse supported linear equilibrium for a finite small-displacement truss.
///
/// Optional prepared geometry must match model positions and connectivity.
/// Return finite displacements, reactions, tensile-positive forces, strains,
/// stresses, conditioning evidence, and optional diagnostics. Geometry or
/// rigidity rejection raises TrussDesignRejected; input and arithmetic failures
/// remain distinct. The model assumes pin joints and axial linear elasticity.
/// condition_method is exact (default) or hager-higham-estimate. The estimate needs at most
/// 10 solves per condition number. It is a lower bound, so the rank rejection and the warning can
/// differ near their thresholds. The result names the method in condition_method.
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

/// Register checked sparse truss models, preparation, analysis, and rejection errors.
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
