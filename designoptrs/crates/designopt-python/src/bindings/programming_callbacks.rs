//! Bind bounded native coefficient recovery and callback linear/quadratic programming evidence.

use super::programming::{PyLinearProgram, PyQuadraticProgram};
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_point::coefficients::*;
use designopt_point::programming::{
    self, CallbackProgramOptions, CallbackProgramResult, ProgramBounds, ProgramRecovery,
    ProgramValidationEvidence,
};
use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::{PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, collections::BTreeMap};

/// Own stable finite output groups and textual application metadata for one callback batch.
///
/// Each matrix has one row per submitted design. Empty-width groups represent
/// absent response families. Native recovery checks row counts, stable widths,
/// and finite values at every callback boundary. Metadata does not affect math.
#[pyclass(name = "FunctionEvaluation", frozen, module = "designoptrs")]
pub(super) struct PyFunctionEvaluation {
    pub(super) inner: FunctionEvaluation,
}

#[pymethods]
impl PyFunctionEvaluation {
    /// Copy output-group matrices and optional string-to-string batch metadata.
    #[new]
    #[pyo3(signature = (values, *, metadata=None))]
    fn new(values: Vec<RealArray2>, metadata: Option<BTreeMap<String, String>>) -> Self {
        Self {
            inner: FunctionEvaluation {
                values: values.into_iter().map(|array| array.0).collect(),
                metadata: metadata.unwrap_or_default(),
            },
        }
    }
    /// Copy a single output matrix into one group with no application metadata.
    #[staticmethod]
    fn single(values: RealArray2) -> Self {
        Self {
            inner: FunctionEvaluation::single(values.0),
        }
    }
    /// Return independent copies of all grouped output matrices.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        arrays_to_python(py, &self.inner.values)
    }
    /// Return copied textual application metadata without numerical interpretation.
    #[getter]
    fn metadata(&self) -> BTreeMap<String, String> {
        self.inner.metadata.clone()
    }
}

/// Store finite affine response coefficients, with one row per output column.
#[pyclass(name = "AffineCoefficients", frozen, module = "designoptrs")]
struct PyAffineCoefficients {
    inner: AffineCoefficients,
}

#[pymethods]
impl PyAffineCoefficients {
    /// Copy finite linear coefficients and constants, then validate their output dimensions natively.
    #[new]
    fn new(linear: RealArray2, constant: RealArray1) -> PyResult<Self> {
        let inner = AffineCoefficients {
            linear: linear.0,
            constant: constant.0,
        };
        inner
            .evaluate(Array2::zeros((0, inner.linear.ncols())).view())
            .map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Return copied finite coefficients shaped (output_count, variable_count).
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// Return copied finite constants, one per output column.
    #[getter]
    fn constant<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.constant.to_owned().into_pyarray(py)
    }
    /// Evaluate finite sample rows with the native affine model and return finite output rows.
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        points: RealArray2,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .evaluate(points.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }
}

/// Store finite quadratic response coefficients in x.T*Q*x + linear*x + constant convention.
#[pyclass(name = "QuadraticCoefficients", frozen, module = "designoptrs")]
struct PyQuadraticCoefficients {
    inner: QuadraticCoefficients,
}

#[pymethods]
impl PyQuadraticCoefficients {
    /// Copy quadratic tensors, linear matrices, and constants; validate matching dimensions natively.
    #[new]
    fn new(
        quadratic: super::RealArray<ndarray::Ix3>,
        linear: RealArray2,
        constant: RealArray1,
    ) -> PyResult<Self> {
        let inner = QuadraticCoefficients {
            quadratic: quadratic.0,
            linear: linear.0,
            constant: constant.0,
        };
        inner
            .evaluate(Array2::zeros((0, inner.linear.ncols())).view())
            .map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Return copied quadratic coefficients shaped (output_count, variable_count, variable_count).
    #[getter]
    fn quadratic<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.inner.quadratic.to_owned().into_pyarray(py)
    }
    /// Return copied finite linear coefficients with one row per output column.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// Return copied finite constant coefficients, one per output column.
    #[getter]
    fn constant<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.constant.to_owned().into_pyarray(py)
    }
    /// Evaluate finite sample rows natively, without a one-half factor on quadratic terms.
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        points: RealArray2,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .evaluate(points.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }
}

/// Copy grouped matrices into a new Python list, without retaining native array borrows.
fn arrays_to_python<'py>(py: Python<'py>, arrays: &[Array2<f64>]) -> PyResult<Bound<'py, PyList>> {
    let values = PyList::empty(py);
    for array in arrays {
        values.append(array.to_owned().into_pyarray(py))?;
    }
    Ok(values)
}

/// Read explicit ordered lower/upper program endpoints, including outward infinities.
fn bounds_from_dictionary(dictionary: &Bound<'_, PyDict>) -> PyResult<ProgramBounds> {
    for (key, _) in dictionary {
        if !matches!(key.extract::<String>()?.as_str(), "lower" | "upper") {
            return Err(PyValueError::new_err(
                "probe bounds accept lower and upper only",
            ));
        }
    }
    let lower = dictionary
        .get_item("lower")?
        .ok_or_else(|| PyValueError::new_err("probe bounds require lower"))?
        .extract::<RealArray1>()?
        .0;
    let upper = dictionary
        .get_item("upper")?
        .ok_or_else(|| PyValueError::new_err("probe bounds require upper"))?
        .extract::<RealArray1>()?
        .0;
    ProgramBounds::new(lower, upper).map_err(native_error)
}

/// Read bounded native probe geometry and strict callback batch/retention controls.
fn probe_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<CoefficientProbeOptions> {
    let mut options = CoefficientProbeOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "bounds" => {
                    options.bounds = if value.is_none() {
                        None
                    } else {
                        Some(bounds_from_dictionary(value.cast::<PyDict>()?)?)
                    }
                }
                "center" => {
                    options.center = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "scale" => {
                    options.scale = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "batch_size" => options.batch_size = super::scalars::checked_extract(&value)?,
                "retain_probes" => options.retain_probes = super::scalars::checked_extract(&value)?,
                // Cap on the callback rows of one recovery, checked before the first probe; None is no cap.
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown coefficient probe option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read callback-program controls while retaining native validation-on defaults.
fn callback_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<CallbackProgramOptions> {
    let mut options = CallbackProgramOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "probes" => options.probes = probe_options(Some(value.cast::<PyDict>()?))?,
                "validate_model" => {
                    options.validate_model = super::scalars::checked_extract(&value)?
                }
                "validation_tolerance" => {
                    options.validation_tolerance = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown callback-program option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Invoke a grouped-output callback with owned design rows and retain its original Python exception.
fn evaluate_function(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    points: ArrayView2<'_, f64>,
    errors: &RefCell<Option<PyErr>>,
) -> designopt_core::Result<FunctionEvaluation> {
    if errors.borrow().is_some() {
        return Err(designopt_core::DesignOptError::Evaluation(
            "Python callback already failed".into(),
        ));
    }
    let result = callback
        .call1((points.to_owned().into_pyarray(py),))
        .and_then(|value| {
            let result = value.extract::<PyRef<'_, PyFunctionEvaluation>>()?;
            Ok(result.inner.clone())
        });
    match result {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Copy actual row/batch counts independently of diagnostic retention.
fn counts_to_python<'py>(
    py: Python<'py>,
    counts: &CoefficientEvaluationCounts,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("rows", counts.rows)?;
    item.set_item("batches", counts.batches)?;
    Ok(item)
}

/// Copy optional probe rows, grouped values, and per-call textual metadata.
fn evaluation_to_python<'py>(
    py: Python<'py>,
    evidence: &CoefficientEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("points", evidence.points.to_owned().into_pyarray(py))?;
    item.set_item("values", arrays_to_python(py, &evidence.values)?)?;
    item.set_item("batch_metadata", &evidence.batch_metadata)?;
    Ok(item)
}

/// Copy coefficient probe geometry, actual work, and optional evaluated rows.
fn recovery_evidence_to_python<'py>(
    py: Python<'py>,
    evidence: &CoefficientRecoveryEvidence,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("center", evidence.center.to_owned().into_pyarray(py))?;
    item.set_item("scale", evidence.scale.to_owned().into_pyarray(py))?;
    // The declared probe domain; absent probe bounds read as -inf and +inf in every coordinate.
    item.set_item(
        "bounds",
        super::point_records::program_bounds(py, &evidence.bounds)?,
    )?;
    item.set_item("free_coordinates", &evidence.free_coordinates)?;
    item.set_item("unresolved_outputs", &evidence.unresolved_outputs)?;
    for (group, outputs) in evidence.unresolved_outputs.iter().enumerate() {
        if !outputs.is_empty() {
            py.import("warnings")?.call_method1("warn", (
                format!("coefficient recovery is unresolved at the callback's floating-point resolution for group {group}, output(s) {outputs:?}; increase the probe scale or subtract the known offset"),
                py.get_type::<PyRuntimeWarning>(),
                2,
            ))?;
        }
    }
    item.set_item("counts", counts_to_python(py, &evidence.counts)?)?;
    item.set_item(
        "evaluation",
        evidence
            .evaluation
            .as_ref()
            .map(|value| evaluation_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("elapsed_seconds", evidence.elapsed_seconds)?;
    Ok(item)
}

/// Copy independent sampled validation without turning agreement into a polynomial identity claim.
fn validation_to_python<'py>(
    py: Python<'py>,
    evidence: &CoefficientValidationEvidence,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("passed", evidence.passed)?;
    item.set_item("tolerance", evidence.tolerance)?;
    item.set_item("maximum_level_error", evidence.maximum_level_error)?;
    item.set_item("maximum_variation_error", evidence.maximum_variation_error)?;
    item.set_item("counts", counts_to_python(py, &evidence.counts)?)?;
    item.set_item(
        "evaluation",
        evidence
            .evaluation
            .as_ref()
            .map(|value| evaluation_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "predictions",
        evidence
            .predictions
            .as_ref()
            .map(|values| arrays_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item("message", &evidence.message)?;
    item.set_item("elapsed_seconds", evidence.elapsed_seconds)?;
    Ok(item)
}

/// Copy objective and constraint validation as separate observed callback routes.
fn program_validation_to_python<'py>(
    py: Python<'py>,
    evidence: &ProgramValidationEvidence,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("passed", evidence.passed)?;
    item.set_item("objective", validation_to_python(py, &evidence.objective)?)?;
    item.set_item(
        "constraints",
        evidence
            .constraints
            .as_ref()
            .map(|value| validation_to_python(py, value))
            .transpose()?,
    )?;
    Ok(item)
}

/// Copy a typed recovered program and its route-specific native evidence.
fn program_recovery_to_python<'py, P>(
    py: Python<'py>,
    recovery: ProgramRecovery<P>,
    wrap: impl FnOnce(P) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("program", wrap(recovery.program)?)?;
    item.set_item(
        "objective_evidence",
        recovery_evidence_to_python(py, &recovery.objective_evidence)?,
    )?;
    item.set_item(
        "constraint_evidence",
        recovery
            .constraint_evidence
            .as_ref()
            .map(|value| recovery_evidence_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "validation",
        recovery
            .validation
            .as_ref()
            .map(|value| program_validation_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("elapsed_seconds", recovery.elapsed_seconds)?;
    Ok(item)
}

/// Copy optional certificate solver output; failed sampled validation keeps solver_result=None.
fn callback_result_to_python<'py, P>(
    py: Python<'py>,
    result: CallbackProgramResult<P>,
    wrap: impl FnOnce(P) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "objective_counts",
        counts_to_python(py, &result.objective_counts)?,
    )?;
    item.set_item(
        "constraint_counts",
        counts_to_python(py, &result.constraint_counts)?,
    )?;
    let qualification = result
        .final_qualification
        .map(|value| -> PyResult<_> {
            let record = PyDict::new(py);
            record.set_item("inequality", value.inequality.into_pyarray(py))?;
            record.set_item("equality", value.equality.into_pyarray(py))?;
            record.set_item("feasible", value.feasible)?;
            record.set_item("counts", counts_to_python(py, &value.counts)?)?;
            Ok(record)
        })
        .transpose()?;
    item.set_item("final_qualification", qualification)?;
    item.set_item(
        "recovery",
        program_recovery_to_python(py, result.recovery, wrap)?,
    )?;
    item.set_item(
        "solver_result",
        result
            .solver_result
            .map(|value| super::programming::result_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(item)
}

/// Recover native affine models from bounded owned-point batches and stable FunctionEvaluation groups.
///
/// Dimension is positive. Function may be None for a zero-width model. Options
/// configure physical bounds, center, half-steps, positive batch size, and probe
/// retention. Return one typed model per output group and separate recovery
/// evidence. Fixed coordinates cannot be identified and receive zero coefficients.
/// A nonpolynomial callback produces an interpolant; validate independent samples
/// separately. Original Python callback exceptions propagate unchanged.
#[pyfunction(name = "extract_affine_coefficients", signature = (function, dimension, *, options=None))]
fn py_extract_affine<'py>(
    py: Python<'py>,
    function: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] dimension: usize,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = probe_options(options)?;
    let errors = RefCell::new(None);
    let mut callback = |points: ArrayView2<'_, f64>| {
        evaluate_function(
            py,
            function.as_ref().expect("function supplied"),
            points,
            &errors,
        )
    };
    let result = extract_affine_coefficients(
        if function.is_some() {
            Some(&mut callback as &mut dyn CoefficientFunction)
        } else {
            None
        },
        dimension,
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let item = PyDict::new(py);
    let models = PyList::empty(py);
    for inner in result.models {
        models.append(PyAffineCoefficients { inner })?;
    }
    item.set_item("models", models)?;
    item.set_item(
        "evidence",
        recovery_evidence_to_python(py, &result.evidence)?,
    )?;
    Ok(item)
}

/// Validate native affine models against independent finite grouped callback samples.
///
/// Function returns FunctionEvaluation from owned design rows. Models have stable
/// matching groups. Options configure physical probe geometry, batches, and
/// retention. Tolerance is finite and nonnegative. Return passed, normalized
/// level/change errors, actual work, optional observations/predictions, and time.
/// Sampled agreement does not prove polynomial identity outside those samples.
#[pyfunction(name = "validate_affine_coefficients", signature = (function, models, *, options=None, tolerance=1e-8))]
fn py_validate_affine<'py>(
    py: Python<'py>,
    function: Bound<'py, PyAny>,
    models: Vec<PyRef<'py, PyAffineCoefficients>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] tolerance: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let options = probe_options(options)?;
    let models: Vec<AffineCoefficients> = models.iter().map(|model| model.inner.clone()).collect();
    let errors = RefCell::new(None);
    let mut callback =
        |points: ArrayView2<'_, f64>| evaluate_function(py, &function, points, &errors);
    let result = validate_affine_coefficients(&mut callback, &models, &options, tolerance);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    validation_to_python(py, &result.map_err(native_error)?)
}

/// Recover native quadratic models from bounded owned-point batches and stable FunctionEvaluation groups.
///
/// Dimension is positive. Function may be None for a zero-width model. Options
/// configure physical bounds, center, half-steps, positive batch size, and probe
/// retention. Return one typed model per output group and separate recovery
/// evidence. Fixed coordinates cannot be identified and receive zero coefficients.
/// A nonpolynomial callback produces an interpolant; validate independent samples
/// separately. Original Python callback exceptions propagate unchanged.
#[pyfunction(name = "extract_quadratic_coefficients", signature = (function, dimension, *, options=None))]
fn py_extract_quadratic<'py>(
    py: Python<'py>,
    function: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] dimension: usize,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = probe_options(options)?;
    let errors = RefCell::new(None);
    let mut callback = |points: ArrayView2<'_, f64>| {
        evaluate_function(
            py,
            function.as_ref().expect("function supplied"),
            points,
            &errors,
        )
    };
    let result = extract_quadratic_coefficients(
        if function.is_some() {
            Some(&mut callback as &mut dyn CoefficientFunction)
        } else {
            None
        },
        dimension,
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let item = PyDict::new(py);
    let models = PyList::empty(py);
    for inner in result.models {
        models.append(PyQuadraticCoefficients { inner })?;
    }
    item.set_item("models", models)?;
    item.set_item(
        "evidence",
        recovery_evidence_to_python(py, &result.evidence)?,
    )?;
    Ok(item)
}

/// Validate native quadratic models against independent finite grouped callback samples.
///
/// Function returns FunctionEvaluation from owned design rows. Models have stable
/// matching groups. Options configure physical probe geometry, batches, and
/// retention. Tolerance is finite and nonnegative. Return passed, normalized
/// level/change errors, actual work, optional observations/predictions, and time.
/// Sampled agreement does not prove polynomial identity outside those samples.
#[pyfunction(name = "validate_quadratic_coefficients", signature = (function, models, *, options=None, tolerance=1e-8))]
fn py_validate_quadratic<'py>(
    py: Python<'py>,
    function: Bound<'py, PyAny>,
    models: Vec<PyRef<'py, PyQuadraticCoefficients>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] tolerance: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let options = probe_options(options)?;
    let models: Vec<QuadraticCoefficients> =
        models.iter().map(|model| model.inner.clone()).collect();
    let errors = RefCell::new(None);
    let mut callback =
        |points: ArrayView2<'_, f64>| evaluate_function(py, &function, points, &errors);
    let result = validate_quadratic_coefficients(&mut callback, &models, &options, tolerance);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    validation_to_python(py, &result.map_err(native_error)?)
}

/// Recover a native bounded linear coefficient program and retain independent callback evidence.
///
/// Objective returns one FunctionEvaluation group with one column. Constraints
/// optionally returns two groups: inequality residuals <= 0 and equality
/// residuals = 0. Empty-width families are valid. Lower/upper endpoints are
/// ordered and allow outward infinity. Recovery probes remain inside their
/// declared physical bounds. Options configure probes and sampled validation.
/// Return the owned program, route-specific recovery/validation evidence, and
/// time. Validation failure remains passed=false; sampled agreement is not proof.
#[pyfunction(name = "recover_linear_program", signature = (objective, lower, upper, *, constraints=None, options=None))]
fn py_recover_linear<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    lower: RealArray1,
    upper: RealArray1,
    constraints: Option<Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = ProgramBounds::new(lower.0, upper.0).map_err(native_error)?;
    let options = callback_options(options)?;
    let errors = RefCell::new(None);
    let mut scalar =
        |points: ArrayView2<'_, f64>| evaluate_function(py, &objective, points, &errors);
    let mut residuals = |points: ArrayView2<'_, f64>| {
        evaluate_function(
            py,
            constraints.as_ref().expect("constraints supplied"),
            points,
            &errors,
        )
    };
    let result = programming::recover_linear_program(
        &mut scalar,
        if constraints.is_some() {
            Some(&mut residuals as &mut dyn CoefficientFunction)
        } else {
            None
        },
        &bounds,
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    program_recovery_to_python(py, result.map_err(native_error)?, |inner| {
        Ok(Py::new(py, PyLinearProgram { inner })?
            .into_bound(py)
            .into_any())
    })
}

/// Recover, optionally validate, and solve a bounded native callback linear program.
///
/// Callback groups and bounds follow recover_linear_program. Initial_point is
/// finite, dimension-matched, and within its bounds. Options configure native
/// recovery/validation; solver_options configure the existing coefficient solver.
/// Return recovery evidence, optional native solver_result, and total time.
/// Failed validation keeps solver_result=None. Certificates concern the recovered
/// coefficient model. They do not prove that arbitrary callbacks have that degree.
#[pyfunction(name = "solve_linear_program_callbacks", signature = (objective, initial_point, lower, upper, *, constraints=None, options=None, solver_options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Recovery and certificate solver controls remain separate public inputs."
)]
fn py_solve_linear<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    lower: RealArray1,
    upper: RealArray1,
    constraints: Option<Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    solver_options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = ProgramBounds::new(lower.0, upper.0).map_err(native_error)?;
    let options = callback_options(options)?;
    let solver_options = super::programming::simplex_options(
        solver_options,
        programming::SimplexOptions::default(),
    )?;
    let errors = RefCell::new(None);
    let mut scalar =
        |points: ArrayView2<'_, f64>| evaluate_function(py, &objective, points, &errors);
    let mut residuals = |points: ArrayView2<'_, f64>| {
        evaluate_function(
            py,
            constraints.as_ref().expect("constraints supplied"),
            points,
            &errors,
        )
    };
    let result = programming::solve_linear_program_callbacks(
        &mut scalar,
        if constraints.is_some() {
            Some(&mut residuals as &mut dyn CoefficientFunction)
        } else {
            None
        },
        initial_point.as_array(),
        &bounds,
        &options,
        &solver_options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    callback_result_to_python(py, result.map_err(native_error)?, |inner| {
        Ok(Py::new(py, PyLinearProgram { inner })?
            .into_bound(py)
            .into_any())
    })
}

/// Recover a native bounded quadratic coefficient program and retain independent callback evidence.
///
/// Objective returns one FunctionEvaluation group with one column. Constraints
/// optionally returns two groups: inequality residuals <= 0 and equality
/// residuals = 0. Empty-width families are valid. Lower/upper endpoints are
/// ordered and allow outward infinity. Recovery probes remain inside their
/// declared physical bounds. Options configure probes and sampled validation.
/// Return the owned program, route-specific recovery/validation evidence, and
/// time. Validation failure remains passed=false; sampled agreement is not proof.
#[pyfunction(name = "recover_quadratic_program", signature = (objective, lower, upper, *, constraints=None, options=None))]
fn py_recover_quadratic<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    lower: RealArray1,
    upper: RealArray1,
    constraints: Option<Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = ProgramBounds::new(lower.0, upper.0).map_err(native_error)?;
    let options = callback_options(options)?;
    let errors = RefCell::new(None);
    let mut scalar =
        |points: ArrayView2<'_, f64>| evaluate_function(py, &objective, points, &errors);
    let mut residuals = |points: ArrayView2<'_, f64>| {
        evaluate_function(
            py,
            constraints.as_ref().expect("constraints supplied"),
            points,
            &errors,
        )
    };
    let result = programming::recover_quadratic_program(
        &mut scalar,
        if constraints.is_some() {
            Some(&mut residuals as &mut dyn CoefficientFunction)
        } else {
            None
        },
        &bounds,
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    program_recovery_to_python(py, result.map_err(native_error)?, |inner| {
        Ok(Py::new(py, PyQuadraticProgram { inner })?
            .into_bound(py)
            .into_any())
    })
}

/// Recover, optionally validate, and solve a bounded native callback quadratic program.
///
/// Callback groups and bounds follow recover_quadratic_program. Initial_point is
/// finite, dimension-matched, and within its bounds. Options configure native
/// recovery/validation; solver_options configure the existing coefficient solver.
/// Return recovery evidence, optional native solver_result, and total time.
/// Failed validation keeps solver_result=None. Certificates concern the recovered
/// coefficient model. They do not prove that arbitrary callbacks have that degree.
#[pyfunction(name = "solve_quadratic_program_callbacks", signature = (objective, initial_point, lower, upper, *, constraints=None, options=None, solver_options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Recovery and certificate solver controls remain separate public inputs."
)]
fn py_solve_quadratic<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    lower: RealArray1,
    upper: RealArray1,
    constraints: Option<Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    solver_options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = ProgramBounds::new(lower.0, upper.0).map_err(native_error)?;
    let options = callback_options(options)?;
    let solver_options = super::programming::active_set_options(solver_options)?;
    let errors = RefCell::new(None);
    let mut scalar =
        |points: ArrayView2<'_, f64>| evaluate_function(py, &objective, points, &errors);
    let mut residuals = |points: ArrayView2<'_, f64>| {
        evaluate_function(
            py,
            constraints.as_ref().expect("constraints supplied"),
            points,
            &errors,
        )
    };
    let result = programming::solve_quadratic_program_callbacks(
        &mut scalar,
        if constraints.is_some() {
            Some(&mut residuals as &mut dyn CoefficientFunction)
        } else {
            None
        },
        initial_point.as_array(),
        &bounds,
        &options,
        &solver_options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    callback_result_to_python(py, result.map_err(native_error)?, |inner| {
        Ok(Py::new(py, PyQuadraticProgram { inner })?
            .into_bound(py)
            .into_any())
    })
}

/// Register complete owned coefficient models and native batched callback program workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFunctionEvaluation>()?;
    module.add_class::<PyAffineCoefficients>()?;
    module.add_class::<PyQuadraticCoefficients>()?;
    module.add_function(wrap_pyfunction!(py_extract_affine, module)?)?;
    module.add_function(wrap_pyfunction!(py_extract_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(py_validate_affine, module)?)?;
    module.add_function(wrap_pyfunction!(py_validate_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(py_recover_linear, module)?)?;
    module.add_function(wrap_pyfunction!(py_recover_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(py_solve_linear, module)?)?;
    module.add_function(wrap_pyfunction!(py_solve_quadratic, module)?)?;
    Ok(())
}
