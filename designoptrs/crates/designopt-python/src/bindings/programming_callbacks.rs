//! Bind coefficient recovery from callbacks and the callback linear and quadratic programs.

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

/// The grouped outputs of one callback batch, with optional text metadata.
///
/// Each output group is a finite matrix with one row per submitted design. A group of zero width
/// stands for an absent response family. The recovery checks the row counts, the stable widths, and
/// the finite values at every callback. The metadata does not affect the mathematics.
///
/// Parameters:
/// - `values` (list of 2D arrays of float): the output groups.
/// - `metadata` (dict of str to str or None): application text for the batch.
#[pyclass(name = "FunctionEvaluation", frozen, module = "designoptrs")]
pub(super) struct PyFunctionEvaluation {
    pub(super) inner: FunctionEvaluation,
}

#[pymethods]
impl PyFunctionEvaluation {
    /// Copy the output groups and the optional metadata.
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
    /// Return an evaluation with one output group and no metadata.
    #[staticmethod]
    fn single(values: RealArray2) -> Self {
        Self {
            inner: FunctionEvaluation::single(values.0),
        }
    }
    /// The output groups, as new arrays.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        arrays_to_python(py, &self.inner.values)
    }
    /// The application metadata, as a new dictionary.
    #[getter]
    fn metadata(&self) -> BTreeMap<String, String> {
        self.inner.metadata.clone()
    }
}

/// Affine response coefficients: `output = linear @ x + constant`, one row per output column.
///
/// Parameters:
/// - `linear` (2D array of float): finite, shape `(output_count, variable_count)`.
/// - `constant` (1D array of float): finite, one per output column.
#[pyclass(name = "AffineCoefficients", frozen, module = "designoptrs")]
struct PyAffineCoefficients {
    inner: AffineCoefficients,
}

#[pymethods]
impl PyAffineCoefficients {
    /// Copy the coefficients and check their dimensions.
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
    /// The coefficients, as a new array of shape `(output_count, variable_count)`.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// The constants, as a new array with one value per output column.
    #[getter]
    fn constant<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.constant.to_owned().into_pyarray(py)
    }
    /// Return the model outputs of finite design rows, one output row per design.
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

/// Quadratic response coefficients: `output = x @ Q @ x + linear @ x + constant` per output column.
///
/// The quadratic term has no factor 1/2.
///
/// Parameters:
/// - `quadratic` (3D array of float): finite, shape `(output_count, variable_count,
///   variable_count)`.
/// - `linear`, `constant`: as for `AffineCoefficients`.
#[pyclass(name = "QuadraticCoefficients", frozen, module = "designoptrs")]
struct PyQuadraticCoefficients {
    inner: QuadraticCoefficients,
}

#[pymethods]
impl PyQuadraticCoefficients {
    /// Copy the coefficients and check their dimensions.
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
    /// The quadratic coefficients, as a new array of shape `(output_count, variable_count,
    /// variable_count)`.
    #[getter]
    fn quadratic<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.inner.quadratic.to_owned().into_pyarray(py)
    }
    /// The linear coefficients, as a new array with one row per output column.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// The constants, as a new array with one value per output column.
    #[getter]
    fn constant<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.constant.to_owned().into_pyarray(py)
    }
    /// Return the model outputs of finite design rows, one output row per design.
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

/// Copy grouped matrices into a new Python list.
fn arrays_to_python<'py>(py: Python<'py>, arrays: &[Array2<f64>]) -> PyResult<Bound<'py, PyList>> {
    let values = PyList::empty(py);
    for array in arrays {
        values.append(array.to_owned().into_pyarray(py))?;
    }
    Ok(values)
}

/// Read the probe `bounds` mapping `{lower, upper}`; infinite endpoints are allowed outward.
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

/// Read the probe options of the coefficient functions; `extract_affine_coefficients` documents the
/// keys.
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
                // Cap on the callback rows of one recovery, checked before the first probe; None is
                // no cap.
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

/// Read the `options` mapping of the callback programs; validation stays on by default.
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

/// Call a grouped-output callback with copied design rows and keep its first Python exception.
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

/// Copy the actual row and batch counts, whether or not the records are retained.
fn counts_to_python<'py>(
    py: Python<'py>,
    counts: &CoefficientEvaluationCounts,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("rows", counts.rows)?;
    item.set_item("batches", counts.batches)?;
    Ok(item)
}

/// Copy the optional probe rows, grouped values, and per-call metadata.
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

/// Copy the probe geometry, the actual work, and the optional evaluated rows.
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

/// Copy a sampled validation; agreement on samples is not a polynomial identity.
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

/// Copy the objective and constraint validations as separate callback routes.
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

/// Copy a recovered program and its route-specific records.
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

/// Copy a callback program result; after a failed validation, `solver_result` stays None.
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

/// Recover affine models from a callback by probing designs in batches.
///
/// The recovery solves for the coefficients from the probe responses. A fixed coordinate cannot be
/// identified and gets zero coefficients. A callback that is not affine gives an interpolant; check
/// it on independent samples with `validate_affine_coefficients`.
///
/// Parameters:
/// - `function` (callable or None): takes a copied 2D array of designs and returns a
///   `FunctionEvaluation`. None gives a model of zero width.
/// - `dimension` (int): the positive variable count.
/// - `options` (dict or None): the fields of the native `CoefficientProbeOptions`
///   (designopt-point), which documents their meanings and defaults: `bounds` (`{"lower": ...,
///   "upper": ...}`), `center`, `scale` (half-steps), `batch_size` (positive), `retain_probes`, and
///   `max_evaluations` (a cap on the callback rows, checked before the first probe; None sets no
///   cap).
///
/// Returns: `{"models": [AffineCoefficients, ...], "evidence": ...}`, one model per output group,
/// and the recovery record.
///
/// Raises:
/// - `ValueError`: invalid input or an unknown option key.
///
/// The first exception of `function` is raised unchanged.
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

/// Validate affine models against independent callback samples.
///
/// Agreement on the samples does not prove that the callback is affine elsewhere.
///
/// Parameters:
/// - `function` (callable): as for `extract_affine_coefficients`.
/// - `models` (list of `AffineCoefficients`): one model per output group.
/// - `options` (dict or None): the probe options of `extract_affine_coefficients`.
/// - `tolerance` (float): finite, at least 0. Default 1e-8.
///
/// Returns: a dictionary with `passed`, `tolerance`, the normalized errors `maximum_level_error`
/// and `maximum_variation_error`, the actual `counts`, the optional `evaluation` record (the
/// observations) and `predictions`, `message`, and `elapsed_seconds`.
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

/// Recover quadratic models from a callback by probing designs in batches.
///
/// Parameters, results, and limits are as for `extract_affine_coefficients`, with
/// `QuadraticCoefficients` models.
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

/// Validate quadratic models against independent callback samples.
///
/// Parameters and results are as for `validate_affine_coefficients`, with `QuadraticCoefficients`
/// models.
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

/// Recover a `LinearProgram` from objective and constraint callbacks inside bounds.
///
/// The probes stay inside the bounds. A failed validation gives `passed=False`; agreement on
/// samples is not a proof.
///
/// Parameters:
/// - `objective` (callable): takes a copied 2D array of designs and returns a `FunctionEvaluation`
///   with one group of one column.
/// - `lower`, `upper` (1D arrays of float): ordered bounds; infinities are allowed outward.
/// - `constraints` (callable or None): returns a `FunctionEvaluation` with two groups: inequality
///   residuals (`<= 0`) and equality residuals (`= 0`). A group can have zero width.
/// - `options` (dict or None): `probes` (the probe options of `extract_affine_coefficients`),
///   `validate_model` (bool), and `validation_tolerance` (float). The native
///   `CallbackProgramOptions` (designopt-point) documents the defaults.
///
/// Returns: a dictionary with the recovered program, the route-specific recovery and validation
/// records, and the elapsed time.
///
/// The first exception of a callback is raised unchanged.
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

/// Recover, optionally validate, and solve a callback linear program.
///
/// The certificates concern the recovered model. They do not prove that the callbacks are affine.
///
/// Parameters:
/// - `objective`, `lower`, `upper`, `constraints`, `options`: as for `recover_linear_program`.
/// - `initial_point` (1D array of float): finite, one value per variable, inside the bounds. It is
///   checked but not used as a simplex start.
/// - `solver_options` (dict or None): the options of `solve_linear_program`.
///
/// Returns: a dictionary with the recovery records, the optional `solver_result` (None after a
/// failed validation), and the total time.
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

/// Recover a `QuadraticProgram` from objective and constraint callbacks inside bounds.
///
/// Parameters and results are as for `recover_linear_program`, with a quadratic objective.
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

/// Recover, optionally validate, and solve a callback quadratic program.
///
/// The certificates concern the recovered model. They do not prove that the callbacks are
/// quadratic.
///
/// Parameters:
/// - `objective`, `lower`, `upper`, `constraints`, `options`: as for `recover_quadratic_program`.
/// - `initial_point` (1D array of float): finite, one value per variable, inside the bounds.
/// - `solver_options` (dict or None): the options of `solve_quadratic_program`.
///
/// Returns: as for `solve_linear_program_callbacks`.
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

/// Register the coefficient models, the coefficient functions, and the callback programs.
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
