//! Bind native acquisition scores and bounded coordinate searches with copied callback arrays.

use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_surrogate::{
    AcquisitionOptimizationResult, AcquisitionOptimizerOptions, AcquisitionTermination,
    CandidateSelection, OptimizationDirection, ResponseLimits,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Inclusive per-output response intervals. NaN endpoints disable the corresponding bound.
#[pyclass(name = "ResponseLimits", frozen, module = "designoptrs")]
pub(super) struct PyResponseLimits {
    pub(super) inner: ResponseLimits,
}

#[pymethods]
impl PyResponseLimits {
    /// Copy equally sized real endpoint vectors; reject empty, reversed, or invalid infinite endpoints.
    #[new]
    fn new(lower: RealArray1, upper: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: ResponseLimits::new(lower.0, upper.0).map_err(native_error)?,
        })
    }

    /// Return copied lower endpoints after disabled-bound normalization.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lower.to_owned().into_pyarray(py)
    }

    /// Return copied upper endpoints after disabled-bound normalization.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.upper.to_owned().into_pyarray(py)
    }
}

/// Convert a named scalar optimization direction without guessing its sign convention.
fn direction(value: &str) -> PyResult<OptimizationDirection> {
    match designopt_core::choice!(value, ["minimize", "maximize"]) {
        Some("minimize") => Ok(OptimizationDirection::Minimize),
        Some("maximize") => Ok(OptimizationDirection::Maximize),
        _ => Err(PyValueError::new_err(
            "direction must be minimize or maximize",
        )),
    }
}

/// Parse native coordinate-search controls and reject every unknown key.
pub(super) fn optimizer_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<AcquisitionOptimizerOptions> {
    let mut options = AcquisitionOptimizerOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "maximum_iterations" => options.maximum_iterations = checked_extract(&value)?,
                "initial_step" => options.initial_step = checked_extract(&value)?,
                "step_tolerance" => options.step_tolerance = checked_extract(&value)?,
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "refined_starts" => options.refined_starts = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown acquisition optimizer option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Classify non-NaN response rows against inclusive limits; positive infinity always rejects its row.
#[pyfunction]
fn classify_designs<'py>(
    py: Python<'py>,
    measures: RealArray2,
    limits: &PyResponseLimits,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    Ok(
        designopt_surrogate::classify_designs(measures.as_array(), &limits.inner)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Score Gaussian boundary proximity from finite means and available nonnegative deviations.
#[pyfunction]
#[pyo3(signature=(prediction, limits, exploration_factor=0.0))]
fn gaussian_straddle_acquisition<'py>(
    py: Python<'py>,
    prediction: &PyPrediction,
    limits: &PyResponseLimits,
    #[pyo3(from_py_with=checked_extract)] exploration_factor: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_surrogate::gaussian_straddle_acquisition(
        &prediction.inner,
        &limits.inner,
        exploration_factor,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Return expected positive improvement for a finite best response and nonnegative exploration margin.
#[pyfunction]
#[pyo3(signature=(prediction, output, best, *, exploration=0.0, direction="minimize"))]
fn expected_improvement<'py>(
    py: Python<'py>,
    prediction: &PyPrediction,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] best: f64,
    #[pyo3(from_py_with=checked_extract)] exploration: f64,
    direction: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_surrogate::expected_improvement(
        &prediction.inner,
        output,
        best,
        exploration,
        self::direction(direction)?,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Return the probability of strict improvement; zero deviation gives a deterministic zero or one.
#[pyfunction]
#[pyo3(signature=(prediction, output, best, *, exploration=0.0, direction="minimize"))]
fn probability_of_improvement<'py>(
    py: Python<'py>,
    prediction: &PyPrediction,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] best: f64,
    #[pyo3(from_py_with=checked_extract)] exploration: f64,
    direction: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_surrogate::probability_of_improvement(
        &prediction.inner,
        output,
        best,
        exploration,
        self::direction(direction)?,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Return signed mean plus factor times deviation, with a maximized score for either response direction.
#[pyfunction]
#[pyo3(signature=(prediction, output, *, factor=1.0, direction="minimize"))]
fn confidence_bound<'py>(
    py: Python<'py>,
    prediction: &PyPrediction,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] factor: f64,
    direction: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_surrogate::confidence_bound(
        &prediction.inner,
        output,
        factor,
        self::direction(direction)?,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Return the largest available marginal deviation in each finite prediction row.
#[pyfunction]
fn maximum_uncertainty<'py>(
    py: Python<'py>,
    prediction: &PyPrediction,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_surrogate::maximum_uncertainty(&prediction.inner)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Copy native coordinate-search results without inferring counts or global optimality.
///
/// Output keys: `designs`, `acquisition`, `converged`, `terminations` (kebab-case names), `predictor_rows`,
/// `optimizer_iterations`, `objective_history` (None when not retained), and `trials`: one `SamplingOptimizationTrial`
/// record per start (design row), in start order, with the native snake-case termination token
/// (`"step_tolerance"`, `"iteration_limit"`, `"fixed_domain"`, `"not_refined"`). The trial rows sum to
/// `predictor_rows` and the trial iterations sum to `optimizer_iterations`.
pub(super) fn optimization_result<'py>(
    py: Python<'py>,
    record: &AcquisitionOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
    result.set_item(
        "acquisition",
        record.acquisition.to_owned().into_pyarray(py),
    )?;
    result.set_item("converged", record.converged)?;
    result.set_item(
        "terminations",
        record
            .terminations
            .iter()
            .map(|value| match value {
                AcquisitionTermination::StepTolerance => "step-tolerance",
                AcquisitionTermination::IterationLimit => "iteration-limit",
                AcquisitionTermination::FixedDomain => "fixed-domain",
                AcquisitionTermination::NotRefined => "not-refined",
            })
            .collect::<Vec<_>>(),
    )?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("optimizer_iterations", record.optimizer_iterations)?;
    result.set_item("objective_history", &record.objective_history)?;
    let trials = PyList::empty(py);
    for trial in &record.trials {
        trials.append(super::surrogate_optimal_sampling::trial_result(py, trial)?)?;
    }
    result.set_item("trials", trials)?;
    Ok(result)
}

/// Copy selected designs and each optional native evidence field independently.
pub(super) fn selection_result<'py>(
    py: Python<'py>,
    record: &CandidateSelection,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
    result.set_item(
        "acquisition",
        record
            .acquisition
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_acquisition",
        record
            .candidate_acquisition
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "optimizer_result",
        record
            .optimizer_result
            .as_ref()
            .map(|value| optimization_result(py, value))
            .transpose()?,
    )?;
    result.set_item("used_region_fallback", record.used_region_fallback)?;
    Ok(result)
}

/// Maximize a Python batch acquisition by native bounded coordinate search from finite bounded starts.
/// The callback receives an owned matrix and returns one finite real score per row. Original Python errors propagate.
#[pyfunction]
#[pyo3(signature=(acquisition, bounds, starts, *, options=None))]
fn optimize_acquisition<'py>(
    py: Python<'py>,
    acquisition: Py<PyAny>,
    bounds: &PyDesignBox,
    starts: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = optimizer_options(options)?;
    let errors = RefCell::new(None);
    let result = designopt_surrogate::optimize_acquisition(
        |samples| match acquisition
            .call1(py, (samples.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray1>(py))
        {
            Ok(value) => Ok(value.0),
            Err(error) => callback_failure(&errors, error),
        },
        &bounds.inner,
        starts.as_array(),
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    optimization_result(py, &result.map_err(native_error)?)
}

/// Register complete native response-limit and acquisition interfaces.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyResponseLimits>()?;
    module.add_function(wrap_pyfunction!(classify_designs, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_straddle_acquisition, module)?)?;
    module.add_function(wrap_pyfunction!(expected_improvement, module)?)?;
    module.add_function(wrap_pyfunction!(probability_of_improvement, module)?)?;
    module.add_function(wrap_pyfunction!(confidence_bound, module)?)?;
    module.add_function(wrap_pyfunction!(maximum_uncertainty, module)?)?;
    module.add_function(wrap_pyfunction!(optimize_acquisition, module)?)?;
    Ok(())
}
