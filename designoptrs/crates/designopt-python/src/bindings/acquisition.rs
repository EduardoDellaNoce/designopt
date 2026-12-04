//! Acquisition scores, response limits, and the bounded coordinate search of an acquisition.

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

/// Inclusive response intervals, one `[lower, upper]` pair per model output.
///
/// A NaN endpoint disables that bound: it is stored as negative or positive infinity.
#[pyclass(name = "ResponseLimits", frozen, module = "designoptrs")]
pub(super) struct PyResponseLimits {
    pub(super) inner: ResponseLimits,
}

#[pymethods]
impl PyResponseLimits {
    /// Copy two float vectors of equal length.
    ///
    /// Raises `ValueError` for empty vectors, unequal lengths, or `lower > upper`.
    #[new]
    fn new(lower: RealArray1, upper: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: ResponseLimits::new(lower.0, upper.0).map_err(native_error)?,
        })
    }

    /// Return a copy of the lower endpoints; a disabled bound is negative infinity.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lower.to_owned().into_pyarray(py)
    }

    /// Return a copy of the upper endpoints; a disabled bound is positive infinity.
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

/// Parse the coordinate-search options of [`optimize_acquisition`]; an unknown key raises `ValueError`.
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

/// Return one bool per row of `measures`: True when every measure lies inside its limits.
///
/// `measures` is a float array (n_rows, n_outputs). A measure of positive infinity always gives False.
/// Negative infinity satisfies an upper-only limit and violates a finite lower limit.
/// Raises `ValueError` for a NaN measure or limits whose length is neither 1 nor n_outputs.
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

/// Score each prediction row by how close it lies to a response limit (straddle acquisition).
///
/// For a finite `exploration_factor`, the score of one output is `exploration_factor * deviation - distance`,
/// where `distance` is the distance from the mean to the nearest finite limit, or zero without a finite limit.
/// `exploration_factor=inf` scores each output by its deviation alone. The row score is the largest output
/// score, in response units. A larger score marks a row near a limit or with a large deviation.
/// `exploration_factor` is in `[0, inf]`. Returns one float per row. Raises `ValueError` when the prediction has no standard deviation or the
/// limits do not match the outputs, and `RuntimeError` when a score is not finite.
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

/// Return the expected improvement of each prediction row over the best response `best` of one output.
///
/// The improvement is `I = s * (mean - best) - exploration`, with `s = -1` for "minimize" and `+1` for
/// "maximize". The score is `I * Phi(I / sd) + sd * phi(I / sd)`, clipped at zero; a zero deviation gives
/// `max(I, 0)`. `output` is a zero-based column, `best` is finite, and `exploration` is a finite nonnegative
/// margin in response units. Raises `ValueError` for invalid inputs or a prediction without deviation, and
/// `RuntimeError` when a score is not finite.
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

/// Return the probability that each prediction row improves on `best` by more than `exploration`.
///
/// The score is `Phi(I / sd)` with the improvement `I` of `expected_improvement`. A zero deviation gives 1
/// for `I > 0` and 0 otherwise. The parameters are those of `expected_improvement`. Raises `ValueError` for
/// invalid inputs or a prediction without deviation.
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

/// Return the confidence-bound score `s * mean + factor * sd` of each prediction row for one output.
///
/// `s = -1` for "minimize" and `+1` for "maximize", so a larger score is better in both directions.
/// `factor` is a finite deviation multiplier in `[0, inf)`. Raises `ValueError` for invalid inputs or a
/// prediction without deviation, and `RuntimeError` when a score is not finite.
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

/// Return the largest predicted standard deviation over the outputs of each prediction row.
///
/// Raises `ValueError` when the prediction has no standard deviation or no output.
#[pyfunction]
fn maximum_uncertainty<'py>(
    py: Python<'py>,
    prediction: &PyPrediction,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(designopt_surrogate::maximum_uncertainty(&prediction.inner)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Copy a coordinate-search result to the dictionary that [`optimize_acquisition`] describes.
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

/// Copy a candidate selection: `designs`, and the optional `acquisition`, `candidates`,
/// `candidate_acquisition`, `optimizer_result`, and `used_region_fallback` entries.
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

/// Maximize a Python batch acquisition by bounded coordinate search from each start row.
///
/// Parameters: `acquisition(samples)` receives a float array (n, dimension) and returns one finite
/// score per row. `bounds` is a `DesignBox`. `starts` is a finite (n_starts, dimension) array inside
/// `bounds`. `options` is None or a dict with the keys `maximum_iterations` (default 100),
/// `initial_step` (default 0.25, in normalized box coordinates), `step_tolerance` (default 1e-6),
/// `retain_history` (default False), and `refined_starts` (default None: refine every start; k refines
/// only the k starts with the largest start scores, which costs about k / n_starts of the predictor
/// rows but can miss the largest maximum).
///
/// Returns a dict: `designs` and `acquisition` (one row per start, in start order), `converged`,
/// `terminations` ("step-tolerance", "iteration-limit", "fixed-domain", or "not-refined" per start),
/// `predictor_rows`, `optimizer_iterations`, `objective_history` (None unless retained), and `trials`
/// (one `SamplingOptimizationTrial` per start, whose `termination` is in snake case, such as "step_tolerance").
/// The trial rows sum to `predictor_rows`, and the trial iterations sum to `optimizer_iterations`. The search
/// is local, so the result is not a certified global maximum. Raises the original exception of the callback, or
/// `ValueError` for invalid inputs or an unknown option key.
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

/// Register the response-limit and acquisition bindings.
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
