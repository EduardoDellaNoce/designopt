//! Bind projected limited-memory BFGS (L-BFGS) and the Python objective and constraint adapters.

use super::constrained::PyConstraintResiduals;
use super::{RealArray1, callback_failure, native_error};
use designopt_point::{
    Gradient, LimitedMemoryBfgsIteration, LimitedMemoryBfgsOptions, LineSearchResult, Objective,
    ObjectiveGradient, OptimizationResult, limited_memory_bfgs,
};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Read the `options` mapping of `limited_memory_bfgs` over `options`; omitted keys keep their
/// values.
pub(super) fn options_from_python(
    dictionary: Option<&Bound<'_, PyDict>>,
    mut options: LimitedMemoryBfgsOptions,
) -> PyResult<LimitedMemoryBfgsOptions> {
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "memory_size" => options.memory_size = super::scalars::checked_extract(&value)?,
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "gradient_tolerance" => {
                    options.gradient_tolerance = super::scalars::checked_extract(&value)?
                }
                "gradient_step" => {
                    options.gradient_step =
                        super::optimization_utilities::coordinate_control(&value, "gradient_step")?
                }
                "typical_x" => {
                    options.typical_x =
                        super::optimization_utilities::coordinate_control(&value, "typical_x")?
                }
                "curvature_tolerance" => {
                    options.curvature_tolerance = super::scalars::checked_extract(&value)?
                }
                "gradient_relative_points" => {
                    options.gradient_relative_points =
                        super::optimization_utilities::relative_points(&value)?
                }
                "use_relative_step_size" => {
                    options.use_relative_step_size = super::scalars::checked_extract(&value)?
                }
                "evaluation_batch_size" => {
                    options.evaluation_batch_size = super::scalars::checked_extract(&value)?
                }
                "retain_derivative_records" => {
                    options.retain_derivative_records = super::scalars::checked_extract(&value)?
                }
                "sufficient_decrease_fraction" => {
                    options.sufficient_decrease_fraction = super::scalars::checked_extract(&value)?
                }
                "step_contraction_factor" => {
                    options.step_contraction_factor = super::scalars::checked_extract(&value)?
                }
                "max_line_search_iterations" => {
                    options.max_line_search_iterations = super::scalars::checked_extract(&value)?
                }
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "history_stride" => {
                    options.history_stride = super::scalars::checked_extract(&value)?
                }
                "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown point option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Return a new dictionary with the default options of `limited_memory_bfgs`.
///
/// The keys are the fields of the native `LimitedMemoryBfgsOptions` (designopt-point), which
/// documents their meanings: `memory_size`, `max_iterations`, `max_evaluations`,
/// `gradient_tolerance`, `gradient_step`, `typical_x`, `curvature_tolerance`,
/// `gradient_relative_points`, `use_relative_step_size`, `evaluation_batch_size`,
/// `retain_derivative_records`, `sufficient_decrease_fraction`, `step_contraction_factor`,
/// `max_line_search_iterations`, `retain_history`, `history_stride`, and `history_limit`.
#[pyfunction]
fn limited_memory_bfgs_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let options = LimitedMemoryBfgsOptions::default();
    let dictionary = PyDict::new(py);
    dictionary.set_item("memory_size", options.memory_size)?;
    dictionary.set_item("max_iterations", options.max_iterations)?;
    dictionary.set_item("max_evaluations", options.max_evaluations)?;
    dictionary.set_item("gradient_tolerance", options.gradient_tolerance)?;
    dictionary.set_item(
        "gradient_step",
        super::optimization_utilities::control_to_python(py, &options.gradient_step)?,
    )?;
    dictionary.set_item(
        "typical_x",
        super::optimization_utilities::control_to_python(py, &options.typical_x)?,
    )?;
    dictionary.set_item("curvature_tolerance", options.curvature_tolerance)?;
    dictionary.set_item(
        "gradient_relative_points",
        options
            .gradient_relative_points
            .as_ref()
            .map(|points| points.to_owned().into_pyarray(py)),
    )?;
    dictionary.set_item("use_relative_step_size", options.use_relative_step_size)?;
    dictionary.set_item("evaluation_batch_size", options.evaluation_batch_size)?;
    dictionary.set_item(
        "retain_derivative_records",
        options.retain_derivative_records,
    )?;
    dictionary.set_item(
        "sufficient_decrease_fraction",
        options.sufficient_decrease_fraction,
    )?;
    dictionary.set_item("step_contraction_factor", options.step_contraction_factor)?;
    dictionary.set_item(
        "max_line_search_iterations",
        options.max_line_search_iterations,
    )?;
    dictionary.set_item("retain_history", options.retain_history)?;
    dictionary.set_item("history_stride", options.history_stride)?;
    dictionary.set_item("history_limit", options.history_limit)?;
    Ok(dictionary)
}

/// Copy evaluated line-search trials and their acceptance record into a dictionary.
fn line_search_to_python<'py>(
    py: Python<'py>,
    search: &LineSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("step_size", search.step_size)?;
    dictionary.set_item("converged", search.converged)?;
    dictionary.set_item("n_trials", search.n_trials)?;
    let iterations = PyList::empty(py);
    for trial in &search.iterations {
        let item = PyDict::new(py);
        item.set_item("iteration", trial.iteration)?;
        item.set_item("phase", trial.phase.as_str())?;
        item.set_item("step_size", trial.step_size)?;
        item.set_item("point", trial.point.to_owned().into_pyarray(py))?;
        item.set_item("objective_value", trial.objective_value)?;
        item.set_item("working_interval", trial.working_interval)?;
        iterations.append(item)?;
    }
    dictionary.set_item("iterations", iterations)?;
    Ok(dictionary)
}

/// Copy an attempted BFGS step, with the optional stationarity and restart records.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &LimitedMemoryBfgsIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("iteration", record.iteration)?;
    dictionary.set_item(
        "starting_point",
        record.starting_point.to_owned().into_pyarray(py),
    )?;
    dictionary.set_item("point", record.point.to_owned().into_pyarray(py))?;
    dictionary.set_item("objective_value", record.objective_value)?;
    dictionary.set_item("gradient", record.gradient.to_owned().into_pyarray(py))?;
    dictionary.set_item(
        "search_direction",
        record.search_direction.to_owned().into_pyarray(py),
    )?;
    dictionary.set_item("step_size", record.step_size)?;
    dictionary.set_item(
        "line_search",
        line_search_to_python(py, &record.line_search)?,
    )?;
    let memory = PyList::empty(py);
    for pair in &record.memory {
        let item = PyDict::new(py);
        item.set_item("step", pair.step.to_owned().into_pyarray(py))?;
        item.set_item(
            "gradient_change",
            pair.gradient_change.to_owned().into_pyarray(py),
        )?;
        memory.append(item)?;
    }
    dictionary.set_item("memory", memory)?;
    dictionary.set_item("initial_inverse_scale", record.initial_inverse_scale)?;
    dictionary.set_item("memory_reset", record.memory_reset)?;
    dictionary.set_item("descent_fallback", record.descent_fallback)?;
    dictionary.set_item(
        "discarded_search_direction",
        record
            .discarded_search_direction
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    dictionary.set_item(
        "discarded_line_search",
        record
            .discarded_line_search
            .as_ref()
            .map(|search| line_search_to_python(py, search))
            .transpose()?,
    )?;
    dictionary.set_item("curvature", record.curvature)?;
    dictionary.set_item("update_applied", record.update_applied)?;
    dictionary.set_item("next_memory_size", record.next_memory_size)?;
    dictionary.set_item("projected_gradient_norm", record.projected_gradient_norm)?;
    dictionary.set_item(
        "gradient_record",
        super::point_records::derivative_record(py, record.gradient_record.as_ref())?,
    )?;
    let counts = super::counts_to_python(py, &record.counts)?;
    dictionary.set_item("counts", counts)?;
    dictionary.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(dictionary)
}

/// Copy a point result; unavailable scalars stay None and never become zero.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &OptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("point", result.point.to_owned().into_pyarray(py))?;
    dictionary.set_item("objective_value", result.objective_value)?;
    dictionary.set_item(
        "initial_point",
        result.initial_point.to_owned().into_pyarray(py),
    )?;
    dictionary.set_item("initial_objective_value", result.initial_objective_value)?;
    dictionary.set_item("status", result.status.as_str())?;
    dictionary.set_item("solver_status", result.solver_status.as_str())?;
    dictionary.set_item("success", result.success)?;
    dictionary.set_item("feasible", result.feasible)?;
    dictionary.set_item("constraint_violation", result.constraint_violation)?;
    dictionary.set_item("message", &result.message)?;
    dictionary.set_item("n_iterations", result.n_iterations)?;
    let counts = super::counts_to_python(py, &result.counts)?;
    dictionary.set_item("counts", counts)?;
    dictionary.set_item("projected_gradient_norm", result.projected_gradient_norm)?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    dictionary.set_item("history", history)?;
    Ok(dictionary)
}

/// Minimize a finite scalar objective inside bounds with projected limited-memory BFGS (L-BFGS).
///
/// The result is a local candidate. Only status "converged" gives local first-order stationarity on
/// the box; feasibility refers to the box bounds, and global optimality is not certified.
///
/// Parameters:
/// - `objective` (callable): takes a copied 1D float64 point and returns a finite float. With
///   `vectorized=True`, it takes a 2D array with one design per row and returns a 1D array with one
///   value per row; each complete batch of designs then forms one call.
/// - `initial_point` (array of float): the start point.
/// - `bounds` (`PointBounds` or `DesignBox`): the domain.
/// - `options` (dict or None): overrides of the defaults by name; `limited_memory_bfgs_defaults()`
///   returns the defaults and the key names. An unknown key raises `ValueError("unknown point
///   option: <name>")`. With `constraints`, the key `evaluation` selects the merit policy, as for
///   `optimize_constrained`.
/// - `gradient` (callable or None): returns one finite derivative per variable, directly or through
///   a generator. A generator yields bounded points, receives their actual objective values, and
///   returns the derivative array; each value is a counted objective evaluation. None uses bounded
///   three-point differences, which spend objective evaluations.
/// - `progress` (callable or None): receives a copied iteration dictionary; a return value of True
///   stops the run.
/// - `vectorized` (bool): see `objective`. Default False.
/// - `constraints` (callable or None): returns `ConstraintResiduals` (a sequence of them, one per
///   row, with `vectorized=True`). The method then minimizes the merit of `options["evaluation"]`,
///   which by default equals the objective. It qualifies the returned design with the residuals and
///   the optional tolerances. `objective_value` and the records report the merit, and
///   `max_evaluations` caps objective plus constraint rows.
/// - `nonfinite_policy`, `inequality_tolerances`, `equality_tolerances`: as for
///   `optimize_constrained`. They need `constraints`.
///
/// Returns: a dictionary with the fields of the native `OptimizationResult`: `point`,
/// `objective_value`, `initial_point`, `initial_objective_value`, `status`, `solver_status`,
/// `success`, `feasible`, `constraint_violation`, `message`, `n_iterations`, `counts`,
/// `projected_gradient_norm` (None when no gradient was calculated at the point),
/// `elapsed_seconds`, and `history`. The native type documents the status meanings.
///
/// Raises:
/// - `ValueError`: invalid inputs or options, or tolerances or `evaluation` without `constraints`.
///
/// The first exception of a Python callable is raised unchanged.
#[pyfunction(name = "limited_memory_bfgs", signature = (objective, initial_point, bounds, *, options=None, gradient=None, progress=None, vectorized=false, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the objective, its row form, controls, and observation separately."
)]
fn py_limited_memory_bfgs<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let (options, evaluation) = super::constrained::split_evaluation(options)?;
    let options = options_from_python(options.as_ref(), LimitedMemoryBfgsOptions::default())?;
    let copied_initial_point = initial_point.as_array().to_owned();
    drop(initial_point);
    let errors = std::rc::Rc::new(RefCell::new(None));
    let mut objective_callback = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints.as_ref().map(|callable| PythonConstraints {
        py,
        callable,
        errors: &errors,
        vectorized,
    });
    let (mut native_constraints, evaluation) = super::constrained::gradient_constraints(
        residuals.as_mut().map(|residuals| {
            residuals as &mut dyn designopt_point::constrained::ConstraintCallback
        }),
        inequality_tolerances,
        equality_tolerances,
        nonfinite_policy,
        evaluation.as_ref(),
        errors.clone(),
    )?;
    let mut gradient_callback = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                gradient
                    .as_ref()
                    .expect("gradient adapter is used only when supplied"),
                objective,
                point,
                &bounds,
                &errors,
            )?;
            match value.extract::<RealArray1>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    let mut progress_callback = |record: &LimitedMemoryBfgsIteration| {
        let observed = iteration_to_python(py, record)
            .and_then(|item| {
                progress
                    .as_ref()
                    .expect("progress adapter is used only when supplied")
                    .call1((item,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match observed {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let gradient_callback = if gradient.is_some() {
        Some(&mut gradient_callback as &mut dyn Gradient)
    } else {
        None
    };
    let progress_callback = if progress.is_some() {
        Some(&mut progress_callback as &mut designopt_point::ProgressCallback<'_>)
    } else {
        None
    };
    let result = match native_constraints.as_mut() {
        Some(native_constraints) => designopt_point::limited_memory_bfgs_with_constraints(
            &mut objective_callback,
            copied_initial_point.view(),
            &bounds,
            native_constraints,
            &options,
            &evaluation,
            gradient_callback,
            progress_callback,
        ),
        None => limited_memory_bfgs(
            &mut objective_callback,
            copied_initial_point.view(),
            &bounds,
            &options,
            gradient_callback,
            progress_callback,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Return the native error of a call after an earlier Python callback failure.
fn already_failed<T>() -> designopt_core::Result<T> {
    Err(designopt_core::DesignOptError::Evaluation(
        "Python callback already failed".into(),
    ))
}

/// Adapt a Python objective to the native scalar objective, one design or one matrix per call.
///
/// With `vectorized` false, each call passes one copied 1D design and reads one real scalar. With
/// `vectorized` true, each call passes one copied 2D array with one design per row and reads a 1D
/// real array with one value per row. The native solvers then send each complete batch of
/// independent designs in one call: a population generation, a derivative stencil, or a complete
/// poll. A single design arrives as a one-row array. The first Python exception is kept in
/// `errors`; later calls do not call Python again.
pub(super) struct PythonObjective<'a, 'py> {
    pub(super) py: Python<'py>,
    pub(super) callable: &'a Bound<'py, PyAny>,
    pub(super) errors: &'a RefCell<Option<PyErr>>,
    pub(super) vectorized: bool,
}

impl Objective for PythonObjective<'_, '_> {
    /// Return the Python scalar of one design. A vectorized callable receives a one-row array.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> designopt_core::Result<f64> {
        if self.vectorized {
            let values = self.evaluate_rows(point.insert_axis(ndarray::Axis(0)))?;
            return match values.as_slice() {
                Some([value]) => Ok(*value),
                _ => Err(designopt_core::DesignOptError::Evaluation(
                    "vectorized objective must return one value per design row".into(),
                )),
            };
        }
        if self.errors.borrow().is_some() {
            return already_failed();
        }
        match self
            .callable
            .call1((point.to_owned().into_pyarray(self.py),))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }

    /// Accept complete row batches only for a vectorized callable.
    fn accepts_row_batches(&self) -> bool {
        self.vectorized
    }

    /// Pass all rows to a vectorized callable in one call, or call a scalar callable once per row.
    fn evaluate_rows(
        &mut self,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<ndarray::Array1<f64>> {
        if !self.vectorized {
            return points
                .rows()
                .into_iter()
                .map(|row| self.evaluate(row))
                .collect();
        }
        if self.errors.borrow().is_some() {
            return already_failed();
        }
        match self
            .callable
            .call1((points.to_owned().into_pyarray(self.py),))
            .and_then(|value| value.extract::<RealArray1>())
        {
            Ok(values) => Ok(values.0),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Adapt a Python vector objective to the native Pareto objective, one design or one matrix per
/// call.
///
/// With `vectorized` true, each call passes one copied 2D array with one design per row and reads a
/// 2D real array with one objective vector per row. A single design arrives as a one-row array.
pub(super) struct PythonMultiObjective<'a, 'py> {
    pub(super) py: Python<'py>,
    pub(super) callable: &'a Bound<'py, PyAny>,
    pub(super) errors: &'a RefCell<Option<PyErr>>,
    pub(super) vectorized: bool,
}

impl designopt_point::population::MultiObjective for PythonMultiObjective<'_, '_> {
    /// Return the Python objective vector of one design. A vectorized callable receives a one-row
    /// array.
    fn evaluate(
        &mut self,
        point: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<ndarray::Array1<f64>> {
        if self.vectorized {
            let values = self.evaluate_rows(point.insert_axis(ndarray::Axis(0)))?;
            if values.nrows() != 1 {
                return Err(designopt_core::DesignOptError::Evaluation(
                    "vectorized Pareto objective must return one row per design row".into(),
                ));
            }
            return Ok(values.row(0).to_owned());
        }
        if self.errors.borrow().is_some() {
            return already_failed();
        }
        match self
            .callable
            .call1((point.to_owned().into_pyarray(self.py),))
            .and_then(|value| value.extract::<RealArray1>())
        {
            Ok(values) => Ok(values.0),
            Err(error) => callback_failure(self.errors, error),
        }
    }

    /// Accept complete row batches only for a vectorized callable.
    fn accepts_row_batches(&self) -> bool {
        self.vectorized
    }

    /// Pass all rows to a vectorized callable in one call. A row-by-row callable is never batched.
    fn evaluate_rows(
        &mut self,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<ndarray::Array2<f64>> {
        if !self.vectorized {
            return Err(designopt_core::DesignOptError::InvalidInput(
                "row batches require a vectorized Pareto objective".into(),
            ));
        }
        if self.errors.borrow().is_some() {
            return already_failed();
        }
        match self
            .callable
            .call1((points.to_owned().into_pyarray(self.py),))
            .and_then(|value| value.extract::<super::RealArray2>())
        {
            Ok(values) => Ok(values.0),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Adapt a Python residual callable to the native constraint callback, one design or one matrix per
/// call.
///
/// Each call returns `ConstraintResiduals`. With `vectorized` true, each call passes one copied 2D
/// array with one design per row and reads a sequence with one `ConstraintResiduals` per row.
pub(super) struct PythonConstraints<'a, 'py> {
    pub(super) py: Python<'py>,
    pub(super) callable: &'a Bound<'py, PyAny>,
    pub(super) errors: &'a RefCell<Option<PyErr>>,
    pub(super) vectorized: bool,
}

impl designopt_point::constrained::ConstraintCallback for PythonConstraints<'_, '_> {
    /// Return the Python residuals of one design. A vectorized callable receives a one-row array.
    fn evaluate(
        &mut self,
        point: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<designopt_point::constrained::ConstraintResiduals> {
        if self.vectorized {
            let mut records = self.evaluate_rows(point.insert_axis(ndarray::Axis(0)))?;
            if records.len() != 1 {
                return Err(designopt_core::DesignOptError::Evaluation(
                    "vectorized constraints must return one residual record per design row".into(),
                ));
            }
            return Ok(records.remove(0));
        }
        if self.errors.borrow().is_some() {
            return already_failed();
        }
        let result = self
            .callable
            .call1((point.to_owned().into_pyarray(self.py),))
            .and_then(|value| {
                let result = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                Ok(result.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }

    /// Accept complete row batches only for a vectorized callable.
    fn accepts_row_batches(&self) -> bool {
        self.vectorized
    }

    /// Pass all rows to a vectorized callable in one call, or call a scalar callable once per row.
    fn evaluate_rows(
        &mut self,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Vec<designopt_point::constrained::ConstraintResiduals>> {
        if !self.vectorized {
            return points
                .rows()
                .into_iter()
                .map(|row| self.evaluate(row))
                .collect();
        }
        if self.errors.borrow().is_some() {
            return already_failed();
        }
        let result = self
            .callable
            .call1((points.to_owned().into_pyarray(self.py),))
            .and_then(|value| {
                value
                    .try_iter()?
                    .map(|item| {
                        let item = item?;
                        let record = item.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                        Ok(record.inner.clone())
                    })
                    .collect::<PyResult<Vec<_>>>()
            });
        match result {
            Ok(records) => Ok(records),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Register `limited_memory_bfgs` and its default options.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_limited_memory_bfgs, module)?)?;
    module.add_function(wrap_pyfunction!(limited_memory_bfgs_defaults, module)?)?;
    Ok(())
}
