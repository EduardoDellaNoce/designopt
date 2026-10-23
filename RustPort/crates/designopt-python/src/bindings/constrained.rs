//! Keep original constrained-model evidence separate from transformed inner objectives.

use super::{PyDesignBox, RealArray1, callback_failure, counts_to_python, native_error};
use designopt_core::{DesignOptError, Result};
use designopt_point::PatternSearchOptions;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerResult, ConstrainedInnerSolver,
    ConstrainedIteration, ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals,
    ConstraintTolerances, FeasibleStartOptions, MovingAsymptotesOptions, NonlinearConstraints,
    PenaltyMode, PenaltyOptions, SequentialOptions,
};
use ndarray::{Array1, ArrayView1};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Physical residual vectors: inequalities satisfy c<=tolerance, equalities satisfy abs(h)<=tolerance.
///
/// NaN is invalid. Positive infinity rejects an inequality; negative infinity
/// marks it inactive. Either equality infinity rejects the design.
#[pyclass(name = "ConstraintResiduals", frozen, module = "designopt_rust")]
pub(super) struct PyConstraintResiduals {
    pub(super) inner: ConstraintResiduals,
}

#[pymethods]
impl PyConstraintResiduals {
    /// Copy optional one-dimensional residual families; absent families are empty.
    #[new]
    #[pyo3(signature = (inequality=None, equality=None))]
    fn new(inequality: Option<RealArray1>, equality: Option<RealArray1>) -> PyResult<Self> {
        Ok(Self {
            inner: ConstraintResiduals::new(
                inequality
                    .map(|array| array.0)
                    .unwrap_or_else(|| Array1::zeros(0)),
                equality
                    .map(|array| array.0)
                    .unwrap_or_else(|| Array1::zeros(0)),
            )
            .map_err(native_error)?,
        })
    }
    /// Return copied physical inequality residuals.
    #[getter]
    fn inequality<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.inequality.to_owned().into_pyarray(py)
    }
    /// Return copied physical equality residuals.
    #[getter]
    fn equality<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.equality.to_owned().into_pyarray(py)
    }
    /// Return the maximum positive inequality or absolute equality residual before tolerances.
    #[getter]
    fn violation(&self) -> f64 {
        self.inner.violation()
    }
}

/// Read common controls while preserving the tighter native constrained inner defaults.
pub(super) fn common_options(
    dictionary: Option<&Bound<'_, PyDict>>,
    mut options: ConstrainedOptions,
) -> PyResult<ConstrainedOptions> {
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    if let Some(kind) = dictionary.get_item("inner_solver")? {
        options.inner_solver = match kind.extract::<String>()?.as_str() {
            "limited_memory_bfgs" => ConstrainedInnerSolver::default(),
            "pattern_search" => {
                ConstrainedInnerSolver::PatternSearch(PatternSearchOptions::default())
            }
            _ => {
                return Err(PyValueError::new_err(
                    "inner_solver must be limited_memory_bfgs or pattern_search",
                ));
            }
        };
    }
    if let Some(inner) = dictionary.get_item("inner_options")? {
        let inner = inner.cast::<PyDict>()?;
        options.inner_solver = match options.inner_solver {
            ConstrainedInnerSolver::LimitedMemoryBfgs(settings) => {
                ConstrainedInnerSolver::LimitedMemoryBfgs(super::point::options_from_python(
                    Some(inner),
                    settings,
                )?)
            }
            ConstrainedInnerSolver::PatternSearch(settings) => {
                ConstrainedInnerSolver::PatternSearch(super::pattern::options_from_python(
                    Some(inner),
                    settings,
                )?)
            }
        };
    }
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "inner_solver" | "inner_options" => {}
            "max_iterations" => options.max_iterations = super::scalars::checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = super::scalars::checked_extract(&value)?,
            "max_constraint_evaluations" => {
                options.max_constraint_evaluations = super::scalars::checked_extract(&value)?
            }
            "gradient_step" => options.gradient_step = super::scalars::checked_extract(&value)?,
            "stationarity_tolerance" => {
                options.stationarity_tolerance = super::scalars::checked_extract(&value)?
            }
            "complementarity_tolerance" => {
                options.complementarity_tolerance = super::scalars::checked_extract(&value)?
            }
            "retain_history" => options.retain_history = super::scalars::checked_extract(&value)?,
            "history_stride" => options.history_stride = super::scalars::checked_extract(&value)?,
            "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown constrained common option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Read one sequential-model control, preserving all omitted native defaults.
fn sequential_option(
    options: &mut SequentialOptions,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match name {
        "move_limit_fraction" => {
            options.move_limit_fraction = super::scalars::checked_extract(value)?
        }
        "minimum_move_fraction" => {
            options.minimum_move_fraction = super::scalars::checked_extract(value)?
        }
        "maximum_move_fraction" => {
            options.maximum_move_fraction = super::scalars::checked_extract(value)?
        }
        "merit_penalty" => options.merit_penalty = super::scalars::checked_extract(value)?,
        "line_search_contraction" => {
            options.line_search_contraction = super::scalars::checked_extract(value)?
        }
        "sufficient_decrease_fraction" => {
            options.sufficient_decrease_fraction = super::scalars::checked_extract(value)?
        }
        "max_line_search_iterations" => {
            options.max_line_search_iterations = super::scalars::checked_extract(value)?
        }
        "curvature_tolerance" => {
            options.curvature_tolerance = super::scalars::checked_extract(value)?
        }
        "subproblem_tolerance" => {
            options.subproblem_tolerance = super::scalars::checked_extract(value)?
        }
        "subproblem_max_iterations" => {
            options.subproblem_max_iterations = super::scalars::checked_extract(value)?
        }
        "retain_subproblem_history" => {
            options.retain_subproblem_history = super::scalars::checked_extract(value)?
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown sequential programming option: {name}"
            )));
        }
    }
    Ok(())
}

/// Read one reciprocal-model control and its native augmented-Lagrangian subproblem settings.
fn moving_option(
    options: &mut MovingAsymptotesOptions,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match name {
        "initial_asymptote_fraction" => {
            options.initial_asymptote_fraction = super::scalars::checked_extract(value)?
        }
        "asymptote_contraction" => {
            options.asymptote_contraction = super::scalars::checked_extract(value)?
        }
        "asymptote_expansion" => {
            options.asymptote_expansion = super::scalars::checked_extract(value)?
        }
        "move_limit_fraction" => {
            options.move_limit_fraction = super::scalars::checked_extract(value)?
        }
        "pole_margin_fraction" => {
            options.pole_margin_fraction = super::scalars::checked_extract(value)?
        }
        "reciprocal_regularization" => {
            options.reciprocal_regularization = super::scalars::checked_extract(value)?
        }
        "merit_penalty" => options.merit_penalty = super::scalars::checked_extract(value)?,
        "max_line_search_iterations" => {
            options.max_line_search_iterations = super::scalars::checked_extract(value)?
        }
        "subproblem_options" => {
            for (key, value) in value.cast::<PyDict>()? {
                let name: String = key.extract()?;
                match name.as_str() {
                    "common" => {
                        options.subproblem_options.common = common_options(
                            Some(value.cast::<PyDict>()?),
                            options.subproblem_options.common.clone(),
                        )?
                    }
                    "initial_penalty" => {
                        options.subproblem_options.initial_penalty =
                            super::scalars::checked_extract(&value)?
                    }
                    "maximum_penalty" => {
                        options.subproblem_options.maximum_penalty =
                            super::scalars::checked_extract(&value)?
                    }
                    "penalty_growth" => {
                        options.subproblem_options.penalty_growth =
                            super::scalars::checked_extract(&value)?
                    }
                    "required_progress" => {
                        options.subproblem_options.required_progress =
                            super::scalars::checked_extract(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown moving-asymptotes subproblem option: {name}"
                        )));
                    }
                }
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown moving-asymptotes option: {name}"
            )));
        }
    }
    Ok(())
}

/// Copy one constrained outer record, retaining nested native method evidence when available.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("point", record.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item(
        "constraints",
        PyConstraintResiduals {
            inner: record.constraints.clone(),
        },
    )?;
    item.set_item("constraint_violation", record.constraint_violation)?;
    item.set_item("stationarity", record.stationarity)?;
    item.set_item("complementarity", record.complementarity)?;
    item.set_item(
        "inequality_multipliers",
        record.inequality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_multipliers",
        record.equality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item("penalty_parameter", record.penalty_parameter)?;
    let inner = record
        .inner_result
        .as_ref()
        .map(|inner| -> PyResult<Bound<'py, PyDict>> {
            match inner {
                ConstrainedInnerResult::LimitedMemoryBfgs(result) => {
                    let data = super::point::result_to_python(py, result)?;
                    data.set_item("method", "limited_memory_bfgs")?;
                    Ok(data)
                }
                ConstrainedInnerResult::PatternSearch(result) => {
                    let data = super::pattern::result_to_python(py, result)?;
                    data.set_item("method", "pattern_search")?;
                    Ok(data)
                }
                ConstrainedInnerResult::Custom(result) => {
                    let data = PyDict::new(py);
                    data.set_item("method", "custom")?;
                    data.set_item("point", result.point.to_owned().into_pyarray(py))?;
                    data.set_item("status", result.status.as_str())?;
                    data.set_item("n_iterations", result.n_iterations)?;
                    data.set_item("message", &result.message)?;
                    Ok(data)
                }
            }
        })
        .transpose()?;
    item.set_item("inner_result", inner)?;
    item.set_item(
        "program_result",
        record
            .program_result
            .as_ref()
            .map(|result| super::programming::result_to_python(py, result.clone()))
            .transpose()?,
    )?;
    item.set_item(
        "approximation_result",
        record
            .approximation_result
            .as_ref()
            .map(|result| result_to_python(py, result))
            .transpose()?,
    )?;
    let moving = record
        .moving_asymptotes
        .as_ref()
        .map(|record| -> PyResult<_> {
            let data = PyDict::new(py);
            data.set_item("free_coordinates", &record.free_coordinates)?;
            data.set_item(
                "matching_point",
                record.matching_point.to_owned().into_pyarray(py),
            )?;
            data.set_item(
                "lower_poles",
                record.lower_poles.to_owned().into_pyarray(py),
            )?;
            data.set_item(
                "upper_poles",
                record.upper_poles.to_owned().into_pyarray(py),
            )?;
            data.set_item("move_lower", record.move_lower.to_owned().into_pyarray(py))?;
            data.set_item("move_upper", record.move_upper.to_owned().into_pyarray(py))?;
            data.set_item(
                "positive_coefficients",
                record.positive_coefficients.to_owned().into_pyarray(py),
            )?;
            data.set_item(
                "negative_coefficients",
                record.negative_coefficients.to_owned().into_pyarray(py),
            )?;
            data.set_item("constant", record.constant.to_owned().into_pyarray(py))?;
            Ok(data)
        })
        .transpose()?;
    item.set_item("moving_asymptotes", moving)?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Copy fresh physical endpoint evidence without substituting transformed inner success.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &ConstrainedOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("final_checked", result.final_checked)?;
    item.set_item("converged", result.converged)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("rejected_evaluations", result.rejected_evaluations)?;
    item.set_item("finite_view_clips", result.finite_view_clips)?;
    item.set_item("stationarity", result.stationarity)?;
    item.set_item("complementarity", result.complementarity)?;
    item.set_item(
        "inequality_multipliers",
        result.inequality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_multipliers",
        result.equality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Minimize a scalar with native penalty, barrier, multiplier, sequential, or reciprocal models.
///
/// Constraint callback returns ConstraintResiduals. Tolerance vectors define the
/// exact inequality/equality dimensions; provide at least one residual tolerance.
/// Callbacks receive owned points. Positive-infinity objective/residual rejection
/// remains physical rejection after finite solver views. Options contain common
/// controls plus method-specific penalty parameters. Progress observes copied
/// outer records and True stops. Return fresh original objective and residuals,
/// independent stationarity/complementarity, counts, and optional nested history.
/// Inner success alone never establishes constrained success or global optimality.
/// Optional callbacks select original derivative providers and native policy hooks.
/// Derivative and inner generators use counted owned-point request protocols.
/// Native code independently verifies custom endpoints and physical first-order evidence.
#[pyfunction(signature = (method, objective, constraints, initial_point, bounds, *, inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, callbacks=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python inputs separate physical residual families, budgets, and model callbacks."
)]
fn optimize_constrained<'py>(
    py: Python<'py>,
    method: &str,
    objective: Bound<'py, PyAny>,
    constraints: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &PyDesignBox,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    callbacks: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    super::constrained_callbacks::validate_method_callbacks(method, callbacks)?;
    if !matches!(
        method,
        "penalty"
            | "log_barrier"
            | "augmented_lagrangian"
            | "sequential_linear_programming"
            | "sequential_quadratic_programming"
            | "moving_asymptotes"
    ) {
        return Err(PyValueError::new_err("unknown native constrained method"));
    }
    let common_dictionary = options
        .map(|dictionary| dictionary.get_item("common"))
        .transpose()?
        .flatten();
    let common = common_options(
        common_dictionary
            .as_ref()
            .map(|value| value.cast::<PyDict>())
            .transpose()?,
        if matches!(
            method,
            "sequential_linear_programming" | "sequential_quadratic_programming"
        ) {
            SequentialOptions::default().common
        } else if method == "moving_asymptotes" {
            MovingAsymptotesOptions::default().common
        } else {
            ConstrainedOptions::default()
        },
    )?;
    let mut penalty = PenaltyOptions {
        common: common.clone(),
        mode: if method == "log_barrier" {
            PenaltyMode::LogBarrier
        } else {
            PenaltyMode::Exterior
        },
        ..Default::default()
    };
    let mut augmented = AugmentedLagrangianOptions {
        common: common.clone(),
        ..Default::default()
    };
    let mut sequential = SequentialOptions {
        common: common.clone(),
        ..Default::default()
    };
    let mut moving = MovingAsymptotesOptions {
        common,
        ..Default::default()
    };
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "common" => {}
                "initial_penalty_factor" if matches!(method, "penalty" | "log_barrier") => {
                    penalty.initial_penalty_factor = super::scalars::checked_extract(&value)?
                }
                "factor_reduction" if matches!(method, "penalty" | "log_barrier") => {
                    penalty.factor_reduction = super::scalars::checked_extract(&value)?
                }
                "minimum_penalty_factor" if matches!(method, "penalty" | "log_barrier") => {
                    penalty.minimum_penalty_factor = super::scalars::checked_extract(&value)?
                }
                "initial_penalty" if method == "augmented_lagrangian" => {
                    augmented.initial_penalty = super::scalars::checked_extract(&value)?
                }
                "maximum_penalty" if method == "augmented_lagrangian" => {
                    augmented.maximum_penalty = super::scalars::checked_extract(&value)?
                }
                "penalty_growth" if method == "augmented_lagrangian" => {
                    augmented.penalty_growth = super::scalars::checked_extract(&value)?
                }
                "required_progress" if method == "augmented_lagrangian" => {
                    augmented.required_progress = super::scalars::checked_extract(&value)?
                }
                _ if matches!(
                    method,
                    "sequential_linear_programming" | "sequential_quadratic_programming"
                ) =>
                {
                    sequential_option(&mut sequential, &name, &value)?
                }
                _ if method == "moving_asymptotes" => moving_option(&mut moving, &name, &value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown {method} option: {name}"
                    )));
                }
            }
        }
    }
    let tolerances = ConstraintTolerances::new(
        inequality_tolerances
            .map(|array| array.0)
            .unwrap_or_else(|| Array1::zeros(0)),
        equality_tolerances
            .map(|array| array.0)
            .unwrap_or_else(|| Array1::zeros(0)),
    )
    .map_err(native_error)?;
    let errors = RefCell::new(None);
    let mut scalar = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match objective
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut residuals = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        let result = constraints
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| {
                let result = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                Ok(result.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut observer = |record: &ConstrainedIteration| {
        if errors.borrow().is_some() {
            return true;
        }
        let result = iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress adapter is used only when supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, tolerances).map_err(native_error)?;
    let progress = if progress.is_some() {
        Some(&mut observer as &mut designopt_point::constrained::ConstrainedProgressCallback<'_>)
    } else {
        None
    };
    let result = super::constrained_callbacks::with_callbacks(
        py,
        callbacks,
        &bounds.inner,
        &errors,
        |callbacks| {
            if method == "augmented_lagrangian" {
                designopt_point::constrained::augmented_lagrangian_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds.inner,
                    &mut constraints,
                    &augmented,
                    callbacks,
                    progress,
                )
            } else if method == "sequential_linear_programming" {
                designopt_point::constrained::sequential_linear_programming_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds.inner,
                    &mut constraints,
                    &sequential,
                    callbacks,
                    progress,
                )
            } else if method == "sequential_quadratic_programming" {
                designopt_point::constrained::sequential_quadratic_programming_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds.inner,
                    &mut constraints,
                    &sequential,
                    callbacks,
                    progress,
                )
            } else if method == "moving_asymptotes" {
                designopt_point::constrained::method_of_moving_asymptotes_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds.inner,
                    &mut constraints,
                    &moving,
                    callbacks,
                    progress,
                )
            } else {
                designopt_point::constrained::penalty_barrier_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds.inner,
                    &mut constraints,
                    &penalty,
                    callbacks,
                    progress,
                )
            }
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Find a physically feasible bounded start using only native residual evaluations.
///
/// Constraints returns ConstraintResiduals from each owned finite point. Tolerance
/// vectors define residual lengths. Options select a native inner solver, seeded
/// restarts, an independent residual budget, strict inequality margin, and history.
/// Return the best recovery point, fresh optional residuals, physical flags, native
/// status, exact counts, optional inner results, and elapsed seconds. Success
/// certifies the requested start criterion only. Failed local recovery does not
/// prove infeasibility. A positive strict_margin seeks an interior barrier start.
/// Optional callbacks can replace its inner optimizer through counted point requests.
#[pyfunction(signature = (constraints, initial_point, bounds, *, inequality_tolerances=None, equality_tolerances=None, options=None, callbacks=None))]
#[expect(
    clippy::too_many_arguments,
    reason = "Seven public parameters preserve the Python keyword interface; the Python token is internal."
)]
fn find_feasible_start<'py>(
    py: Python<'py>,
    constraints: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &PyDesignBox,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    callbacks: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    super::constrained_callbacks::validate_method_callbacks("feasible_start", callbacks)?;
    let mut settings = FeasibleStartOptions::default();
    if let Some(dictionary) = options {
        let inner = PyDict::new(py);
        for name in ["inner_solver", "inner_options"] {
            if let Some(value) = dictionary.get_item(name)? {
                inner.set_item(name, value)?;
            }
        }
        settings.inner_solver = common_options(
            Some(&inner),
            ConstrainedOptions {
                inner_solver: settings.inner_solver,
                ..Default::default()
            },
        )?
        .inner_solver;
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "inner_solver" | "inner_options" => {}
                "random_restarts" => {
                    settings.random_restarts = super::scalars::checked_extract(&value)?
                }
                "random_seed" => settings.random_seed = super::scalars::checked_extract(&value)?,
                "max_evaluations" => {
                    settings.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "strict_margin" => {
                    settings.strict_margin = super::scalars::checked_extract(&value)?
                }
                "retain_history" => {
                    settings.retain_history = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown feasible-start option: {name}"
                    )));
                }
            }
        }
    }
    let tolerances = ConstraintTolerances::new(
        inequality_tolerances
            .map(|array| array.0)
            .unwrap_or_else(|| Array1::zeros(0)),
        equality_tolerances
            .map(|array| array.0)
            .unwrap_or_else(|| Array1::zeros(0)),
    )
    .map_err(native_error)?;
    let errors = RefCell::new(None);
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let result = constraints
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| {
                let result = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                Ok(result.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut nonlinear =
        NonlinearConstraints::new(&mut residuals, tolerances).map_err(native_error)?;
    let result = super::constrained_callbacks::with_callbacks(
        py,
        callbacks,
        &bounds.inner,
        &errors,
        |callbacks| {
            designopt_point::constrained::feasible_start_with_callbacks(
                initial_point.as_array(),
                &bounds.inner,
                &mut nonlinear,
                &settings,
                callbacks,
            )
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let item = PyDict::new(py);
    item.set_item("point", result.point.into_pyarray(py))?;
    item.set_item(
        "constraints",
        result
            .constraints
            .map(|inner| PyConstraintResiduals { inner }),
    )?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("final_checked", result.final_checked)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let inner = PyList::empty(py);
    for result in result.inner_results {
        let data = match result {
            ConstrainedInnerResult::LimitedMemoryBfgs(result) => {
                let data = super::point::result_to_python(py, &result)?;
                data.set_item("method", "limited_memory_bfgs")?;
                data
            }
            ConstrainedInnerResult::PatternSearch(result) => {
                let data = super::pattern::result_to_python(py, &result)?;
                data.set_item("method", "pattern_search")?;
                data
            }
            ConstrainedInnerResult::Custom(result) => {
                let data = PyDict::new(py);
                data.set_item("method", "custom")?;
                data.set_item("point", result.point.into_pyarray(py))?;
                data.set_item("status", result.status.as_str())?;
                data.set_item("n_iterations", result.n_iterations)?;
                data.set_item("message", result.message)?;
                data
            }
        };
        inner.append(data)?;
    }
    item.set_item("inner_results", inner)?;
    Ok(item)
}

/// Register native physical residual records, constrained optimization, and residual-only recovery.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyConstraintResiduals>()?;
    module.add_function(wrap_pyfunction!(optimize_constrained, module)?)?;
    module.add_function(wrap_pyfunction!(find_feasible_start, module)?)?;
    Ok(())
}
