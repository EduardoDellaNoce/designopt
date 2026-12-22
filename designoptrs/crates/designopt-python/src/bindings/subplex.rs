//! Subplex and the common callback adapters for bounded derivative-free searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::point::{PythonConstraints, PythonObjective};
use super::scalars::checked_extract;
use super::{RealArray1, callback_failure, native_error, point_records};
use designopt_point::constrained::{ConstraintCallback, NonlinearConstraints};
use designopt_point::subplex::{SubplexIteration, SubplexOptions, SubplexResult, subplex};
use designopt_point::{EvaluationOptions, Objective, PointBounds};
use ndarray::ArrayView1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

type OptionsReader<O> = fn(Option<&Bound<'_, PyDict>>, EvaluationOptions) -> PyResult<O>;

/// Read the nested evaluation policy in a workflow and keep its Python exception slot.
pub(super) fn options_from_python<O>(
    options: Option<&Bound<'_, PyDict>>,
    errors: Rc<RefCell<Option<PyErr>>>,
    reader: OptionsReader<O>,
) -> PyResult<O> {
    let (settings, evaluation) = super::constrained::split_evaluation(options)?;
    let policy = evaluation
        .as_ref()
        .map(|value| super::constrained::evaluation_options(value, errors))
        .transpose()?
        .unwrap_or_default();
    reader(settings.as_ref(), policy)
}

pub(super) fn read_options(
    options: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<SubplexOptions> {
    options_from_python(options, errors.clone(), options_reader)
}

fn options_reader(
    settings: Option<&Bound<'_, PyDict>>,
    evaluation: EvaluationOptions,
) -> PyResult<SubplexOptions> {
    let mut options = SubplexOptions {
        evaluation,
        ..Default::default()
    };
    if let Some(settings) = settings {
        for (key, value) in settings {
            match key.extract::<&str>()? {
                "max_iterations" => options.max_iterations = checked_extract(&value)?,
                "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
                "initial_step" => options.initial_step = checked_extract(&value)?,
                "step_tolerance" => options.step_tolerance = checked_extract(&value)?,
                "simplex_reduction" => options.simplex_reduction = checked_extract(&value)?,
                "step_reduction" => options.step_reduction = checked_extract(&value)?,
                "history_stride" => options.history_stride = checked_extract(&value)?,
                "history_limit" => options.history_limit = checked_extract(&value)?,
                "retain_evaluations" => options.retain_evaluations = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown SubplexOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

fn iteration_converter<'py>(
    py: Python<'py>,
    value: &SubplexIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["evaluation"])?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, value.evaluation.as_ref())?,
    )?;
    Ok(item)
}

pub(super) fn result_converter<'py>(
    py: Python<'py>,
    value: &SubplexResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["history", "final_constraints"])?;
    item.set_item(
        "final_constraints",
        value
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    let history = PyList::empty(py);
    for record in &value.history {
        history.append(iteration_converter(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Common call signature for the local derivative-free solvers.
type Solver<O, I, R> = fn(
    &mut dyn Objective,
    ArrayView1<'_, f64>,
    &PointBounds,
    Option<&mut NonlinearConstraints<'_>>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<R>;

/// Use one callback error slot for physical design rows, merit terms and progress.
#[allow(
    clippy::too_many_arguments,
    reason = "The shared adapter mirrors the Python keywords and accepts each solver's conversions."
)]
pub(super) fn solve<'py, O, I, R>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    reader: OptionsReader<O>,
    iteration: fn(Python<'py>, &I) -> PyResult<Bound<'py, PyDict>>,
    solver: Solver<O, I, R>,
) -> PyResult<R> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("constraints", constraints.as_ref()),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    let domain = super::extract_point_bounds(bounds)?;
    let errors = Rc::new(RefCell::new(None));
    let mut scalar = PythonObjective {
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
    let (settings, evaluation) = super::constrained::split_evaluation(options)?;
    let (mut nonlinear, policy) = super::constrained::gradient_constraints(
        residuals.as_mut().map(|c| c as &mut dyn ConstraintCallback),
        inequality_tolerances,
        equality_tolerances,
        nonfinite_policy,
        evaluation.as_ref(),
        errors.clone(),
    )?;
    let options = reader(settings.as_ref(), policy)?;
    let mut observer = |record: &I| {
        let reply = iteration(py, record)
            .and_then(|item| progress.as_ref().expect("supplied progress").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = solver(
        &mut scalar,
        initial_point.as_array(),
        &domain,
        nonlinear.as_mut(),
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Minimize a scalar merit in a finite box by adaptive subspace searches.
///
/// Each cycle groups coordinates by their previous movement and runs Nelder-Mead in each group.
/// Small steps do not prove stationarity.
///
/// - `initial_point` is one continuous design inside `bounds` (PointBounds or DesignBox).
/// - `objective(point)` returns a scalar. Optional `constraints(point)` returns ConstraintResiduals.
///   With `vectorized=True`, callbacks receive a design matrix and return one result per row.
///   The objective returns a vector. Constraints return a sequence of ConstraintResiduals.
/// - `inequality_tolerances` and `equality_tolerances` set physical constraint tolerances.
///   `nonfinite_policy` selects "error" or "reject" for a constrained problem.
/// - `options` sets `max_iterations` (500 cycles), `max_evaluations` (10000 combined rows),
///   `initial_step` (0.05 of each width), `step_tolerance` (1e-7), `simplex_reduction` (0.25),
///   `step_reduction` (0.1), `history_stride` (1), `history_limit` (None), and
///   `retain_evaluations` (False). With constraints, `evaluation` sets the merit policy.
/// - `progress(cycle)` returns True to stop before the step test.
///
/// Return the best observation with its residuals, row and subproblem counts, and cycle history.
/// Invalid options, bounds and starts raise ValueError. Callback exceptions propagate.
#[pyfunction(name = "subplex", signature = (objective, initial_point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the constraint, progress and vectorization keywords explicit."
)]
fn py_subplex<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let result = solve(
        py,
        objective,
        initial_point,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        options_reader,
        iteration_converter,
        subplex,
    )?;
    result_converter(py, &result)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_subplex, module)?)
}
