//! Python bindings for DIRECT and shared callback handling for global scalar searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::point::{PythonConstraints, PythonObjective};
use super::scalars::checked_extract;
use super::{RealArray, RealArray1, callback_failure, native_error, point_records};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::dividing_rectangles::{
    DirectConstraintHandling, DividingRectanglesIteration, DividingRectanglesOptions,
    DividingRectanglesResult, dividing_rectangles,
};
use designopt_point::workflow::PointProblem;
use ndarray::{Array2, Dimension};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type ErrorSlot = Rc<RefCell<Option<PyErr>>>;

/// Keep standalone and workflow option parsing identical.
pub(super) fn options_from_python(
    _py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<DividingRectanglesOptions> {
    let mut controls = DividingRectanglesOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<&str>()? {
                "max_iterations" => controls.max_iterations = checked_extract(&value)?,
                "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
                "epsilon" => controls.epsilon = checked_extract(&value)?,
                "locally_biased" => controls.locally_biased = checked_extract(&value)?,
                "lipschitz_constant" => controls.lipschitz_constant = checked_extract(&value)?,
                "gap_tolerance" => controls.gap_tolerance = checked_extract(&value)?,
                "constraint_handling" => {
                    let name = value.extract::<&str>()?;
                    controls.constraint_handling = DirectConstraintHandling::from_name(name)
                        .ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "constraint_handling",
                                name,
                                &DirectConstraintHandling::ALL
                                    .map(DirectConstraintHandling::as_str),
                            ))
                        })?;
                }
                "evaluation" => {
                    if !value.is_none() {
                        controls.evaluation =
                            super::constrained::evaluation_options(&value, errors.clone())?;
                    }
                }
                "retain_history" => controls.retain_history = checked_extract(&value)?,
                "history_stride" => controls.history_stride = checked_extract(&value)?,
                "history_limit" => controls.history_limit = checked_extract(&value)?,
                "retain_trials" => controls.retain_trials = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown DividingRectanglesOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(controls)
}

fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &DividingRectanglesIteration,
    _options: &DividingRectanglesOptions,
) -> PyResult<Bound<'py, PyDict>> {
    point_records::record(py, record, &[])
}

/// Preserve the actual constraint witness as a Python ConstraintResiduals object.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &DividingRectanglesResult,
    _options: &DividingRectanglesOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = point_records::record(py, result, &["final_constraints"])?;
    fields.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    Ok(fields)
}

type GlobalSolver<O, I, R> = fn(
    &mut PointProblem<'_, '_>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<R>;
type Reader<'py, O> = fn(Python<'py>, Option<&Bound<'py, PyDict>>, &ErrorSlot) -> PyResult<O>;
type Converter<'py, T, O> = fn(Python<'py>, &T, &O) -> PyResult<Bound<'py, PyDict>>;

/// Use the same callback error slot for global updates and any nested local solves.
#[allow(
    clippy::too_many_arguments,
    reason = "The adapter mirrors the Python keywords and accepts solver-specific conversions."
)]
pub(super) fn solve_global<'py, D: Dimension, O, I, R>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial: Option<RealArray<D>>,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    read_options: Reader<'py, O>,
    iteration: Converter<'py, I, O>,
    solver: GlobalSolver<O, I, R>,
    convert: Converter<'py, R, O>,
) -> PyResult<Bound<'py, PyDict>> {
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
    let initial_design = if let Some(rows) = initial {
        super::workflow::design_rows(RealArray(rows.0.into_dyn()))?
    } else {
        Array2::zeros((0, domain.dimension()))
    };
    if constraints.is_none() {
        if inequality_tolerances.is_some() || equality_tolerances.is_some() {
            return Err(PyValueError::new_err(
                "nonlinear tolerances require a constraints callback",
            ));
        }
        if let Some(options) = options
            && options
                .get_item("evaluation")?
                .is_some_and(|value| !value.is_none())
        {
            return Err(PyValueError::new_err(
                "evaluation requires a constraints callback",
            ));
        }
    }
    let errors = Rc::new(RefCell::new(None));
    let options = read_options(py, options, &errors)?;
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
    let mut nonlinear = residuals
        .as_mut()
        .map(|source| {
            super::constrained::apply_nonfinite_policy(
                NonlinearConstraints::with_optional_tolerances(
                    source,
                    inequality_tolerances.map(|a| a.0),
                    equality_tolerances.map(|a| a.0),
                )
                .map_err(native_error)?,
                nonfinite_policy,
            )
        })
        .transpose()?;
    let mut problem = PointProblem {
        objective: &mut scalar,
        constraints: nonlinear.as_mut(),
        bounds: domain,
        initial_design,
        integer_variables: Vec::new(),
        evaluation_budget: Default::default(),
    };
    let mut observer = |record: &I| {
        let reply = iteration(py, record, &options)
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
        &mut problem,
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
    convert(py, &result.map_err(native_error)?, &options)
}

/// Minimize a scalar objective in a finite box by dividing rectangles (DIRECT).
///
/// The search starts at the center of `bounds` (PointBounds or DesignBox).
/// Each selected rectangle offers a low center value or room to improve.
/// Set `locally_biased=True` in `options` for DIRECT-L. This variant considers
/// one rectangle per size, which can miss distant minima.
///
/// - `objective(point)` returns a scalar. Optional `constraints(point)` returns
///   ConstraintResiduals. With `vectorized=True` each callback receives a matrix
///   and returns one value or residual record per row.
/// - `inequality_tolerances` and `equality_tolerances` set physical constraint
///   tolerances. Omitting both gives 1e-6 for all residuals. With constraints,
///   `nonfinite_policy` selects "error" or "reject".
/// - `options` sets `max_iterations` (100), `max_evaluations` (10000 combined
///   rows), `epsilon` (1e-4 predicted relative improvement) and `constraint_handling`.
///   The default "barrier" skips infeasible objectives. "auxiliary-function"
///   evaluates all centers. With constraints, `evaluation` must give penalties,
///   multipliers and merit terms zero weight.
/// - `retain_history` (True), `history_stride` (1), `history_limit` (None)
///   and `retain_trials` (False) control diagnostics. `progress(iteration)`
///   receives each update before the gap test. Return True to stop.
///
/// Returns the best observation, its residuals, counts and selected history.
/// The optional `lipschitz_constant` bounds objective change per unit Euclidean
/// distance in physical coordinates. Only a valid constant, finite center values
/// and a feasible gap within `gap_tolerance` (1e-6) support global optimality.
/// Invalid controls raise ValueError or TypeError. Callback exceptions propagate.
#[pyfunction(name = "dividing_rectangles", signature = (objective, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The scalar methods expose independent callbacks, tolerances and solver controls."
)]
fn py_dividing_rectangles<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve_global(
        py,
        objective,
        None::<RealArray1>,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        options_from_python,
        iteration_to_python,
        dividing_rectangles,
        result_to_python,
    )
}

/// Register DIRECT and DIRECT-L under one callable.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_dividing_rectangles, module)?)
}
