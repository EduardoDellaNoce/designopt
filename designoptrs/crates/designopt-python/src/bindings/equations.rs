//! Python callbacks and evidence for square systems of nonlinear equations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_point::least_squares::Jacobian;
use designopt_point::powell_hybrid::{PowellHybridOptions, powell_hybrid};
use designopt_point::{EquationOptions, EquationProblem, EquationResult, EvaluationBudget};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::scalars::checked_extract;
use super::{
    RealArray1, RealArray2, callback_failure, extract_point_bounds, native_error, point_records,
};

pub(super) fn common_options(dictionary: &Bound<'_, PyDict>) -> PyResult<EquationOptions> {
    let mut controls = EquationOptions::default();
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "residual_tolerance" => controls.residual_tolerance = checked_extract(&value)?,
            "gradient_tolerance" => controls.gradient_tolerance = checked_extract(&value)?,
            "step_tolerance" => controls.step_tolerance = checked_extract(&value)?,
            "jacobian_step" => controls.jacobian_step = checked_extract(&value)?,
            "evaluation_batch_size" => controls.evaluation_batch_size = checked_extract(&value)?,
            "history_stride" => controls.history_stride = checked_extract(&value)?,
            "history_limit" => controls.history_limit = checked_extract(&value)?,
            "retain_derivatives" => controls.retain_derivatives = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown equation option: {name}"
                )));
            }
        }
    }
    Ok(controls)
}

type Solver<O, I> = fn(
    &mut EquationProblem<'_>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<EquationResult<I>>;

/// Keep the first callback exception and copy the evidence before exposing it to Python.
#[allow(
    clippy::too_many_arguments,
    reason = "Both equation solvers share these Python arguments."
)]
pub(super) fn run<'py, O, I: serde::Serialize>(
    py: Python<'py>,
    residual: Bound<'py, PyAny>,
    initial_design: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    evaluation_budget: Option<usize>,
    progress: Option<Bound<'py, PyAny>>,
    controls: &O,
    solver: Solver<O, I>,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("residual", Some(&residual)),
        ("jacobian", jacobian.as_ref()),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    let errors = RefCell::new(None);
    let mut function = |point: ArrayView1<'_, f64>| match residual
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<RealArray1>())
    {
        Ok(values) => Ok(values.0),
        Err(error) => callback_failure(&errors, error),
    };
    let mut derivative = |point: ArrayView1<'_, f64>| match jacobian
        .as_ref()
        .expect("supplied Jacobian")
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<RealArray2>())
    {
        Ok(matrix) => Ok(matrix.0),
        Err(error) => callback_failure(&errors, error),
    };
    let mut problem = EquationProblem::new(
        &mut function,
        initial_design.0,
        jacobian
            .as_ref()
            .map(|_| &mut derivative as &mut dyn Jacobian),
        bounds.map(extract_point_bounds).transpose()?,
        EvaluationBudget {
            total: evaluation_budget,
        },
    )
    .map_err(native_error)?;
    let mut observer = |trial: &I| {
        let response = point_records::record(py, trial, &[])
            .and_then(|item| progress.as_ref().expect("supplied progress").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match response {
            Ok(stop) => stop,
            Err(error) => {
                let _ = callback_failure::<()>(&errors, error);
                true
            }
        }
    };
    let result = solver(
        &mut problem,
        controls,
        progress
            .as_ref()
            .map(|_| &mut observer as &mut dyn FnMut(&I) -> bool),
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    point_records::record(py, &result.map_err(native_error)?, &[])
}

/// Find a root of a square system with scaled dogleg steps and Broyden updates.
///
/// `initial_design` is a finite vector inside the optional bounds. `residual(x)`
/// returns a finite vector of the same length. `jacobian(x)` returns a square
/// matrix. Without it the method uses bounded three-point differences.
/// The nonnegative `evaluation_budget` caps residual rows, including probes.
///
/// `options` accepts a positive `initial_radius` (1), a `maximum_radius`
/// at least as large (1e8), an `acceptance_threshold` in (0, 0.25) (1e-4)
/// and a positive `restart_after` (2 consecutive slow trials).
/// `options["common"]` accepts `max_iterations` (100), `max_evaluations`
/// (None, subject to the budget), `residual_tolerance` and `gradient_tolerance`
/// (1e-8), `step_tolerance` (1e-12), positive `jacobian_step` (cube root of
/// machine precision), `evaluation_batch_size` (1 probe per reservation),
/// `history_stride` (1), `history_limit` (None) and `retain_derivatives` (True).
/// Each residual call receives one design. `progress(trial)` can return True
/// to stop before the root test.
///
/// Return the accepted point, residuals, checked norms, work counts and history.
/// Only a checked root succeeds. A stationary non-root requires a fresh Jacobian.
#[pyfunction(name = "powell_hybrid", signature = (residual, initial_design, *, bounds=None, jacobian=None, evaluation_budget=None, options=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the independent Python keyword controls explicit."
)]
fn py_powell_hybrid<'py>(
    py: Python<'py>,
    residual: Bound<'py, PyAny>,
    initial_design: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut controls = PowellHybridOptions::default();
    if let Some(dictionary) = options {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "common" => controls.common = common_options(value.cast::<PyDict>()?)?,
                "initial_radius" => controls.initial_radius = checked_extract(&value)?,
                "maximum_radius" => controls.maximum_radius = checked_extract(&value)?,
                "acceptance_threshold" => controls.acceptance_threshold = checked_extract(&value)?,
                "restart_after" => controls.restart_after = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown powell_hybrid option: {name}"
                    )));
                }
            }
        }
    }
    run(
        py,
        residual,
        initial_design,
        bounds,
        jacobian,
        evaluation_budget,
        progress,
        &controls,
        powell_hybrid,
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_powell_hybrid, module)?)
}
