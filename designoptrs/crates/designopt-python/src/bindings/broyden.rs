//! Broyden's method with a Jacobian or inverse model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::scalars::checked_extract;
use super::{RealArray1, equations};
use designopt_point::broyden::{BroydenOptions, BroydenUpdate, broyden};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Find a root of a square system with Broyden's secant updates.
///
/// `initial_design` is a finite vector inside the optional bounds.
/// `residual(point)` returns one finite value per variable. The optional
/// `jacobian(point)` returns a square matrix with one row per equation.
/// Both receive a copy of the design vector. Without a Jacobian the solver
/// uses finite differences inside the optional PointBounds or DesignBox.
///
/// `options["common"]` accepts `max_iterations` (100), `residual_tolerance`
/// and `gradient_tolerance` (1e-8), `step_tolerance` (1e-12), `jacobian_step`
/// (cube root of machine precision), `evaluation_batch_size` (1 probe per
/// reservation), `history_stride` (1), `history_limit` (None) and
/// `retain_derivatives` (True). Its `max_evaluations` and the separate
/// `evaluation_budget` both default to None. The smaller limit caps residual
/// calls, including numerical probes.
///
/// The `update` option selects "good" (default, update the Jacobian) or
/// "bad" (update its inverse). Inverse updates avoid repeated solves
/// but can amplify roundoff. `update_tolerance` in [0, 1) defaults to 1e-14.
/// It skips small secant denominators relative to the squared endpoint norms.
/// The positive `initial_allowance` (0.1) halves after each search.
/// Positive `sufficient_decrease` (1e-4) penalizes the squared step length.
/// Nonnegative `max_backtracks` (64) limits halvings in each search.
///
/// `progress(record)` can return True after a completed search to stop
/// before the root test. The result includes the last design, residuals,
/// counts and search history. Only a root is a success.
/// Callback exceptions propagate.
#[pyfunction(name = "broyden", signature = (residual, initial_design, *, bounds=None, jacobian=None, evaluation_budget=None, options=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the equation solver keywords explicit."
)]
fn py_broyden<'py>(
    py: Python<'py>,
    residual: Bound<'py, PyAny>,
    initial_design: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut controls = BroydenOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<&str>()? {
                "common" => controls.common = equations::common_options(value.cast::<PyDict>()?)?,
                "update" => {
                    let name = value.extract::<&str>()?;
                    controls.update = BroydenUpdate::from_name(name).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "update",
                            name,
                            &BroydenUpdate::ALL.map(BroydenUpdate::as_str),
                        ))
                    })?;
                }
                "initial_allowance" => controls.initial_allowance = checked_extract(&value)?,
                "sufficient_decrease" => controls.sufficient_decrease = checked_extract(&value)?,
                "max_backtracks" => controls.max_backtracks = checked_extract(&value)?,
                "update_tolerance" => controls.update_tolerance = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown BroydenOptions option: {name}"
                    )));
                }
            }
        }
    }
    equations::run(
        py,
        residual,
        initial_design,
        bounds,
        jacobian,
        evaluation_budget,
        progress,
        &controls,
        broyden,
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_broyden, module)?)
}
