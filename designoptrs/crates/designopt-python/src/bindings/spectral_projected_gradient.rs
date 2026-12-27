//! Bind spectral projected gradient and preserve accepted merit and line-search evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::optimization_utilities::{coordinate_control, relative_points};
use super::point::{PythonConstraints, PythonObjective};
use super::scalars::checked_extract;
use super::{RealArray1, callback_failure, native_error, point_records};
use designopt_point::constrained::ConstraintCallback;
use designopt_point::spectral_projected_gradient::*;
use designopt_point::{Gradient, Objective, ObjectiveGradient};
use ndarray::ArrayView1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;
use std::rc::Rc;

/// Read solver options after separating the constraint merit policy.
pub(super) fn options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<SpectralProjectedGradientOptions> {
    let mut settings = SpectralProjectedGradientOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name = key.extract::<String>()?;
            match name.as_str() {
                "memory" => settings.memory = checked_extract(&value)?,
                "spectral_step" => {
                    settings.spectral_step = {
                        let supplied = value.extract::<String>()?;
                        SpectralStep::from_name(&supplied).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "spectral_step",
                                &supplied,
                                &SpectralStep::ALL.map(SpectralStep::as_str),
                            ))
                        })?
                    }
                }
                "initial_spectral_step" => {
                    settings.initial_spectral_step = checked_extract(&value)?
                }
                "min_spectral_step" => settings.min_spectral_step = checked_extract(&value)?,
                "max_spectral_step" => settings.max_spectral_step = checked_extract(&value)?,
                "sufficient_decrease_fraction" => {
                    settings.sufficient_decrease_fraction = checked_extract(&value)?
                }
                "step_contraction_factor" => {
                    settings.step_contraction_factor = checked_extract(&value)?
                }
                "max_line_search_iterations" => {
                    settings.max_line_search_iterations = checked_extract(&value)?
                }
                "max_iterations" => settings.max_iterations = checked_extract(&value)?,
                "max_evaluations" => settings.max_evaluations = checked_extract(&value)?,
                "gradient_tolerance" => settings.gradient_tolerance = checked_extract(&value)?,
                "gradient_step" => {
                    settings.gradient_step = coordinate_control(&value, "gradient_step")?
                }
                "typical_x" => settings.typical_x = coordinate_control(&value, "typical_x")?,
                "use_relative_step_size" => {
                    settings.use_relative_step_size = checked_extract(&value)?
                }
                "first_derivative_stencil" => {
                    settings.first_derivative_stencil =
                        super::truncated_newton::first_derivative_stencil(&value)?
                }
                "gradient_relative_points" => {
                    settings.gradient_relative_points = relative_points(&value)?
                }
                "evaluation_batch_size" => {
                    settings.evaluation_batch_size = checked_extract(&value)?
                }
                "retain_derivatives" => settings.retain_derivatives = checked_extract(&value)?,
                "retain_derivative_records" => {
                    settings.retain_derivative_records = checked_extract(&value)?
                }
                "retain_line_search" => settings.retain_line_search = checked_extract(&value)?,
                "retain_evaluations" => settings.retain_evaluations = checked_extract(&value)?,
                "history_stride" => settings.history_stride = checked_extract(&value)?,
                "history_limit" => settings.history_limit = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown SpectralProjectedGradientOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Copy the retained evaluation, preserving constraint objects and search interval tuples.
fn iteration_to_python<'py>(
    py: Python<'py>,
    value: &SpectralProjectedGradientIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["evaluation", "line_search"])?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, value.evaluation.as_ref())?,
    )?;
    item.set_item(
        "line_search",
        value
            .line_search
            .as_ref()
            .map(|line| super::gradient::line_to_python(py, line))
            .transpose()?,
    )?;
    Ok(item)
}

/// Convert the same evidence for direct and workflow calls.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    value: &SpectralProjectedGradientResult,
) -> PyResult<Bound<'py, PyDict>> {
    point_records::with_history(py, value, &value.history, iteration_to_python)
}

/// Minimize a smooth box merit with spectral projected gradient.
///
/// A Barzilai–Borwein step projects the scaled gradient onto the box. Backtracking
/// accepts a decrease from the largest recent merit, so the merit may rise between
/// steps. Only a small projected gradient establishes stationarity.
///
/// Parameters
/// ----------
/// objective, initial_point, bounds
///     A scalar function of one design, a finite start and its PointBounds or DesignBox.
/// options
///     SpectralProjectedGradientOptions dictionary. spectral_step selects "bb1"
///     (default), "bb2" or "alternating". memory defaults to 10 accepted merits.
///     Use 1 for monotone search. max_evaluations caps objective and constraint rows.
/// gradient
///     Optional gradient of the full merit. A generator can yield designs for counted
///     merit probes. Otherwise the solver uses bound-aware finite differences.
/// progress
///     Receives each completed search, including a rejection. True requests a stop.
/// vectorized
///     True passes design matrices to the objective and constraints. Return one
///     scalar or ConstraintResiduals object per row, respectively.
/// constraints, nonfinite_policy, inequality_tolerances, equality_tolerances
///     Optional residual function, "error" or "reject" policy and tolerance vectors.
///     With constraints, options["evaluation"] sets the merit and the residuals
///     qualify the returned design.
///
/// Returns a dictionary with the retained design, optional projected gradient norm,
/// work counts and selected history. Invalid controls raise ValueError or TypeError.
#[pyfunction(name = "spectral_projected_gradient", signature = (objective, initial_point, bounds, *, options=None, gradient=None, progress=None, vectorized=false, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None))]
#[allow(clippy::too_many_arguments)]
fn py_spectral_projected_gradient<'py>(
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
    let settings = self::options(options.as_ref())?;
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("gradient", gradient.as_ref()),
        ("progress", progress.as_ref()),
        ("constraints", constraints.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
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
    let (mut native_constraints, policy) = super::constrained::gradient_constraints(
        residuals
            .as_mut()
            .map(|residuals| residuals as &mut dyn ConstraintCallback),
        inequality_tolerances,
        equality_tolerances,
        nonfinite_policy,
        evaluation.as_ref(),
        errors.clone(),
    )?;
    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                gradient.as_ref().expect("supplied gradient"),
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
    let mut observer = |record: &SpectralProjectedGradientIteration| {
        let reply = iteration_to_python(py, record)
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
    let derivative = gradient
        .as_ref()
        .map(|_| &mut derivative as &mut dyn Gradient);
    let observer = progress
        .as_ref()
        .map(|_| &mut observer as &mut SpectralProjectedGradientProgressCallback<'_>);
    let result = match native_constraints.as_mut() {
        Some(nonlinear) => spectral_projected_gradient_with_constraints(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            nonlinear,
            &settings,
            &policy,
            derivative,
            observer,
        ),
        None => spectral_projected_gradient(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            &settings,
            derivative,
            observer,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Register the direct solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_spectral_projected_gradient, module)?)
}
