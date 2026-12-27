//! Composite optimization and proximal operators on design rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::DesignOptError;
use designopt_point::EvaluationBudget;
use designopt_point::composite::{self, CompositeProblem, ProximalError, ProximalResult};
use designopt_point::proximal_gradient::*;
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, Ix2};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyFloatingPointError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::point::PythonObjective;
use super::scalars::checked_extract;
use super::{
    RealArray2, RealArrayDyn, callback_failure, extract_point_bounds, native_error, point_records,
};

pyo3::create_exception!(
    designoptrs,
    _LostShrinkageError,
    PyFloatingPointError,
    "A positive L1 reduction rounded away along a free direction."
);

fn rows(points: RealArrayDyn) -> PyResult<Array2<f64>> {
    let points = if points.0.ndim() == 1 {
        points.0.insert_axis(Axis(0))
    } else {
        points.0
    };
    points
        .into_dimensionality::<Ix2>()
        .map_err(|_| PyValueError::new_err("Expected a design vector or matrix."))
}

fn output(py: Python<'_>, result: ProximalResult) -> PyResult<Bound<'_, PyArray2<f64>>> {
    match result {
        Ok(values) => Ok(values.into_pyarray(py)),
        Err(error @ ProximalError::LostShrinkage) => {
            Err(_LostShrinkageError::new_err(error.to_string()))
        }
        Err(ProximalError::Callback(error)) => Err(native_error(error)),
    }
}

/// Apply weighted L1 soft thresholding to a finite vector or matrix.
///
/// Return one design per row. The positive finite step times the nonnegative
/// finite weight reduces each magnitude down to zero. Optional bounds clip each
/// minimum to its interval. A lost reduction raises FloatingPointError.
#[pyfunction(signature = (v, step, *, weight=1.0, bounds=None))]
fn prox_l1<'py>(
    py: Python<'py>,
    v: RealArrayDyn,
    #[pyo3(from_py_with = checked_extract)] step: f64,
    #[pyo3(from_py_with = checked_extract)] weight: f64,
    bounds: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bounds = bounds.map(extract_point_bounds).transpose()?;
    output(
        py,
        composite::prox_l1(rows(v)?.view(), step, weight, bounds.as_ref()),
    )
}

/// Project a finite vector or matrix onto a closed box.
///
/// Supply PointBounds or DesignBox and a positive finite step. Return one row per design.
#[pyfunction(signature = (v, step, *, bounds))]
fn prox_box<'py>(
    py: Python<'py>,
    v: RealArrayDyn,
    #[pyo3(from_py_with = checked_extract)] step: f64,
    bounds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    output(
        py,
        composite::prox_box(rows(v)?.view(), step, &extract_point_bounds(bounds)?),
    )
}

/// Set negative coordinates of a finite vector or matrix to zero.
///
/// Supply a positive finite step. Return one row per design.
#[pyfunction]
fn prox_nonnegative(
    py: Python<'_>,
    v: RealArrayDyn,
    #[pyo3(from_py_with = checked_extract)] step: f64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    output(py, composite::prox_nonnegative(rows(v)?.view(), step))
}

/// Project a finite vector or matrix onto a Euclidean ball about zero.
///
/// Supply a positive finite step and a nonnegative finite radius. Return one row per design.
#[pyfunction(signature = (v, step, *, radius=1.0))]
fn prox_l2_ball(
    py: Python<'_>,
    v: RealArrayDyn,
    #[pyo3(from_py_with = checked_extract)] step: f64,
    #[pyo3(from_py_with = checked_extract)] radius: f64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    output(py, composite::prox_l2_ball(rows(v)?.view(), step, radius))
}

fn read_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ProximalGradientOptions> {
    let mut options = ProximalGradientOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "acceleration" => {
                let choice: String = value.extract()?;
                options.acceleration = ProximalGradientAcceleration::from_name(&choice)
                    .ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "acceleration",
                            &choice,
                            &ProximalGradientAcceleration::ALL
                                .map(ProximalGradientAcceleration::as_str),
                        ))
                    })?;
            }
            "restart" => {
                let choice: String = value.extract()?;
                options.restart = ProximalGradientRestart::from_name(&choice).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "restart",
                        &choice,
                        &ProximalGradientRestart::ALL.map(ProximalGradientRestart::as_str),
                    ))
                })?;
            }
            "initial_lipschitz" => options.initial_lipschitz = checked_extract(&value)?,
            "backtracking_factor" => options.backtracking_factor = checked_extract(&value)?,
            "max_backtracking_trials" => options.max_backtracking_trials = checked_extract(&value)?,
            "mapping_tolerance" => options.mapping_tolerance = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "retain_derivatives" => options.retain_derivatives = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown proximal_gradient option {name}."
                )));
            }
        }
    }
    Ok(options)
}

/// Minimize a smooth term plus a closed convex term from one starting design.
///
/// Each callback receives a matrix with one design per row. smooth and
/// nonsmooth_value return vectors. smooth_gradient(rows) and prox(rows, step)
/// return matrices of the input shape. The proximal operator must include the
/// indicator of any bounds. The nonsmooth value may exclude a design with +inf.
///
/// Options select acceleration ("fista" by default or "none") and restart
/// ("function" by default, "gradient" or "none"). Backtracking starts at
/// initial_lipschitz 1.0 and uses backtracking_factor 2.0 for at most
/// max_backtracking_trials 60 trials per step. max_iterations defaults to 500.
/// The smaller of evaluation_budget and max_evaluations caps paired objective
/// rows. Both default to None. retain_derivatives defaults to True, history_stride
/// to 1 and history_limit to None. A true progress reply stops after an accepted step.
///
/// Return the last design, evidence, work counts and history. Convergence requires
/// a finite objective and gradient mapping norm within mapping_tolerance (default
/// 1e-6) times the larger of one and the initial norm. An infinite norm means
/// unavailable evidence. None means no gradient was evaluated.
#[pyfunction(name = "proximal_gradient", signature = (smooth, smooth_gradient, prox, nonsmooth_value, initial_design, *, bounds=None, evaluation_budget=None, options=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The four composite callbacks have distinct signatures and roles."
)]
fn py_proximal_gradient<'py>(
    py: Python<'py>,
    smooth: &Bound<'py, PyAny>,
    smooth_gradient: &Bound<'py, PyAny>,
    prox: &Bound<'py, PyAny>,
    nonsmooth_value: &Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("smooth", Some(smooth)),
        ("smooth_gradient", Some(smooth_gradient)),
        ("prox", Some(prox)),
        ("nonsmooth_value", Some(nonsmooth_value)),
        ("progress", progress),
    ] {
        if callback.is_some_and(|item| !item.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable.")));
        }
    }
    let settings = read_options(options)?;
    let start = rows(initial_design)?;
    if start.nrows() != 1 {
        return Err(PyValueError::new_err(
            "initial_design must contain one design.",
        ));
    }
    let errors = RefCell::new(None);
    let mut smooth = PythonObjective {
        py,
        callable: smooth,
        errors: &errors,
        vectorized: true,
    };
    let mut term = PythonObjective {
        py,
        callable: nonsmooth_value,
        errors: &errors,
        vectorized: true,
    };
    let mut gradient = |x: ArrayView1<'_, f64>| {
        let reply = smooth_gradient
            .call1((x.to_owned().insert_axis(Axis(0)).into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray2>());
        match reply {
            Ok(matrix) if matrix.0.nrows() == 1 => Ok(matrix.0.remove_axis(Axis(0))),
            Ok(_) => Err(DesignOptError::Evaluation(
                "smooth_gradient must return one row per design.".into(),
            )),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut operator = |v: ArrayView2<'_, f64>, step: f64| -> ProximalResult {
        let reply = prox
            .call1((v.to_owned().into_pyarray(py), step))
            .and_then(|value| value.extract::<RealArray2>());
        match reply {
            Ok(matrix) => Ok(matrix.0),
            Err(error) if error.is_instance_of::<_LostShrinkageError>(py) => {
                Err(ProximalError::LostShrinkage)
            }
            Err(error) => callback_failure(&errors, error).map_err(ProximalError::Callback),
        }
    };
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut operator,
        &mut term,
        start.remove_axis(Axis(0)),
        bounds.map(extract_point_bounds).transpose()?,
        EvaluationBudget {
            total: evaluation_budget,
        },
    )
    .map_err(native_error)?;
    let mut observer = |record: &ProximalGradientIteration| {
        let reply = point_records::record(py, record, &[])
            .and_then(|record| progress.expect("supplied progress").call1((record,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = proximal_gradient(
        &mut problem,
        &settings,
        progress.map(|_| &mut observer as &mut ProximalGradientProgressCallback<'_>),
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    point_records::record(py, &result.map_err(native_error)?, &[])
}

/// Expose the composite model callbacks and row operators.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(prox_l1, module)?)?;
    module.add_function(wrap_pyfunction!(prox_box, module)?)?;
    module.add_function(wrap_pyfunction!(prox_nonnegative, module)?)?;
    module.add_function(wrap_pyfunction!(prox_l2_ball, module)?)?;
    module.add_function(wrap_pyfunction!(py_proximal_gradient, module)?)?;
    Ok(())
}
