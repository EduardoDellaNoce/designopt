//! Stochastic optimization with vectorized sample losses and gradients.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_point::stochastic_gradient::{
    LearningRateSchedule, StochasticGradientIteration, StochasticGradientOptions,
    StochasticGradientUpdate, stochastic_gradient,
};
use designopt_point::{EvaluationBudget, StochasticProblem};
use ndarray::{Array1, ArrayView2, Ix2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::scalars::checked_extract;
use super::{
    RealArrayDyn, callback_failure, core_evaluation::callback_array, extract_point_bounds,
    native_error, point_records,
};

/// Check Python controls before the solver invokes any sample callback.
fn settings(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<StochasticGradientOptions> {
    let mut options = StochasticGradientOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "update" => {
                let rule: String = value.extract()?;
                options.update = StochasticGradientUpdate::from_name(&rule).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "update",
                        &rule,
                        &StochasticGradientUpdate::ALL.map(StochasticGradientUpdate::as_str),
                    ))
                })?;
            }
            "schedule" => {
                let schedule: String = value.extract()?;
                options.schedule = LearningRateSchedule::from_name(&schedule).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "schedule",
                        &schedule,
                        &LearningRateSchedule::ALL.map(LearningRateSchedule::as_str),
                    ))
                })?;
            }
            "learning_rate" => options.learning_rate = checked_extract(&value)?,
            "batch_size" => options.batch_size = checked_extract(&value)?,
            "momentum" => options.momentum = checked_extract(&value)?,
            "beta1" => options.beta1 = checked_extract(&value)?,
            "beta2" => options.beta2 = checked_extract(&value)?,
            "epsilon" => options.epsilon = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "gradient_tolerance" => options.gradient_tolerance = checked_extract(&value)?,
            "final_stationarity_check" => {
                options.final_stationarity_check = checked_extract(&value)?
            }
            "record_full_objective" => options.record_full_objective = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown stochastic_gradient option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Minimize a finite mean loss with shuffled mini-batches and box projection.
///
/// Each callback receives independent copies of repeated design rows and a
/// vector of zero-based sample indices. `objective(points, indices)` returns
/// finite losses as a vector or single column. `gradient(points, indices)`
/// returns finite gradients with the same shape as `points`.
///
/// - `n_samples` is a positive integer. `initial_design` is one finite vector
///   or row inside `bounds` (PointBounds, DesignBox or None for no limits).
/// - `evaluation_budget` and `options["max_evaluations"]` limit loss and
///   gradient rows together. The smaller nonnegative limit applies. Both
///   default to None for no limit.
/// - `seed` is an unsigned 64-bit ChaCha8 seed. The default is 0.
/// - `options` accepts `update` ("sgd" by default, "momentum", "nesterov",
///   "adagrad", "rmsprop", "adam", "amsgrad") and `schedule` ("constant" by
///   default, "inverse-time", "cosine"). Positive controls are `batch_size`
///   (32), `learning_rate` (0.01) and `epsilon` (1e-8). Fractions in [0, 1)
///   are `momentum` (0.9), `beta1` (0.9) and `beta2` (0.999).
/// - `max_iterations` sets the epoch count (100). Zero skips training.
///   `gradient_tolerance` is a nonnegative relative tolerance (1e-6).
///   Disabling `final_stationarity_check` (True) saves two full gradient
///   passes and precludes success. Enabling `record_full_objective` (False)
///   costs one extra loss pass per earlier epoch.
/// - `progress(record)` sees each completed epoch and returns True to stop.
///   Positive `history_stride` (1) and `history_limit` (None for no cap)
///   affect only the retained epochs.
///
/// Return the last design, full loss when available, stationarity evidence,
/// counts and history. Only a fresh full gradient can confirm convergence.
/// A denied optional loss keeps the completed epoch. A callback stop takes
/// priority. Invalid controls or sample rows raise TypeError or ValueError.
#[pyfunction(name = "stochastic_gradient", signature = (objective, gradient, n_samples, initial_design, *, bounds=None, evaluation_budget=None, seed=0, options=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the sample contract and solver controls explicit."
)]
fn py_stochastic_gradient<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    gradient: Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] n_samples: usize,
    initial_design: RealArrayDyn,
    bounds: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("gradient", Some(&gradient)),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    if !matches!(initial_design.0.shape(), [_] | [1, _]) {
        return Err(PyValueError::new_err(
            "initial_design must be a vector or a single row",
        ));
    }
    let initial = Array1::from_iter(initial_design.0);
    let bounds = bounds.map(extract_point_bounds).transpose()?;
    let options = settings(options)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let errors = RefCell::new(None);
    let mut losses = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        let rows = objective
            .call1((
                x.to_owned().into_pyarray(py),
                indices.to_vec().into_pyarray(py),
            ))
            .and_then(|value| callback_array(&value))
            .and_then(|rows| {
                if !matches!(rows.shape(), [_] | [_, 1]) {
                    return Err(PyValueError::new_err(
                        "objective must return a vector or a single column of losses",
                    ));
                }
                Ok(Array1::from_iter(rows))
            });
        match rows {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut slopes = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        let rows = gradient
            .call1((
                x.to_owned().into_pyarray(py),
                indices.to_vec().into_pyarray(py),
            ))
            .and_then(|value| callback_array(&value))
            .and_then(|rows| {
                rows.into_dimensionality::<Ix2>().map_err(|_| {
                    PyValueError::new_err("gradient must return a matrix of sample rows")
                })
            });
        match rows {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut problem = StochasticProblem::new(
        &mut losses,
        &mut slopes,
        n_samples,
        initial,
        bounds,
        EvaluationBudget {
            total: evaluation_budget,
        },
    )
    .map_err(native_error)?;
    let mut observer = |record: &StochasticGradientIteration| {
        let answer = point_records::record(py, record, &[])
            .and_then(|row| progress.as_ref().expect("supplied progress").call1((row,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match answer {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = stochastic_gradient(
        &mut problem,
        &mut rng,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    point_records::record(py, &result.map_err(native_error)?, &[])
}

/// Register the stochastic solver with the native extension.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_stochastic_gradient, module)?)
}
