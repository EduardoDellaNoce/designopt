//! Python callbacks and observation records for sequential scalar searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::dividing_rectangles::solve_global;
use super::scalars::{CheckedFromPython, checked_extract};
use super::{RealArray1, RealArrayDyn, point_records};
use designopt_core::choice_names::unknown_choice;
use designopt_point::radial_basis_optimization::{
    RadialBasisCandidates, RadialBasisOptions as RadialBasisOptimizationOptions,
    radial_basis_optimization,
};
use designopt_point::random_forest_optimization::{
    RandomForestOptions, random_forest_optimization,
};
use designopt_point::sequential_model::SequentialModelResult;
use designopt_point::tree_parzen_estimator::{TreeParzenEstimatorOptions, tree_parzen_estimator};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

impl CheckedFromPython for RadialBasisCandidates {
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let name = value.extract::<&str>()?;
        Self::from_name(name).ok_or_else(|| {
            PyValueError::new_err(unknown_choice(
                "candidates",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

/// Standalone calls and workflow phases share the same strict field checks and merit callbacks.
macro_rules! options_reader {
    ($reader:ident, $settings:ident { $($field:ident),+ $(,)? }) => {
        pub(super) fn $reader(
            _py: Python<'_>,
            options: Option<&Bound<'_, PyDict>>,
            errors: &Rc<RefCell<Option<PyErr>>>,
        ) -> PyResult<$settings> {
            super::subplex::options_from_python(options, errors.clone(), |fields, evaluation| {
                let mut controls = $settings { evaluation, ..Default::default() };
                if let Some(fields) = fields {
                    for (key, value) in fields {
                        match key.extract::<&str>()? {
                            $(stringify!($field) => controls.$field = checked_extract(&value)?,)+
                            name => return Err(PyValueError::new_err(format!(
                                "unknown {} option: {name}", stringify!($settings)
                            ))),
                        }
                    }
                }
                Ok(controls)
            })
        }
    };
}

options_reader!(
    radial_options_from_python,
    RadialBasisOptimizationOptions {
        candidates,
        initial_evaluations,
        candidate_count,
        perturbation_scale,
        max_iterations,
        max_evaluations,
        seed,
        retain_history,
        history_stride,
        history_limit
    }
);
options_reader!(
    parzen_options_from_python,
    TreeParzenEstimatorOptions {
        gamma,
        n_startup,
        n_candidates,
        multivariate,
        max_evaluations,
        max_iterations,
        seed,
        retain_history,
        history_stride,
        history_limit,
        retain_candidates
    }
);
options_reader!(
    forest_options_from_python,
    RandomForestOptions {
        initial_evaluations,
        n_trees,
        random_candidates,
        local_starts,
        local_steps,
        random_interval,
        max_iterations,
        max_evaluations,
        seed,
        retain_history,
        history_stride,
        history_limit
    }
);

/// Keep the accepted observation's actual residuals as a Python object.
pub(super) fn result_to_python<'py, I: serde::Serialize>(
    py: Python<'py>,
    result: &SequentialModelResult<I>,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = point_records::record(py, result, &["final_constraints"])?;
    fields.set_item(
        "final_constraints",
        result
            .final_constraints
            .clone()
            .map(|inner| PyConstraintResiduals { inner }),
    )?;
    Ok(fields)
}

/// Minimize scalar merit in a finite continuous box using cubic radial basis interpolation.
///
/// Each trial balances low predicted merit against distance to observations.
/// The returned history includes signed leave-one-out errors. An unavailable error is +inf.
///
/// - `bounds` accepts PointBounds or DesignBox. `initial_design` supplies one vector or
///   a matrix of starting rows. Sampling fills the remaining `initial_evaluations` (10).
/// - `objective(point)` returns a scalar and optional `constraints(point)` returns
///   ConstraintResiduals. With `vectorized=True`, each receives a matrix and returns one reply per row.
///   The tolerance vectors set physical feasibility limits. With constraints, `nonfinite_policy`
///   accepts "error" or "reject". Set `options.evaluation` to include constraint terms in the merit.
/// - In `options`, `candidates` selects "global-local" or "dycors" for dynamic coordinate search.
///   Set `candidate_count` (256), `perturbation_scale` (0.2 of each width) and `seed` (0).
///   `max_iterations` limits trials. `max_evaluations` limits combined objective and constraint rows.
/// - `progress(iteration)` receives each trial even with `retain_history=False`. Return True to stop.
///
/// Returns the best observation, its residuals, finite training data, counts and selected history.
/// A budget stop gives no optimality certificate. Invalid inputs raise ValueError or TypeError.
/// Callback exceptions propagate.
#[pyfunction(name = "radial_basis_optimization", signature = (objective, bounds, *, initial_design=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The search exposes separate design, constraint, progress and vectorization keywords."
)]
fn py_radial_basis_optimization<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    initial_design: Option<RealArrayDyn>,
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
        initial_design,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        radial_options_from_python,
        |py, step, _| point_records::record(py, step, &[]),
        radial_basis_optimization,
        |py, result, _| result_to_python(py, result),
    )
}

/// Minimize scalar merit by comparing bounded probability densities fitted to two groups.
///
/// The tree-structured Parzen estimator ranks candidates by the log probability ratio
/// of the best observations to the remaining observations. Integer probabilities use full bins.
///
/// - `bounds` accepts finite PointBounds or DesignBox. `integer_variables` lists zero-based
///   integer coordinates. The magnitude of each admissible integer must be below 2**52.
///   `initial_design` supplies one vector or a matrix of rows toward `n_startup` (10).
/// - `objective(point)` returns a scalar and optional `constraints(point)` returns
///   ConstraintResiduals. With `vectorized=True`, each receives a matrix and returns one reply per row.
///   The tolerance vectors set physical feasibility limits. With constraints, `nonfinite_policy`
///   accepts "error" or "reject". Set `options.evaluation` to include constraint terms in the merit.
/// - In `options`, `gamma` (0.2) sets the best fraction in [0.1, 0.25]. `multivariate` (True)
///   selects joint sampling. Set `n_candidates` (64), `retain_candidates` (True) and `seed` (0).
///   `max_iterations` limits trials. `max_evaluations` limits combined objective and constraint rows.
/// - `progress(iteration)` receives each trial even with `retain_history=False`. Return True to stop.
///
/// Returns the best observation, its residuals, finite training data, counts and selected history.
/// A budget stop gives no optimality certificate. Invalid inputs raise ValueError or TypeError.
/// Callback exceptions propagate.
#[pyfunction(name = "tree_parzen_estimator", signature = (objective, bounds, *, initial_design=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The search exposes separate design, constraint, progress and vectorization keywords."
)]
fn py_tree_parzen_estimator<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    initial_design: Option<RealArrayDyn>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve_global(
        py,
        objective,
        initial_design,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        parzen_options_from_python,
        |py, step, _| point_records::record(py, step, &[]),
        |problem, settings, progress| {
            problem.integer_variables = integer_variables.unwrap_or_default();
            tree_parzen_estimator(problem, settings, progress)
        },
        |py, result, _| result_to_python(py, result),
    )
}

/// Minimize scalar merit using expected improvement under a regression forest.
///
/// The mean and spread of the tree predictions rank random candidates and local probes.
/// Periodic random trials explore without a model and have no prediction.
///
/// - `bounds` accepts finite PointBounds or DesignBox. `integer_variables` lists zero-based
///   integer coordinates. `initial_design` supplies one vector or a matrix of starting rows.
///   Sampling fills the remaining `initial_evaluations` (10).
/// - `objective(point)` returns a scalar and optional `constraints(point)` returns
///   ConstraintResiduals. With `vectorized=True`, each receives a matrix and returns one reply per row.
///   The tolerance vectors set physical feasibility limits. With constraints, `nonfinite_policy`
///   accepts "error" or "reject". Set `options.evaluation` to include constraint terms in the merit.
/// - In `options`, set `n_trees` (16), `random_candidates` (128), `local_starts` (5),
///   `local_steps` (8), `random_interval` (5) and `seed` (0).
///   `max_iterations` limits trials. `max_evaluations` limits combined objective and constraint rows.
/// - `progress(iteration)` receives each trial even with `retain_history=False`. Return True to stop.
///
/// Returns the best observation, its residuals, finite training data, counts and selected history.
/// A budget stop gives no optimality certificate. Invalid inputs raise ValueError or TypeError.
/// Callback exceptions propagate.
#[pyfunction(name = "random_forest_optimization", signature = (objective, bounds, *, initial_design=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The search exposes separate design, constraint, progress and vectorization keywords."
)]
fn py_random_forest_optimization<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    initial_design: Option<RealArrayDyn>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve_global(
        py,
        objective,
        initial_design,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        progress,
        vectorized,
        forest_options_from_python,
        |py, step, _| point_records::record(py, step, &[]),
        |problem, settings, progress| {
            problem.integer_variables = integer_variables.unwrap_or_default();
            random_forest_optimization(problem, settings, progress)
        },
        |py, result, _| result_to_python(py, result),
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_radial_basis_optimization, module)?)?;
    module.add_function(wrap_pyfunction!(py_tree_parzen_estimator, module)?)?;
    module.add_function(wrap_pyfunction!(py_random_forest_optimization, module)?)
}
