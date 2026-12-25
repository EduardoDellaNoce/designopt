//! Expose the goal attainment and minimax transformations and fresh goal observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::point::PythonMultiObjective;
use super::point_bounds::extract_point_bounds;
use super::scalarized_pareto_front::PyScalarizedProblem;
use super::scalars::checked_extract;
use super::{RealArray1, native_error};
use designopt_point::goal_attainment as native;
use designopt_point::scalarized_pareto_front::VectorProblem;
use designopt_point::workflow::{SolveResult, SolverDetails};
use ndarray::{Axis, Slice};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Return a ScalarizedProblem that minimizes gamma subject to F(x) - goals <= gamma * weights.
///
/// Supply at least two finite upper goals and one finite weight per goal.
/// A zero weight fixes a limit. A negative weight tightens it as gamma increases.
/// Without a positive weight, any feasible problem is unbounded below.
/// Invalid lengths and nonfinite entries raise ValueError.
#[pyfunction]
fn goal_attainment_problem(
    goals: RealArray1,
    weights: RealArray1,
) -> PyResult<PyScalarizedProblem> {
    let inner = native::goal_attainment_problem(goals.as_array(), weights.as_array())
        .map_err(native_error)?;
    Ok(PyScalarizedProblem { inner })
}

/// Return a ScalarizedProblem that minimizes an upper bound t on all objectives.
///
/// The vector objective must return at least two finite values per design.
/// The last coordinate t is free and starts at zero.
#[pyfunction]
fn minimax_problem() -> PyScalarizedProblem {
    PyScalarizedProblem {
        inner: native::minimax_problem(),
    }
}

/// Observe which goals the returned design meets without a tolerance.
///
/// Supply the goal transformation, original vector objective, original bounds
/// and result of transformation.solve. With vectorized=True the objective
/// receives and returns a one-row matrix. This fresh observation runs outside
/// the solver budget and counts. Noisy objectives can give different values.
///
/// Return one Boolean per goal in objective order. A missing objective value or
/// an out-of-domain design gives None per goal without a callback. An invalid
/// transformation or design width raises ValueError. Callback exceptions propagate.
#[pyfunction(signature = (transformation, objective, bounds, result, *, vectorized=false))]
fn goal_outcomes<'py>(
    py: Python<'py>,
    transformation: &PyScalarizedProblem,
    objective: &Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    result: &Bound<'py, PyDict>,
    #[pyo3(from_py_with = checked_extract)] vectorized: bool,
) -> PyResult<Vec<Option<bool>>> {
    let point = result.as_any().get_item("point")?.extract::<RealArray1>()?;
    let mut observation = SolveResult::new(point.0, SolverDetails::Custom);
    observation.objective_value = checked_extract(&result.as_any().get_item("objective_value")?)?;
    let errors = RefCell::new(None);
    let mut callback = PythonMultiObjective {
        py,
        callable: objective,
        errors: &errors,
        vectorized,
    };
    // The observation needs only the returned design. The last coordinate is gamma.
    let x = observation.point.slice_axis(
        Axis(0),
        Slice::from(..observation.point.len().saturating_sub(1)),
    );
    let mut problem = VectorProblem::new(&mut callback, extract_point_bounds(bounds)?, x);
    let outcomes = native::goal_outcomes(&transformation.inner, &mut problem, &observation);
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    outcomes.map_err(native_error)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(goal_attainment_problem, module)?)?;
    module.add_function(wrap_pyfunction!(minimax_problem, module)?)?;
    module.add_function(wrap_pyfunction!(goal_outcomes, module)?)?;
    Ok(())
}
