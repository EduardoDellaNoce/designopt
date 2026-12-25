//! Bind normal boundary intersections to the shared scalarized problem class.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::scalarized_pareto_front::PyScalarizedProblem;
use super::{RealArray1, RealArray2, native_error};
use pyo3::prelude::*;

/// Build a ScalarizedProblem that minimizes -t along one line through the payoff hull.
///
/// Row i of the finite square payoff_table holds all values from minimizing objective i.
/// Supply at least two rows and one weight in [0, 1] per row. The sum of beta must be
/// within 1e-12 of one. Invalid inputs raise ValueError. Identical rows or overflow
/// in the line calculation raise RuntimeError.
///
/// The transformation adds a free coordinate t and an equality for each objective.
/// Even an exact solution can be dominated. The scalarized_pareto_front driver
/// flags these results with dominated_by_archive.
#[pyfunction]
fn normal_boundary_intersection_problem(
    py: Python<'_>,
    payoff_table: RealArray2,
    beta: RealArray1,
) -> PyResult<PyScalarizedProblem> {
    let inner = py
        .detach(|| {
            designopt_point::normal_boundary_intersection_problem(
                payoff_table.as_array(),
                beta.as_array(),
            )
        })
        .map_err(native_error)?;
    Ok(PyScalarizedProblem { inner })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        normal_boundary_intersection_problem,
        module
    )?)?;
    Ok(())
}
