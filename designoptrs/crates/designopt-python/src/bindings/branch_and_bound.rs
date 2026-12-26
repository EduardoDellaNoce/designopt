//! Bind mixed-integer linear search and preserve its gap and cut evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::programming::PyLinearProgram;
use super::scalars::checked_extract;
use super::{native_error, point_records};
use designopt_point::branch_and_bound::{
    BranchAndBoundIteration, BranchAndBoundOptions, BranchAndBoundProgressCallback, Branching,
    Cuts, NodeSelection, branch_and_bound_with_progress,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Keep omitted settings at their native defaults. Parse each choice by its native name.
pub(super) fn read_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<BranchAndBoundOptions> {
    let mut options = BranchAndBoundOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name = key.extract::<String>()?;
        match name.as_str() {
            "node_selection" => {
                let text: String = checked_extract(&value)?;
                options.node_selection = NodeSelection::from_name(&text).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        &name,
                        &text,
                        &NodeSelection::ALL.map(NodeSelection::as_str),
                    ))
                })?;
            }
            "branching" => {
                let text: String = checked_extract(&value)?;
                options.branching = Branching::from_name(&text).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        &name,
                        &text,
                        &Branching::ALL.map(Branching::as_str),
                    ))
                })?;
            }
            "cuts" => {
                let text: String = checked_extract(&value)?;
                options.cuts = Cuts::from_name(&text).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        &name,
                        &text,
                        &Cuts::ALL.map(Cuts::as_str),
                    ))
                })?;
            }
            "cut_rounds" => options.cut_rounds = checked_extract(&value)?,
            "absolute_gap" => options.absolute_gap = checked_extract(&value)?,
            "relative_gap" => options.relative_gap = checked_extract(&value)?,
            "max_nodes" => options.max_nodes = checked_extract(&value)?,
            "max_pivots" => options.max_pivots = checked_extract(&value)?,
            "integrality_tolerance" => options.integrality_tolerance = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown BranchAndBoundOptions option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Minimize a linear program with integer variables by branch-and-bound.
///
/// The LinearProgram must declare integer_variables. The options dictionary sets
/// node_selection ('best-bound' or 'depth-first') and branching ('most-fractional'
/// or 'pseudo-costs'). The first choice in each pair is the default. Set cuts
/// to 'gomory' to try up to cut_rounds cuts per node (default 5). The default
/// 'none' uses branching alone. Cuts can save nodes at the cost of more solves.
///
/// max_nodes defaults to 10000 and max_pivots to 1000 per relaxation.
/// integrality_tolerance in [0, 0.5) controls when to try fixing integer values.
/// It defaults to 1e-9, as do the finite nonnegative absolute_gap and relative_gap.
/// Either gap can close the search. Larger gaps allow earlier stops with weaker bounds.
/// Counts are nonnegative. history_stride is positive (default 1). history_limit
/// defaults to None and zero drops history. True from progress(node) stops the
/// search after a node, independently of history retention.
///
/// Return a dictionary with the incumbent, bounds, gap, cut counts and node history.
/// Without a checked incumbent, objective_value is None and point is the initial design.
/// Invalid options or a missing integer declaration raise ValueError or TypeError.
#[pyfunction(signature = (program, *, options=None, progress=None))]
fn branch_and_bound<'py>(
    py: Python<'py>,
    program: &PyLinearProgram,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = read_options(options)?;
    if progress.is_some_and(|callback| !callback.is_callable()) {
        return Err(PyTypeError::new_err("progress must be callable"));
    }
    let mut failure = None;
    let mut observe = |step: &BranchAndBoundIteration| {
        let response = point_records::record(py, step, &[])
            .and_then(|record| progress.expect("supplied progress").call1((record,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match response {
            Ok(stop) => stop,
            Err(error) => {
                failure = Some(error);
                true
            }
        }
    };
    let observer = progress.map(|_| &mut observe as &mut BranchAndBoundProgressCallback<'_>);
    let result = branch_and_bound_with_progress(&program.inner, &settings, observer);
    if let Some(error) = failure {
        return Err(error);
    }
    point_records::record(py, &result.map_err(native_error)?, &[])
}

/// Register the direct mixed-integer linear solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(branch_and_bound, module)?)
}
