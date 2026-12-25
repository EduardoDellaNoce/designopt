//! Read local solver settings and retain each start with its native solve evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{BridgeError, BridgeResult, Value};
use designopt_point::LocalRunRecord;
use designopt_point::workflow::PointSolver;
use std::rc::Rc;

value_record!(LocalRunRecord {
    start,
    result,
    counts
});

/// Read the nested fields after the outer solver has checked its option keys.
fn read_solver(
    record: Option<&Value>,
    default_name: Option<&str>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<Option<PointSolver>> {
    let field = |key| match record {
        None | Some(Value::None) => Ok(None),
        Some(record) => record.field(key),
    };
    let name = match field("local_solver")? {
        None => default_name,
        Some(Value::None) => None,
        Some(value) => Some(value.as_text()?),
    };
    let options = field("local_options")?.filter(|value| !matches!(value, Value::None));
    let Some(name) = name else {
        if options.is_some() {
            return Err(BridgeError::invalid("local_options requires local_solver"));
        }
        return Ok(None);
    };
    // Reject another outer method before its options can invoke this reader again.
    if !PointSolver::from_name(name).is_some_and(|solver| solver.is_local()) {
        return Err(BridgeError::invalid(format!(
            "local_solver must name a local scalar solver, got {name:?}"
        )));
    }
    super::workflow::point_solver(name, options, callbacks).map(Some)
}

/// Select the outer method's default solver when the caller omits its name.
pub(super) fn solver_from_value(
    record: Option<&Value>,
    default_name: &str,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<PointSolver> {
    read_solver(record, Some(default_name), callbacks)?
        .ok_or_else(|| BridgeError::invalid("local_solver is required"))
}

/// Keep local polishing disabled when the caller omits the solver.
pub(super) fn optional_solver_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<Option<Box<PointSolver>>> {
    Ok(read_solver(record, None, callbacks)?.map(Box::new))
}
