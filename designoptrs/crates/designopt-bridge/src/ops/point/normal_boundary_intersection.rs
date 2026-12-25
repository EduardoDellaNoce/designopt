//! Expose a normal boundary intersection through the shared scalarized problem handle.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{FromValue, add, p};
use crate::{Args, BridgeResult, CallContext, ObjectCell, ParamKind as K, Registry, Value};
use designopt_point::normal_boundary_intersection_problem;
use ndarray::{Array1, Array2};

fn intersection(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let payoff_table = Array2::read(args.required("payoff_table")?)?;
    let beta = Array1::read(args.required("beta")?)?;
    let problem = normal_boundary_intersection_problem(payoff_table.view(), beta.view())?;
    Ok(Value::Object(ObjectCell::new("ScalarizedProblem", problem)))
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "normal_boundary_intersection_problem",
        const { &[p("payoff_table", K::RealArray), p("beta", K::RealArray)] },
        "Build a ScalarizedProblem that minimizes -t on a line through the payoff hull. Supply one finite payoff row per minimized objective and nonnegative simplex weights beta. Even an exact intersection can be dominated.",
        intersection,
    );
}
