//! Bind goal attainment and minimax to the shared scalarized problem handle.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{
    Callbacks, FromValue, HostMultiObjective, ToValue, add, bounds, field, k, p, vectorized,
};
use crate::{Args, BridgeResult, CallContext, ObjectCell, ParamKind as K, Registry, Value};
use designopt_point::goal_attainment as native;
use designopt_point::scalarized_pareto_front::{ScalarizedProblem, VectorProblem};
use designopt_point::workflow::{SolveResult, SolverDetails};
use ndarray::{Array1, Axis, Slice};

fn goal_attainment_problem(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let goals = Array1::read(args.required("goals")?)?;
    let weights = Array1::read(args.required("weights")?)?;
    Ok(Value::Object(ObjectCell::new(
        "ScalarizedProblem",
        native::goal_attainment_problem(goals.view(), weights.view())?,
    )))
}

fn minimax_problem(_: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "ScalarizedProblem",
        native::minimax_problem(),
    )))
}

fn goal_outcomes(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let transformation = args
        .required("transformation")?
        .as_object()?
        .with::<ScalarizedProblem, _>(|model| Ok(model.clone()))?;
    let record = args.required("result")?;
    let point = Array1::read(field(record, "point")?)?;
    let mut result = SolveResult::new(point, SolverDetails::Custom);
    result.objective_value = Option::<f64>::read(field(record, "objective_value")?)?;
    let callbacks = Callbacks::new(context);
    let mut objective = HostMultiObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized: vectorized(args)?,
    };
    // The observation needs only the returned design. The last coordinate is gamma.
    let x = result
        .point
        .slice_axis(Axis(0), Slice::from(..result.point.len().saturating_sub(1)));
    let mut problem = VectorProblem::new(&mut objective, bounds(args.required("bounds")?)?, x);
    let outcomes = native::goal_outcomes(&transformation, &mut problem, &result);
    Ok(callbacks.finish(outcomes)?.value())
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "goal_attainment_problem",
        const { &[p("goals", K::RealArray), p("weights", K::RealArray)] },
        "Return a ScalarizedProblem minimizing gamma subject to F(x) - goals <= gamma * weights. Supply at least two finite goals and one finite weight per goal. A zero weight fixes a limit. A negative weight tightens it as gamma increases.",
        goal_attainment_problem,
    );
    add(
        registry,
        "minimax_problem",
        &[],
        "Return a ScalarizedProblem minimizing the last coordinate t subject to F(x) <= t. The vector objective must return at least two finite values per design.",
        minimax_problem,
    );
    add(
        registry,
        "goal_outcomes",
        const {
            &[
                p("transformation", K::Object),
                p("objective", K::Callback),
                p("bounds", K::Object),
                p("result", K::Record),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Supply the goal transformation, original vector objective, original bounds and scalar solve result. Return one Boolean per goal for F(x) <= goals, without tolerance. A missing objective value or out-of-domain design gives None per goal. Otherwise a fresh observation runs outside the solver budget and can differ for noisy callbacks. With vectorized=True the callback receives and returns a one-row matrix.",
        goal_outcomes,
    );
}
