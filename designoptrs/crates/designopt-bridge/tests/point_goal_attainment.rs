//! Check the goal and minimax handles and a separate goal observation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

fn args(positional: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(positional))])
}

fn vector(xs: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![xs.len()],
        data: xs.to_vec(),
    }
}

struct Opposed;

impl HostCallback for Opposed {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, [1]);
        Ok(vector(&[point[0], 1.0 - point[0], 0.25, 0.125]))
    }
}

/// A negative-weight goal can be missed even when the transformed result is feasible.
#[test]
fn goal_outcomes_use_the_original_design() -> BridgeResult<()> {
    let registry = Registry::standard();
    let bounds = Value::Object(
        registry
            .new_object("PointBounds", &args(vec![vector(&[0.0]), vector(&[1.0])]))?
            .object,
    );
    let objective = Value::Callback(CallbackCell::new(Opposed));
    let goals = registry
        .call(
            "goal_attainment_problem",
            &args(vec![
                vector(&[1.0, 1.0, 0.25, 0.0]),
                vector(&[1.0, 1.0, 0.0, -1.0]),
            ]),
        )?
        .value;
    let result = registry
        .call_method(
            goals.as_object()?,
            "solve",
            &args(vec![objective.clone(), vector(&[0.2]), bounds.clone()]),
        )?
        .value;
    assert!(result.field("feasible")?.unwrap().as_bool()?);
    let observe = |transform| {
        registry.call(
            "goal_outcomes",
            &args(vec![
                transform,
                objective.clone(),
                bounds.clone(),
                result.clone(),
            ]),
        )
    };
    let outcomes = observe(goals)?.value;
    let met = outcomes
        .as_list()?
        .iter()
        .map(Value::as_bool)
        .collect::<BridgeResult<Vec<_>>>()?;
    assert_eq!(met, [true, true, true, false]);
    let minimax = registry.call("minimax_problem", &args(vec![]))?.value;
    assert!(observe(minimax).is_err());
    Ok(())
}
