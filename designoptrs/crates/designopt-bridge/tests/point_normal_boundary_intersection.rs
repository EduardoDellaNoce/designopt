//! Check payoff rows, simplex weights and scalar evaluation through the bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

fn args(positional: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(positional))])
}

fn vector(values: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![values.len()],
        data: values.to_vec(),
    }
}

struct Quadratics;

impl HostCallback for Quadratics {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, values) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, &[1]);
        let x = values[0];
        Ok(vector(&[x * x, (1. - x).powi(2)]))
    }
}

/// Each callback receives only the original coordinate. The extra coordinate controls the line.
#[test]
fn intersection_preserves_payoff_row_order() -> BridgeResult<()> {
    let registry = Registry::standard();
    let payoff = Value::RealArray {
        shape: vec![2, 2],
        data: vec![0., 1., 1., 0.],
    };
    let make = |beta: &[f64]| {
        registry.call(
            "normal_boundary_intersection_problem",
            &args(vec![payoff.clone(), vector(beta)]),
        )
    };
    assert!(make(&[0.75, 0.75]).is_err());
    let scalar = make(&[0.25, 0.75])?.value;
    let bounds = registry
        .new_object("PointBounds", &args(vec![vector(&[0.]), vector(&[1.])]))?
        .object;
    let points = Value::RealArray {
        shape: vec![2, 2],
        data: vec![0.75, 0.1875, 0.5, 0.],
    };
    let values = registry
        .call_method(
            scalar.as_object()?,
            "evaluate",
            &args(vec![
                Value::Callback(CallbackCell::new(Quadratics)),
                vector(&[0.5]),
                Value::Object(bounds),
                points,
            ]),
        )?
        .value;
    let scores = values.field("objective")?.unwrap().as_real_array()?;
    assert_eq!(scores.1, &[-0.1875, 0.]);
    let residuals = values.field("equality")?.unwrap().as_real_array()?;
    assert_eq!(residuals.0, &[2, 2]);
    assert_eq!(residuals.1, &[0., 0., -0.5, 0.]);
    Ok(())
}
