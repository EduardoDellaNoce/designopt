//! Exercise the gradient projection options and evidence through the shared constrained operation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

struct Decreasing;

impl HostCallback for Decreasing {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1[0];
        Ok(Value::Real(-x))
    }
}

/// A short first step leaves the lower bound. The upper bound must have a positive multiplier.
#[test]
fn bound_only_projection_keeps_the_accepted_step_and_multiplier() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &arguments(vec![vector(0.), vector(1.)], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("initial_step".into(), Value::Real(0.5)),
        ("retain_evaluations".into(), Value::Bool(false)),
    ]);
    let result = registry
        .call(
            "optimize_constrained",
            &arguments(
                vec![
                    Value::Text("gradient-projection".into()),
                    Value::Callback(CallbackCell::new(Decreasing)),
                    Value::None,
                    vector(0.),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    assert!(field(&result, "success").as_bool().unwrap());
    let history = field(&result, "history").as_list().unwrap();
    let step = field(&history[0], "gradient_projection");
    assert_eq!(field(step, "step_length").as_real().unwrap(), 0.5);
    assert_eq!(field(step, "released").as_usize().unwrap(), 1);
    assert!(matches!(field(step, "evaluation"), Value::None));
    let upper = field(field(&result, "kkt"), "upper_multipliers")
        .as_real_array()
        .unwrap();
    assert_eq!(upper.0, &[1]);
    assert!((upper.1[0] - 1.).abs() < 1e-10);
    assert!(
        field(field(&result, "stationarity_evidence"), "stationary")
            .as_bool()
            .unwrap()
    );
}
