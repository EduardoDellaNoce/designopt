//! Protect Subplex group indices and merit records at the bridge boundary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

struct Linear;

impl HostCallback for Linear {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point[0]))
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

/// The registry transmits the requested step and keeps the accepted decomposition.
#[test]
fn subplex_cycle_preserves_zero_based_groups_and_merit() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(0.0), vector(1.0)]),
            )]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("initial_step".into(), Value::Real(0.125)),
        ("max_iterations".into(), Value::UInt(1)),
        ("retain_evaluations".into(), Value::Bool(true)),
    ]);
    let result = registry
        .call(
            "subplex",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Linear)),
                        vector(0.0),
                        Value::Object(bounds),
                    ]),
                ),
                (
                    "keywords".into(),
                    Value::Record(vec![("options".into(), options)]),
                ),
            ]),
        )
        .unwrap()
        .value;
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "max_iterations"
    );
    let cycle = &field(&result, "history").as_list().unwrap()[0];
    let groups = field(cycle, "subspaces").as_list().unwrap();
    assert_eq!(groups[0].as_list().unwrap()[0].as_uint().unwrap(), 0);
    assert_eq!(field(cycle, "step_norm").as_real().unwrap(), 0.03125);
    assert_eq!(
        field(field(cycle, "evaluation"), "objective")
            .as_real()
            .unwrap(),
        0.0
    );
}
