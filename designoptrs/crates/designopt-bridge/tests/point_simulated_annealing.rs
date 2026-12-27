//! Check outer and local status reporting through the bridge registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

struct Square;

impl HostCallback for Square {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point[0] * point[0]))
    }
}

/// A converged local solver cannot turn an exhausted annealing budget into success.
#[test]
fn local_success_stays_in_the_local_record() {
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
        ("local_solver".into(), Value::Text("nelder-mead".into())),
        ("block_size".into(), Value::UInt(1)),
        ("step_scale".into(), Value::Real(0.025)),
        ("max_iterations".into(), Value::UInt(1)),
    ]);
    let result = registry
        .call(
            "simulated_annealing",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Square)),
                        vector(1.0),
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
    assert!(!field(&result, "success").as_bool().unwrap());
    assert!(field(&result, "budget_exhausted").as_bool().unwrap());
    let run = &field(&result, "local_runs").as_list().unwrap()[0];
    let local = field(run, "result");
    assert_eq!(field(local, "status").as_text().unwrap(), "converged");
    assert!(field(local, "success").as_bool().unwrap());
    let total = |entry| field(field(entry, "counts"), "total").as_uint().unwrap();
    // The start, trial and outer check each use one objective row.
    assert_eq!(total(&result), total(run) + 3);
}
