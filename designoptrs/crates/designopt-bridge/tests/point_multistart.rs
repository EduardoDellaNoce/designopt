//! Check multistart screening and nested solver records through the bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

struct Quadratic;

impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point[0].powi(2)))
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

/// Repeated starts keep their own results even when their endpoints merge.
#[test]
fn multistart_preserves_local_results_and_candidate_indices() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(-2.0), vector(2.0)]),
            )]),
        )
        .unwrap()
        .object;
    let samples = Value::RealArray {
        shape: vec![5, 1],
        data: vec![-1.5, -1.0, 1.0, 1.5, -1.0],
    };
    let local_options = Value::Record(vec![
        ("initial_step".into(), Value::Real(0.0625)),
        ("max_iterations".into(), Value::UInt(0)),
    ]);
    let options = Value::Record(vec![
        ("start_selection".into(), Value::Text("mlsl".into())),
        ("batch_size".into(), Value::UInt(5)),
        ("sigma".into(), Value::Real(1.0)),
        ("max_iterations".into(), Value::UInt(1)),
        ("local_options".into(), local_options),
    ]);
    let result = registry
        .call(
            "multistart",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Quadratic)),
                        samples,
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
    let runs = field(&result, "local_runs").as_list().unwrap();
    assert_eq!(runs.len(), 3);
    let local = field(&runs[0], "result");
    assert_eq!(field(local, "status").as_text().unwrap(), "max_iterations");
    assert_eq!(field(local, "objective_value").as_real().unwrap(), 0.5625);
    let indices = field(&result, "candidate_indices").as_list().unwrap();
    assert_eq!(indices.len(), 2);
    assert_eq!(indices[0].as_uint().unwrap(), 0);
    assert_eq!(indices[1].as_uint().unwrap(), 1);
}
