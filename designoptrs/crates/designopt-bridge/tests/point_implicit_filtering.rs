//! Check the implicit filtering callback and evidence shapes through the bridge registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(data: Vec<f64>) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data,
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

struct Sphere;

impl HostCallback for Sphere {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, [points.len(), 1]);
        Ok(vector(points.iter().map(|x| x * x).collect()))
    }
}

/// A whole vectorized stencil uses one batch and keeps the probe matrix in the result.
#[test]
fn registry_exposes_stencil_evidence() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(vec![-1.0]), vector(vec![1.0])]),
            )]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("initial_scale".into(), Value::Real(0.25)),
        ("minimum_scale".into(), Value::Real(0.25)),
        ("retain_stencil".into(), Value::Bool(true)),
    ]);
    let result = registry
        .call(
            "implicit_filtering",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Sphere)),
                        vector(vec![0.0]),
                        Value::Object(bounds),
                    ]),
                ),
                (
                    "keywords".into(),
                    Value::Record(vec![
                        ("options".into(), options),
                        ("vectorized".into(), Value::Bool(true)),
                    ]),
                ),
            ]),
        )
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "converged");
    let counts = field(&result, "counts");
    assert_eq!(field(counts, "objective_batches").as_uint().unwrap(), 2);
    assert_eq!(field(counts, "objective").as_uint().unwrap(), 3);
    let record = &field(&result, "history").as_list().unwrap()[0];
    assert!(field(record, "stencil_failure").as_bool().unwrap());
    let (shape, data) = field(record, "stencil_points").as_real_array().unwrap();
    assert_eq!(shape, [2, 1]);
    assert_eq!(data, [-0.5, 0.5]);
}
