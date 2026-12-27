//! Check that the host sees the local solve and the independent endpoint score.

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

/// A two-row budget admits one local observation and reserves one outer score.
#[test]
fn vectorized_search_preserves_local_counts_at_the_cap() {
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
    let options = Value::Record(vec![("max_evaluations".into(), Value::UInt(2))]);
    let result = registry
        .call(
            "basin_hopping",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Sphere)),
                        vector(vec![0.5]),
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
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "max_evaluations"
    );
    assert_eq!(field(&result, "objective_value").as_real().unwrap(), 0.25);
    assert_eq!(
        field(field(&result, "counts"), "objective")
            .as_uint()
            .unwrap(),
        2
    );
    assert_eq!(field(&result, "best_run_index").as_uint().unwrap(), 0);
    let runs = field(&result, "local_runs").as_list().unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(
        field(field(&runs[0], "counts"), "objective")
            .as_uint()
            .unwrap(),
        1
    );
    let local = field(field(&result, "best_run"), "result");
    assert_eq!(field(local, "status").as_text().unwrap(), "max_evaluations");
}
