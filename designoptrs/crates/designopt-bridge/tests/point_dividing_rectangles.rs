//! Check DIRECT selection and gap evidence through the foreign registry.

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

struct Linear;

impl HostCallback for Linear {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, [points.len(), 1]);
        Ok(vector(points.to_vec()))
    }
}

/// DIRECT-L uses the longest normalized side for selection and the physical radius for the gap.
#[test]
fn registry_returns_physical_gap_and_selected_sizes() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(vec![0.0]), vector(vec![6.0])]),
            )]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("locally_biased".into(), Value::Bool(true)),
        ("retain_trials".into(), Value::Bool(true)),
        ("lipschitz_constant".into(), Value::Real(1.0)),
        ("gap_tolerance".into(), Value::Real(1.0)),
        ("max_evaluations".into(), Value::UInt(3)),
    ]);
    let result = registry
        .call(
            "dividing_rectangles",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Linear)),
                        Value::Object(bounds),
                    ]),
                ),
                (
                    "keywords".into(),
                    Value::Record(vec![
                        ("vectorized".into(), Value::Bool(true)),
                        ("options".into(), options),
                    ]),
                ),
            ]),
        )
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "optimal");
    assert_eq!(field(&result, "gap").as_real().unwrap(), 1.0);
    assert_eq!(field(&result, "lower_bound").as_real().unwrap(), 0.0);
    let counts = field(&result, "counts");
    assert_eq!(field(counts, "objective_batches").as_uint().unwrap(), 2);
    assert_eq!(field(counts, "objective").as_uint().unwrap(), 3);
    let record = &field(&result, "history").as_list().unwrap()[0];
    assert_eq!(
        field(record, "potentially_optimal_sizes")
            .as_real_array()
            .unwrap()
            .1,
        [1.0]
    );
    let (shape, points) = field(record, "trial_points").as_real_array().unwrap();
    assert_eq!(shape, [2, 1]);
    assert_eq!(points, [1.0, 5.0]);
}
