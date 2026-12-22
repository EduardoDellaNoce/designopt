//! Diagonal covariance evidence through the point optimization bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Squared distance to the origin.
struct Sphere;

impl HostCallback for Sphere {
    /// Evaluate one design received from the bridge.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point.iter().map(|x| x * x).sum()))
    }
}

/// Build a two-coordinate design or box face.
fn pair(value: f64) -> Value {
    Value::RealArray {
        shape: vec![2],
        data: vec![value; 2],
    }
}

/// Pack positional arguments and keyword options for the foreign interface.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// The bridge preserves the rank of the starting and updated covariance.
#[test]
fn diagonal_covariance_reaches_the_generation_record() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![pair(-1.), pair(1.)], vec![]))
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("max_iterations".into(), Value::UInt(1)),
        ("covariance".into(), Value::Text("diagonal".into())),
    ]);
    let output = registry
        .call(
            "covariance_matrix_adaptation",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Sphere)),
                    pair(0.5),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    let record = &output.field("history").unwrap().unwrap().as_list().unwrap()[0];
    let details = record.field("details").unwrap().unwrap();
    for key in ["starting_covariance", "covariance"] {
        let (shape, values) = details
            .field(key)
            .unwrap()
            .unwrap()
            .as_real_array()
            .unwrap();
        assert_eq!(shape, &[2]);
        assert!(values.iter().all(|v| *v > 0.));
    }
}
