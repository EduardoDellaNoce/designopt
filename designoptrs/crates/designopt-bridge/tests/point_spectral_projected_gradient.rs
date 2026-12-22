//! Protect spectral option routing and nested search evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![x.len()],
        data: x.to_vec(),
    }
}

fn field<'a>(record: &'a Value, key: &str) -> &'a Value {
    record.field(key).unwrap().unwrap()
}

enum Quadratic {
    Value,
    Gradient,
}

impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, x) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(match self {
            Self::Value => Value::Real(0.5 * x[0].powi(2) + 3. * x[1].powi(2)),
            Self::Gradient => vector(&[x[0], 6. * x[1]]),
        })
    }
}

/// A second spectral fit must use the requested rule after thinning to one record.
#[test]
fn bb2_reaches_the_bridge_history() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(&[-20.; 2]), vector(&[20.; 2])]),
            )]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("spectral_step".into(), Value::Text("bb2".into())),
        ("max_iterations".into(), Value::UInt(2)),
        ("history_limit".into(), Value::UInt(1)),
    ]);
    let result = registry
        .call(
            "spectral_projected_gradient",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Quadratic::Value)),
                        vector(&[10., 1.]),
                        Value::Object(bounds),
                    ]),
                ),
                (
                    "keywords".into(),
                    Value::Record(vec![
                        ("options".into(), options),
                        (
                            "gradient".into(),
                            Value::Callback(CallbackCell::new(Quadratic::Gradient)),
                        ),
                    ]),
                ),
            ]),
        )
        .unwrap()
        .value;
    let history = field(&result, "history").as_list().unwrap();
    assert_eq!(history.len(), 1);
    let step = &history[0];
    assert_eq!(field(step, "reference_value").as_real().unwrap(), 53.);
    assert_eq!(field(step, "spectral_step").as_real().unwrap(), 79. / 349.);
    let search = field(step, "line_search");
    assert_eq!(field(search, "n_evaluations").as_uint().unwrap(), 1);
    let accepted = field(search, "accepted_evaluation");
    assert_eq!(
        field(accepted, "point").as_real_array().unwrap(),
        field(&result, "point").as_real_array().unwrap()
    );
}
