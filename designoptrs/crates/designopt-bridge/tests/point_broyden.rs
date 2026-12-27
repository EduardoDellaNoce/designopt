//! Exercise Broyden's model and progress records through the public operation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

enum Linear {
    Residual,
    Jacobian,
    Stop,
}

impl HostCallback for Linear {
    fn call(&self, arguments: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let input = &arguments.as_list().unwrap()[0];
        Ok(match self {
            Self::Residual => {
                let (shape, x) = input.as_real_array().unwrap();
                assert_eq!(shape, [1]);
                Value::RealArray {
                    shape: vec![1],
                    data: vec![2.0 * x[0]],
                }
            }
            Self::Jacobian => Value::RealArray {
                shape: vec![1, 1],
                data: vec![2.0],
            },
            Self::Stop => {
                assert_eq!(field(input, "update").as_text().unwrap(), "bad");
                assert_eq!(field(input, "allowance").as_real().unwrap(), 0.25);
                Value::Bool(true)
            }
        })
    }
}

/// A stop at an exact root keeps the inverse and the observed residual.
#[test]
fn inverse_search_preserves_callback_stop() {
    let callback = |f| Value::Callback(CallbackCell::new(f));
    let options = Value::Record(vec![
        (
            "common".into(),
            Value::Record(vec![("max_iterations".into(), Value::UInt(1))]),
        ),
        ("update".into(), Value::Text("BAD".into())),
        ("initial_allowance".into(), Value::Real(0.25)),
    ]);
    let args = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                callback(Linear::Residual),
                Value::RealArray {
                    shape: vec![1],
                    data: vec![1.0],
                },
            ]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![
                ("jacobian".into(), callback(Linear::Jacobian)),
                ("progress".into(), callback(Linear::Stop)),
                ("options".into(), options),
            ]),
        ),
    ]);
    let result = Registry::standard().call("broyden", &args).unwrap().value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "stopped");
    assert!(!field(&result, "success").as_bool().unwrap());
    assert_eq!(field(&result, "residual_norm").as_real().unwrap(), 0.0);
    let search = &field(&result, "history").as_list().unwrap()[0];
    let (shape, model) = field(search, "model").as_real_array().unwrap();
    assert_eq!(shape, [1, 1]);
    assert_eq!(model, [0.5]);
    assert!(matches!(field(&result, "gradient_norm"), Value::None));
}
