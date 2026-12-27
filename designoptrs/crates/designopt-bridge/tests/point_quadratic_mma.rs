//! Check the quadratic option of the method of moving asymptotes (MMA).
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(data: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data: data.to_vec(),
    }
}

fn call(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

enum Channel {
    Objective,
    Inequality,
}

impl HostCallback for Channel {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1[0];
        Ok(match self {
            Self::Objective => Value::Real(-x),
            Self::Inequality => Value::List(vec![vector(&[x - 0.9]), vector(&[])]),
        })
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

/// The quadratic model -x + x² has its minimum at 0.5 and uses no reciprocal coefficients.
#[test]
fn quadratic_option_reaches_the_dual_solver() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &call(vec![vector(&[0.]), vector(&[1.])], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        (
            "common".into(),
            Value::Record(vec![("max_iterations".into(), Value::UInt(1))]),
        ),
        ("globalization".into(), Value::Text("conservative".into())),
        ("approximation".into(), Value::Text("quadratic".into())),
        ("raa0".into(), Value::Real(2.)),
    ]);
    let result = registry
        .call(
            "optimize_constrained",
            &call(
                vec![
                    Value::Text("mma".into()),
                    Value::Callback(CallbackCell::new(Channel::Objective)),
                    Value::Callback(CallbackCell::new(Channel::Inequality)),
                    vector(&[0.]),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    let history = field(&result, "history").as_list().unwrap();
    assert_eq!(history.len(), 1);
    let model = field(&history[0], "moving_asymptotes");
    let subproblem = field(&history[0], "approximation_result");
    assert!(matches!(field(model, "positive_coefficients"), Value::None));
    assert!(matches!(
        field(subproblem, "barrier_parameter"),
        Value::None
    ));
    assert!((field(subproblem, "point").as_real_array().unwrap().1[0] - 0.5).abs() < 1e-10);
    assert!(field(subproblem, "residual_norm").as_real().unwrap() <= 1e-7);
}
