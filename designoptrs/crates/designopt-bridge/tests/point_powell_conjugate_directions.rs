//! Verify signed steps and Powell's nested line evidence through the public bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

fn vector(x: f64) -> Value {
    Value::real_array(vec![1], vec![x]).unwrap()
}

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.field(name).unwrap().unwrap()
}

enum Model {
    Square,
    Constraint,
}
impl HostCallback for Model {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1[0];
        Ok(match self {
            Self::Square => Value::Real(x * x),
            Self::Constraint => Value::List(vec![
                vector(x - 1.),
                Value::real_array(vec![0], vec![]).unwrap(),
            ]),
        })
    }
}

/// A reverse step must survive conversion through the public operation.
#[test]
fn signed_line_returns_a_negative_step() {
    let registry = Registry::standard();
    let result = registry
        .call(
            "brent_search",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Model::Square)),
                    vector(1.),
                    vector(1.),
                    Value::Real(1.),
                ],
                vec![("minimum_step".into(), Value::Real(-2.))],
            ),
        )
        .unwrap()
        .value;
    assert!(field(&result, "interval_converged").as_bool().unwrap());
    assert!((field(&result, "step_size").as_real().unwrap() + 1.).abs() < 1e-8);
    assert!(matches!(field(&result, "accepted_evaluation"), Value::None));
}

/// Turning off trial history must keep the original constraint objects on accepted lines.
#[test]
fn nested_line_retains_the_accepted_residuals() {
    let registry = Registry::standard();
    let domain = registry
        .new_object(
            "PointBounds",
            &arguments(vec![vector(-2.), vector(2.)], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("max_iterations".into(), Value::UInt(1)),
        (
            "line_search".into(),
            Value::Record(vec![("retain_history".into(), Value::Bool(false))]),
        ),
    ]);
    let result = registry
        .call(
            "powell_conjugate_directions",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Model::Square)),
                    vector(1.),
                    Value::Object(domain),
                ],
                vec![
                    (
                        "constraints".into(),
                        Value::Callback(CallbackCell::new(Model::Constraint)),
                    ),
                    ("options".into(), options),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "max_iterations"
    );
    assert!(matches!(
        field(&result, "final_constraints"),
        Value::Object(_)
    ));
    let cycle = &field(&result, "history").as_list().unwrap()[0];
    assert_eq!(
        field(cycle, "directions").as_real_array().unwrap().0,
        &[1, 1]
    );
    let line = &field(cycle, "line_searches").as_list().unwrap()[0];
    assert!(field(line, "iterations").as_list().unwrap().is_empty());
    assert!(matches!(
        field(field(line, "accepted_evaluation"), "constraints"),
        Value::Object(_)
    ));
}
