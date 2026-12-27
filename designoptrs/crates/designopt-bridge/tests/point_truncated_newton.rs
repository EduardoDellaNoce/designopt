//! Route analytic products and Wolfe evidence through the truncated Newton operation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(value: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![value],
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(key, value)| (key.into(), value))
                    .collect(),
            ),
        ),
    ])
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

enum Quadratic {
    Value,
    Gradient,
    Product,
}

impl HostCallback for Quadratic {
    fn call(&self, arguments: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let args = arguments.as_list().unwrap();
        let x = args[0].as_real_array().unwrap().1[0];
        Ok(match self {
            Self::Value => Value::Real(x * x),
            Self::Gradient => vector(2. * x),
            Self::Product => vector(2. * args[1].as_real_array().unwrap().1[0]),
        })
    }
}

/// A diagonal solve uses two products and the Wolfe trial supplies the final gradient.
#[test]
fn product_and_wolfe_evidence() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &arguments(vec![vector(-2.), vector(2.)], vec![]),
        )
        .unwrap()
        .object;
    let callback = |operation| Value::Callback(CallbackCell::new(operation));
    let options = Value::Record(vec![
        ("max_iterations".into(), Value::UInt(1)),
        ("forcing".into(), Value::Text("quadratic".into())),
        ("preconditioner".into(), Value::Text("diagonal".into())),
        (
            "first_derivative_stencil".into(),
            Value::Text("two-point".into()),
        ),
        (
            "line_search".into(),
            Value::Record(vec![(
                "kind".into(),
                Value::Text("strong-wolfe-search".into()),
            )]),
        ),
    ]);
    let result = registry
        .call(
            "truncated_newton",
            &arguments(
                vec![
                    callback(Quadratic::Value),
                    vector(1.),
                    Value::Object(bounds),
                ],
                vec![
                    ("options", options),
                    ("gradient", callback(Quadratic::Gradient)),
                    ("hessian_vector_function", callback(Quadratic::Product)),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "converged");
    assert_eq!(
        field(field(&result, "counts"), "gradient")
            .as_uint()
            .unwrap(),
        2
    );
    let step = &field(&result, "history").as_list().unwrap()[0];
    assert_eq!(field(step, "inner_exit").as_text().unwrap(), "residual");
    assert_eq!(field(step, "hessian_vector_products").as_uint().unwrap(), 2);
    assert_eq!(
        field(field(step, "line_search"), "acceptance_condition")
            .as_text()
            .unwrap(),
        "strong-wolfe"
    );
    assert_eq!(
        field(field(step, "evaluation"), "point")
            .as_real_array()
            .unwrap()
            .1,
        &[0.]
    );
}
