//! Route Davidon-Fletcher-Powell (DFP) inputs through the foreign language bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

fn vector(x: f64, y: f64) -> Value {
    Value::RealArray {
        shape: vec![2],
        data: vec![x, y],
    }
}

/// A direct update returns both the matrix and its acceptance flag.
#[test]
fn dfp_operation_returns_the_secant_matrix() {
    let identity = Value::RealArray {
        shape: vec![2, 2],
        data: vec![1., 0., 0., 1.],
    };
    let input = arguments(
        vec![identity, vector(1., 1.), vector(0., 1.)],
        vec![("form".into(), Value::Text("rank-two".into()))],
    );
    let response = Registry::standard()
        .call("dfp_inverse_update", &input)
        .unwrap();
    let output = response.value.as_list().unwrap();
    assert!(output[1].as_bool().unwrap());
    assert_eq!(output[0].as_real_array().unwrap().1, &[2., 1., 1., 1.]);
}

struct Quadratic;
impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, x) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(0.5 * x[0].powi(2) + x[1].powi(2)))
    }
}

/// Selecting DFP changes the second matrix in the solver history.
#[test]
fn solver_uses_the_selected_update() {
    let registry = Registry::standard();
    let domain = arguments(vec![vector(-3., -3.), vector(3., 3.)], vec![]);
    let bounds = registry.new_object("PointBounds", &domain).unwrap().object;
    let options = Value::Record(vec![
        ("max_iterations".into(), Value::UInt(2)),
        ("update".into(), Value::Text("dfp".into())),
        ("inverse_update_form".into(), Value::Text("product".into())),
    ]);
    let input = arguments(
        vec![
            Value::Text("quasi-newton".into()),
            Value::Callback(CallbackCell::new(Quadratic)),
            vector(2., 1.),
            Value::Object(bounds),
        ],
        vec![("options".into(), options)],
    );
    let output = registry.call("optimize_gradient", &input).unwrap();
    let history = output
        .value
        .field("history")
        .unwrap()
        .unwrap()
        .as_list()
        .unwrap();
    let matrix = history[1]
        .field("inverse_hessian")
        .unwrap()
        .unwrap()
        .as_real_array()
        .unwrap()
        .1;
    // The first step follows (-2, -2) up to finite-difference rounding.
    assert!((matrix[0] - 17. / 15.).abs() < 1e-8);
}
