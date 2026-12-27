//! Composite design rows, progress records and proximal operators through the public bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(keywords.into_iter().map(|(k, v)| (k.into(), v)).collect()),
        ),
    ])
}

fn vector(data: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data: data.to_vec(),
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

enum Model {
    Smooth,
    Gradient,
    Prox,
    Term,
    Progress,
}

impl HostCallback for Model {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let args = args.as_list().unwrap();
        if matches!(self, Self::Progress) {
            assert_eq!(field(&args[0], "mapping_norm").as_real().unwrap(), 0.);
            return Ok(Value::Bool(true));
        }
        let (shape, data) = args[0].as_real_array().unwrap();
        assert_eq!(shape, [1, 1]);
        let x = data[0];
        let value = match self {
            Self::Smooth => vector(&[0.5 * (x - 2.).powi(2)]),
            Self::Gradient => Value::RealArray {
                shape: vec![1, 1],
                data: vec![x - 2.],
            },
            Self::Prox => {
                let step = args[1].as_real().unwrap();
                Value::RealArray {
                    shape: vec![1, 1],
                    data: vec![(x.abs() - step).max(0.).copysign(x)],
                }
            }
            Self::Term => vector(&[x.abs()]),
            Self::Progress => unreachable!(),
        };
        Ok(value)
    }
}

/// A host stop at the optimum must preserve the mapping and the paired row counts.
#[test]
fn composite_callbacks_receive_rows_and_stop_before_convergence() {
    let registry = Registry::standard();
    let callback = |model| Value::Callback(CallbackCell::new(model));
    let result = registry
        .call(
            "proximal_gradient",
            &arguments(
                vec![
                    callback(Model::Smooth),
                    callback(Model::Gradient),
                    callback(Model::Prox),
                    callback(Model::Term),
                    vector(&[0.]),
                ],
                vec![
                    ("evaluation_budget", Value::UInt(4)),
                    (
                        "options",
                        Value::Record(vec![
                            ("initial_lipschitz".into(), Value::Real(0.25)),
                            ("acceleration".into(), Value::Text("none".into())),
                            ("retain_derivatives".into(), Value::Bool(false)),
                        ]),
                    ),
                    ("progress", callback(Model::Progress)),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "stopped");
    assert!(!field(&result, "success").as_bool().unwrap());
    assert_eq!(field(&result, "point").as_real_array().unwrap().1, [1.]);
    assert_eq!(
        field(field(&result, "counts"), "objective")
            .as_uint()
            .unwrap(),
        4
    );
    let first = &field(&result, "history").as_list().unwrap()[0];
    assert_eq!(field(first, "backtracks").as_uint().unwrap(), 2);
    assert_eq!(field(first, "gradient").as_real_array().unwrap().0, [0]);
}

/// All four operators convert a single design to a one-row matrix.
#[test]
fn proximal_operators_return_design_rows() {
    let registry = Registry::standard();
    let bounds = Value::Object(
        registry
            .new_object(
                "PointBounds",
                &arguments(vec![vector(&[0., -1.]), vector(&[1., 1.])], vec![]),
            )
            .unwrap()
            .object,
    );
    for (name, keys, expected) in [
        ("prox_l1", vec![("weight", Value::Real(2.))], [2., -3.]),
        ("prox_box", vec![("bounds", bounds)], [1., -1.]),
        ("prox_nonnegative", vec![], [3., 0.]),
        (
            "prox_l2_ball",
            vec![("radius", Value::Real(2.5))],
            [1.5, -2.],
        ),
    ] {
        let result = registry
            .call(
                name,
                &arguments(vec![vector(&[3., -4.]), Value::Real(0.5)], keys),
            )
            .unwrap()
            .value;
        let (shape, data) = result.as_real_array().unwrap();
        assert_eq!(shape, [1, 2]);
        assert_eq!(data, expected);
    }
}
