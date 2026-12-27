//! Exercise the feasible direction LP through the shared constrained bridge.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(data: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data: data.to_vec(),
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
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
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1;
        Ok(match self {
            Self::Objective => Value::Real(-x[0]),
            Self::Inequality => Value::List(vec![vector(&[x[0] + x[1]]), vector(&[])]),
        })
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

/// The active row requires d1 + d2 + 2b <= 0. Together with d1 >= b, it limits b to 1/3.
#[test]
fn push_off_factor_and_direction_evidence_cross_the_bridge() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &arguments(vec![vector(&[-3.0, -3.0]), vector(&[3.0, 3.0])], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        (
            "common".into(),
            Value::Record(vec![("max_iterations".into(), Value::UInt(1))]),
        ),
        ("variant".into(), Value::Text("zoutendijk".into())),
        ("push_off_factors".into(), vector(&[2.0])),
        ("initial_epsilon".into(), Value::Real(0.02)),
        ("initial_step_size".into(), Value::Real(0.5)),
    ]);
    let result = registry
        .call(
            "optimize_constrained",
            &arguments(
                vec![
                    Value::Text("feasible-directions".into()),
                    Value::Callback(CallbackCell::new(Channel::Objective)),
                    Value::Callback(CallbackCell::new(Channel::Inequality)),
                    vector(&[0.0, 0.0]),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "max_iterations"
    );
    let history = field(&result, "history").as_list().unwrap();
    let step = field(&history[0], "feasible_directions");
    let (shape, direction) = field(step, "direction").as_real_array().unwrap();
    assert_eq!(shape, &[2]);
    assert!((direction[0] - 1.0 / 3.0).abs() < 1e-12);
    assert!((direction[1] + 1.0).abs() < 1e-12);
    assert_eq!(field(step, "epsilon").as_real().unwrap(), 0.02);
    assert_eq!(field(step, "step_size").as_real().unwrap(), 0.5);
    assert_eq!(field(step, "line_search_iterations").as_usize().unwrap(), 1);
    let lp = field(&history[0], "program_result");
    assert_eq!(field(lp, "status").as_text().unwrap(), "optimal");
    let value = field(field(step, "evaluation"), "objective")
        .as_real()
        .unwrap();
    assert!((value + 1.0 / 6.0).abs() < 1e-12);
}
