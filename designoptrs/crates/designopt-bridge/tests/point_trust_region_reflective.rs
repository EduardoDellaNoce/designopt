//! Check the reflective trial and callback evidence at the bridge boundary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct Residual;

impl HostCallback for Residual {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::RealArray {
            shape: vec![1],
            data: vec![point[0] - 2.0],
        })
    }
}

struct Stop;

impl HostCallback for Stop {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let trial = &args.as_list().unwrap()[0];
        let field = |name| trial.field(name).unwrap().unwrap();
        assert_eq!(field("step_kind").as_text().unwrap(), "direct");
        assert_eq!(field("trust_radius").as_real().unwrap(), 0.25);
        assert_eq!(field("next_trust_radius").as_real().unwrap(), 0.5);
        assert_eq!(field("jacobian").as_real_array().unwrap().0, &[1, 1]);
        assert!(matches!(field("jacobian_record"), Value::Record(_)));
        Ok(Value::Bool(true))
    }
}

/// One forward probe leaves a trial row under the budget, even with no retained history.
#[test]
fn reflective_callback_receives_the_trial() {
    let common = Value::Record(vec![
        ("max_evaluations".into(), Value::UInt(3)),
        (
            "first_derivative_stencil".into(),
            Value::Text("two-point".into()),
        ),
        ("retain_history".into(), Value::Bool(false)),
        ("retain_derivative_records".into(), Value::Bool(true)),
    ]);
    let options = Value::Record(vec![
        ("common".into(), common),
        ("initial_radius".into(), Value::Real(0.25)),
        ("subproblem".into(), Value::Text("two-dimensional".into())),
    ]);
    let args = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Text("trust-region-reflective".into()),
                Value::Callback(CallbackCell::new(Residual)),
                Value::RealArray {
                    shape: vec![1],
                    data: vec![0.0],
                },
            ]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![
                ("options".into(), options),
                ("progress".into(), Value::Callback(CallbackCell::new(Stop))),
            ]),
        ),
    ]);
    let result = Registry::standard()
        .call("optimize_least_squares", &args)
        .unwrap()
        .value;
    let field = |name| result.field(name).unwrap().unwrap();
    assert_eq!(field("status").as_text().unwrap(), "stopped");
    assert_eq!(
        field("method").as_text().unwrap(),
        "trust-region-reflective"
    );
    assert_eq!(
        field("counts")
            .field("objective")
            .unwrap()
            .unwrap()
            .as_uint()
            .unwrap(),
        3
    );
    assert!(matches!(field("gradient_norm"), Value::None));
    assert!(field("history").as_list().unwrap().is_empty());
}
