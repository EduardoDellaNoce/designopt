//! Check rectangular dogleg trials through the public point bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct Residual;

impl HostCallback for Residual {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let x = point[0];
        Ok(Value::RealArray {
            shape: vec![3],
            data: vec![x, x, x - 6.0],
        })
    }
}

fn field<'a>(record: &'a Value, key: &str) -> &'a Value {
    record.field(key).unwrap().unwrap()
}

/// The Huber cost decreases from the ordinary mean and the radius limits the first step.
#[test]
fn one_huber_step_retains_the_model_and_the_free_mask() {
    let common = Value::Record(vec![
        ("loss".into(), Value::Text("huber".into())),
        ("loss_scale".into(), Value::Real(2.0)),
        (
            "first_derivative_stencil".into(),
            Value::Text("two-point".into()),
        ),
        ("max_iterations".into(), Value::UInt(1)),
    ]);
    let options = Value::Record(vec![
        ("common".into(), common),
        ("initial_radius".into(), Value::Real(0.25)),
        ("maximum_radius".into(), Value::Real(0.375)),
    ]);
    let args = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Text("dogbox".into()),
                Value::Callback(CallbackCell::new(Residual)),
                Value::real_array(vec![1], vec![2.0]).unwrap(),
            ]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![("options".into(), options)]),
        ),
    ]);
    let result = Registry::standard()
        .call("optimize_least_squares", &args)
        .unwrap()
        .value;
    assert_eq!(field(&result, "method").as_text().unwrap(), "dogbox");
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "max_iterations"
    );
    assert!(matches!(field(&result, "gradient_norm"), Value::None));
    assert_eq!(
        field(field(&result, "counts"), "objective")
            .as_uint()
            .unwrap(),
        3
    );
    let first = &field(&result, "history").as_list().unwrap()[0];
    assert_eq!(field(first, "jacobian").as_real_array().unwrap().0, &[3, 1]);
    assert_eq!(
        field(first, "free_variables").as_bool_array().unwrap().1,
        &[true]
    );
    assert_eq!(
        field(first, "trial_point").as_real_array().unwrap().1,
        &[1.75]
    );
    assert_eq!(field(first, "next_trust_radius").as_real().unwrap(), 0.375);
    assert_eq!(field(first, "actual_reduction").as_real().unwrap(), 0.4375);
}
