//! Verify a counted stationarity check through the equation bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

enum Quadratic {
    Residual,
    Jacobian,
}

impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, &[1]);
        let x = point[0];
        Ok(match self {
            Self::Residual => Value::real_array(vec![1], vec![1.0 + x * x]).unwrap(),
            Self::Jacobian => Value::real_array(vec![1, 1], vec![2.0 * x]).unwrap(),
        })
    }
}

fn field<'a>(record: &'a Value, key: &str) -> &'a Value {
    record.field(key).unwrap().unwrap()
}

/// Identical rounded residuals need two analytic checks to establish a stationary non-root.
#[test]
fn powell_hybrid_keeps_checked_tie_evidence() {
    let common = Value::Record(vec![("max_iterations".into(), Value::UInt(1))]);
    let options = Value::Record(vec![
        ("common".into(), common),
        ("initial_radius".into(), Value::Real(2.0_f64.powi(-53))),
    ]);
    let args = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Callback(CallbackCell::new(Quadratic::Residual)),
                Value::real_array(vec![1], vec![2.0_f64.powi(-27)]).unwrap(),
            ]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![
                (
                    "jacobian".into(),
                    Value::Callback(CallbackCell::new(Quadratic::Jacobian)),
                ),
                ("evaluation_budget".into(), Value::UInt(2)),
                ("options".into(), options),
            ]),
        ),
    ]);
    let result = Registry::standard()
        .call("powell_hybrid", &args)
        .unwrap()
        .value;
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "residual_stationary"
    );
    assert!(!field(&result, "success").as_bool().unwrap());
    assert_eq!(field(&result, "residual_norm").as_real().unwrap(), 1.0);
    assert_eq!(field(&result, "gradient_norm").as_real().unwrap(), 0.0);
    let counts = field(&result, "counts");
    assert_eq!(field(counts, "gradient").as_uint().unwrap(), 2);
    assert_eq!(field(counts, "objective").as_uint().unwrap(), 2);
    let trial = &field(&result, "history").as_list().unwrap()[0];
    assert_eq!(field(trial, "jacobian").as_real_array().unwrap().0, &[1, 1]);
    assert_eq!(field(trial, "trial_gradient_norm").as_real().unwrap(), 0.0);
    assert!(field(trial, "step_accepted").as_bool().unwrap());
}
