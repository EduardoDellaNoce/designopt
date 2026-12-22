//! Check robust residual options and optional counts through the point bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Return observations at the Huber transition and above it.
struct Residual;

impl HostCallback for Residual {
    /// Two residuals are within scale two, and one is outside.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        Ok(Value::RealArray {
            shape: vec![3],
            data: vec![2.0, -2.0, 4.0],
        })
    }
}

/// Both methods preserve the requested loss and report counts only for an observed design.
#[test]
fn loss_and_scale_reach_the_scalar_cost() {
    let registry = Registry::standard();
    for (method, budget) in [("gauss-newton", 1), ("levenberg-marquardt", 0)] {
        let common = Value::Record(vec![
            ("loss".into(), Value::Text("HUBER".into())),
            ("loss_scale".into(), Value::Real(2.0)),
            ("max_iterations".into(), Value::UInt(0)),
            ("max_evaluations".into(), Value::UInt(budget)),
        ]);
        let args = Value::Record(vec![
            (
                "positional".into(),
                Value::List(vec![
                    Value::Text(method.into()),
                    Value::Callback(CallbackCell::new(Residual)),
                    Value::RealArray {
                        shape: vec![1],
                        data: vec![0.0],
                    },
                ]),
            ),
            (
                "keywords".into(),
                Value::Record(vec![(
                    "options".into(),
                    Value::Record(vec![("common".into(), common)]),
                )]),
            ),
        ]);
        let result = registry
            .call("optimize_least_squares", &args)
            .unwrap()
            .value;
        let field = |name| result.field(name).unwrap().unwrap();
        if budget == 0 {
            assert!(matches!(field("inlier_count"), Value::None));
            assert!(matches!(field("outlier_count"), Value::None));
        } else {
            assert_eq!(field("objective_value").as_real().unwrap(), 10.0);
            assert_eq!(field("inlier_count").as_uint().unwrap(), 2);
            assert_eq!(field("outlier_count").as_uint().unwrap(), 1);
        }
    }
}
