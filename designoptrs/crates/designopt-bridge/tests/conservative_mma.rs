//! Exercise conservative MMA (method of moving asymptotes) through the bridge.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Represent a one-coordinate design or a single constraint.
fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

/// Supply the positional arguments and optional solver settings.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// Evaluate one channel of the scalar quadratic example.
enum Channel {
    Objective,
    Constraint,
}

impl HostCallback for Channel {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1[0];
        match self {
            Self::Objective => Ok(Value::Real((x - 0.3).powi(2))),
            Self::Constraint => Ok(Value::List(vec![
                vector(x - 0.9),
                Value::RealArray {
                    shape: vec![0],
                    data: vec![],
                },
            ])),
        }
    }
}

/// Read one field of a returned solver record.
fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

/// The bridge sends the retry cap and returns one curvature row per subproblem solve.
#[test]
fn conservative_retries_reach_the_bridge() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &arguments(vec![vector(0.0), vector(1.0)], vec![]),
        )
        .unwrap()
        .object;
    for limit in [0, 30] {
        let options = Value::Record(vec![
            (
                "common".into(),
                Value::Record(vec![("max_iterations".into(), Value::UInt(1))]),
            ),
            ("globalization".into(), Value::Text("conservative".into())),
            ("max_inner_iterations".into(), Value::UInt(limit)),
        ]);
        let result = registry
            .call(
                "optimize_constrained",
                &arguments(
                    vec![
                        Value::Text("mma".into()),
                        Value::Callback(CallbackCell::new(Channel::Objective)),
                        Value::Callback(CallbackCell::new(Channel::Constraint)),
                        vector(0.8),
                        Value::Object(bounds.clone()),
                    ],
                    vec![
                        ("inequality_tolerances".into(), vector(1e-6)),
                        ("options".into(), options),
                    ],
                ),
            )
            .unwrap()
            .value;
        let history = field(&result, "history").as_list().unwrap();
        if limit == 0 {
            assert!(history.is_empty());
            assert_eq!(field(&result, "point").as_real_array().unwrap().1, &[0.8]);
        } else {
            let step = field(&history[0], "moving_asymptotes");
            let retries = field(step, "inner_iterations").as_usize().unwrap();
            assert!(retries > 0);
            assert_eq!(
                field(step, "rho").as_real_array().unwrap().0,
                &[retries + 1, 2]
            );
            assert!(field(step, "feasible").as_bool().unwrap());
            assert!(field(step, "objective_change").as_real().unwrap() < 0.0);
            assert!(!field(step, "monotonicity_verified").as_bool().unwrap());
        }
    }
}
