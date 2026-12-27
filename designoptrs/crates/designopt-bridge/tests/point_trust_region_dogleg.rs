//! Check subproblem selection and Cholesky failure through the bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

struct Concave;

impl HostCallback for Concave {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1[0];
        Ok(Value::Real(-x * x))
    }
}

fn solve(method: &str) -> Value {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(-2.), vector(2.)]),
            )]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![("subproblem".into(), Value::Text(method.into()))]);
    registry
        .call(
            "trust_region",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Concave)),
                        vector(1.0),
                        Value::Object(bounds),
                    ]),
                ),
                (
                    "keywords".into(),
                    Value::Record(vec![("options".into(), options)]),
                ),
            ]),
        )
        .unwrap()
        .value
}

/// The same history schema distinguishes full-ball evidence from a reduced solve.
#[test]
fn registry_distinguishes_full_and_reduced_models() {
    for method in ["more-sorensen", "gltr"] {
        let result = solve(method);
        let history = result.field("history").unwrap().unwrap().as_list().unwrap();
        let trial = &history[0];
        let ball = trial.field("ball_optimal").unwrap().unwrap();
        let reduced = trial.field("subspace_converged").unwrap().unwrap();
        if method == "gltr" {
            assert!(matches!(ball, Value::None));
            assert!(reduced.as_bool().unwrap());
        } else {
            assert!(ball.as_bool().unwrap());
            assert!(matches!(reduced, Value::None));
        }
    }
}

/// A concave objective forces the selected dogleg method to use the Cauchy step.
#[test]
fn dogleg_reports_fallback_in_registry_history() {
    let result = solve("dogleg");
    let history = result.field("history").unwrap().unwrap().as_list().unwrap();
    let trial = &history[0];
    assert!(
        trial
            .field("subproblem_fallback")
            .unwrap()
            .unwrap()
            .as_bool()
            .unwrap()
    );
    assert_eq!(
        trial
            .field("cg_stop_reason")
            .unwrap()
            .unwrap()
            .as_text()
            .unwrap(),
        "not_run"
    );
}
