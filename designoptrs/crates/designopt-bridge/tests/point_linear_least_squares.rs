//! Check solver records, the fitted model and callback priority through the bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(data: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data: data.to_vec(),
    }
}

fn arguments(input: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(input)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

fn field<'a>(record: &'a Value, key: &str) -> &'a Value {
    record.field(key).unwrap().unwrap()
}

/// A fit keeps a usable model and the rank of each returned array.
#[test]
fn nonnegative_fit_exposes_its_model_and_history() {
    let registry = Registry::standard();
    let matrix = Value::RealArray {
        shape: vec![2, 2],
        data: vec![1., 1., 1., 0.],
    };
    let fit = registry
        .call(
            "nonnegative_least_squares",
            &arguments(vec![matrix, vector(&[5., 4.])], vec![]),
        )
        .unwrap()
        .value;
    assert_eq!(field(&fit, "status").as_text().unwrap(), "optimal");
    assert_eq!(
        field(&fit, "final_residuals").as_real_array().unwrap().0,
        &[2]
    );
    let history = field(&fit, "history").as_list().unwrap();
    assert_eq!(
        field(&history[0], "entering_variable").as_uint().unwrap(),
        0
    );
    assert!(matches!(
        field(&history[0], "blocking_variable"),
        Value::None
    ));
    let model = field(&fit, "model").as_object().unwrap();
    let rows = Value::RealArray {
        shape: vec![2, 2],
        data: vec![2., 3., 4., 1.],
    };
    let costs = registry
        .call_method(model, "objective", &arguments(vec![rows], vec![]))
        .unwrap()
        .value;
    let (shape, values) = costs.as_real_array().unwrap();
    assert_eq!(shape, &[2]);
    assert_eq!(values, &[2., 0.]);
}

struct StopAtBound;

impl HostCallback for StopAtBound {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let step = &args.as_list().unwrap()[0];
        assert_eq!(field(step, "blocking_variable").as_uint().unwrap(), 0);
        Ok(Value::Bool(true))
    }
}

/// Suppressing history still permits stopping at a certified upper bound.
#[test]
fn bounded_fit_preserves_stop_and_gradient_evidence() {
    let matrix = Value::RealArray {
        shape: vec![1, 1],
        data: vec![1.],
    };
    let args = arguments(
        vec![matrix, vector(&[2.]), vector(&[0.]), vector(&[1.])],
        vec![
            (
                "options".into(),
                Value::Record(vec![("history_limit".into(), Value::UInt(0))]),
            ),
            (
                "progress".into(),
                Value::Callback(CallbackCell::new(StopAtBound)),
            ),
        ],
    );
    let fit = Registry::standard()
        .call("bounded_least_squares", &args)
        .unwrap()
        .value;
    assert_eq!(field(&fit, "status").as_text().unwrap(), "stopped");
    assert!(!field(&fit, "success").as_bool().unwrap());
    assert!(field(&fit, "kkt_satisfied").as_bool().unwrap());
    assert!(field(&fit, "history").as_list().unwrap().is_empty());
}
