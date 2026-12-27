//! Covariance matrix adaptation restart summaries across the foreign interface.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// A constant objective makes every offspring spread zero.
struct Constant;

impl HostCallback for Constant {
    /// Return the same value at every sampled point.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        Ok(Value::Real(1.0))
    }
}

/// Pack a one-coordinate design.
fn point(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

/// Pack arguments for the registry.
fn args(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// Both restart controls reach the solver, and the bridge keeps the local evidence.
#[test]
fn bipop_keeps_small_population_summaries() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object("DesignBox", &args(vec![point(-1.), point(1.)], vec![]))
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("restarts".into(), Value::Text("BIPOP".into())),
        ("max_restarts".into(), Value::UInt(2)),
        ("point_tolerance".into(), Value::Real(1e20)),
    ]);
    let output = registry
        .call(
            "covariance_matrix_adaptation",
            &args(
                vec![
                    Value::Callback(CallbackCell::new(Constant)),
                    point(0.),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    let summaries = output
        .field("restart_summaries")
        .unwrap()
        .unwrap()
        .as_list()
        .unwrap();
    assert_eq!(summaries.len(), 3);
    let read = |key: &str| summaries[2].field(key).unwrap().unwrap();
    assert_eq!(read("regime").as_text().unwrap(), "small");
    assert_eq!(read("status").as_text().unwrap(), "converged");
    assert_eq!(read("best_value").as_real().unwrap(), 1.);
    assert_eq!(read("population_size").as_usize().unwrap(), 4);
    assert_eq!(read("evaluations").as_usize().unwrap(), 4);
    assert_eq!(read("n_iterations").as_usize().unwrap(), 1);
    assert!((0.002..=0.2).contains(&read("initial_step_size").as_real().unwrap()));
}
