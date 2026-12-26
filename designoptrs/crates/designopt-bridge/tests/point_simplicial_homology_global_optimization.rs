//! Check grid and local evidence through the foreign registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(data: Vec<f64>) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data,
    }
}

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

struct Wells;

impl HostCallback for Wells {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, [points.len(), 1]);
        Ok(vector(
            points.iter().map(|x| (x * x - 1.0).powi(2)).collect(),
        ))
    }
}

/// Two grids can reach the same endpoints while retaining every local status.
#[test]
fn repeated_minima_keep_the_original_local_runs() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(vec![-2.0]), vector(vec![2.0])]),
            )]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("initial_subdivisions".into(), Value::UInt(4)),
        ("stable_iterations".into(), Value::UInt(1)),
        ("local_solver".into(), Value::Text("nelder-mead".into())),
        (
            "local_options".into(),
            Value::Record(vec![("max_iterations".into(), Value::UInt(0))]),
        ),
        ("retain_evaluations".into(), Value::Bool(true)),
        ("history_limit".into(), Value::UInt(1)),
    ]);
    let result = registry
        .call(
            "simplicial_homology_global_optimization",
            &Value::Record(vec![
                (
                    "positional".into(),
                    Value::List(vec![
                        Value::Callback(CallbackCell::new(Wells)),
                        vector(vec![0.0]),
                        Value::Object(bounds),
                    ]),
                ),
                (
                    "keywords".into(),
                    Value::Record(vec![
                        ("vectorized".into(), Value::Bool(true)),
                        ("options".into(), options),
                    ]),
                ),
            ]),
        )
        .unwrap()
        .value;
    assert_eq!(
        field(&result, "status").as_text().unwrap(),
        "pool_size_stable"
    );
    assert!(!field(&result, "success").as_bool().unwrap());
    let history = field(&result, "history").as_list().unwrap();
    assert_eq!(history.len(), 1);
    let grid = &history[0];
    assert_eq!(field(grid, "vertex_count").as_uint().unwrap(), 9);
    assert_eq!(field(grid, "pool_size").as_uint().unwrap(), 2);
    let (shape, starts) = field(grid, "starts").as_real_array().unwrap();
    assert_eq!(shape, [2, 1]);
    assert_eq!(starts, [-1.0, 1.0]);
    assert_eq!(
        field(field(grid, "evaluation"), "objective")
            .as_real()
            .unwrap(),
        0.0
    );
    let runs = field(&result, "local_runs").as_list().unwrap();
    assert_eq!(runs.len(), 4);
    for run in runs {
        assert_eq!(
            field(field(run, "result"), "status").as_text().unwrap(),
            "max_iterations"
        );
    }
    let indices = field(&result, "candidate_indices").as_list().unwrap();
    assert_eq!(indices.len(), 2);
    assert_eq!(indices[0].as_uint().unwrap(), 0);
    assert_eq!(indices[1].as_uint().unwrap(), 1);
}
