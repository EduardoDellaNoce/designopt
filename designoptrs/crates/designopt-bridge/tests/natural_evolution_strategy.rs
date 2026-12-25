//! Check natural evolution strategy evidence across the foreign interface.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// A constant cost gives every sample the same rank.
struct Constant;

impl HostCallback for Constant {
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        Ok(Value::Real(1.0))
    }
}

/// Pack positional arguments and keyword controls.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// The retained distribution has zero rank weights and the selected factor shape.
#[test]
fn tied_rank_evidence_preserves_the_covariance_mode() {
    let registry = Registry::standard();
    let face = |value| Value::RealArray {
        shape: vec![2],
        data: vec![value; 2],
    };
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![face(-1.), face(1.)], vec![]))
        .unwrap()
        .object;
    for (mode, shape) in [("full", vec![2, 2]), ("separable", vec![2])] {
        let options = Value::Record(vec![
            ("covariance".into(), Value::Text(mode.into())),
            (
                "evaluation_budget".into(),
                Value::Record(vec![("total".into(), Value::UInt(7))]),
            ),
        ]);
        let initial = Value::RealArray {
            shape: vec![1, 2],
            data: vec![0., 0.],
        };
        let output = registry
            .call(
                "optimize_population_domain",
                &arguments(
                    vec![
                        Value::Text("natural-evolution-strategy".into()),
                        Value::Callback(CallbackCell::new(Constant)),
                        Value::Object(bounds.clone()),
                    ],
                    vec![("initial".into(), initial), ("options".into(), options)],
                ),
            )
            .unwrap()
            .value;
        assert_eq!(
            output.field("status").unwrap().unwrap().as_text().unwrap(),
            "max_evaluations"
        );
        let history = output.field("history").unwrap().unwrap().as_list().unwrap();
        assert_eq!(history.len(), 1);
        let details = history[0].field("details").unwrap().unwrap();
        let read = |key| details.field(key).unwrap().unwrap();
        assert_eq!(
            read("kind").as_text().unwrap(),
            "natural-evolution-strategy"
        );
        assert_eq!(read("natural_samples").as_real_array().unwrap().0, &[6, 2]);
        assert_eq!(read("utilities").as_real_array().unwrap().1, &[0.; 6]);
        assert_eq!(read("step_size").as_real().unwrap(), 0.2);
        for key in ["starting_shape_factor", "shape_factor"] {
            assert_eq!(read(key).as_real_array().unwrap().0, shape);
        }
    }
}
