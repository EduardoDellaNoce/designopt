//! Reference-direction options and niche evidence at the point bridge.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Return a list of positional arguments and the named options.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// Copy a real vector into the bridge.
fn vector(values: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![values.len()],
        data: values.to_vec(),
    }
}

struct Tradeoff;

impl HostCallback for Tradeoff {
    /// Return the two distances to the endpoints of the unit interval.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(vector(&[point[0], 1.0 - point[0]]))
    }
}

/// A single supplied direction takes precedence over the default pair of axes.
#[test]
fn pareto_options_and_niche_evidence_cross_the_bridge() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(&[0.0]), vector(&[1.0])], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        (
            "survival".into(),
            Value::Text("Reference_Directions".into()),
        ),
        (
            "reference_directions".into(),
            Value::RealArray {
                shape: vec![1, 2],
                data: vec![1.0, 0.0],
            },
        ),
        ("population_size".into(), Value::UInt(2)),
        ("max_iterations".into(), Value::UInt(1)),
    ]);
    let args = arguments(
        vec![
            Value::Callback(CallbackCell::new(Tradeoff)),
            Value::Object(bounds),
        ],
        vec![
            ("options".into(), options),
            (
                "initial".into(),
                Value::RealArray {
                    shape: vec![2, 1],
                    data: vec![0.0, 1.0],
                },
            ),
        ],
    );
    for method in ["pareto_search", "pareto_search_domain"] {
        let output = registry.call(method, &args).unwrap().value;
        let history = output.field("history").unwrap().unwrap().as_list().unwrap();
        let field = |key| history[0].field(key).unwrap().unwrap();
        assert_eq!(field("niche_selection_count").as_uint().unwrap(), 2);
        let indices: Vec<_> = field("niche_indices")
            .as_list()
            .unwrap()
            .iter()
            .map(|value| value.as_uint().unwrap())
            .collect();
        assert_eq!(indices, [0, 0]);
        let distances: Vec<_> = field("niche_distances")
            .as_list()
            .unwrap()
            .iter()
            .map(|value| value.as_real().unwrap())
            .collect();
        assert_eq!(distances.len(), 2);
        assert_eq!(distances[0], 0.0);
        assert!((0.0..=1.0).contains(&distances[1]));
    }
}
