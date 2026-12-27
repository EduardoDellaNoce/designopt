//! Reference-point options and survivor diagnostics across the Pareto bridge.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct Front;

impl HostCallback for Front {
    /// Return conflicting objectives along a line.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, x) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::RealArray {
            shape: vec![2],
            data: vec![x[0], 1.0 - x[0]],
        })
    }
}

/// Pack positional arguments and keyword options.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

#[test]
/// A radius covering the front leaves exactly one uncleared survivor on both routes.
fn preference_reaches_pareto_records() {
    let registry = Registry::standard();
    for method in ["pareto_search", "pareto_search_domain"] {
        let bound = |v| Value::RealArray {
            shape: vec![1],
            data: vec![v],
        };
        let bounds = registry
            .new_object("DesignBox", &arguments(vec![bound(0.), bound(1.)], vec![]))
            .unwrap()
            .object;
        let options = Value::Record(vec![
            ("population_size".into(), Value::UInt(4)),
            ("max_iterations".into(), Value::UInt(1)),
            ("survival".into(), Value::Text("reference-points".into())),
            (
                "aspiration_points".into(),
                Value::RealArray {
                    shape: vec![1, 2],
                    data: vec![0.5, 0.5],
                },
            ),
            ("epsilon".into(), Value::Real(2.0)),
        ]);
        let result = registry
            .call(
                method,
                &arguments(
                    vec![
                        Value::Callback(CallbackCell::new(Front)),
                        Value::Object(bounds),
                    ],
                    vec![("options".into(), options)],
                ),
            )
            .unwrap()
            .value;
        let record = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
        let field = |key| record.field(key).unwrap().unwrap().as_list().unwrap();
        assert!(
            field("preference_ranks")
                .iter()
                .all(|rank| rank.as_usize().unwrap() >= 1)
        );
        let cleared: Vec<_> = field("cleared")
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(cleared, [false, true, true, true]);
    }
}
