//! Exercise bounded direct search through the public bridge.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(key, value)| (key.into(), value))
                    .collect(),
            ),
        ),
    ])
}

fn field<'a>(item: &'a Value, key: &str) -> &'a Value {
    item.field(key).unwrap().unwrap()
}

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

enum Model {
    Objective,
    Constraint,
}

impl HostCallback for Model {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args.as_list().unwrap()[0].as_real_array().unwrap().1[0];
        match self {
            Self::Objective => Ok(Value::Real(x * x)),
            Self::Constraint => Registry::standard()
                .new_object(
                    "ConstraintResiduals",
                    &arguments(vec![vector(0.5 - x)], vec![]),
                )
                .map(|result| Value::Object(result.object))
                .map_err(|error| HostFailure::new(error.message)),
        }
    }
}

/// A deferred witness leaves two rows for the initial simplex and one for the returned vertex.
#[test]
fn nelder_mead_reserves_the_last_constraint_row() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(0.), vector(1.)], vec![]),
        )
        .unwrap()
        .object;
    let solve = |interval| {
        let options = Value::Record(vec![
            ("rank_check_interval".into(), Value::UInt(interval)),
            ("defer_constraint_witness".into(), Value::Bool(true)),
            ("max_evaluations".into(), Value::UInt(3)),
        ]);
        registry.call(
            "nelder_mead",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Model::Objective)),
                    vector(0.5),
                    Value::Object(bounds.clone()),
                ],
                vec![
                    (
                        "constraints",
                        Value::Callback(CallbackCell::new(Model::Constraint)),
                    ),
                    ("inequality_tolerances", vector(0.)),
                    ("options", options),
                ],
            ),
        )
    };
    assert!(solve(0).is_err());
    let result = solve(4).unwrap().value;
    let counts = field(&result, "counts");
    assert_eq!(field(counts, "objective").as_uint().unwrap(), 2);
    assert_eq!(field(counts, "constraints").as_uint().unwrap(), 1);
    assert!(field(&result, "feasible").as_bool().unwrap());
}

/// Nested options select an adaptive barrier with distinct mesh and frame sizes.
#[test]
fn barrier_returns_both_centers_and_frame_size() {
    let registry = Registry::standard();
    let defaults = registry
        .call("pattern_search_defaults", &arguments(vec![], vec![]))
        .unwrap()
        .value;
    assert_eq!(field(&defaults, "poll").as_text().unwrap(), "coordinate");
    assert!(!field(&defaults, "reuse_poll_values").as_bool().unwrap());
    assert_eq!(
        field(&defaults, "constraint_handling").as_text().unwrap(),
        "current"
    );

    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(0.), vector(1.)], vec![]),
        )
        .unwrap()
        .object;
    let search = Value::Record(vec![
        ("poll".into(), Value::Text("orthomads".into())),
        (
            "constraint_handling".into(),
            Value::Text("progressive-barrier".into()),
        ),
        ("initial_mesh_size".into(), Value::Real(0.125)),
        ("max_iterations".into(), Value::UInt(5)),
        ("complete_poll".into(), Value::Bool(true)),
        ("reuse_poll_values".into(), Value::Bool(true)),
    ]);
    let result = registry
        .call(
            "pattern_search_with_constraints",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Model::Objective)),
                    vector(0.),
                    Value::Object(bounds),
                    Value::Callback(CallbackCell::new(Model::Constraint)),
                ],
                vec![
                    ("inequality_tolerances", vector(0.)),
                    ("options", Value::Record(vec![("search".into(), search)])),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(field(&result, "point").as_real_array().unwrap().1, &[0.5]);
    assert!(
        field(&result, "history")
            .as_list()
            .unwrap()
            .iter()
            .any(|poll| field(poll, "n_reused_values").as_usize().unwrap() > 0)
    );
    let last = field(&result, "history").as_list().unwrap().last().unwrap();
    assert_eq!(field(last, "mesh_size").as_real().unwrap(), 0.125);
    assert_eq!(field(last, "frame_size").as_real().unwrap(), 0.25);
    assert_eq!(field(last, "h_max").as_real().unwrap(), 0.125);
    assert_eq!(
        field(last, "infeasible_point").as_real_array().unwrap().1,
        &[0.375]
    );
}
