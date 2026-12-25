//! Verify exclusive volumes and survivor order across the host callback boundary.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct Observations;

impl HostCallback for Observations {
    /// Supply the parents and then the child in two vectorized observations.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, _) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let data = match shape {
            [3, 1] => vec![0., 0., 2., 6., 3., 3.],
            [1, 1] => vec![6., 1.],
            _ => panic!("expected three parents or one child"),
        };
        Ok(Value::RealArray {
            shape: vec![shape[0], 2],
            data,
        })
    }
}

/// Pack the arguments of a registered operation.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// Dominated rows still have distinct exclusive areas within the worst front.
#[test]
fn single_child_selection_reports_the_worst_front() {
    let registry = Registry::standard();
    let vector = |data: Vec<f64>| Value::RealArray {
        shape: vec![data.len()],
        data,
    };
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(vec![0.]), vector(vec![1.])], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("population_size".into(), Value::UInt(3)),
        ("max_iterations".into(), Value::UInt(1)),
        ("hypervolume_reference_point".into(), vector(vec![7., 7.])),
    ]);
    let result = registry
        .call(
            "hypervolume_evolution",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Observations)),
                    Value::Object(bounds),
                ],
                vec![
                    ("options".into(), options),
                    ("vectorized".into(), Value::Bool(true)),
                ],
            ),
        )
        .unwrap()
        .value;
    let step = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
    let field = |key| step.field(key).unwrap().unwrap();
    assert_eq!(
        field("contributions").as_real_array().unwrap().1,
        [1., 9., 2.]
    );
    assert_eq!(field("removed_index").as_usize().unwrap(), 1);
    let population = field("population").as_list().unwrap();
    let survivor = population
        .last()
        .unwrap()
        .field("objectives")
        .unwrap()
        .unwrap();
    assert_eq!(survivor.as_real_array().unwrap().1, [6., 1.]);
}
