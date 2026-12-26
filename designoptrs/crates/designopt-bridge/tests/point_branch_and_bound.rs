//! Check mixed-integer solver controls, callbacks and evidence through the registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

struct StopAtRoot;

impl HostCallback for StopAtRoot {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let node = &args.as_list().unwrap()[0];
        assert_eq!(field(node, "branch_variable").as_usize().unwrap(), 0);
        assert_eq!(field(node, "open_nodes").as_usize().unwrap(), 2);
        assert!(matches!(field(node, "incumbent"), Value::None));
        Ok(Value::Bool(true))
    }
}

/// One Gomory cut closes the root of 2x <= 3. Without cuts the observer can stop at the split.
#[test]
fn root_cut_and_interrupted_split_report_distinct_evidence() -> BridgeResult<()> {
    let registry = Registry::standard();
    let vector = |entry| Value::RealArray {
        shape: vec![1],
        data: vec![entry],
    };
    let rows = Value::Record(vec![
        (
            "inequality_matrix".into(),
            Value::RealArray {
                shape: vec![1, 1],
                data: vec![2.],
            },
        ),
        ("inequality_rhs".into(), vector(3.)),
    ]);
    let model = registry
        .new_object(
            "LinearProgram",
            &arguments(
                vec![vector(-1.), vector(0.), vector(3.)],
                vec![
                    ("constraints".into(), rows),
                    (
                        "integer_variables".into(),
                        Value::List(vec![Value::UInt(0)]),
                    ),
                ],
            ),
        )?
        .object;
    let stopped = registry
        .call(
            "branch_and_bound",
            &arguments(
                vec![Value::Object(model.clone())],
                vec![(
                    "progress".into(),
                    Value::Callback(CallbackCell::new(StopAtRoot)),
                )],
            ),
        )?
        .value;
    assert_eq!(field(&stopped, "status").as_text()?, "stopped");
    assert!(!field(&stopped, "success").as_bool()?);
    assert!(matches!(field(&stopped, "absolute_gap"), Value::None));
    let options = Value::Record(vec![
        ("cuts".into(), Value::Text("gomory".into())),
        ("cut_rounds".into(), Value::UInt(1)),
        ("max_nodes".into(), Value::UInt(1)),
    ]);
    let solved = registry
        .call(
            "branch_and_bound",
            &arguments(
                vec![Value::Object(model)],
                vec![("options".into(), options)],
            ),
        )?
        .value;
    assert_eq!(field(&solved, "status").as_text()?, "optimal");
    assert_eq!(field(&solved, "point").as_real_array()?.1, [1.]);
    assert_eq!(field(&solved, "lower_bound").as_real()?, -1.);
    assert_eq!(field(&solved, "absolute_gap").as_real()?, 0.);
    assert_eq!(field(&solved, "global_cuts").as_usize()?, 1);
    let root = &field(&solved, "history").as_list()?[0];
    assert_eq!(field(root, "relaxation_status").as_text()?, "optimal");
    assert_eq!(field(root, "global_cuts").as_usize()?, 1);
    Ok(())
}
