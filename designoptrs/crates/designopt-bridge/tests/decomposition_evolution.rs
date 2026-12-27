//! Check decomposition weights and signed replacement rows across the bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

struct Observations;

impl HostCallback for Observations {
    /// Supply the initial observations, then the same child objective for each slot.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, _) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let data = match shape {
            [3, 1] => vec![3., 0., 2., 0., 2., 1.8],
            [1, 1] => vec![0., 2.],
            _ => panic!("unexpected batch shape {shape:?}"),
        };
        Ok(Value::RealArray {
            shape: vec![shape[0], 2],
            data,
        })
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// The first child lowers the ideal point, improves only slot zero and leaves all later ties intact.
#[test]
fn signed_replacements_distinguish_slot_zero_from_unused_entries() -> BridgeResult<()> {
    let registry = Registry::standard();
    let bound = |v| Value::RealArray {
        shape: vec![1],
        data: vec![v],
    };
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![bound(0.), bound(1.)], vec![]))?
        .object;
    let options = Value::Record(vec![
        (
            "weights".into(),
            Value::RealArray {
                shape: vec![3, 2],
                data: vec![1., 1., 2., 3., 9., 11.],
            },
        ),
        ("scalarization".into(), Value::Text("tchebycheff".into())),
        ("variation".into(), Value::Text("differential".into())),
        ("max_iterations".into(), Value::UInt(1)),
    ]);
    let result = registry
        .call(
            "decomposition_evolution",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Observations)),
                    Value::Object(bounds),
                ],
                vec![
                    ("vectorized".into(), Value::Bool(true)),
                    ("options".into(), options),
                ],
            ),
        )?
        .value;
    let record = &result.field("history")?.unwrap().as_list()?[0];
    assert_eq!(
        record.field("parents")?.unwrap().as_index_array()?.0,
        &[3, 2]
    );
    assert_eq!(
        record.field("ideal_point")?.unwrap().as_real_array()?.1,
        &[0., 0.]
    );
    let replacements = record.field("replacements")?.unwrap().as_list()?;
    assert_eq!(replacements.len(), 3);
    for (row, expected) in replacements.iter().zip([[0, -1], [-1, -1], [-1, -1]]) {
        let slots = row
            .as_list()?
            .iter()
            .map(Value::as_int)
            .collect::<BridgeResult<Vec<_>>>()?;
        assert_eq!(slots, expected);
    }
    Ok(())
}
