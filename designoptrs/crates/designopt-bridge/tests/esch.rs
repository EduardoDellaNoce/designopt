//! Check the evaluated offspring prefix of the evolutionary strategy with Cauchy distribution (ESCH).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

struct Sphere;

impl HostCallback for Sphere {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point[0].powi(2)))
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// A cap admits one child. No mutation still leaves a two-column integer matrix.
#[test]
fn partial_generation_preserves_index_shapes() -> BridgeResult<()> {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(
                vec![
                    Value::real_array(vec![1], vec![0.])?,
                    Value::real_array(vec![1], vec![1.])?,
                ],
                vec![],
            ),
        )?
        .object;
    let options = Value::Record(vec![
        ("population_size".into(), Value::UInt(2)),
        ("offspring_count".into(), Value::UInt(4)),
        ("mutation_count".into(), Value::UInt(0)),
        (
            "evaluation_budget".into(),
            Value::Record(vec![("total".into(), Value::UInt(3))]),
        ),
    ]);
    let result = registry
        .call(
            "optimize_population_domain",
            &arguments(
                vec![
                    Value::Text("esch".into()),
                    Value::Callback(CallbackCell::new(Sphere)),
                    Value::Object(bounds),
                ],
                vec![
                    (
                        "initial".into(),
                        Value::real_array(vec![2, 1], vec![0., 1.])?,
                    ),
                    ("options".into(), options),
                ],
            ),
        )?
        .value;
    assert_eq!(
        result.field("status")?.unwrap().as_text()?,
        "max_evaluations"
    );
    let history = result.field("history")?.unwrap().as_list()?;
    assert_eq!(history.len(), 1);
    let details = history[0].field("details")?.unwrap();
    assert_eq!(details.field("kind")?.unwrap().as_text()?, "esch");
    let (shape, parents) = details.field("parent_indices")?.unwrap().as_index_array()?;
    assert_eq!(shape, &[1, 2]);
    assert_eq!(
        details
            .field("mutation_indices")?
            .unwrap()
            .as_index_array()?
            .0,
        &[0, 2]
    );
    let (shape, children) = details.field("mutated")?.unwrap().as_real_array()?;
    assert_eq!(shape, &[1, 1]);
    assert_eq!(children[0], parents[0] as f64);
    Ok(())
}
