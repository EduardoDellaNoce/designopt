//! Strength Pareto selection and mating evidence through the host bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

struct Costs;

impl HostCallback for Costs {
    /// Two identical costs leave one nondominated design and a dominated mating parent.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, &[3, 1]);
        Ok(Value::RealArray {
            shape: vec![3, 2],
            data: points.iter().flat_map(|&x| [x, x]).collect(),
        })
    }
}

struct Stop;

impl HostCallback for Stop {
    /// The observer receives the full pool, including both previous parents.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let record = &args.as_list().unwrap()[0];
        assert_eq!(
            record
                .field("pool")
                .unwrap()
                .unwrap()
                .as_list()
                .unwrap()
                .len(),
            5
        );
        Ok(Value::Bool(true))
    }
}

/// A stopped generation keeps its own selection indices and fitness evidence.
#[test]
fn mating_archive_and_reported_front_remain_distinct() -> BridgeResult<()> {
    let registry = Registry::standard();
    let vector = |x| Value::RealArray {
        shape: vec![1],
        data: vec![x],
    };
    let bounds = registry
        .new_object(
            "DesignBox",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(0.), vector(2.)]),
            )]),
        )?
        .object;
    let args = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Callback(CallbackCell::new(Costs)),
                Value::Object(bounds),
            ]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![
                (
                    "initial".into(),
                    Value::RealArray {
                        shape: vec![3, 1],
                        data: vec![0., 1., 2.],
                    },
                ),
                ("vectorized".into(), Value::Bool(true)),
                ("progress".into(), Value::Callback(CallbackCell::new(Stop))),
                (
                    "options".into(),
                    Value::Record(vec![
                        ("population_size".into(), Value::UInt(3)),
                        ("archive_size".into(), Value::UInt(2)),
                        ("retain_pool".into(), Value::Bool(true)),
                    ]),
                ),
            ]),
        ),
    ]);
    let result = registry.call("strength_pareto_evolution", &args)?.value;
    assert_eq!(result.field("status")?.unwrap().as_text()?, "stopped");
    assert_eq!(result.field("archive")?.unwrap().as_list()?.len(), 1);
    assert_eq!(
        result.field("final_population")?.unwrap().as_list()?.len(),
        2
    );
    let record = &result.field("history")?.unwrap().as_list()?[0];
    assert_eq!(
        record.field("selected_indices")?.unwrap().as_list()?.len(),
        2
    );
    assert_eq!(record.field("raw_fitness")?.unwrap().as_list()?.len(), 5);
    assert_eq!(record.field("density")?.unwrap().as_list()?.len(), 5);
    Ok(())
}
