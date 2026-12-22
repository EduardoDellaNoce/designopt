//! Adaptive trial evidence through the population bridge.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Supply positional inputs and named controls to the public registry.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// Evaluate a sphere at each design supplied by the bridge.
struct Sphere;

impl HostCallback for Sphere {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point.iter().map(|x| x * x).sum()))
    }
}

/// Read a required field in retained trial evidence.
fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.field(key).unwrap().unwrap()
}

#[test]
/// SaDE keeps five source indices and an explicit missing crossover draw for current-to-rand.
fn sade_records_all_sources_and_skipped_crossover() {
    let registry = Registry::standard();
    let bound = |v| Value::RealArray {
        shape: vec![2],
        data: vec![v; 2],
    };
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(vec![bound(-2.0), bound(2.0)], vec![]),
        )
        .unwrap()
        .object;
    let options = Value::Record(vec![
        (
            "population".into(),
            Value::Record(vec![
                ("population_size".into(), Value::UInt(8)),
                ("max_iterations".into(), Value::UInt(2)),
            ]),
        ),
        ("control".into(), Value::Text("sade".into())),
        ("learning_period".into(), Value::UInt(1)),
        ("retain_adaptation".into(), Value::Bool(true)),
    ]);
    let result = registry
        .call(
            "optimize_population",
            &arguments(
                vec![
                    Value::Text("differential-evolution".into()),
                    Value::Callback(CallbackCell::new(Sphere)),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    let history = field(&result, "history").as_list().unwrap();
    let first = field(&history[0], "details");
    for sources in field(first, "donor_indices").as_list().unwrap() {
        assert_eq!(sources.as_list().unwrap().len(), 5);
    }
    let ids = field(first, "strategy_indices").as_list().unwrap();
    let controls = field(first, "adaptation");
    let cr = field(controls, "crossover_probabilities")
        .as_list()
        .unwrap();
    assert_eq!(ids.len(), 8);
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(
            cr[i].as_real().unwrap().is_nan(),
            id.as_usize().unwrap() == 3
        );
    }
    let last = field(field(&history[1], "details"), "adaptation");
    assert_eq!(field(last, "strategy_attempts").as_list().unwrap().len(), 1);
}
