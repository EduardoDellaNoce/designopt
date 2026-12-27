//! Check native bee colony defaults and trial evidence through the population bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Pack positional and keyword arguments for a bridge operation.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// A plateau makes every visit fail to improve its source.
struct Plateau;

impl HostCallback for Plateau {
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        Ok(Value::Real(0.0))
    }
}

/// Partial controls preserve the colony size and expose the reset after a stalled cycle.
#[test]
fn partial_population_controls_and_scout_evidence_cross_the_bridge() {
    let registry = Registry::standard();
    let face = |x| Value::real_array(vec![2], vec![x, x]).unwrap();
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![face(-1.), face(1.)], vec![]))
        .unwrap()
        .object;
    let options = Value::Record(vec![
        (
            "population".into(),
            Value::Record(vec![("max_iterations".into(), Value::UInt(1))]),
        ),
        ("limit".into(), Value::UInt(1)),
    ]);
    let result = registry
        .call(
            "optimize_population_domain",
            &arguments(
                vec![
                    Value::Text("artificial-bee-colony".into()),
                    Value::Callback(CallbackCell::new(Plateau)),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    let cycle = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
    let details = cycle.field("details").unwrap().unwrap();
    let field = |key| details.field(key).unwrap().unwrap();
    assert_eq!(field("kind").as_text().unwrap(), "artificial-bee-colony");
    for key in ["starting_population", "employed_trials", "onlooker_trials"] {
        assert_eq!(field(key).as_real_array().unwrap().0, &[20, 2]);
    }
    let probabilities = field("onlooker_probabilities").as_list().unwrap();
    assert_eq!(probabilities.len(), 20);
    assert!(probabilities.iter().all(|p| p.as_real().unwrap() == 0.05));
    let scout = field("scout_source").as_usize().unwrap();
    assert_eq!(
        field("failures").as_list().unwrap()[scout]
            .as_usize()
            .unwrap(),
        0
    );
}
