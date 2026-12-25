//! Verify the controlled random search trial evidence across the bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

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

/// A reflection tied with the worst row triggers a second trial before the row budget ends.
#[test]
fn rejected_reflection_preserves_both_trials() {
    let registry = Registry::standard();
    let face = |x| Value::real_array(vec![1], vec![x]).unwrap();
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![face(-2.), face(2.)], vec![]))
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("population_size".into(), Value::UInt(2)),
        (
            "evaluation_budget".into(),
            Value::Record(vec![("total".into(), Value::UInt(4))]),
        ),
    ]);
    let result = registry
        .call(
            "optimize_population_domain",
            &arguments(
                vec![
                    Value::Text("controlled-random-search".into()),
                    Value::Callback(CallbackCell::new(Sphere)),
                    Value::Object(bounds),
                ],
                vec![
                    (
                        "initial".into(),
                        Value::real_array(vec![2, 1], vec![0., 1.]).unwrap(),
                    ),
                    ("options".into(), options),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(
        result.field("status").unwrap().unwrap().as_text().unwrap(),
        "max_evaluations"
    );
    let history = result.field("history").unwrap().unwrap().as_list().unwrap();
    assert_eq!(history.len(), 1);
    let details = history[0].field("details").unwrap().unwrap();
    let field = |key| details.field(key).unwrap().unwrap();
    assert_eq!(field("kind").as_text().unwrap(), "controlled-random-search");
    assert_eq!(field("worst_index").as_usize().unwrap(), 1);
    let (shape, trials) = field("trials").as_real_array().unwrap();
    assert_eq!(shape, &[2, 1]);
    assert_eq!(trials[0], -1.);
    assert!(trials[1] > 0. && trials[1] < 1.);
    assert!(field("accepted").as_bool().unwrap());
    let merits = field("trial_objectives").as_list().unwrap();
    assert_eq!(merits[1].as_real().unwrap(), trials[1].powi(2));
}
