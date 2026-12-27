//! Verify stochastic ranking options and parent evidence across the native bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

/// Assemble a bridge invocation.
fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// The first coordinate orders the supplied parents exactly.
struct Linear;

impl HostCallback for Linear {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point[0]))
    }
}

/// A partial population mapping must preserve 200 members and their recorded step sizes.
#[test]
fn omitted_population_size_keeps_the_stochastic_ranking_default() {
    let registry = Registry::standard();
    let face = |x| Value::real_array(vec![1], vec![x]).unwrap();
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![face(0.), face(4.)], vec![]))
        .unwrap();
    let options = Value::Record(vec![
        (
            "population".into(),
            Value::Record(vec![("max_iterations".into(), Value::UInt(1))]),
        ),
        ("variant".into(), Value::Text("isres".into())),
        ("parent_count".into(), Value::UInt(3)),
        ("objective_probability".into(), Value::Real(0.0)),
    ]);
    let result = registry
        .call(
            "optimize_population_domain",
            &arguments(
                vec![
                    Value::Text("stochastic-ranking-evolution-strategy".into()),
                    Value::Callback(CallbackCell::new(Linear)),
                    Value::Object(bounds.object),
                ],
                vec![("options".into(), options), ("seed".into(), Value::UInt(8))],
            ),
        )
        .unwrap()
        .value;
    let step = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
    let details = step.field("details").unwrap().unwrap();
    let field = |key| details.field(key).unwrap().unwrap();
    assert_eq!(
        field("kind").as_text().unwrap(),
        "stochastic-ranking-evolution-strategy"
    );
    let (shape, points) = field("starting_population").as_real_array().unwrap();
    assert_eq!(shape, &[200, 1]);
    let selected: Vec<_> = field("selected_indices")
        .as_list()
        .unwrap()
        .iter()
        .map(|index| index.as_usize().unwrap())
        .collect();
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_by(|&a, &b| points[a].total_cmp(&points[b]));
    assert_eq!(selected, &order[..3]);
    let (shape, scales) = field("step_sizes").as_real_array().unwrap();
    assert_eq!(shape, &[200, 1]);
    assert_eq!(&scales[..2], &[4.0, 4.0]);
    assert_eq!(
        field("ranking_violation").as_real_array().unwrap().0,
        &[200]
    );
}
