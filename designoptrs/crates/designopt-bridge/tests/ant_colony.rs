//! Check rank probabilities and retained kernels across the foreign bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct Sphere;

impl HostCallback for Sphere {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(point[1], 4.);
        Ok(Value::Real(point.iter().map(|x| x * x).sum()))
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// A short last generation retains one basis per evaluated ant and omits the fixed coordinate.
#[test]
fn paired_directions_follow_the_budget_and_free_coordinates() {
    let registry = Registry::standard();
    let face = |x| Value::real_array(vec![3], vec![x, 4., x]).unwrap();
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![face(-1.), face(1.)], vec![]))
        .unwrap()
        .object;
    let options = Value::Record(vec![
        ("archive_size".into(), Value::UInt(3)),
        ("ants".into(), Value::UInt(4)),
        ("q".into(), Value::Real(1. / 3.)),
        (
            "evaluation_budget".into(),
            Value::Record(vec![("total".into(), Value::UInt(5))]),
        ),
    ]);
    let result = registry
        .call(
            "optimize_population_domain",
            &arguments(
                vec![
                    Value::Text("ant-colony".into()),
                    Value::Callback(CallbackCell::new(Sphere)),
                    Value::Object(bounds),
                ],
                vec![("options".into(), options)],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(
        result.field("status").unwrap().unwrap().as_text().unwrap(),
        "max_evaluations"
    );
    let step = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
    let details = step.field("details").unwrap().unwrap();
    let field = |key| details.field(key).unwrap().unwrap();
    assert_eq!(field("kind").as_text().unwrap(), "ant-colony");
    assert_eq!(field("trials").as_real_array().unwrap().0, &[2, 3]);
    assert_eq!(
        field("standard_deviations").as_real_array().unwrap().0,
        &[2, 2]
    );
    let bases = field("directions").as_list().unwrap();
    assert_eq!(bases.len(), 2);
    for basis in bases {
        assert_eq!(basis.as_real_array().unwrap().0, &[2, 2]);
    }
    let (_, probabilities) = field("rank_probabilities").as_real_array().unwrap();
    assert!((probabilities[1] / probabilities[0] - (-0.5_f64).exp()).abs() < 1e-14);
}
