//! Expose conjugacy formulas and restart evidence through the foreign language bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

fn pair(x: f64, y: f64) -> Value {
    Value::RealArray {
        shape: vec![2],
        data: vec![x, y],
    }
}

/// The third vector determines the directional curvature of Hager-Zhang.
#[test]
fn public_coefficient_uses_the_previous_direction() {
    let args = arguments(vec![pair(1., 2.), pair(3., -1.), pair(-3., 1.)], vec![]);
    let value = Registry::standard()
        .call("hager_zhang_coefficient", &args)
        .unwrap()
        .value;
    assert!((value.as_real().unwrap() - 62. / 81.).abs() < 1e-14);
}

struct Quadratic;
impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, x) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(0.25 * x[0].powi(2) + x[1].powi(2)))
    }
}

/// Powell discards the raw Dai-Yuan coefficient even without a retained line trace.
#[test]
fn powell_restart_overrides_dai_yuan() {
    let registry = Registry::standard();
    let domain = arguments(vec![pair(-5., -5.), pair(5., 5.)], vec![]);
    let bounds = registry.new_object("PointBounds", &domain).unwrap().object;
    let options = Value::Record(vec![
        ("max_iterations".into(), Value::UInt(2)),
        ("retain_line_search".into(), Value::Bool(false)),
        ("beta".into(), Value::Text("dai-yuan".into())),
        ("restart".into(), Value::Text("powell".into())),
        (
            "line_search".into(),
            Value::Record(vec![(
                "kind".into(),
                Value::Text("strong-wolfe-search".into()),
            )]),
        ),
    ]);
    let input = arguments(
        vec![
            Value::Text("conjugate-gradient".into()),
            Value::Callback(CallbackCell::new(Quadratic)),
            pair(2., 0.5),
            Value::Object(bounds),
        ],
        vec![("options".into(), options)],
    );
    let output = registry.call("optimize_gradient", &input).unwrap();
    let step = &output
        .value
        .field("history")
        .unwrap()
        .unwrap()
        .as_list()
        .unwrap()[1];
    let field = |key: &str| step.field(key).unwrap().unwrap();
    assert!(field("restarted").as_bool().unwrap());
    assert!((field("conjugacy_coefficient").as_real().unwrap() - 0.5).abs() < 1e-8);
    assert_eq!(field("effective_coefficient").as_real().unwrap(), 0.0);
    assert_eq!(
        field("line_search_name").as_text().unwrap(),
        "strong_wolfe_search"
    );
}
