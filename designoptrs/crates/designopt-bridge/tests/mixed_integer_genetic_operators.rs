//! Verify mixed-integer operator inputs and the two recorded proposal stages.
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

/// One integer coordinate in [0, 3].
struct Linear;

impl HostCallback for Linear {
    /// Only integral designs may reach the objective.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(point[0].fract(), 0.0);
        Ok(Value::Real(point[0]))
    }
}

/// A small scale isolates the location term and makes premature rounding visible.
#[test]
fn operator_parameters_and_fractional_children_cross_the_bridge() {
    let registry = Registry::standard();
    let face = |x| Value::real_array(vec![1], vec![x]).unwrap();
    let matrix = |x| Value::real_array(vec![1, 1], vec![x]).unwrap();
    let bounds = Value::Object(
        registry
            .new_object("DesignBox", &arguments(vec![face(0.), face(3.)], vec![]))
            .unwrap()
            .object,
    );
    let indices = (
        "integer_variables".into(),
        Value::List(vec![Value::UInt(0)]),
    );
    let settings = vec![
        ("location".into(), Value::Real(0.25)),
        ("integer_scale".into(), Value::Real(1e-20)),
    ];
    let mut keywords = settings.clone();
    keywords.push(indices.clone());
    keywords.push(("truncate".into(), Value::Bool(false)));
    let children = registry
        .call(
            "laplace_crossover",
            &arguments(vec![matrix(0.), matrix(2.)], keywords),
        )
        .unwrap()
        .value;
    let first = &children.as_list().unwrap()[0];
    assert_eq!(first.as_real_array().unwrap().1, &[0.5]);
    let proposal = registry
        .call(
            "power_mutation",
            &arguments(vec![first.clone(), bounds.clone()], vec![indices.clone()]),
        )
        .unwrap()
        .value;
    assert_eq!(proposal.as_real_array().unwrap().1[0].fract(), 0.0);

    let options = Value::Record(vec![
        (
            "population".into(),
            Value::Record(vec![
                ("max_iterations".into(), Value::UInt(1)),
                ("population_size".into(), Value::UInt(2)),
            ]),
        ),
        ("crossover_options".into(), Value::Record(settings)),
        (
            "mutation_options".into(),
            Value::Record(vec![("integer_exponent".into(), Value::Real(2.0))]),
        ),
        ("crossover".into(), Value::Text("laplace".into())),
        ("mutation".into(), Value::Text("power".into())),
    ]);
    let result = registry
        .call(
            "optimize_population_domain",
            &arguments(
                vec![
                    Value::Text("genetic-algorithm".into()),
                    Value::Callback(CallbackCell::new(Linear)),
                    bounds,
                ],
                vec![
                    indices,
                    (
                        "initial".into(),
                        Value::real_array(vec![2, 1], vec![0., 2.]).unwrap(),
                    ),
                    ("options".into(), options),
                ],
            ),
        )
        .unwrap()
        .value;
    let step = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
    let details = step.field("details").unwrap().unwrap();
    assert_eq!(
        details
            .field("offspring")
            .unwrap()
            .unwrap()
            .as_real_array()
            .unwrap()
            .1,
        &[0.5, 2.5]
    );
    assert!(
        details
            .field("candidates")
            .unwrap()
            .unwrap()
            .as_real_array()
            .unwrap()
            .1
            .iter()
            .all(|x| x.fract() == 0.0)
    );
}
