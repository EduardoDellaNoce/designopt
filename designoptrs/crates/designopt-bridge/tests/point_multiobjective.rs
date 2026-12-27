//! Check reference geometry and volume argument routing through the registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{Registry, Value};

fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(name, v)| (name.into(), v))
                    .collect(),
            ),
        ),
    ])
}

/// Exercise both layers, vector scores, extrema and matrix normalization.
#[test]
fn registry_preserves_reference_geometry_shapes() {
    let registry = Registry::standard();
    let run = |name: &str, values, options| {
        registry
            .call(name, &arguments(values, options))
            .unwrap()
            .value
    };
    let rows = run(
        "reference_directions",
        vec![Value::UInt(2), Value::UInt(1)],
        vec![("inner_partitions", Value::UInt(1))],
    );
    assert_eq!(rows.as_real_array().unwrap().0, &[4, 2]);
    let ideal = run("ideal_point", vec![rows.clone()], vec![]);
    let nadir = run("nadir_estimate", vec![rows.clone()], vec![]);
    assert_eq!(ideal.as_real_array().unwrap().1, &[0., 0.]);
    assert_eq!(nadir.as_real_array().unwrap().1, &[1., 1.]);
    let scaled = run("normalize_by_intercepts", vec![rows.clone()], vec![]);
    assert_eq!(scaled.as_real_array().unwrap().0, &[4, 2]);
    let scores = run(
        "achievement_scalarizing_function",
        vec![rows, ideal, nadir],
        vec![("augmentation", Value::Real(0.5))],
    );
    assert_eq!(scores.as_real_array().unwrap().1, &[1.5, 1.5, 1.25, 1.25]);
}

/// A singleton covers the whole sampling box. Both paths must agree exactly.
#[test]
fn registry_accepts_exact_and_sampled_contributions() {
    let registry = Registry::standard();
    let rows = Value::RealArray {
        shape: vec![1, 2],
        data: vec![0., 0.],
    };
    let target = Value::RealArray {
        shape: vec![2],
        data: vec![2., 3.],
    };
    let run = |options| {
        registry.call(
            "hypervolume_contributions",
            &arguments(vec![rows.clone(), target.clone()], options),
        )
    };
    for options in [
        vec![],
        vec![
            ("monte_carlo_samples", Value::UInt(10)),
            ("rng", Value::UInt(9)),
        ],
    ] {
        assert_eq!(
            run(options).unwrap().value.as_real_array().unwrap().1,
            &[6.]
        );
    }
    assert!(run(vec![("rng", Value::UInt(9))]).is_err());
}
