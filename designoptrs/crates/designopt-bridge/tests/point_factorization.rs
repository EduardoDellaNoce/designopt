//! Native factor objects must pass through the point registry without losing dimensions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{Registry, Value};

fn args(positional: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(positional))])
}

/// Exercise the factory, factor evidence, both solve ranks and the secular equation.
#[test]
fn the_bridge_preserves_factor_objects_and_solution_shapes() {
    let registry = Registry::standard();
    let matrix = Value::RealArray {
        shape: vec![2, 2],
        data: vec![0., 2., 2., 0.],
    };
    let vector = Value::RealArray {
        shape: vec![2],
        data: vec![4., 6.],
    };
    let factors = registry
        .call("bunch_kaufman", &args(vec![matrix.clone()]))
        .unwrap()
        .value;
    let object = factors.as_object().unwrap();
    let call = |name: &str, values| {
        registry
            .call_method(object, name, &args(values))
            .unwrap()
            .value
    };
    assert_eq!(
        call("permutation", vec![]).as_index_array().unwrap().1,
        &[0, 1]
    );
    let counts = call("inertia", vec![]);
    let signs: Vec<_> = counts
        .as_list()
        .unwrap()
        .iter()
        .map(|x| x.as_uint().unwrap())
        .collect();
    assert_eq!(signs, [1, 1, 0]);
    assert_eq!(
        call("solve", vec![vector.clone()])
            .as_real_array()
            .unwrap()
            .1,
        &[3., 2.]
    );
    let identity = call("solve", vec![matrix]);
    assert_eq!(identity.as_real_array().unwrap().0, &[2, 2]);
    assert_eq!(identity.as_real_array().unwrap().1, &[1., 0., 0., 1.]);
    let result = registry
        .call(
            "trust_region_secular_equation",
            &args(vec![vector, identity, Value::Real(2.)]),
        )
        .unwrap()
        .value;
    let pair = result.as_list().unwrap();
    assert_eq!(pair.len(), 2);
    assert!((pair[0].as_real().unwrap() - (1.0 / 52.0_f64.sqrt() - 0.5)).abs() < 1e-14);
}
