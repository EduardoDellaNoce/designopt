//! Check the conic model, progress records and certificates across the value bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn array(shape: &[usize], data: &[f64]) -> Value {
    Value::RealArray {
        shape: shape.to_vec(),
        data: data.to_vec(),
    }
}

fn args(positional: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(positional))])
}

fn field<'a>(record: &'a Value, key: &str) -> &'a Value {
    record.field(key).unwrap().unwrap()
}

/// Keep the shape and scaling of the symmetric matrix across both methods.
#[test]
fn symmetric_block_round_trip() {
    let registry = Registry::standard();
    let cone = registry
        .new_object("PositiveSemidefiniteCone", &args(vec![Value::UInt(2)]))
        .unwrap()
        .object;
    let dimension = registry
        .call_method(&cone, "dimension", &args(vec![]))
        .unwrap()
        .value;
    assert_eq!(dimension.as_uint().unwrap(), 3);
    let matrix = array(&[2, 2], &[1., 1., 1., 3.]);
    let packed = registry
        .call_method(&cone, "pack", &args(vec![matrix]))
        .unwrap()
        .value;
    let (shape, data) = packed.as_real_array().unwrap();
    assert_eq!(shape, &[3]);
    assert_eq!(data, &[1., std::f64::consts::SQRT_2, 3.]);
    let unpacked = registry
        .call_method(&cone, "unpack", &args(vec![packed]))
        .unwrap()
        .value;
    let (shape, data) = unpacked.as_real_array().unwrap();
    assert_eq!(shape, &[2, 2]);
    assert_eq!(data, &[1., 1., 1., 3.]);
    assert!(
        registry
            .new_object("NonnegativeCone", &args(vec![Value::Bool(true)]))
            .is_err()
    );
}

/// The cone requires the scalar design to equal or exceed the norm of [3, 4].
fn norm_program(registry: &Registry) -> Value {
    let cone = registry
        .new_object("SecondOrderCone", &args(vec![Value::UInt(3)]))
        .unwrap()
        .object;
    let parameters = args(vec![
        array(&[1], &[1.]),
        array(&[0, 1], &[]),
        array(&[0], &[]),
        array(&[3, 1], &[-1., 0., 0.]),
        array(&[3], &[0., 3., 4.]),
        Value::List(vec![Value::Object(cone)]),
    ]);
    Value::Object(
        registry
            .new_object("ConicProgram", &parameters)
            .unwrap()
            .object,
    )
}

/// A checked solution keeps its cone blocks, empty equality family and finite gap.
#[test]
fn conic_solution_preserves_shapes_and_bounds() {
    let registry = Registry::standard();
    let model = norm_program(&registry);
    let object = model.as_object().unwrap();
    let blocks = registry
        .call_method(object, "cones", &args(vec![]))
        .unwrap()
        .value;
    assert_eq!(
        blocks.as_list().unwrap()[0].as_object().unwrap().class(),
        "SecondOrderCone"
    );
    let matrix = registry
        .call_method(object, "A", &args(vec![]))
        .unwrap()
        .value;
    assert_eq!(matrix.as_real_array().unwrap().0, &[0, 1]);
    let result = registry
        .call("solve_conic_program", &args(vec![model]))
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "optimal");
    assert!(field(&result, "success").as_bool().unwrap());
    assert_eq!(
        field(&result, "equality_multipliers")
            .as_real_array()
            .unwrap()
            .0,
        &[0]
    );
    assert_eq!(
        field(&result, "slack_values").as_real_array().unwrap().0,
        &[3]
    );
    assert!((field(&result, "objective_value").as_real().unwrap() - 5.).abs() < 1e-8);
    assert!(field(&result, "dual_lower_bound").as_real().unwrap() <= 5.);
    assert!(field(&result, "duality_gap").as_real().unwrap() >= 0.);
    assert!(matches!(
        field(&result, "infeasibility_certificate"),
        Value::None
    ));
}

struct Stop;

impl HostCallback for Stop {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let step = &args.as_list().unwrap()[0];
        assert_eq!(field(step, "iteration").as_uint().unwrap(), 1);
        assert!(field(step, "tau").as_real().unwrap() > 0.);
        assert_eq!(field(step, "point").as_real_array().unwrap().0, &[1]);
        Ok(Value::Bool(true))
    }
}

/// Stopping without history keeps counts and leaves unavailable evidence absent.
#[test]
fn progress_stops_before_a_claim() {
    let registry = Registry::standard();
    let arguments = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![norm_program(&registry)]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![
                (
                    "options".into(),
                    Value::Record(vec![("history_limit".into(), Value::UInt(0))]),
                ),
                ("progress".into(), Value::Callback(CallbackCell::new(Stop))),
            ]),
        ),
    ]);
    let result = registry
        .call("solve_conic_program", &arguments)
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "stopped");
    assert_eq!(
        field(field(&result, "counts"), "subproblems")
            .as_uint()
            .unwrap(),
        1
    );
    assert!(field(&result, "history").as_list().unwrap().is_empty());
    assert!(matches!(field(&result, "duality_gap"), Value::None));
}
