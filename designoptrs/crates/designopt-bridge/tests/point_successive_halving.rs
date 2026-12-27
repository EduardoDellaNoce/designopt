//! Check multi-fidelity callbacks and rung evidence through the bridge registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

struct Cost;

impl HostCallback for Cost {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let inputs = args.as_list().unwrap();
        let (shape, points) = inputs[0].as_real_array().unwrap();
        let resource = inputs[1].as_real().unwrap();
        assert_eq!(shape, [points.len(), 1]);
        Ok(Value::RealArray {
            shape: shape.to_vec(),
            data: points.iter().map(|x| x + resource).collect(),
        })
    }
}

struct StopAtTarget;

impl HostCallback for StopAtTarget {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let rung = &args.as_list().unwrap()[0];
        let size = field(rung, "planned_size").as_usize().unwrap();
        assert_eq!(field(rung, "values").as_real_array().unwrap().0, [size]);
        Ok(Value::Bool(
            field(rung, "resource").as_real().unwrap() == 4.,
        ))
    }
}

fn run(maximum: f64, keywords: Vec<(String, Value)>) -> BridgeResult<Value> {
    let registry = Registry::standard();
    let fixed = Value::RealArray {
        shape: vec![1],
        data: vec![2.],
    };
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![fixed.clone(), fixed]),
            )]),
        )?
        .object;
    let inputs = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Callback(CallbackCell::new(Cost)),
                Value::Object(bounds),
                Value::Real(1.),
                Value::Real(maximum),
            ]),
        ),
        ("keywords".into(), Value::Record(keywords)),
    ]);
    Ok(registry.call("successive_halving", &inputs)?.value)
}

/// A stop at full resource wins both exact budget ties and retains the complete schedule.
#[test]
fn callback_sees_the_target_rung_before_budget_checks() -> BridgeResult<()> {
    let options = Value::Record(vec![
        ("brackets".into(), Value::Text("single".into())),
        ("reduction_factor".into(), Value::UInt(2)),
        ("n_designs".into(), Value::UInt(6)),
        ("history_limit".into(), Value::UInt(1)),
    ]);
    let result = run(
        4.,
        vec![
            ("options".into(), options),
            (
                "progress".into(),
                Value::Callback(CallbackCell::new(StopAtTarget)),
            ),
            ("evaluation_budget".into(), Value::UInt(10)),
            ("resource_budget".into(), Value::Real(16.)),
        ],
    )?;
    assert_eq!(field(&result, "status").as_text()?, "stopped");
    assert!(!field(&result, "success").as_bool()?);
    assert!(!field(&result, "budget_exhausted").as_bool()?);
    assert_eq!(field(&result, "objective_value").as_real()?, 6.);
    assert_eq!(field(&result, "point").as_real_array()?.1, [2.]);
    let counts = field(&result, "counts");
    assert_eq!(field(counts, "resource").as_real()?, 16.);
    assert_eq!(field(counts, "objective").as_uint()?, 10);
    assert_eq!(field(counts, "objective_batches").as_uint()?, 3);
    assert_eq!(field(&result, "rungs").as_list()?.len(), 3);
    let history = field(&result, "history").as_list()?;
    assert_eq!(history.len(), 1);
    assert_eq!(field(&history[0], "iteration").as_uint()?, 3);
    assert_eq!(
        field(field(&result, "initial_rng_state"), "word_pos").as_uint()?,
        0
    );
    Ok(())
}

/// An oversized planned count must reach the host without wrapping or rounding.
#[test]
fn planned_size_above_u64_is_decimal_text() -> BridgeResult<()> {
    let options = Value::Record(vec![
        ("reduction_factor".into(), Value::UInt(2)),
        ("max_evaluations".into(), Value::UInt(1)),
    ]);
    let result = run(2_f64.powi(64), vec![("options".into(), options)])?;
    let first = &field(&result, "rungs").as_list()?[0];
    assert_eq!(
        field(first, "planned_size").as_text()?,
        "18446744073709551616"
    );
    assert_eq!(field(first, "designs").as_real_array()?.0, [1, 1]);
    assert_eq!(field(&result, "status").as_text()?, "max_evaluations");
    Ok(())
}
