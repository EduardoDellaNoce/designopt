//! Check that the scalarized driver preserves the evidence behind each tradeoff.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

fn vector(values: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![values.len()],
        data: values.to_vec(),
    }
}

struct Opposed;

impl HostCallback for Opposed {
    fn call(&self, arguments: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, values) = arguments.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, [1]);
        Ok(vector(&[values[0], 1. - values[0]]))
    }
}

/// Keep each original archive observation and the local solve that produced it.
#[test]
fn archive_indices_link_to_scalar_results() -> BridgeResult<()> {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(&[0.]), vector(&[1.])]),
            )]),
        )?
        .object;
    let run = |options| {
        let arguments = Value::Record(vec![
            (
                "positional".into(),
                Value::List(vec![
                    Value::Callback(CallbackCell::new(Opposed)),
                    vector(&[0.2]),
                    Value::Object(bounds.clone()),
                ]),
            ),
            (
                "keywords".into(),
                Value::Record(vec![("options".into(), Value::Record(options))]),
            ),
        ]);
        registry.call("scalarized_pareto_front", &arguments)
    };
    let front = run(vec![
        ("method".into(), Value::Text("epsilon-constraint".into())),
        ("partitions".into(), Value::UInt(2)),
        ("local_solver".into(), Value::Text("sqp".into())),
    ])?
    .value;
    assert_eq!(
        front.field("status")?.unwrap().as_text()?,
        "evaluations_completed"
    );
    let runs = front.field("subproblems")?.unwrap().as_list()?;
    assert_eq!(runs.len(), 5);
    assert_eq!(
        runs[2].field("method")?.unwrap().as_text()?,
        "epsilon-constraint"
    );
    let indices = front.field("archive_indices")?.unwrap().as_list()?;
    let (shape, objectives) = front.field("pareto_objectives")?.unwrap().as_real_array()?;
    assert_eq!(shape, [indices.len(), 2]);
    assert!(indices.len() >= 3);
    for (index, row) in indices.iter().zip(objectives.as_chunks::<2>().0) {
        let run = &runs[index.as_usize()?];
        assert_eq!(run.field("objectives")?.unwrap().as_real_array()?.1, row);
        assert!(
            run.field("result")?
                .unwrap()
                .field("feasible")?
                .unwrap()
                .as_bool()?
        );
    }
    let limited = run(vec![("max_evaluations".into(), Value::UInt(0))])?.value;
    assert!(limited.field("budget_exhausted")?.unwrap().as_bool()?);
    assert!(limited.field("subproblems")?.unwrap().as_list()?.is_empty());
    assert!(run(vec![("unknown".into(), Value::UInt(1))]).is_err());
    Ok(())
}
