//! Stochastic sample callbacks through the point bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct Samples {
    gradient: bool,
}

impl HostCallback for Samples {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let inputs = args.as_list().unwrap();
        let (shape, points) = inputs[0].as_real_array().unwrap();
        let (index_shape, ids) = inputs[1].as_index_array().unwrap();
        assert_eq!(shape, [2, 1]);
        assert_eq!(index_shape, [2]);
        assert!(ids == [0, 1] || ids == [1, 0]);
        assert_eq!(points[0], points[1]);
        let data = points
            .iter()
            .zip(ids)
            .map(|(&x, &i)| {
                let error = x - [1.0, 3.0][i as usize];
                if self.gradient {
                    error
                } else {
                    0.5 * error * error
                }
            })
            .collect();
        Ok(Value::RealArray {
            shape: shape.to_vec(),
            data,
        })
    }
}

/// A loss column and typed sample indices reach the native stationarity check.
#[test]
fn stochastic_gradient_preserves_rows_and_evidence() {
    let inputs = Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Callback(CallbackCell::new(Samples { gradient: false })),
                Value::Callback(CallbackCell::new(Samples { gradient: true })),
                Value::UInt(2),
                Value::RealArray {
                    shape: vec![1],
                    data: vec![0.0],
                },
            ]),
        ),
        (
            "keywords".into(),
            Value::Record(vec![
                ("evaluation_budget".into(), Value::UInt(10)),
                ("seed".into(), Value::UInt(2)),
                (
                    "options".into(),
                    Value::Record(vec![
                        ("update".into(), Value::Text("momentum".into())),
                        ("schedule".into(), Value::Text("inverse-time".into())),
                        ("learning_rate".into(), Value::Real(1.0)),
                        ("max_iterations".into(), Value::UInt(1)),
                    ]),
                ),
            ]),
        ),
    ]);
    let result = Registry::standard()
        .call("stochastic_gradient", &inputs)
        .unwrap()
        .value;
    let field = |key| result.field(key).unwrap().unwrap();
    assert_eq!(field("status").as_text().unwrap(), "converged");
    assert_eq!(field("point").as_real_array().unwrap().1, [2.0]);
    assert_eq!(field("objective_value").as_real().unwrap(), 0.5);
    assert_eq!(field("projected_gradient_norm").as_real().unwrap(), 0.0);
    assert_eq!(
        field("counts")
            .field("gradient")
            .unwrap()
            .unwrap()
            .as_uint()
            .unwrap(),
        6
    );
    let history = field("history").as_list().unwrap();
    assert_eq!(history.len(), 1);
    assert!(matches!(
        history[0].field("objective_value").unwrap(),
        Some(Value::None)
    ));
    assert!(field("initial_rng_state").field("seed").unwrap().is_some());
}
