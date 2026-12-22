//! Verify trust-region model selection and evidence through the registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn vector(x: f64) -> Value {
    Value::RealArray {
        shape: vec![1],
        data: vec![x],
    }
}

enum Quadratic {
    Value,
    Gradient,
}

impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let x = args
            .as_list()
            .unwrap()
            .last()
            .unwrap()
            .as_real_array()
            .unwrap()
            .1[0];
        Ok(match self {
            Self::Value => Value::Real(-x * x / 2.0),
            Self::Gradient => vector(-x),
        })
    }
}

/// The selected update determines whether the second model has negative curvature.
#[test]
fn registry_exposes_model_inertia_and_update_decisions() {
    let registry = Registry::standard();
    let domain = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(-5.0), vector(5.0)]),
            )]),
        )
        .unwrap()
        .object;
    for (model, negative) in [("sr1", 1), ("bfgs", 0)] {
        let result = registry
            .call(
                "trust_region",
                &Value::Record(vec![
                    (
                        "positional".into(),
                        Value::List(vec![
                            Value::Callback(CallbackCell::new(Quadratic::Value)),
                            vector(1.0),
                            Value::Object(domain.clone()),
                        ]),
                    ),
                    (
                        "keywords".into(),
                        Value::Record(vec![
                            (
                                "gradient".into(),
                                Value::Callback(CallbackCell::new(Quadratic::Gradient)),
                            ),
                            (
                                "options".into(),
                                Value::Record(vec![("hessian".into(), Value::Text(model.into()))]),
                            ),
                        ]),
                    ),
                ]),
            )
            .unwrap()
            .value;
        let history = result.field("history").unwrap().unwrap().as_list().unwrap();
        let skipped = history[0].field("hessian_update_skipped").unwrap().unwrap();
        assert!(matches!(skipped, Value::Bool(false)));
        let counts = history[1]
            .field("hessian_inertia")
            .unwrap()
            .unwrap()
            .as_list()
            .unwrap();
        assert_eq!(counts[1].as_uint().unwrap(), negative);
    }
}
