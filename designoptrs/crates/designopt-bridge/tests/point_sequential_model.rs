//! Check observed designs and progress records across the sequential search bindings.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

fn vector(data: Vec<f64>) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data,
    }
}

struct Linear;

impl HostCallback for Linear {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, [points.len(), 1]);
        Ok(vector(points.to_vec()))
    }
}

struct Stop;

impl HostCallback for Stop {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let trial = &args.as_list().unwrap()[0];
        assert_eq!(field(trial, "iteration").as_uint().unwrap(), 1);
        assert_eq!(
            field(field(trial, "counts"), "objective")
                .as_uint()
                .unwrap(),
            4
        );
        Ok(Value::Bool(true))
    }
}

/// Each method must expose the same completed trial to progress and retained history.
#[test]
fn progress_stops_after_the_first_trial_and_preserves_model_evidence() {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(vec![0.0]), vector(vec![3.0])]),
            )]),
        )
        .unwrap()
        .object;
    for (name, initial, extra, fits) in [
        (
            "radial_basis_optimization",
            "initial_evaluations",
            ("candidates", Value::Text("dycors".into())),
            1,
        ),
        (
            "tree_parzen_estimator",
            "n_startup",
            ("n_candidates", Value::UInt(7)),
            2,
        ),
        (
            "random_forest_optimization",
            "initial_evaluations",
            ("n_trees", Value::UInt(4)),
            1,
        ),
    ] {
        let mixed = name != "radial_basis_optimization";
        let options = Value::Record(vec![
            (initial.into(), Value::UInt(3)),
            (extra.0.into(), extra.1),
            ("seed".into(), Value::UInt(17)),
        ]);
        let starts = Value::RealArray {
            shape: vec![3, 1],
            data: if mixed {
                vec![0.1, 0.9, 2.2]
            } else {
                vec![0., 1., 2.]
            },
        };
        let mut keywords = vec![
            ("initial_design".into(), starts),
            ("options".into(), options),
            ("vectorized".into(), Value::Bool(true)),
            ("progress".into(), Value::Callback(CallbackCell::new(Stop))),
        ];
        if mixed {
            keywords.push((
                "integer_variables".into(),
                Value::List(vec![Value::UInt(0)]),
            ));
        }
        let result = registry
            .call(
                name,
                &Value::Record(vec![
                    (
                        "positional".into(),
                        Value::List(vec![
                            Value::Callback(CallbackCell::new(Linear)),
                            Value::Object(bounds.clone()),
                        ]),
                    ),
                    ("keywords".into(), Value::Record(keywords)),
                ]),
            )
            .unwrap()
            .value;
        assert_eq!(field(&result, "status").as_text().unwrap(), "stopped");
        assert_eq!(field(&result, "model_fits").as_uint().unwrap(), fits);
        let (shape, data) = field(&result, "observed_points").as_real_array().unwrap();
        assert_eq!(shape, [4, 1]);
        assert_eq!(&data[..3], &[0., 1., 2.]);
        assert_eq!(
            field(&result, "observed_values").as_real_array().unwrap().1,
            data
        );
        let history = field(&result, "history").as_list().unwrap();
        assert_eq!(history.len(), 1);
        let trial = &history[0];
        assert_eq!(field(trial, "trial_value").as_real().unwrap(), data[3]);
        match name {
            "radial_basis_optimization" => {
                let (_, errors) = field(trial, "loo_errors").as_real_array().unwrap();
                assert_eq!(errors.len(), 3);
                assert!(errors.iter().all(|e| e.abs() < 1e-12));
            }
            "tree_parzen_estimator" => {
                assert_eq!(
                    field(trial, "candidate_points").as_real_array().unwrap().0,
                    [7, 1]
                );
                assert_eq!(field(trial, "log_ratios").as_real_array().unwrap().0, [7]);
            }
            _ => {
                assert!(matches!(
                    field(trial, "source").as_text().unwrap(),
                    "pool" | "local"
                ));
                assert!(field(trial, "expected_improvement").as_real().unwrap() >= 0.0);
            }
        }
    }
}
