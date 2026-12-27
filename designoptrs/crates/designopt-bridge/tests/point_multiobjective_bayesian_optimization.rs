//! Check Bayesian acquisition records and retained models across the host bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value,
};

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

fn vector(data: Vec<f64>) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data,
    }
}

struct Costs;

impl HostCallback for Costs {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert!(matches!(shape, [2, 1] | [1, 1]));
        Ok(Value::RealArray {
            shape: vec![shape[0], 2],
            data: points.iter().flat_map(|&x| [x, 2.0 - x]).collect(),
        })
    }
}

struct Constraints;

impl HostCallback for Constraints {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::List(
            points
                .iter()
                .map(|&x| Value::Record(vec![("inequality".into(), vector(vec![x - 1.0]))]))
                .collect(),
        ))
    }
}

struct Stop;

impl HostCallback for Stop {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let step = &args.as_list().unwrap()[0];
        let field = |key| step.field(key).unwrap().unwrap();
        assert_eq!(field("acquisition").as_text().unwrap(), "ehvi");
        assert_eq!(
            field("nondominated").as_bool_array().unwrap().1,
            [true, false, true]
        );
        assert_eq!(field("surrogates").as_list().unwrap().len(), 2);
        Ok(Value::Bool(true))
    }
}

/// A denied archive check must preserve the observation, progress stop and fitted models.
#[test]
fn acquisition_models_remain_callable_after_a_denied_archive_check() -> BridgeResult<()> {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(vec![0.0]), vector(vec![2.0])], vec![]),
        )?
        .object;
    let options = Value::Record(vec![
        ("acquisition".into(), Value::Text("ehvi".into())),
        ("initial_evaluations".into(), Value::UInt(2)),
        ("trial_batch_size".into(), Value::UInt(3)),
        ("fit_hyperparameters".into(), Value::Bool(false)),
        ("hypervolume_reference_point".into(), vector(vec![3.0, 3.0])),
        (
            "evaluation_budget".into(),
            Value::Record(vec![("total".into(), Value::UInt(6))]),
        ),
    ]);
    let result = registry
        .call(
            "multiobjective_bayesian_optimization",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Costs)),
                    Value::Object(bounds),
                ],
                vec![
                    (
                        "initial".into(),
                        Value::RealArray {
                            shape: vec![2, 1],
                            data: vec![1.0, 2.0],
                        },
                    ),
                    (
                        "integer_variables".into(),
                        Value::List(vec![Value::UInt(0)]),
                    ),
                    (
                        "constraints".into(),
                        Value::Callback(CallbackCell::new(Constraints)),
                    ),
                    ("inequality_tolerances".into(), vector(vec![0.0])),
                    ("options".into(), options),
                    ("progress".into(), Value::Callback(CallbackCell::new(Stop))),
                    ("vectorized".into(), Value::Bool(true)),
                ],
            ),
        )?
        .value;
    let field = |key| result.field(key).unwrap().unwrap();
    assert_eq!(field("status").as_text()?, "max_evaluations");
    assert_eq!(field("solver_status").as_text()?, "stopped");
    assert_eq!(field("pareto_designs").as_real_array()?.1, [1.0, 0.0]);
    assert!(matches!(field("feasible"), Value::None));
    assert!(matches!(field("final_hypervolume"), Value::None));
    assert_eq!(field("final_population_constraints").as_list()?.len(), 3);
    assert_eq!(field("model_fits").as_usize()?, 2);
    assert_eq!(field("acquisition_rows").as_usize()?, 1);
    let step = &field("history").as_list()?[0];
    let model = step.field("surrogates")?.unwrap().as_list()?[0].as_object()?;
    let prediction = registry
        .call_method(
            model,
            "predict",
            &arguments(
                vec![step.field("trial_points")?.unwrap().clone()],
                vec![("uncertainty_kind".into(), Value::Text("latent".into()))],
            ),
        )?
        .value;
    assert_eq!(
        prediction.field("uncertainty_kind")?.unwrap().as_text()?,
        "latent"
    );
    assert_eq!(prediction.field("mean")?.unwrap().as_real_array()?.0, &[1]);
    Ok(())
}
