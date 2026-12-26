//! Check the stochastic global optimization (StoGO) host interface.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

fn vector(x: f64) -> Value {
    Value::real_array(vec![1], vec![x]).unwrap()
}

struct Linear;
impl HostCallback for Linear {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(-point[0]))
    }
}

struct Gradient;
impl HostCallback for Gradient {
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let point = &args.as_list().unwrap()[0];
        let probe = scope
            .request("point.objective", point)
            .map_err(|error| HostFailure::new(error.message))?;
        assert_eq!(
            probe.as_real().unwrap(),
            -point.as_real_array().unwrap().1[0]
        );
        Ok(vector(-1.))
    }
}

struct Stop;
impl HostCallback for Stop {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let step = &args.as_list().unwrap()[0];
        field(step, "bounds").as_object().unwrap();
        assert_eq!(field(step, "estimated_lower_bound").as_real().unwrap(), -1.);
        assert_eq!(field(step, "starts").as_real_array().unwrap().0, &[1, 1]);
        Ok(Value::Bool(true))
    }
}

fn request(registry: &Registry, keywords: Vec<(String, Value)>) -> Value {
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(0.), vector(1.)]),
            )]),
        )
        .unwrap()
        .object;
    Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![
                Value::Callback(CallbackCell::new(Linear)),
                vector(0.25),
                Value::Object(bounds),
            ]),
        ),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// Stop at the root and retain the local evidence without retaining box history.
#[test]
fn progress_and_counted_probes_work_without_history() {
    let registry = Registry::standard();
    let options = Value::Record(vec![
        ("starts_per_box".into(), Value::UInt(1)),
        ("retain_history".into(), Value::Bool(false)),
    ]);
    let input = request(
        &registry,
        vec![
            ("options".into(), options),
            (
                "gradient".into(),
                Value::Callback(CallbackCell::new(Gradient)),
            ),
            ("progress".into(), Value::Callback(CallbackCell::new(Stop))),
        ],
    );
    let result = registry.call("stogo", &input).unwrap().value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "stopped");
    assert!(!field(&result, "success").as_bool().unwrap());
    assert!(field(&result, "history").as_list().unwrap().is_empty());
    let runs = field(&result, "local_runs").as_list().unwrap();
    assert_eq!(runs.len(), 1);
    let local = field(&runs[0], "result");
    assert_eq!(
        field(field(local, "details"), "kind").as_text().unwrap(),
        "limited-memory-bfgs"
    );
    let objective_rows =
        |item: &Value| field(field(item, "counts"), "objective").as_uint().unwrap();
    // The sample and its gradient probe add two objective rows outside the local solve.
    assert_eq!(objective_rows(&result), objective_rows(&runs[0]) + 2);
}

/// A one-row workflow budget leaves the initial observation and no randomized local runs.
#[test]
fn workflow_keeps_the_budget_stop_and_partial_evidence() {
    let registry = Registry::standard();
    let input = request(
        &registry,
        vec![
            ("solver".into(), Value::Text("stogo".into())),
            ("evaluation_budget".into(), Value::UInt(1)),
            (
                "options".into(),
                Value::Record(vec![("gradient_step".into(), vector(1e-5))]),
            ),
        ],
    );
    let result = registry.call("solve", &input).unwrap().value;
    let details = field(&result, "details");
    assert_eq!(field(details, "kind").as_text().unwrap(), "stogo");
    let search = field(details, "result");
    assert_eq!(
        field(search, "status").as_text().unwrap(),
        "max_evaluations"
    );
    assert_eq!(field(search, "objective_value").as_real().unwrap(), -0.25);
    assert!(field(search, "budget_exhausted").as_bool().unwrap());
    assert!(field(search, "local_runs").as_list().unwrap().is_empty());
    assert!(matches!(field(search, "initial_rng_state"), Value::None));
}
