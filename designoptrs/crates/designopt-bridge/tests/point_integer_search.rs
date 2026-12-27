//! Check nonlinear integer search callbacks and nested results at the bridge boundary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn field<'a>(record: &'a Value, name: &str) -> &'a Value {
    record.field(name).unwrap().unwrap()
}

fn vector(x: f64) -> Value {
    Value::real_array(vec![1], vec![x]).unwrap()
}

fn coordinate(point: &Value) -> f64 {
    point.as_real_array().unwrap().1[0]
}

struct Callback<F>(F);

impl<F: Fn(&Value) -> Value> HostCallback for Callback<F> {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        Ok((self.0)(&args.as_list().unwrap()[0]))
    }
}

fn callback(f: impl Fn(&Value) -> Value + 'static) -> Value {
    Value::Callback(CallbackCell::new(Callback(f)))
}

fn request(registry: &Registry, mut keywords: Vec<(String, Value)>) -> Value {
    let bounds = registry
        .new_object(
            "PointBounds",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![vector(0.), vector(2.)]),
            )]),
        )
        .unwrap()
        .object;
    let cost = callback(|x| Value::Real((coordinate(x) - 1.).powi(2)));
    keywords.push((
        "gradient".into(),
        callback(|x| vector(2. * (coordinate(x) - 1.))),
    ));
    keywords.push((
        "integer_variables".into(),
        Value::List(vec![Value::UInt(0)]),
    ));
    Value::Record(vec![
        (
            "positional".into(),
            Value::List(vec![cost, vector(1.), Value::Object(bounds)]),
        ),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// A checked gap needs both derivative callbacks and the caller's convexity declaration.
#[test]
fn convex_searches_keep_local_and_master_evidence() {
    let registry = Registry::standard();
    for method in ["nonlinear_branch_and_bound", "outer_approximation"] {
        let mut options = vec![
            ("assume_convex".into(), Value::Bool(true)),
            ("local_solver".into(), Value::Text("sqp".into())),
        ];
        if method == "outer_approximation" {
            options.push((
                "master_options".into(),
                Value::Record(vec![("history_limit".into(), Value::UInt(0))]),
            ));
        }
        let constraints = callback(|x| Value::List(vec![vector(coordinate(x) - 1.5), Value::None]));
        let jacobian = callback(|_| {
            Value::List(vec![
                Value::real_array(vec![1, 1], vec![1.]).unwrap(),
                Value::real_array(vec![0, 1], vec![]).unwrap(),
            ])
        });
        let input = request(
            &registry,
            vec![
                ("options".into(), Value::Record(options)),
                ("constraints".into(), constraints),
                ("jacobian".into(), jacobian),
            ],
        );
        let result = registry.call(method, &input).unwrap().value;
        assert!(field(&result, "absolute_gap").as_real().unwrap() < 1e-5);
        let runs = field(&result, "local_runs").as_list().unwrap();
        let local = field(&runs[0], "result");
        assert_eq!(
            field(field(local, "details"), "kind").as_text().unwrap(),
            "constrained"
        );
        if method == "outer_approximation" {
            let history = field(&result, "history").as_list().unwrap();
            let master = field(&history[0], "master");
            assert!(field(master, "history").as_list().unwrap().is_empty());
        }
    }
}

/// A spatial search passes actual interval handles to the provider and retains its relaxation.
#[test]
fn spatial_search_reads_interval_matrices() {
    let registry = Registry::standard();
    let two = registry
        .new_object(
            "Interval",
            &Value::Record(vec![(
                "positional".into(),
                Value::List(vec![Value::Real(2.), Value::Real(2.)]),
            )]),
        )
        .unwrap()
        .object;
    let hessians = callback(move |coordinates| {
        coordinates.as_list().unwrap()[0].as_object().unwrap();
        let row = Value::List(vec![Value::Object(two.clone())]);
        Value::List(vec![Value::List(vec![row])])
    });
    let input = request(&registry, vec![("interval_hessians".into(), hessians)]);
    let result = registry
        .call("spatial_branch_and_bound", &input)
        .unwrap()
        .value;
    assert!(field(&result, "bound_rigorous").as_bool().unwrap());
    assert!(
        !field(&result, "relaxation_runs")
            .as_list()
            .unwrap()
            .is_empty()
    );
    let history = field(&result, "history").as_list().unwrap();
    field(&history[0], "bounds").as_object().unwrap();
}

/// A progress callback can stop an affine-constrained search with history disabled.
#[test]
fn callback_receives_the_node_without_history() {
    let registry = Registry::standard();
    let rows = Value::Record(vec![
        (
            "inequality_matrix".into(),
            Value::real_array(vec![1, 1], vec![1.]).unwrap(),
        ),
        ("inequality_rhs".into(), vector(1.5)),
    ]);
    let progress = callback(|node| {
        field(node, "constraints").as_object().unwrap();
        Value::Bool(true)
    });
    let input = request(
        &registry,
        vec![
            ("linear_constraints".into(), rows),
            ("progress".into(), progress),
            (
                "options".into(),
                Value::Record(vec![("retain_history".into(), Value::Bool(false))]),
            ),
        ],
    );
    let result = registry
        .call("nonlinear_branch_and_bound", &input)
        .unwrap()
        .value;
    assert_eq!(field(&result, "status").as_text().unwrap(), "stopped");
    assert!(field(&result, "history").as_list().unwrap().is_empty());
}

/// Reject nested search solvers and unknown local settings.
#[test]
fn search_options_restrict_the_inner_solver() {
    let registry = Registry::standard();
    for (name, value) in [
        ("local_solver", Value::Text("outer-approximation".into())),
        (
            "local_options",
            Value::Record(vec![("assume_convex".into(), Value::Bool(true))]),
        ),
    ] {
        let options = Value::Record(vec![(name.into(), value)]);
        let input = request(&registry, vec![("options".into(), options)]);
        assert!(registry.call("nonlinear_branch_and_bound", &input).is_err());
    }
}
