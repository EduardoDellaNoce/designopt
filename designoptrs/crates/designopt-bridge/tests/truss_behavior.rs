//! Behavior of native truss analysis through the shared bridge.

use designopt_bridge::{ErrorKind, Registry, Value};

/// Build the bridge argument envelope with positional and keyword values.
fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(key, value)| (key.into(), value))
                    .collect(),
            ),
        ),
    ])
}

/// Build one real matrix value.
fn real(shape: Vec<usize>, data: Vec<f64>) -> Value {
    Value::real_array(shape, data).expect("real array")
}

/// Build a one-bar model in plane coordinates. The second node is free in `free_rows`.
fn bar_model(registry: &Registry, free: f64) -> Value {
    let model = registry
        .new_object(
            "TrussModel",
            &arguments(
                vec![
                    real(vec![2, 1], vec![0.0, 1.0]),
                    Value::index_array(vec![1, 2], vec![0, 1]).expect("connectivity"),
                    Value::Real(2.0),
                    Value::Real(3.0),
                    real(vec![2, 1], vec![0.0, 0.006]),
                    real(vec![2, 1], vec![0.0, free]),
                ],
                vec![],
            ),
        )
        .expect("truss model");
    Value::Object(model.object)
}

/// Protect B-parity: C++ and Julia reach truss analysis through the generic bridge call.
#[test]
fn analysis_solves_one_bar_through_the_generic_call() {
    let registry = Registry::standard();
    assert!(registry.families().contains(&"truss"));
    let result = registry
        .call(
            "analyze_truss",
            &arguments(
                vec![bar_model(&registry, f64::NAN)],
                vec![("keep_diagnostics", Value::Bool(true))],
            ),
        )
        .expect("analysis")
        .value;
    let (_, displacements) = result
        .field("displacements")
        .expect("record")
        .expect("displacements")
        .as_real_array()
        .expect("real displacements");
    assert!((displacements[1] - 0.001).abs() < 1e-12);
    assert!(!matches!(
        result.field("diagnostics").expect("record"),
        None | Some(Value::None)
    ));
}

/// The `condition_method` keyword selects the condition method, and the result names it.
/// Regression: a bridge that drops the keyword, a result without the method name, or an unknown
/// method name accepted as the default.
#[test]
fn analysis_names_the_selected_condition_method() {
    let registry = Registry::standard();
    let method = |keywords: Vec<(&str, Value)>| {
        registry
            .call(
                "analyze_truss",
                &arguments(vec![bar_model(&registry, f64::NAN)], keywords),
            )
            .map(|result| {
                result
                    .value
                    .field("condition_method")
                    .expect("record")
                    .cloned()
            })
    };
    assert!(matches!(method(vec![]), Ok(Some(Value::Text(name))) if name == "exact"));
    assert!(matches!(
        method(vec![("condition_method", Value::Text("hager-higham-estimate".into()))]),
        Ok(Some(Value::Text(name))) if name == "hager-higham-estimate"
    ));
    let error = method(vec![("condition_method", Value::Text("estimate".into()))])
        .expect_err("an unknown condition method is an input error");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
}

/// Protect the separate signal: a physical rejection is an Evaluation error with its own detail.
#[test]
fn rejected_design_keeps_a_distinct_error_detail() {
    let registry = Registry::standard();
    let mechanism = registry
        .new_object(
            "TrussModel",
            &arguments(
                vec![
                    real(vec![2, 2], vec![0.0, 0.0, 1.0, 0.0]),
                    Value::index_array(vec![1, 2], vec![0, 1]).expect("connectivity"),
                    Value::Real(1.0),
                    Value::Real(1.0),
                    real(vec![2, 2], vec![0.0, 0.0, 0.0, 1.0]),
                    real(vec![2, 2], vec![0.0, 0.0, f64::NAN, f64::NAN]),
                ],
                vec![],
            ),
        )
        .expect("mechanism model");
    let error = registry
        .call(
            "analyze_truss",
            &arguments(vec![Value::Object(mechanism.object)], vec![]),
        )
        .expect_err("a mechanism has no rigid solution");
    assert_eq!(error.kind, ErrorKind::Evaluation);
    let details = Value::from(*error.details.expect("rejection details"));
    assert!(matches!(
        details.field("truss_rejection").expect("record"),
        Some(Value::Bool(true))
    ));
}
