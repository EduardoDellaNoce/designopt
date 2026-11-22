//! Behavior checks for native surrogate values, fit transactions, and callback failure propagation.
//! These private candidates have not been run. Root owns local qualification after Wave 1.

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, ErrorKind, HostCallback, HostFailure, Registry, Value,
};
use std::{cell::Cell, rc::Rc};

/// Build an argument envelope with positional values and exact keyword fields.
fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(keywords.into_iter().map(|(k, v)| (k.into(), v)).collect()),
        ),
    ])
}

/// Build a checked rank-two real array from sample-major rows.
fn rows(count: usize, width: usize, data: Vec<f64>) -> Value {
    Value::real_array(vec![count, width], data).expect("valid fixture shape")
}

/// Read one required documented result field.
fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value
        .field(name)
        .expect("record")
        .expect("documented field")
}

/// Preserve unavailable prediction uncertainty and reject Boolean reals and fractional integer controls.
#[test]
fn prediction_uncertainty_and_scalar_domains_remain_distinct() -> BridgeResult<()> {
    let registry = Registry::standard();
    let prediction = registry
        .new_object(
            "Prediction",
            &arguments(vec![rows(2, 1, vec![1.0, 2.0])], vec![]),
        )?
        .object;
    assert!(matches!(
        registry
            .call_method(
                &prediction,
                "standard_deviation",
                &arguments(vec![], vec![])
            )?
            .value,
        Value::None
    ));
    let index_error = registry
        .call_method(
            &prediction,
            "select",
            &arguments(vec![Value::List(vec![Value::Real(0.5)])], vec![]),
        )
        .expect_err("fractional indices fail");
    assert_eq!(index_error.kind, ErrorKind::Type);
    let boolean_error = registry
        .call(
            "expected_improvement",
            &arguments(
                vec![Value::Object(prediction), Value::UInt(0), Value::Bool(true)],
                vec![],
            ),
        )
        .expect_err("Boolean best response fails");
    assert_eq!(boolean_error.kind, ErrorKind::Type);
    Ok(())
}

/// A failed replacement fit must retain the previous fitted native prediction.
#[test]
fn failed_surrogate_fit_preserves_last_prediction() -> BridgeResult<()> {
    let registry = Registry::standard();
    let model = registry
        .new_object("Surrogate", &arguments(vec![], vec![]))?
        .object;
    registry.call_method(
        &model,
        "fit",
        &arguments(
            vec![
                rows(3, 1, vec![0.0, 1.0, 2.0]),
                rows(3, 1, vec![1.0, 3.0, 5.0]),
            ],
            vec![],
        ),
    )?;
    let before = registry
        .call_method(
            &model,
            "predict",
            &arguments(vec![rows(1, 1, vec![1.5])], vec![]),
        )?
        .value;
    registry
        .call_method(
            &model,
            "fit",
            &arguments(
                vec![rows(1, 1, vec![f64::NAN]), rows(1, 1, vec![f64::NAN])],
                vec![],
            ),
        )
        .expect_err("no accepted training row");
    let after = registry
        .call_method(
            &model,
            "predict",
            &arguments(vec![rows(1, 1, vec![1.5])], vec![]),
        )?
        .value;
    let before = registry
        .call_method(before.as_object()?, "mean", &arguments(vec![], vec![]))?
        .value;
    let after = registry
        .call_method(after.as_object()?, "mean", &arguments(vec![], vec![]))?
        .value;
    assert_eq!(before.as_real_array()?.1, after.as_real_array()?.1);
    assert!((after.as_real_array()?.1[0] - 4.0).abs() < 1e-10);
    Ok(())
}

/// Constant perfect-response metrics keep mathematically unavailable ratios as NaN, never None or zero.
#[test]
fn regression_metrics_preserve_undefined_nan() -> BridgeResult<()> {
    let registry = Registry::standard();
    let result = registry
        .call(
            "regression_metrics",
            &arguments(
                vec![rows(2, 1, vec![3.0, 3.0]), rows(2, 1, vec![3.0, 3.0])],
                vec![],
            ),
        )?
        .value;
    assert_eq!(field(&result, "mse").as_real_array()?.1, &[0.0]);
    assert!(field(&result, "adjusted_r_squared").as_real_array()?.1[0].is_nan());
    Ok(())
}

struct FailingAcquisition {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for FailingAcquisition {
    /// Fail on the first acquisition call. No later native attempt may invoke this host again.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        Err(HostFailure::new("surrogate callback sentinel"))
    }
}

/// Native optimizer translations must return the first host failure and stop subsequent host invocations.
#[test]
fn acquisition_failure_preserves_first_host_message() -> BridgeResult<()> {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let callback = CallbackCell::new(FailingAcquisition {
        calls: calls.clone(),
    });
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(
                vec![
                    Value::real_array(vec![1], vec![0.0])?,
                    Value::real_array(vec![1], vec![1.0])?,
                ],
                vec![],
            ),
        )?
        .object;
    let error = registry
        .call(
            "optimize_acquisition",
            &arguments(
                vec![
                    Value::Callback(callback),
                    Value::Object(bounds),
                    rows(1, 1, vec![0.5]),
                ],
                vec![],
            ),
        )
        .expect_err("host acquisition fails");
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "surrogate callback sentinel");
    assert_eq!(calls.get(), 1);
    Ok(())
}

/// Bayesian uncertainty learning evaluates one proposal per output, so a row cap has no effect there.
/// This protects against a silently ignored `batch_size` option on the bridge `train_active` route.
#[test]
fn bayesian_uncertainty_learning_rejects_batch_size_before_evaluation() -> BridgeResult<()> {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let evaluator = CallbackCell::new(FailingAcquisition {
        calls: calls.clone(),
    });
    let model = registry
        .new_object("Surrogate", &arguments(vec![], vec![]))?
        .object;
    let bounds = registry
        .new_object(
            "DesignBox",
            &arguments(
                vec![
                    Value::real_array(vec![1], vec![0.0])?,
                    Value::real_array(vec![1], vec![1.0])?,
                ],
                vec![],
            ),
        )?
        .object;
    let error = registry
        .call(
            "train_active",
            &arguments(
                vec![
                    Value::Object(model),
                    Value::Callback(evaluator),
                    Value::Object(bounds),
                ],
                vec![
                    ("strategy", Value::Text("bayesian-uncertainty".into())),
                    (
                        "options",
                        Value::Record(vec![("batch_size".into(), Value::UInt(2))]),
                    ),
                ],
            ),
        )
        .expect_err("batch_size does not apply to Bayesian uncertainty");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(calls.get(), 0);
    Ok(())
}

/// The SVM search-validation record is parsed by the bridge and an unknown method fails before any fit.
///
/// Regression: a typo in the bridge parser of `search_validation` fails only for C, C++, and Julia
/// callers, or an unknown method silently keeps the default k-fold search.
#[test]
fn svm_search_validation_rejects_an_unknown_method() -> BridgeResult<()> {
    let registry = Registry::standard();
    let construct = |method: &str| {
        registry.new_object(
            "Classifier",
            &arguments(
                vec![Value::Text("svm".into())],
                vec![(
                    "options",
                    Value::Record(vec![(
                        "search_validation".into(),
                        Value::Record(vec![("method".into(), Value::Text(method.into()))]),
                    )]),
                )],
            ),
        )
    };
    assert!(construct("k-fold").is_ok());
    let error = construct("leave-one-out").unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(
        error.message,
        "search_validation method must be k-fold, holdout, or partition"
    );
    Ok(())
}
