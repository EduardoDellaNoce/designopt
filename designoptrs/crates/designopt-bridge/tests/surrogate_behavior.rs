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

/// Own the native one-dimensional unit box `[0, 1]`.
fn unit_bounds(registry: &Registry) -> BridgeResult<Value> {
    Ok(Value::Object(
        registry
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
            .object,
    ))
}

/// Batch acquisition `-(x - 0.3)^2`: one finite score per design row, largest at `x = 0.3`.
struct PeakAtThreeTenths;
impl HostCallback for PeakAtThreeTenths {
    /// Return one score per row of the sample matrix.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, data) = args
            .as_list()
            .and_then(|values| values[0].as_real_array())
            .map_err(|error| HostFailure::new(error.message))?;
        let scores = data.iter().map(|x| -(x - 0.3) * (x - 0.3)).collect();
        Value::real_array(vec![shape[0]], scores).map_err(|error| HostFailure::new(error.message))
    }
}

/// The acquisition search returns one per-start record per start, in start order: the records sum to the
/// combined row and iteration counts, name the termination of their start in snake case, and an unrefined
/// start reports one row, no iteration, and no convergence value.
///
/// Fixture: starts 0.1 and 0.9 on `[0, 1]` with `refined_starts = 1`, so only the start 0.1 is searched.
/// Regression: the bridge drops the native `trials` of the acquisition result, so C, C++, and Julia callers
/// lose the per-start optimizer evidence.
#[test]
fn acquisition_search_reports_one_trial_record_per_start() -> BridgeResult<()> {
    let registry = Registry::standard();
    let result = registry
        .call(
            "optimize_acquisition",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(PeakAtThreeTenths)),
                    unit_bounds(&registry)?,
                    rows(2, 1, vec![0.1, 0.9]),
                ],
                vec![(
                    "options",
                    Value::Record(vec![("refined_starts".into(), Value::UInt(1))]),
                )],
            ),
        )?
        .value;
    let trials = field(&result, "trials").as_list()?;
    assert_eq!(trials.len(), 2);
    let mut rows_sum = 0;
    let mut iterations_sum = 0;
    let terminations = field(&result, "terminations").as_list()?;
    for (trial, termination) in trials.iter().zip(terminations) {
        rows_sum += field(trial, "reported_query_rows").as_uint()?;
        iterations_sum += field(trial, "iterations").as_uint()?;
        assert_eq!(
            field(trial, "termination").as_text()?,
            termination.as_text()?.replace('-', "_")
        );
    }
    assert_eq!(rows_sum, field(&result, "predictor_rows").as_uint()?);
    assert_eq!(
        iterations_sum,
        field(&result, "optimizer_iterations").as_uint()?
    );
    let unrefined = &trials[1];
    assert_eq!(field(unrefined, "termination").as_text()?, "not_refined");
    assert!(matches!(field(unrefined, "converged"), Value::None));
    assert_eq!(field(unrefined, "reported_query_rows").as_uint()?, 1);
    assert_eq!(field(unrefined, "iterations").as_uint()?, 0);
    assert!(field(&trials[0], "converged").as_bool().is_ok());
    Ok(())
}

/// Response `x - 0.5` of each design row: designs at or below 0.5 meet the upper limit 0.
struct HalfResponse;
impl HostCallback for HalfResponse {
    /// Return the response matrix with the shape of the sample matrix.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, data) = args
            .as_list()
            .and_then(|values| values[0].as_real_array())
            .map_err(|error| HostFailure::new(error.message))?;
        Value::real_array(shape.to_vec(), data.iter().map(|x| x - 0.5).collect())
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// The classifier active-learning result reports `proposal_rounds`: with a retained history it equals the
/// history length and exceeds `completed_rounds` by at most one, and a budget that the initial designs exhaust
/// gives zero rounds.
///
/// Fixture: the SVM classifier on `[0, 1]` with the response `x - 0.5`, the initial designs 0 and 1, three
/// rounds of one design from pools of 20 rows, and `max_evaluations` 2 for the exhausted budget.
/// Regression: the bridge drops the native counter of the classifier result, so C, C++, and Julia callers
/// cannot tell the rounds that requested proposals from the completed rounds.
#[test]
fn classifier_learning_reports_proposal_rounds() -> BridgeResult<()> {
    let registry = Registry::standard();
    let run = |max_evaluations: Value| -> BridgeResult<Value> {
        let classifier = registry
            .new_object(
                "Classifier",
                &arguments(vec![Value::Text("svm".into())], vec![]),
            )?
            .object;
        let limits = registry
            .new_object(
                "ResponseLimits",
                &arguments(
                    vec![
                        Value::real_array(vec![1], vec![f64::NAN])?,
                        Value::real_array(vec![1], vec![0.0])?,
                    ],
                    vec![],
                ),
            )?
            .object;
        Ok(registry
            .call(
                "train_classifier_active",
                &arguments(
                    vec![
                        Value::Object(classifier),
                        Value::Callback(CallbackCell::new(HalfResponse)),
                        unit_bounds(&registry)?,
                        Value::Object(limits),
                    ],
                    vec![
                        ("initial_designs", rows(2, 1, vec![0.0, 1.0])),
                        (
                            "options",
                            Value::Record(vec![
                                ("iterations".into(), Value::UInt(3)),
                                ("batch_size".into(), Value::UInt(1)),
                                ("candidate_count".into(), Value::UInt(20)),
                                ("retain_history".into(), Value::Bool(true)),
                                ("max_evaluations".into(), max_evaluations),
                            ]),
                        ),
                        ("seed", Value::UInt(4)),
                    ],
                ),
            )?
            .value)
    };
    let full = run(Value::None)?;
    let rounds = field(&full, "proposal_rounds").as_uint()?;
    let completed = field(&full, "completed_rounds").as_uint()?;
    assert_eq!(rounds, field(&full, "history").as_list()?.len() as u64);
    assert!(rounds >= 1 && rounds >= completed && rounds - completed <= 1);
    let exhausted = run(Value::UInt(2))?;
    assert_eq!(field(&exhausted, "proposal_rounds").as_uint()?, 0);
    Ok(())
}

/// The boundary-band selection keeps the native rule: the inclusive band selects three of five designs,
/// a vector of deficits is one requirement column, the default minimum count of 20 widens the selection
/// to every design, zero designs leave the largest deficit unavailable, and a nonpositive band is an input
/// error with the native text, reported before a deficit error.
///
/// Fixture: the deficits -0.05, 0.2, -0.08, 0.1, -0.4 of the native rustdoc example.
/// Regression: C, C++, and Julia callers cannot select the boundary-band designs of a local refit, a
/// one-requirement vector fails although DesignOptPy accepts it, the first error differs from DesignOptPy,
/// or an unavailable largest deficit becomes a number.
#[test]
fn boundary_band_selection_widens_to_the_minimum_count() -> BridgeResult<()> {
    let registry = Registry::standard();
    let select = |deficits: Value, keywords: Vec<(&str, Value)>| {
        registry
            .call("select_boundary_band", &arguments(vec![deficits], keywords))
            .map(|output| output.value)
    };
    let values = vec![-0.05, 0.2, -0.08, 0.1, -0.4];
    let deficits = rows(5, 1, values.clone());
    let band = select(deficits.clone(), vec![("minimum_count", Value::UInt(2))])?;
    assert_eq!(
        field(&band, "is_selected").as_bool_array()?.1,
        &[true, false, true, true, false]
    );
    let vector = Value::real_array(vec![5], values).expect("valid fixture shape");
    let column = select(vector, vec![("minimum_count", Value::UInt(2))])?;
    assert_eq!(
        field(&column, "is_selected").as_bool_array()?.1,
        &[true, false, true, true, false]
    );
    assert_eq!(field(&band, "design_count").as_uint()?, 3);
    assert_eq!(field(&band, "largest_deficit").as_real()?, 0.1);
    assert!(!field(&band, "is_widened").as_bool()?);
    assert_eq!(field(&band, "band").as_real()?, 0.1);

    let widened = select(deficits, vec![])?;
    assert!(field(&widened, "is_widened").as_bool()?);
    assert_eq!(field(&widened, "design_count").as_uint()?, 5);
    assert_eq!(field(&widened, "minimum_count").as_uint()?, 20);

    let empty = select(rows(0, 1, vec![]), vec![])?;
    assert!(matches!(field(&empty, "largest_deficit"), Value::None));
    assert_eq!(field(&empty, "design_count").as_uint()?, 0);

    let nonfinite = Value::real_array(vec![1], vec![f64::NAN]).expect("valid fixture shape");
    let error = select(nonfinite, vec![("band", Value::Real(0.0))]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error.message.ends_with("band must be positive and finite"),
        "{}",
        error.message
    );
    Ok(())
}
