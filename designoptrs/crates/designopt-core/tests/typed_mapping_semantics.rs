//! Typed adapters preserve unavailable groups, source precedence, finite surrogate domains, and moved model evidence.

use designopt_core::{
    BottomUpMapping, CallableMapping, CallableMappingResponseMetadata, DesignOptError,
    MappingPrediction, MappingResult, MeasureOutput, SurrogateMapping,
};
use ndarray::{Array1, Array2, ArrayView2, array};

/// This payload deliberately has no Clone implementation.
struct Audit {
    count: usize,
}

/// Available empty system feasibility overrides separate callbacks and defaults; executed callbacks retain both typed outputs.
#[test]
fn callable_precedence_and_bridge_metadata_preserve_separate_typed_outputs() {
    let mut system_calls = 0;
    let mut feasibility_calls = 0;
    let system = |points: ArrayView2<'_, f64>| {
        system_calls += 1;
        MappingResult::new(
            points.nrows(),
            Some(points.to_owned()),
            (system_calls == 1).then(|| Array2::zeros((points.nrows(), 0))),
            Some(Audit {
                count: system_calls,
            }),
        )
    };
    let feasibility = |points: ArrayView2<'_, f64>| {
        feasibility_calls += 1;
        Ok(MeasureOutput {
            values: Array2::from_elem((points.nrows(), 1), f64::INFINITY),
            metadata: Some(Audit {
                count: feasibility_calls,
            }),
        })
    };
    let mut mapping = CallableMapping::new(system)
        .with_default_feasibility(Some(array![f64::NAN]))
        .with_feasibility_function(feasibility);
    let samples = array![[1.0], [2.0]];
    let first = mapping.response(samples.view()).unwrap();
    assert_eq!(first.physical_feasibility().unwrap().dim(), (2, 0));
    assert!(matches!(
        first.metadata(),
        Some(CallableMappingResponseMetadata::System(Audit { count: 1 }))
    ));
    let second = mapping.response(samples.view()).unwrap();
    assert_eq!(
        second.physical_feasibility().unwrap()[(0, 0)],
        f64::INFINITY
    );
    let Some(CallableMappingResponseMetadata::Combined(output)) = second.metadata() else {
        panic!("separate feasibility output was not retained");
    };
    assert_eq!(output.system_function_metadata.as_ref().unwrap().count, 2);
    assert_eq!(
        output
            .physical_feasibility_function_metadata
            .as_ref()
            .unwrap()
            .count,
        1
    );
    mapping.map(samples.view()).unwrap();
    assert!(mapping.last_output().is_some());
    assert!(matches!(
        mapping.take_output(),
        Some(CallableMappingResponseMetadata::Combined(_))
    ));
    assert!(mapping.last_output().is_none());
    drop(mapping);
    assert_eq!((system_calls, feasibility_calls), (3, 2));
}

/// Missing and empty defaults stay unavailable, while used callable defaults preserve signed physical infinity signals.
#[test]
fn default_rows_preserve_absence_and_only_explicit_bridges_create_empty_groups() {
    let mut mapping = CallableMapping::new(|points: ArrayView2<'_, f64>| {
        MappingResult::new(points.nrows(), None, None, Some("system"))
    })
    .with_default_feasibility(Some(array![f64::NEG_INFINITY, 2.0]));
    let result = mapping.response(array![[0.0], [1.0]].view()).unwrap();
    assert!(result.performance().is_none());
    assert_eq!(
        result.physical_feasibility().unwrap(),
        &array![[f64::NEG_INFINITY, 2.0], [f64::NEG_INFINITY, 2.0]]
    );
    assert!(matches!(
        result.metadata(),
        Some(CallableMappingResponseMetadata::System("system"))
    ));
    let mut absent = SurrogateMapping::new().with_default_performance(Some(Array1::zeros(0)));
    let absent_result = absent.response(array![[0.0], [1.0]].view()).unwrap();
    assert!(absent_result.performance().is_none());
    assert!(absent_result.physical_feasibility().is_none());
    assert!(absent_result.metadata().is_some());
    let bridge = absent.map(array![[0.0], [1.0]].view()).unwrap();
    assert_eq!(bridge.performance_measure().dim(), (2, 0));
    assert_eq!(bridge.physical_feasibility_measure().dim(), (2, 0));
    assert!(matches!(
        MappingResult::<()>::new(1, Some(array![[f64::NAN]]), None, None),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Borrowed mutable predictors override defaults, retain non-Clone payloads, and still execute on declared empty batches.
#[test]
fn surrogate_predictions_keep_mean_groups_and_original_typed_model_evidence() {
    let local_state = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut performance_calls = 0;
    let mut feasibility_calls = 0;
    let performance = |points: ArrayView2<'_, f64>| {
        local_state.set(local_state.get() + 1);
        performance_calls += 1;
        Ok(MappingPrediction {
            values: Array2::from_elem((points.nrows(), 1), 3.0),
            output: Audit {
                count: points.nrows(),
            },
        })
    };
    let mut mapping = SurrogateMapping::new()
        .with_default_performance(Some(array![f64::NAN]))
        .with_performance_model(performance)
        .with_default_feasibility(Some(array![2.0]));
    let response = mapping.response(array![[1.0], [2.0]].view()).unwrap();
    assert_eq!(response.performance().unwrap(), &array![[3.0], [3.0]]);
    assert_eq!(
        response.physical_feasibility().unwrap(),
        &array![[2.0], [2.0]]
    );
    let metadata = response.metadata().unwrap();
    assert_eq!(
        metadata
            .performance_prediction_metadata
            .as_ref()
            .unwrap()
            .count,
        2
    );
    assert!(metadata.physical_feasibility_prediction_metadata.is_none());
    let feasibility = |points: ArrayView2<'_, f64>| {
        feasibility_calls += 1;
        Ok(MappingPrediction::from_values(Array2::zeros((
            points.nrows(),
            1,
        ))))
    };
    let mut mapping = mapping
        .with_default_feasibility(Some(array![f64::NAN]))
        .with_feasibility_model(feasibility);
    let empty = mapping.map(Array2::zeros((0, 1)).view()).unwrap();
    assert_eq!(empty.performance_measure().dim(), (0, 1));
    assert_eq!(empty.physical_feasibility_measure().dim(), (0, 1));
    let evidence = mapping.take_output().unwrap();
    assert_eq!(evidence.performance_prediction_metadata.unwrap().count, 0);
    assert_eq!(
        evidence
            .physical_feasibility_prediction_metadata
            .unwrap()
            .dim(),
        (0, 1)
    );
    drop(mapping);
    assert_eq!((performance_calls, feasibility_calls), (2, 1));
    assert_eq!(local_state.get(), 2);
}

/// Predictive infinity is an evaluation error, invalid used defaults are input errors, and callback failures never become fallback values.
#[test]
fn predictive_domain_and_callback_failures_never_select_silent_defaults() {
    let mut nonfinite = SurrogateMapping::new()
        .with_default_performance(Some(array![1.0]))
        .with_performance_model(|points: ArrayView2<'_, f64>| {
            Ok(MappingPrediction::from_values(Array2::from_elem(
                (points.nrows(), 1),
                f64::INFINITY,
            )))
        });
    assert!(matches!(
        nonfinite.response(array![[0.0]].view()),
        Err(DesignOptError::Evaluation(_))
    ));
    let mut default = SurrogateMapping::new().with_default_performance(Some(array![f64::INFINITY]));
    assert!(matches!(
        default.response(array![[0.0]].view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    let mut failed = CallableMapping::new(
        |_: ArrayView2<'_, f64>| -> designopt_core::Result<MappingResult<()>> {
            Err(DesignOptError::Numerical("callback evidence".into()))
        },
    );
    assert!(
        matches!(failed.response(array![[0.0]].view()), Err(DesignOptError::Numerical(message)) if message == "callback evidence")
    );
}

/// Trusted ranges screen before prediction, keep inclusive endpoints, and use an empty query to learn all-skipped output width.
/// A range without the model of its group is an input error, because a default row has no prediction to restrict.
#[test]
fn trusted_ranges_skip_unsupported_predictions_and_retain_model_specific_masks() {
    let queries = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = queries.clone();
    let mut mapping = SurrogateMapping::new()
        .with_default_feasibility(Some(array![7.0]))
        .with_performance_trusted_range(Some(array![[0.0], [1.0]]))
        .unwrap()
        .with_performance_model(move |points: ArrayView2<'_, f64>| {
            assert!(points.iter().all(|value| (0.0..=1.0).contains(value)));
            seen.borrow_mut().push(points.to_owned());
            Ok(MappingPrediction {
                values: points.to_owned() * 2.0,
                output: Audit {
                    count: points.nrows(),
                },
            })
        });
    let result = mapping
        .response(array![[0.0], [0.5], [1.0], [5.0]].view())
        .unwrap();
    assert_eq!(
        result.performance().unwrap(),
        &array![[0.0], [1.0], [2.0], [f64::INFINITY]]
    );
    let evidence = result.metadata().unwrap();
    assert_eq!(
        evidence
            .performance_prediction_metadata
            .as_ref()
            .unwrap()
            .count,
        3
    );
    assert_eq!(
        evidence.performance_prediction_skipped.as_ref().unwrap(),
        &array![false, false, false, true]
    );
    assert!(evidence.physical_feasibility_prediction_skipped.is_none());
    assert_eq!(queries.borrow()[0], array![[0.0], [0.5], [1.0]]);
    mapping = mapping
        .with_performance_trusted_range(Some(array![[f64::INFINITY], [f64::NEG_INFINITY]]))
        .unwrap();
    let empty = mapping.response(array![[0.5]].view()).unwrap();
    assert_eq!(queries.borrow()[1].dim(), (0, 1));
    assert_eq!(empty.performance().unwrap(), &array![[f64::INFINITY]]);
    assert!(
        empty
            .metadata()
            .unwrap()
            .performance_prediction_metadata
            .is_none()
    );
    assert_eq!(
        empty
            .metadata()
            .unwrap()
            .performance_prediction_skipped
            .as_ref()
            .unwrap(),
        &array![true]
    );
    assert!(
        SurrogateMapping::new()
            .with_performance_trusted_range(Some(array![[f64::NAN], [1.0]]))
            .is_err()
    );
    // A range without its model would change nothing, so the response rejects it before any work.
    let mut defaults = SurrogateMapping::new()
        .with_default_performance(Some(array![4.0]))
        .with_performance_trusted_range(Some(array![[f64::INFINITY], [f64::NEG_INFINITY]]))
        .unwrap();
    assert!(matches!(
        defaults.response(array![[0.5]].view()),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Independent ranges keep each model's rows separate and propagate an admitted predictor's failure.
#[test]
fn trusted_model_groups_keep_independent_ranges_and_admitted_errors() {
    let mut mapping = SurrogateMapping::new()
        .with_performance_model(|rows: ArrayView2<'_, f64>| {
            Ok(MappingPrediction::from_values(rows.to_owned()))
        })
        .with_feasibility_model(|rows: ArrayView2<'_, f64>| {
            Ok(MappingPrediction::from_values(rows.to_owned() * 3.0))
        })
        .with_performance_trusted_range(Some(array![[0.0], [1.0]]))
        .unwrap()
        .with_feasibility_trusted_range(Some(array![[4.0], [6.0]]))
        .unwrap();
    let result = mapping.response(array![[0.5], [5.0]].view()).unwrap();
    assert_eq!(
        result.performance().unwrap(),
        &array![[0.5], [f64::INFINITY]]
    );
    assert_eq!(
        result.physical_feasibility().unwrap(),
        &array![[f64::INFINITY], [15.0]]
    );
    let metadata = result.metadata().unwrap();
    assert_eq!(
        metadata.performance_prediction_skipped.as_ref().unwrap(),
        &array![false, true]
    );
    assert_eq!(
        metadata
            .physical_feasibility_prediction_skipped
            .as_ref()
            .unwrap(),
        &array![true, false]
    );
    let mut failure = SurrogateMapping::new()
        .with_performance_model(
            |_: ArrayView2<'_, f64>| -> designopt_core::Result<MappingPrediction<()>> {
                Err(DesignOptError::Evaluation(
                    "admitted prediction failed".into(),
                ))
            },
        )
        .with_performance_trusted_range(Some(array![[0.0], [1.0]]))
        .unwrap();
    assert!(
        matches!(failure.response(array![[0.5]].view()), Err(DesignOptError::Evaluation(message)) if message == "admitted prediction failed")
    );
}

/// Read one reference vector file of this crate's test data.
fn reference_vectors(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file exists");
    serde_json::from_str(&text).expect("reference vector file is JSON")
}

/// Decode a number, or the tag `{state: nonfinite, value: NAME}`, as in `general_number_format.rs`.
fn number(value: &serde_json::Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Decode a matrix stored as `{shape: [rows, columns], data: row-major values}`.
fn matrix(value: &serde_json::Value) -> Array2<f64> {
    let shape: Vec<usize> = serde_json::from_value(value["shape"].clone()).unwrap();
    let data = value["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(number)
        .collect();
    Array2::from_shape_vec((shape[0], shape[1]), data).unwrap()
}

/// Decode an optional option field: a matrix, or `None` when the field is absent.
fn optional_matrix(options: &serde_json::Value, name: &str) -> Option<Array2<f64>> {
    options.get(name).map(matrix)
}

/// Decode an optional index or row option field, or `None` when the field is absent.
fn optional_list<T: serde::de::DeserializeOwned>(
    options: &serde_json::Value,
    name: &str,
) -> Option<T> {
    options
        .get(name)
        .map(|value| serde_json::from_value(value.clone()).unwrap())
}

/// Assert an input error with the exact message of the reference case.
fn assert_input_error<T>(result: designopt_core::Result<T>, expected: &serde_json::Value) {
    assert_eq!(expected["error_class"], "input");
    let message = expected["message"].as_str().unwrap();
    match result {
        Err(DesignOptError::InvalidInput(actual)) => assert_eq!(actual, message),
        Err(other) => panic!("expected the input error {message:?}, got {other:?}"),
        Ok(_) => panic!("expected the input error {message:?}"),
    }
}

/// The measure index keeps the DesignOptPy prediction columns, also with a trusted range.
///
/// Each case of `G064-measure-index.json` predicts `designs @ W.T` with the model of the named group
/// and selects its index: `[2, 0, 0]` gives `[[3, 1, 1], [7, 2, 2]]`, the range `x0 <= 1.5` gives `+inf` in
/// every selected column of the second design, and the index `[3]` of a width-3 prediction is an input
/// error at the response. Compare exactly (error cases: the message).
/// Regression: the index is ignored, the columns leave their order, or an index outside the width passes.
#[test]
fn measure_index_matches_reference_vectors() {
    let file = reference_vectors("G064-measure-index.json");
    for case in file["cases"].as_array().unwrap() {
        let label = case["name"].as_str().unwrap();
        let weights = matrix(&case["W"]);
        let designs = matrix(&case["designs"]);
        let options = &case["options"];
        let linear = move |rows: ArrayView2<'_, f64>| {
            Ok(MappingPrediction::from_values(rows.dot(&weights.t())))
        };
        let measures = if case["model_group"] == "performance" {
            let mut mapping = SurrogateMapping::new()
                .with_performance_model(linear)
                .with_performance_trusted_range(optional_matrix(
                    options,
                    "performance_trusted_range",
                ))
                .unwrap()
                .with_performance_measure_index(optional_list(options, "performance_measure_index"))
                .unwrap();
            mapping
                .response(designs.view())
                .map(|result| result.performance().unwrap().clone())
        } else {
            let mut mapping = SurrogateMapping::new()
                .with_feasibility_model(linear)
                .with_feasibility_trusted_range(optional_matrix(
                    options,
                    "feasibility_trusted_range",
                ))
                .unwrap()
                .with_feasibility_measure_index(optional_list(options, "feasibility_measure_index"))
                .unwrap();
            mapping
                .response(designs.view())
                .map(|result| result.physical_feasibility().unwrap().clone())
        };
        let expected = &case["expected"];
        if expected.get("error_class").is_some() {
            assert_input_error(measures, expected);
            continue;
        }
        let measures = measures.unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(measures, matrix(&expected["measures"]), "{label}");
    }
}

/// A trusted range or a measure index without the model of its group is an input error at the response.
///
/// Each case of `G327-range-or-index-without-model.json` sets one option and the default row of its group,
/// without any model, and expects the DesignOptPy input error and message (exact). The model is not called,
/// because there is none, and the samples are not read.
/// Regression: a range or an index without its model is accepted and silently changes nothing.
#[test]
fn model_requirements_match_reference_vectors() {
    let file = reference_vectors("G327-range-or-index-without-model.json");
    for case in file["cases"].as_array().unwrap() {
        let options = &case["options"];
        let mut mapping = SurrogateMapping::new()
            .with_default_performance(
                optional_list::<Vec<f64>>(options, "default_performance").map(Array1::from_vec),
            )
            .with_default_feasibility(
                optional_list::<Vec<f64>>(options, "default_feasibility").map(Array1::from_vec),
            )
            .with_performance_trusted_range(optional_matrix(options, "performance_trusted_range"))
            .unwrap()
            .with_feasibility_trusted_range(optional_matrix(options, "feasibility_trusted_range"))
            .unwrap()
            .with_performance_measure_index(optional_list(options, "performance_measure_index"))
            .unwrap()
            .with_feasibility_measure_index(optional_list(options, "feasibility_measure_index"))
            .unwrap();
        assert_input_error(mapping.validate(), &case["expected"]);
        assert_input_error(mapping.response(array![[0.5]].view()), &case["expected"]);
    }
    assert!(matches!(
        SurrogateMapping::new().with_performance_measure_index(Some(Vec::new())),
        Err(DesignOptError::InvalidInput(message))
            if message == "performance_measure_index must be None or a nonempty index vector"
    ));
}
