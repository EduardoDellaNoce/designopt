//! Behavior regressions for training weights in top-down learning: `TrainingWeightFitter` and
//! `supports_sample_weights`.

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Strategy that proposes one fixed design in every requested round.
struct FixedProposal(f64);

impl CandidateStrategy for FixedProposal {
    /// Return the fixed design without acquisition evidence.
    fn select(
        &mut self,
        _: &CandidateRequest<'_>,
        _: &mut dyn RngCore,
    ) -> Result<CandidateSelection> {
        Ok(CandidateSelection {
            designs: array![[self.0]],
            acquisition: None,
            candidates: None,
            candidate_acquisition: None,
            optimizer_result: None,
            used_region_fallback: None,
        })
    }
}

/// Read a JSON number, or the tagged positive infinity `{"state": "nonfinite", "value": "positive_infinity"}`.
fn number(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or_else(|| {
        assert_eq!(value["state"], "nonfinite");
        assert_eq!(value["value"], "positive_infinity");
        f64::INFINITY
    })
}

/// Read a JSON array of numbers as a vector.
fn numbers(value: &serde_json::Value) -> Array1<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Read a JSON array of equal-length number rows as a matrix, one row per entry.
fn matrix(value: &serde_json::Value) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = value.as_array().unwrap().iter().map(numbers).collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
}

/// Weight rule `inverse-one-plus-nearest-limit-distance` of the reference vector, for one response:
/// `w = 1 / (1 + min(|m - lower|, |m - upper|))`. `f64::min` ignores the NaN of `inf - inf`; the fitter then sets
/// the weight of a rejected row to zero, so the fits equal those of the NaN-propagating reference rule.
fn inverse_distance_weights(
    measures: ArrayView2<'_, f64>,
    limits: &ResponseLimits,
) -> Result<Array1<f64>> {
    Ok(measures
        .column(0)
        .mapv(|m| 1.0 / (1.0 + (m - limits.lower[0]).abs().min((m - limits.upper[0]).abs()))))
}

/// Check the predictions and the stored weights of one fit against the reference values.
/// Tolerances: predictions `1e-12 * max(1, |b|)`, weights `1e-15` absolute.
fn assert_fit(
    model: &PolynomialSurrogate,
    queries: &Array2<f64>,
    predictions: &Array1<f64>,
    weights: &Array1<f64>,
) {
    let mean = model.predict(queries.view()).unwrap().mean;
    for (actual, expected) in mean.column(0).iter().zip(predictions) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "prediction {actual} differs from the reference {expected}"
        );
    }
    let stored = model
        .training_data()
        .unwrap()
        .sample_weights
        .clone()
        .unwrap();
    assert_eq!(stored.len(), weights.len());
    for (actual, expected) in stored.iter().zip(weights) {
        assert!(
            (actual - expected).abs() <= 1e-15,
            "weight {actual} differs from the reference {expected}"
        );
    }
}

/// The initial fit and the append update weight their rows as DesignOptPy `train_top_down` with
/// `training_weight_function` does: reference vector `G136-weighted-top-down-fits.json` (two cases, degree-1
/// polynomial, one fixed proposal `0.45`). The initial model is the pre-update snapshot of round one.
///
/// Regression: the weights are skipped at the initial fit or an update, follow another row order than the fit,
/// or the NaN weight of a rejected design breaks the fit; in each case the Rust fits differ from DesignOptPy.
#[test]
fn training_weight_fitter_matches_the_reference_weighted_fits() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G136-weighted-top-down-fits.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        assert_eq!(case["degree"], 1);
        assert_eq!(
            case["weight_rule"],
            "inverse-one-plus-nearest-limit-distance"
        );
        let space = matrix(&case["design_space"]);
        let bounds = DesignBox::new(space.row(0).to_owned(), space.row(1).to_owned()).unwrap();
        let limits = ResponseLimits::new(
            numbers(&case["lower_limits"]),
            numbers(&case["upper_limits"]),
        )
        .unwrap();
        // Designs at or above this coordinate are rejected (infinite response).
        let rejected_from = match case["measure"].as_str().unwrap() {
            "square" => f64::INFINITY,
            "square-rejected-above-0.9" => 0.9,
            other => panic!("unknown reference measure {other}"),
        };
        let measure = |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            Ok(x.mapv(|v| {
                if v < rejected_from {
                    v * v
                } else {
                    f64::INFINITY
                }
            }))
        };
        let mut rule = inverse_distance_weights;
        let mut fitter = TrainingWeightFitter::new(limits, &mut rule);
        let mut copy_model = |model: &PolynomialSurrogate| Ok(model.clone());
        let mut callbacks = LearningWorkflowCallbacks {
            fitter: Some(&mut fitter),
            model_snapshotter: Some(&mut copy_model),
            ..LearningWorkflowCallbacks::<PolynomialSurrogate>::default()
        };
        let options = LearningWorkflowOptions {
            run: LearningRunOptions {
                iterations: 1,
                ..Default::default()
            },
            ..LearningWorkflowOptions::top_down()
        };
        let result = train_learning_workflow(
            || {
                Ok(PolynomialSurrogate::new(PolynomialOptions {
                    degree: 1,
                    ..Default::default()
                }))
            },
            measure,
            &bounds,
            LearningWorkflowInitialization::Designs(matrix(&case["initial_designs"])),
            &mut FixedProposal(numbers(&case["proposed_design"])[0]),
            &options,
            &mut callbacks,
            &mut ChaCha8Rng::seed_from_u64(0),
        )
        .unwrap();
        let queries = matrix(&case["query_designs"]);
        let expected = &case["expected"];
        let record = &result.history.as_ref().unwrap()[0];
        let Some(LearningWorkflowSnapshot::Model(initial)) = record.snapshot.as_ref() else {
            panic!("the pre-update model snapshot is missing");
        };
        assert_fit(
            initial,
            &queries,
            &numbers(&expected["initial_predictions"]),
            &numbers(&expected["initial_weights"]),
        );
        assert_fit(
            result.model.as_ref().unwrap(),
            &queries,
            &numbers(&expected["final_predictions"]),
            &numbers(&expected["final_weights"]),
        );
    }
}

/// A model without weight support fails with `InvalidInput` before the first physical evaluation: a new model from
/// sampled initialization, a resumed fitted model, and a new model through the mapping facade.
///
/// Regression: the check runs after the initial evaluation, or the mapping facade hides `validate_model`, so an
/// unsupported model spends expensive evaluations before it fails.
#[test]
fn training_weight_fitter_rejects_an_unweighted_model_before_any_evaluation() {
    let message = "training weights require a model that supports sample weights";
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 1,
            initial_evaluations: 3,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    let mut resumed = GaussianProcessSurrogate::default();
    resumed
        .fit(
            array![[0.0], [0.5], [1.0]].view(),
            array![[0.0], [0.25], [1.0]].view(),
        )
        .unwrap();
    let calls = Cell::new(0);
    let mut rule = inverse_distance_weights;
    let mut fitter =
        TrainingWeightFitter::new(ResponseLimits::broadcast(0.1, 0.5, 1).unwrap(), &mut rule);
    for initialization in [
        LearningWorkflowInitialization::Sample { region: None },
        LearningWorkflowInitialization::Model(resumed),
    ] {
        let mut callbacks = LearningWorkflowCallbacks {
            fitter: Some(&mut fitter),
            ..LearningWorkflowCallbacks::<GaussianProcessSurrogate>::default()
        };
        let result = train_learning_workflow(
            || Ok(GaussianProcessSurrogate::default()),
            |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
                calls.set(calls.get() + 1);
                Ok(x.mapv(|v| v * v))
            },
            &bounds,
            initialization,
            &mut FixedProposal(0.45),
            &options,
            &mut callbacks,
            &mut ChaCha8Rng::seed_from_u64(0),
        );
        assert!(matches!(result, Err(DesignOptError::InvalidInput(text)) if text == message));
    }
    let mapped = train_mapping_workflow(
        || Ok(GaussianProcessSurrogate::default()),
        |x: ArrayView2<'_, f64>| {
            calls.set(calls.get() + 1);
            LearningEvaluation::<()>::new(Some(x.mapv(|v| v * v)), None, None)
        },
        &bounds,
        MappingLearningInitialization::Designs(array![[0.0], [0.5], [1.0]]),
        &mut FixedProposal(0.45),
        &options,
        MappingLearningCallbacks {
            learning: LearningWorkflowCallbacks {
                fitter: Some(&mut fitter),
                ..LearningWorkflowCallbacks::<GaussianProcessSurrogate>::default()
            },
            trace_sink: None,
        },
        &mut LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    );
    assert!(matches!(mapped, Err(DesignOptError::InvalidInput(text)) if text == message));
    assert_eq!(calls.get(), 0);
}

/// Weighted model families, a boxed weighted model, and the point-prediction preset report weight support; the
/// Gaussian process and its preset do not.
///
/// Regression: a weighted model is rejected before its run, or an unweighted model passes the check and fails
/// only after expensive evaluations.
#[test]
fn supports_sample_weights_reports_weighted_models() {
    assert!(PolynomialSurrogate::default().supports_sample_weights());
    let boxed: Box<dyn SurrogateModel> = Box::new(PolynomialSurrogate::default());
    assert!(TrainableModel::supports_sample_weights(&boxed));
    assert!(!GaussianProcessSurrogate::default().supports_sample_weights());
    assert!(
        TopDownModelType::PointPrediction
            .default_model()
            .supports_sample_weights()
    );
    assert!(
        !TopDownModelType::Gaussian
            .default_model()
            .supports_sample_weights()
    );
}
