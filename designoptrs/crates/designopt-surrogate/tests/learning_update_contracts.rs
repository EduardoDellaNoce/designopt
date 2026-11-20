//! Behavior regressions for raw evaluations, accepted training rows, and final update checkpoints.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::path::Path;

#[derive(Clone, Default)]
struct RetainedModel {
    data: Option<TrainingData>,
}
impl PredictionModel for RetainedModel {
    /// Return the analytic coordinate response; uncertainty is unavailable.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(x.to_owned(), None, None)
    }
}
impl TrainableModel for RetainedModel {
    /// Fit complete finite rows. Infinite raw observations remain outside the retained model.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = Some(TrainingData::from_arrays(x, y, None)?);
        Ok(())
    }
}
impl SurrogateModel for RetainedModel {
    /// Borrow accepted paired rows after the latest successful fit.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

struct Proposals {
    next: usize,
}
impl LearningWorkflowStrategy for Proposals {
    type RoundState = ();
    /// This controlled strategy has no diagnostic payload.
    fn snapshot_state(&self) {}
    /// Propose two novel coordinates, then repeat the last one to isolate the final-update rule.
    fn propose(
        &mut self,
        _: &CandidateRequest<'_>,
        _: usize,
        _: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        let value = [0.5, 0.75, 0.75][self.next.min(2)];
        self.next += 1;
        Ok(vec![
            CandidateSelection {
                designs: array![[value]],
                acquisition: None,
                candidates: None,
                candidate_acquisition: None,
                optimizer_result: None,
                used_region_fallback: None,
            }
            .into(),
        ])
    }
}

/// An off-cadence update stays the final checkpoint when a later round evaluates no design.
#[test]
fn final_checkpoint_keeps_last_update_without_changing_streamed_cadence_records() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut model = RetainedModel::default();
    model
        .fit(array![[0.25]].view(), array![[0.25]].view())
        .unwrap();
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 3,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::Checkpoints,
            cadence: 10,
            retain_final: true,
        },
        ..LearningWorkflowOptions::top_down()
    };
    let copies = Cell::new(0);
    let mut provider = |current: &RetainedModel| {
        copies.set(copies.get() + 1);
        Ok(current.clone())
    };
    let streamed = RefCell::new(Vec::new());
    let mut trace = |record: &LearningWorkflowIteration<RetainedModel, (), ()>| {
        streamed
            .borrow_mut()
            .push((record.iteration, record.snapshot.is_some()));
        Ok(())
    };
    let callbacks = LearningWorkflowCallbacks {
        model_snapshotter: Some(&mut provider),
        trace_sink: Some(&mut trace),
        ..LearningWorkflowCallbacks::<RetainedModel>::default()
    };
    let mapped = train_mapping_workflow(
        || Ok(RetainedModel::default()),
        |x: ArrayView2<'_, f64>| LearningEvaluation::new(Some(x.to_owned()), None, Some(x[[0, 0]])),
        &bounds,
        MappingLearningInitialization::Model(model),
        &mut Proposals { next: 0 },
        &options,
        MappingLearningCallbacks {
            learning: callbacks,
            trace_sink: None,
        },
        &mut LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    let physical = mapped.final_checkpoint_evaluation.as_ref().unwrap();
    assert_eq!(physical.iteration, 2);
    assert_eq!(physical.evaluation.as_ref().unwrap().metadata, Some(0.75));
    let result = mapped.learning;
    assert_eq!(result.completed_rounds, 2);
    assert_eq!(result.stop_reason, LearningStopReason::IterationsCompleted);
    let records = result.history.as_ref().unwrap();
    assert_eq!(
        records
            .iter()
            .map(|record| record.snapshot.is_some())
            .collect::<Vec<_>>(),
        vec![true, false, false]
    );
    assert_eq!(copies.get(), 2);
    assert_eq!(*streamed.borrow(), vec![(1, true), (2, false), (3, false)]);
    let checkpoint = result.final_checkpoint.as_ref().unwrap();
    assert_eq!(checkpoint.iteration, 2);
    match checkpoint.snapshot.as_ref().unwrap() {
        LearningWorkflowSnapshot::Model(model) => assert_eq!(
            model.training_data().unwrap().samples,
            array![[0.25], [0.5]]
        ),
        _ => panic!("independent model checkpoint expected"),
    }
}

/// Raw infinity remains in physical records and the ledger, while results return the model's accepted finite rows.
#[test]
fn rejected_initial_rows_remain_physical_evidence_without_entering_training_results() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: 0,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    let result = train_mapping_workflow(
        || Ok(RetainedModel::default()),
        |_: ArrayView2<'_, f64>| {
            LearningEvaluation::<()>::new(
                Some(array![[0.25], [0.5], [f64::INFINITY]]),
                Some(array![
                    [f64::NEG_INFINITY],
                    [f64::INFINITY],
                    [f64::INFINITY]
                ]),
                None,
            )
        },
        &bounds,
        MappingLearningInitialization::Designs(array![[0.25], [0.5], [0.75]]),
        &mut Proposals { next: 0 },
        &options,
        MappingLearningCallbacks::<RetainedModel>::default(),
        &mut LearningResponseChoice::Performance,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(result.learning.design_samples, array![[0.25], [0.5]]);
    assert_eq!(
        result.learning.evaluation_ledger,
        array![[0.25], [0.5], [0.75]]
    );
    assert_eq!(result.learning.evaluated_rows, 3);
    assert_eq!(
        result
            .initial_evaluation
            .as_ref()
            .unwrap()
            .performance
            .as_ref()
            .unwrap()[[2, 0]],
        f64::INFINITY
    );
    assert_eq!(
        result
            .initial_evaluation
            .as_ref()
            .unwrap()
            .physical_feasibility
            .as_ref()
            .unwrap()[[0, 0]],
        f64::NEG_INFINITY
    );
}

/// An infinite new row can leave a fresh fit valid, but cannot perform an append update by itself.
#[test]
fn rejected_new_batch_preserves_fresh_fit_history_but_fails_append_update() {
    for append in [false, true] {
        let options = LearningWorkflowOptions {
            run: LearningRunOptions {
                iterations: 1,
                ..Default::default()
            },
            snapshot: LearningSnapshotPolicy {
                mode: LearningSnapshotMode::MetricsOnly,
                ..Default::default()
            },
            fit_policy: if append {
                LearningFitPolicy::AppendUpdate
            } else {
                LearningFitPolicy::FreshFit
            },
            retain_accepted_training_rows: append,
            ..Default::default()
        };
        let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
        let result = train_learning_workflow(
            || Ok(RetainedModel::default()),
            |_: ArrayView2<'_, f64>| Ok(array![[f64::INFINITY]]),
            &bounds,
            LearningWorkflowInitialization::Observations {
                samples: array![[0.0], [1.0]],
                measures: array![[0.0], [1.0]],
            },
            &mut Proposals { next: 0 },
            &options,
            &mut LearningWorkflowCallbacks::<RetainedModel>::default(),
            &mut ChaCha8Rng::seed_from_u64(0),
        );
        if append {
            assert!(result.is_err());
        } else {
            let result = result.unwrap();
            assert_eq!(
                result
                    .model
                    .as_ref()
                    .unwrap()
                    .training_data()
                    .unwrap()
                    .samples,
                array![[0.0], [1.0]]
            );
            assert_eq!(result.evaluation_ledger, array![[0.0], [1.0], [0.5]]);
            assert_eq!(result.measures[[2, 0]], f64::INFINITY);
            assert_eq!((result.evaluated_rows, result.completed_rounds), (1, 1));
        }
    }
}

/// Scalar and vector limits identify the same rule only after normalization and channel matching.
#[test]
fn classifier_predicates_normalize_absent_bounds_and_compare_channels() {
    let scalar = ClassificationPredicate::new(
        LearningResponseChoice::Performance,
        array![f64::NAN],
        array![0.0],
    )
    .unwrap();
    let vector = ClassificationPredicate::new(
        LearningResponseChoice::Performance,
        array![f64::NEG_INFINITY, f64::NEG_INFINITY],
        array![0.0, 0.0],
    )
    .unwrap();
    assert!(scalar.matches(&vector));
    let other = ClassificationPredicate::new(
        LearningResponseChoice::PhysicalFeasibility,
        array![f64::NEG_INFINITY],
        array![0.0],
    )
    .unwrap();
    assert!(!scalar.matches(&other));
}

/// Default counts and bounded retry counts are arithmetic decisions; testing them allocates no large candidate pools.
/// The two-ray defaults protect the per-ray prediction budget: the pool count divided by 85 (limit) or 84 (exploration).
#[test]
fn sampler_defaults_and_classifier_retries_follow_dimension_rules() {
    for (dimension, count) in [
        (1, 1_000_000),
        (15, 1_000_000),
        (16, 958_698),
        (20, 789_516),
    ] {
        assert_eq!(default_candidate_count(dimension).unwrap(), count);
    }
    assert!(default_candidate_count(0).is_err());
    // A width of one million leaves a pool of 17 rows, so the ray rule keeps its minimum of one ray.
    for (dimension, limit, exploration) in [
        (15, 11_764, 11_904),
        (16, 11_278, 11_413),
        (1_000_000, 1, 1),
    ] {
        assert_eq!(
            default_ray_count(dimension, RegionalSamplingMode::Limit).unwrap(),
            limit
        );
        assert_eq!(
            default_ray_count(dimension, RegionalSamplingMode::Exploration).unwrap(),
            exploration
        );
    }
    assert!(default_ray_count(0, RegionalSamplingMode::Limit).is_err());
    assert_eq!(classifier_retry_count(2, 1).unwrap(), 20);
    assert_eq!(classifier_retry_count(300_000, 1).unwrap(), 2_000_000);
    assert_eq!(classifier_retry_count(3, 1_000_000).unwrap(), 22);
    assert_eq!(classifier_retry_count(3_000_000, 1).unwrap(), 3_000_000);
    assert_eq!(
        NeuralNetworkOptions::cascade_forward().l2_regularization,
        0.0
    );
}

/// Decode one reference value: a JSON number, or the tag `{"state": "nonfinite", "value": NAME}`.
fn reference_value(value: &Value) -> f64 {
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

/// Decode a reference matrix given as a list of rows.
fn reference_matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(reference_value)
                .collect()
        })
        .collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).unwrap()
}

/// Decode the reference row record `(accepted_rows, discarded_rows)`.
fn reference_record(value: &Value) -> (Vec<usize>, usize) {
    let accepted = value["accepted_rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|index| usize::try_from(index.as_u64().unwrap()).unwrap())
        .collect();
    let discarded = usize::try_from(value["discarded_rows"].as_u64().unwrap()).unwrap();
    (accepted, discarded)
}

/// Return the row record of the last successful fit of `model`.
fn row_record(model: &dyn SurrogateModel) -> (Vec<usize>, usize) {
    let data = model.training_data().unwrap();
    (data.accepted_rows.clone(), data.discarded_rows)
}

/// Assert that two matrices have one shape and differ by at most `tolerance` in every entry.
fn assert_matrix_close(
    actual: &Array2<f64>,
    expected: &Array2<f64>,
    tolerance: f64,
    context: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{context}");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tolerance, "{context}: {a} against {e}");
    }
}

/// `fit` records its accepted rows in the coordinates of the rows passed to it. `update` of a fitted model records
/// them in the coordinates of `[retained rows; new rows as passed]`, and `update` of an unfitted model in the
/// coordinates of the rows passed to it. The worked example of
/// `tests/data/reference-vectors/G153-training-row-indices.json` (DesignOptPy values) fits five rows with one NaN design
/// and one infinite measure, then updates with three rows whose first has a NaN design and whose last has an infinite
/// measure. `LinearSurrogate` covers the default update and is checked against the vector: exact row records,
/// retained rows, and predictions within the absolute tolerance `1e-12`. The predictions after the update also equal
/// those of a fit on the four accepted rows within `1e-12`. A fixed-family Gaussian process, a small neural network,
/// and a one-fit regression factory cover the three `update` overrides and report the same record.
///
/// Regression: an update must report the rows it dropped, in retained-then-new coordinates, instead of zero discarded
/// rows; an update of an unfitted model must report its rows in the coordinates of the rows passed to it.
#[test]
fn update_reports_rows_in_retained_then_new_coordinates() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G153-training-row-indices.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tolerance = document["tolerance"]["absolute"].as_f64().unwrap();
    assert_eq!(tolerance, 1e-12);
    let fit_x = reference_matrix(&document["fit"]["design_samples"]);
    let fit_y = reference_matrix(&document["fit"]["measures"]);
    let update_x = reference_matrix(&document["update"]["design_samples"]);
    let update_y = reference_matrix(&document["update"]["measures"]);
    let query = reference_matrix(&document["query"]);
    let after_fit = &document["after_fit"];
    let after_update = &document["after_update"];

    let mut linear = LinearSurrogate::default();
    linear.fit(fit_x.view(), fit_y.view()).unwrap();
    assert_eq!(row_record(&linear), reference_record(after_fit));
    linear.update(update_x.view(), update_y.view()).unwrap();
    assert_eq!(row_record(&linear), reference_record(after_update));
    let retained = linear.training_data().unwrap();
    let retained_x = reference_matrix(&after_update["design_samples"]);
    let retained_y = reference_matrix(&after_update["measures"]);
    assert_eq!(retained.samples, retained_x);
    assert_eq!(retained.measures, retained_y);
    let updated = linear.predict(query.view()).unwrap().mean;
    let expected = reference_matrix(&after_update["predictions"]);
    assert_matrix_close(&updated, &expected, tolerance, "linear update");
    let mut accepted_only = LinearSurrogate::default();
    accepted_only
        .fit(retained_x.view(), retained_y.view())
        .unwrap();
    let direct = accepted_only.predict(query.view()).unwrap().mean;
    assert_matrix_close(&updated, &direct, tolerance, "fit on accepted rows");

    let mut fresh = LinearSurrogate::default();
    fresh.update(update_x.view(), update_y.view()).unwrap();
    assert_eq!(
        row_record(&fresh),
        reference_record(&document["fresh_update"])
    );

    let overrides: Vec<(&str, Box<dyn SurrogateModel>)> = vec![
        (
            "Gaussian process",
            Box::new(GaussianProcessSurrogate::new(GaussianProcessOptions {
                kernel_candidates: None,
                basis_candidates: None,
                ..Default::default()
            })),
        ),
        (
            "neural network",
            Box::new(NeuralNetworkSurrogate::new(NeuralNetworkOptions {
                hidden_layer_sizes: vec![2],
                maximum_iterations: 20,
                ..Default::default()
            })),
        ),
        (
            "regression factory",
            Box::new(RegressionFactorySurrogate::new(RegressionFactoryOptions {
                search: RegressionFactorySearch::OneFit,
                ..Default::default()
            })),
        ),
    ];
    for (name, mut model) in overrides {
        model.fit(fit_x.view(), fit_y.view()).unwrap();
        assert_eq!(
            row_record(model.as_ref()),
            reference_record(after_fit),
            "{name}"
        );
        model.update(update_x.view(), update_y.view()).unwrap();
        assert_eq!(
            row_record(model.as_ref()),
            reference_record(after_update),
            "{name}"
        );
        assert_eq!(model.training_data().unwrap().samples, retained_x, "{name}");
    }
}
