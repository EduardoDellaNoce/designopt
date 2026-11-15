//! Opt-in worker counts of surrogate fitting keep every result, count, and selection of the serial fit.
//!
//! Each test fits one small fixture with one worker and with three workers and compares all outputs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Return a worker count for the fixtures. Input: a positive count.
fn workers(count: usize) -> WorkerCount {
    WorkerCount::new(count).expect("the fixtures use positive worker counts")
}

/// Return 30 rows of three coordinates and two smooth responses with an interaction.
fn regression_fixture() -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((30, 3), |(i, j)| ((i * (2 * j + 3) + j) % 30) as f64 / 29.0);
    let y = Array2::from_shape_fn((30, 2), |(i, j)| {
        if j == 0 {
            1.0 + 2.0 * x[[i, 0]] - x[[i, 1]] + 3.0 * x[[i, 0]] * x[[i, 2]]
        } else {
            (3.0 * x[[i, 1]]).sin() + 0.1 * (i as f64).cos()
        }
    });
    (x, y)
}

/// A search on three workers selects the same pair as the serial search and reports the same counts and margins.
/// The overlapping classes keep every trial below the largest score, so later trials skip folds at the bound.
/// Protects against a parallel search that changes the selection, the skipped folds, or the trial count.
#[test]
fn svm_search_on_three_workers_matches_the_serial_search() {
    let x = Array2::from_shape_fn((40, 2), |(i, j)| {
        let t = i as f64 / 39.0;
        if j == 0 { t } else { (7.0 * t).sin() }
    });
    // Labels follow a band of the first coordinate, with three flipped rows that no smooth boundary separates.
    let labels = Array1::from_shape_fn(40, |i| (10..30).contains(&i) != [4, 17, 33].contains(&i));
    let fit = |count: usize| {
        let mut model = SvmClassifier::new(SvmClassifierOptions {
            hyperparameter_trials: Some(12),
            search_seed: 3,
            workers: workers(count),
            ..Default::default()
        });
        model.fit(x.view(), labels.view(), None).unwrap();
        let margins = model.classify(x.view()).unwrap().decision;
        (format!("{:?}", model.diagnostics.unwrap()), margins)
    };
    let (serial, serial_margins) = fit(1);
    let (parallel, parallel_margins) = fit(3);
    assert_eq!(parallel, serial);
    assert_eq!(parallel_margins, serial_margins);
    // The fixture must exercise the bound: some trials skip folds, so fewer than 12 * 5 + 1 fits run.
    assert!(serial.contains("search_trials: 12"));
    assert!(!serial.contains("estimator_fits: 61"));
}

/// Factory candidates on three workers give the serial losses, selections, counts, and predictions.
/// Protects against a parallel candidate loop that reorders the losses or breaks the first-lowest tie rule.
#[test]
fn regression_factory_candidates_on_three_workers_match_the_serial_search() {
    let (x, y) = regression_fixture();
    let fit = |count: usize| {
        let mut model = RegressionFactorySurrogate::new(RegressionFactoryOptions {
            family: RegressionFactoryFamily::Ensemble(EnsembleTreeOptions::default()),
            trials: 6,
            folds: 3,
            retain_history: true,
            workers: workers(count),
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        let evidence = model.diagnostics.clone().unwrap();
        (
            format!("{:?} {}", evidence.outputs, evidence.model_fits),
            model.predict(x.view()).unwrap().mean,
        )
    };
    assert_eq!(fit(3), fit(1));
}

/// Forest trees on three workers give the serial forest for the shared stream and for per-tree streams.
/// The shared stream with feature subsampling cannot keep its order on several workers, so it is an input error.
/// Protects against a parallel forest that changes the bootstrap draws or silently runs serially.
#[test]
fn forest_trees_on_three_workers_match_the_serial_forest() {
    let (x, y) = regression_fixture();
    let predict = |streams: ForestStreams, maximum_features: Option<usize>, count: usize| {
        let mut model = EnsembleTreeSurrogate::new(EnsembleTreeOptions {
            trees: 12,
            seed: 5,
            streams,
            workers: workers(count),
            tree: RegressionTreeOptions {
                maximum_features,
                ..Default::default()
            },
            ..Default::default()
        });
        model
            .fit(x.view(), y.view())
            .map(|()| model.predict(x.view()).unwrap().mean)
    };
    let shared = predict(ForestStreams::Shared, None, 1).unwrap();
    assert_eq!(predict(ForestStreams::Shared, None, 3).unwrap(), shared);
    let per_tree = predict(ForestStreams::PerTree, Some(2), 1).unwrap();
    assert_eq!(
        predict(ForestStreams::PerTree, Some(2), 3).unwrap(),
        per_tree
    );
    assert!(matches!(
        predict(ForestStreams::Shared, Some(2), 3),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Stepwise trial fits on three workers select the serial terms with the same evidence and coefficients.
/// Protects against a parallel step that picks another term at a tie or miscounts the least-squares fits.
#[test]
fn stepwise_trial_fits_on_three_workers_match_the_serial_selection() {
    let (x, y) = regression_fixture();
    let fit = |count: usize| {
        let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
            retain_history: true,
            workers: workers(count),
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        let evidence = model.diagnostics.clone().unwrap();
        (
            format!("{:?} {}", evidence.outputs, evidence.least_squares_fits),
            model.predict(x.view()).unwrap().mean,
        )
    };
    let serial = fit(1);
    assert!(
        serial.0.contains("[0, 2]"),
        "the fixture selects the interaction"
    );
    assert_eq!(fit(3), serial);
}

/// Projection screening on three workers selects the one-worker terms with the same evidence and counts.
/// Protects against a parallel projection step that changes a score, a tie, or the screening counts.
#[test]
fn stepwise_projection_screening_on_three_workers_matches_one_worker() {
    let (x, y) = regression_fixture();
    let fit = |count: usize| {
        let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
            retain_history: true,
            workers: workers(count),
            screening: StepwiseScreening::Projection,
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        let evidence = model.diagnostics.clone().unwrap();
        (
            format!(
                "{:?} {} {}",
                evidence.outputs, evidence.least_squares_fits, evidence.screening_projections
            ),
            model.predict(x.view()).unwrap().mean,
        )
    };
    let serial = fit(1);
    assert!(
        serial.0.contains("[0, 2]"),
        "the fixture selects the interaction"
    );
    assert_eq!(fit(3), serial);
}

/// A linear model that fails numerically when its training rows contain the first coordinate value zero.
struct FailsWithOrigin(LinearSurrogate);

impl PredictionModel for FailsWithOrigin {
    /// Predict with the inner linear model.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.0.predict(samples)
    }
}

impl TrainableModel for FailsWithOrigin {
    /// Fit the inner model, or fail numerically when a training row has first coordinate zero.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit the inner model with weights, or fail numerically when a training row has first coordinate zero.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        if samples.column(0).iter().any(|&value| value == 0.0) {
            return Err(DesignOptError::Numerical(
                "training rows contain the origin".into(),
            ));
        }
        self.0.fit_weighted(samples, measures, weights)
    }
}

impl SurrogateModel for FailsWithOrigin {
    /// Borrow the training data of the inner model.
    fn training_data(&self) -> Option<&TrainingData> {
        self.0.training_data()
    }
}

/// Parallel cross-validation and model selection give the serial evidence on three workers.
/// A candidate that fails at its second fold counts the serial fits, although its third fold also runs.
/// The serial forms reject several workers instead of running serially.
/// Protects against parallel fits that change the held-out rows, the failure counts, or the selection.
#[test]
fn validation_fits_on_three_workers_match_the_serial_validation() {
    let x = Array2::from_shape_fn((12, 1), |(i, _)| i as f64 / 11.0);
    let y = x.mapv(|v| 1.0 + 2.0 * v + v * v);
    let serial_options = CrossValidationOptions {
        folds: 3,
        ..Default::default()
    };
    let parallel_options = CrossValidationOptions {
        workers: workers(3),
        ..serial_options.clone()
    };
    let summary = |result: CrossValidationResult<LinearSurrogate>| {
        format!(
            "{:?} {:?} {:?} {:?} {}",
            result.predictions,
            result.fold_index,
            result.metrics,
            result.fold_metrics,
            result.model_fits
        )
    };
    let serial = cross_validate(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &serial_options,
    )
    .unwrap();
    let parallel = cross_validate_parallel(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &parallel_options,
    )
    .unwrap();
    assert_eq!(summary(parallel), summary(serial));
    assert!(matches!(
        cross_validate(
            LinearSurrogate::default,
            x.view(),
            y.view(),
            &parallel_options
        ),
        Err(DesignOptError::InvalidInput(_))
    ));

    // Unshuffled folds put the origin in the first validation fold, so "fails" fits fold 0 and fails at fold 1.
    let selection = |validation: CrossValidationOptions| ModelSelectionOptions {
        validation: CrossValidationOptions {
            shuffle: false,
            retain_folds: false,
            ..validation
        },
        ..Default::default()
    };
    let mut serial_candidates = vec![
        ModelCandidate::new("fails", || {
            Box::new(FailsWithOrigin(LinearSurrogate::default()))
        }),
        ModelCandidate::new("linear", || Box::new(LinearSurrogate::default())),
        ModelCandidate::new("quadratic", || Box::new(PolynomialSurrogate::default())),
    ];
    let parallel_candidates = [
        ParallelModelCandidate::new("fails", || {
            Box::new(FailsWithOrigin(LinearSurrogate::default()))
        }),
        ParallelModelCandidate::new("linear", || Box::new(LinearSurrogate::default())),
        ParallelModelCandidate::new("quadratic", || Box::new(PolynomialSurrogate::default())),
    ];
    let outcome = |result: ModelSelectionResult| {
        (
            format!(
                "{:?} {} {}",
                result.scores, result.selected_index, result.model_fits
            ),
            result.model.predict(x.view()).unwrap().mean,
        )
    };
    let serial = select_model(
        &mut serial_candidates,
        x.view(),
        y.view(),
        &selection(serial_options),
        None,
    )
    .unwrap();
    assert_eq!(serial.model_fits, 2 + 3 + 3 + 1);
    let serial = outcome(serial);
    let parallel = select_model_parallel(
        &parallel_candidates,
        x.view(),
        y.view(),
        &selection(parallel_options.clone()),
        None,
    )
    .unwrap();
    assert_eq!(outcome(parallel), serial);
    assert!(matches!(
        select_model(
            &mut serial_candidates,
            x.view(),
            y.view(),
            &selection(parallel_options),
            None,
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}
