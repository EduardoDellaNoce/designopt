//! Support-vector classifier search: weighted preprocessing, stratified folds, and search validation.

use designopt_core::DesignBox;
use designopt_core::parallel::WorkerCount;
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Return 20 rows of two coordinates and overlapping labels (9 `false`, 11 `true`).
fn overlapping_fixture() -> (Array2<f64>, Array1<bool>) {
    // Labels follow a band of the first coordinate with three flipped rows. No smooth boundary separates them,
    // so search scores stay below one.
    let x = Array2::from_shape_fn((20, 2), |(i, j)| {
        let t = i as f64 / 19.0;
        if j == 0 { t } else { (7.0 * t).sin() }
    });
    let labels = Array1::from_shape_fn(20, |i| (5..15).contains(&i) != [2, 8, 16].contains(&i));
    (x, labels)
}

/// Fit `options` to the overlapping fixture with optional weights and return the search diagnostics.
fn search(
    options: SvmClassifierOptions,
    weights: Option<&Array1<f64>>,
) -> Result<SvmFitDiagnostics> {
    let (x, labels) = overlapping_fixture();
    let mut model = SvmClassifier::new(options);
    model.fit(x.view(), labels.view(), weights.map(|w| w.view()))?;
    Ok(model.diagnostics.unwrap())
}

/// Return the selected pair, the search score, and the fit count of a search, the values that select a model.
fn selection(evidence: &SvmFitDiagnostics) -> (Option<f64>, f64, Option<f64>, usize) {
    (
        evidence.box_constraint,
        evidence.kernel_scale,
        evidence.search_score,
        evidence.estimator_fits,
    )
}

/// Return the message of an `InvalidInput` error, and panic for any other outcome.
fn invalid_input<T>(result: Result<T>) -> String {
    match result {
        Err(DesignOptError::InvalidInput(message)) => message,
        Err(other) => panic!("expected an input error, got {other}"),
        Ok(_) => panic!("expected an input error, got a result"),
    }
}

/// Equal class mass sets the weighted center and unbiased sample scale, including an imbalanced minority fallback.
#[test]
fn svm_uses_equal_class_mass_and_weighted_sample_scaling() {
    let mut model = SvmClassifier::default();
    let x = array![[0.0], [1.0], [2.0], [10.0]];
    let labels = array![false, false, false, true];
    model.fit(x.view(), labels.view(), None).unwrap();
    assert!((model.center().unwrap()[0] - 5.5).abs() < 1e-12);
    assert!((model.scale().unwrap()[0] - 30.875_f64.sqrt()).abs() < 1e-12);
    let evidence = model.diagnostics.as_ref().unwrap();
    assert_eq!(evidence.box_constraint, Some(1.0));
    assert_eq!(evidence.kernel_scale, 1.0);
    assert_eq!(evidence.search_score, None);
    assert_eq!(evidence.estimator_fits, 1);
    let mut weighted = SvmClassifier::default();
    weighted
        .fit(
            x.view(),
            labels.view(),
            Some(array![1.0, 1.0, 10.0, 1.0].view()),
        )
        .unwrap();
    assert!((weighted.center().unwrap()[0] - (5.0 + 21.0 / 24.0)).abs() < 1e-12);
    let accepted = weighted
        .classify(array![[0.0], [10.0]].view())
        .unwrap()
        .labels;
    weighted
        .fit(
            x.view(),
            labels.view(),
            Some(array![10.0, 10.0, 100.0, 10.0].view()),
        )
        .unwrap();
    assert_eq!(
        weighted
            .classify(array![[0.0], [10.0]].view())
            .unwrap()
            .labels,
        accepted
    );
    assert!(
        weighted
            .fit(
                x.view(),
                labels.view(),
                Some(array![1.0, 1.0, 1.0, 0.0].view())
            )
            .is_err()
    );
}

/// Exact constant columns keep unit scale and still count in the default Gaussian kernel width.
#[test]
fn svm_constant_coordinates_keep_unit_scale_and_count_in_kernel_width() {
    let mut model = SvmClassifier::new(SvmClassifierOptions {
        hyperparameter_trials: None,
        ..Default::default()
    });
    model
        .fit(
            array![[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]].view(),
            array![false, false, true, true].view(),
            None,
        )
        .unwrap();
    assert_eq!(model.center().unwrap(), &array![1.5, 5.0]);
    assert!((model.scale().unwrap()[0] - (5.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    assert_eq!(model.scale().unwrap()[1], 1.0);
    assert!((model.diagnostics.as_ref().unwrap().kernel_scale - 2.0_f64.sqrt()).abs() < 1e-12);
    let mut occupied = SvmClassifier::default();
    occupied
        .fit(array![[2.0]].view(), array![false].view(), None)
        .unwrap();
    let boundary = occupied.classify(array![[2.0]].view()).unwrap();
    assert_eq!(boundary.decision[0], 0.0);
    assert!(!boundary.labels[0]);
}

/// Continuous dealing keeps all folds nonempty, even when each class has fewer than five observations.
#[test]
fn svm_folds_keep_both_classes_in_every_training_partition() {
    for per_class in [2, 3] {
        let labels = Array1::from_shape_fn(2 * per_class, |row| row >= per_class);
        let folds = svm_stratified_folds(labels.view(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        for fold in 0..(2 * per_class).min(5) {
            assert!(folds.iter().any(|&value| value == fold));
            assert!((0..labels.len()).any(|row| folds[row] != fold && labels[row]));
            assert!((0..labels.len()).any(|row| folds[row] != fold && !labels[row]));
        }
    }
}

/// A seeded search repeats its pair and counts fold fits and tie refits apart from solver iterations.
#[test]
fn svm_search_repeats_selected_pairs_and_counts_fold_fits() {
    assert_eq!(
        SvmClassifierOptions::default().hyperparameter_trials,
        Some(50)
    );
    let settings = SvmClassifierOptions {
        hyperparameter_trials: Some(3),
        retain_history: true,
        ..Default::default()
    };
    let x = array![[0.0], [0.1], [0.9], [1.0]];
    let labels = array![false, false, true, true];
    let mut first = SvmClassifier::new(settings.clone());
    let mut second = SvmClassifier::new(settings);
    first.fit(x.view(), labels.view(), None).unwrap();
    second.fit(x.view(), labels.view(), None).unwrap();
    let a = first.diagnostics.as_ref().unwrap();
    let b = second.diagnostics.as_ref().unwrap();
    assert_eq!(
        (a.box_constraint, a.kernel_scale, a.search_score),
        (b.box_constraint, b.kernel_scale, b.search_score)
    );
    // The second and third trials label every held-out row correctly. A later trial can tie a perfect score, so all
    // three trials run four fold fits each, and the two tied trials are refitted on all rows: 14 fits.
    assert_eq!(a.search_score, Some(1.0));
    assert_eq!(a.training_score, Some(1.0));
    assert_eq!(a.estimator_fits, 14);
    assert_eq!(a.search_trials, 3);
    assert_eq!(a.folds.as_ref().unwrap().len(), 4);
    assert!((1e-3..=1e3).contains(&a.box_constraint.unwrap()));
    assert!((1e-3..=1e3).contains(&a.kernel_scale));
    assert!((0.0..=1.0).contains(&a.search_score.unwrap()));
    let mut oversized = SvmClassifier::new(SvmClassifierOptions {
        hyperparameter_trials: Some(usize::MAX),
        ..Default::default()
    });
    assert!(oversized.fit(x.view(), labels.view(), None).is_err());
}

/// Tied perfect scores do not stop the search, the refit that reproduces the labels wins, and its score stays in [0, 1].
#[test]
fn svm_search_breaks_ties_by_training_accuracy() {
    for rows in [11, 21] {
        let x = Array2::from_shape_fn((rows, 1), |(i, _)| i as f64 / (rows - 1) as f64);
        let labels = x.column(0).mapv(|value| value <= 0.5);
        let model =
            train_svm_classifier(x.view(), labels.view(), SvmClassifierOptions::default()).unwrap();
        let evidence = model.diagnostics.as_ref().unwrap();
        assert_eq!(evidence.search_trials, 50);
        assert!(evidence.search_score.unwrap() > 1.0 - 1e-12);
        let training = evidence.training_score.unwrap();
        assert!(training > 1.0 - 1e-12 && training <= 1.0);
        assert_eq!(model.classify(x.view()).unwrap().labels, labels);
    }
}

/// A zero-weight row stays out of the fixed fit and its training score, even with an extreme coordinate.
#[test]
fn svm_fixed_fit_ignores_zero_weight_rows() {
    let x = array![[0.0], [0.01], [1e308]];
    let labels = array![false, true, true];
    let weights = array![1.0, 1.0, 0.0];
    let options = SvmClassifierOptions {
        hyperparameter_trials: None,
        ..SvmClassifierOptions::default()
    };
    let mut model = SvmClassifier::new(options);
    model
        .fit(x.view(), labels.view(), Some(weights.view()))
        .unwrap();
    let score = model.diagnostics.unwrap().training_score.unwrap();
    assert!((0.0..=1.0).contains(&score));
}

/// An explicit static five-fold validation gives the pair, score, fit count, and folds of the default search.
#[test]
fn svm_explicit_five_fold_validation_matches_the_default_search() {
    let settings = SvmClassifierOptions {
        hyperparameter_trials: Some(6),
        retain_history: true,
        ..Default::default()
    };
    let default = search(settings.clone(), None).unwrap();
    let explicit = search(
        SvmClassifierOptions {
            search_validation: SvmSearchValidation::KFold {
                fold_count: 5,
                repartition: false,
            },
            ..settings
        },
        None,
    )
    .unwrap();
    assert_eq!(selection(&explicit), selection(&default));
    assert_eq!(explicit.folds, default.folds);
    assert_eq!(default.folds.as_ref().unwrap().iter().max(), Some(&4));
}

/// A holdout validates the DesignOptPy count of rows of each label and scores the balanced accuracy of those rows only.
#[test]
fn svm_holdout_validation_assigns_the_documented_class_counts() {
    // The DesignOptPy rule validates `min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)` rows of each label.
    for (fraction, false_rows, true_rows, false_valid, true_valid) in [
        (0.2, 10, 10, 2, 2),
        (0.2, 2, 8, 1, 2),
        (0.5, 3, 5, 2, 3),
        (0.9, 2, 20, 1, 18),
        (0.25, 4, 6, 1, 2),
        (1e-9, 5, 5, 1, 1),
    ] {
        let rows = false_rows + true_rows;
        let x = Array2::from_shape_fn((rows, 1), |(i, _)| i as f64 / rows as f64);
        let labels = Array1::from_shape_fn(rows, |i| i >= false_rows);
        let mut model = SvmClassifier::new(SvmClassifierOptions {
            hyperparameter_trials: Some(1),
            retain_history: true,
            search_validation: SvmSearchValidation::Holdout {
                fraction,
                repartition: false,
            },
            ..Default::default()
        });
        model.fit(x.view(), labels.view(), None).unwrap();
        let evidence = model.diagnostics.as_ref().unwrap();
        let folds = evidence.folds.as_ref().unwrap();
        assert!(folds.iter().all(|&fold| fold <= 1));
        let validated = |label: bool| {
            (0..rows)
                .filter(|&i| labels[i] == label && folds[i] == 0)
                .count()
        };
        assert_eq!(
            (validated(false), validated(true)),
            (false_valid, true_valid)
        );
        assert!(evidence.estimator_fits <= 2);
    }
    // 2 `false` and 3 `true` rows of the overlapping fixture validate, so 12 times the score is an integer.
    let evidence = search(
        SvmClassifierOptions {
            hyperparameter_trials: Some(5),
            search_validation: SvmSearchValidation::Holdout {
                fraction: 0.25,
                repartition: false,
            },
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let scaled = 12.0 * evidence.search_score.unwrap();
    assert!((scaled - scaled.round()).abs() < 1e-12);
    assert!(evidence.estimator_fits <= 2 * 5);
}

/// A repartitioned search keeps no single partition, repeats with its seed, and does not depend on the worker count.
#[test]
fn svm_repartition_retains_no_single_partition_and_repeats_with_its_seed() {
    let repartitioned = |trials: usize, validation: SvmSearchValidation, workers: usize| {
        search(
            SvmClassifierOptions {
                hyperparameter_trials: Some(trials),
                retain_history: true,
                search_validation: validation,
                workers: WorkerCount::new(workers).unwrap(),
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let k_fold = SvmSearchValidation::KFold {
        fold_count: 5,
        repartition: true,
    };
    let first = repartitioned(4, k_fold.clone(), 1);
    let second = repartitioned(4, k_fold.clone(), 1);
    assert!(first.folds.is_none());
    assert_eq!(selection(&first), selection(&second));
    // With one trial, the repartitioned search draws the static partition and selects the static pair.
    let single = repartitioned(1, k_fold, 1);
    let static_search = repartitioned(1, SvmSearchValidation::default(), 1);
    assert_eq!(selection(&single), selection(&static_search));
    assert!(static_search.folds.is_some());
    let holdout = SvmSearchValidation::Holdout {
        fraction: 0.3,
        repartition: true,
    };
    let serial = repartitioned(6, holdout.clone(), 1);
    let parallel = repartitioned(6, holdout, 2);
    assert_eq!(format!("{parallel:?}"), format!("{serial:?}"));
}

/// Invalid search validations and partitions fail before any fit or evaluation, and a valid partition is used as given.
#[test]
fn svm_supplied_partition_must_keep_both_labels_in_every_training_part() {
    let (_, labels) = overlapping_fixture();
    let with = |validation: SvmSearchValidation| SvmClassifierOptions {
        hyperparameter_trials: Some(3),
        retain_history: true,
        search_validation: validation,
        ..Default::default()
    };
    let partition = |folds: Array1<usize>| with(SvmSearchValidation::Partition { folds });
    for (validation, message) in [
        (
            SvmSearchValidation::KFold {
                fold_count: 1,
                repartition: false,
            },
            "search_validation fold_count must be at least two",
        ),
        (
            SvmSearchValidation::Holdout {
                fraction: 1.0,
                repartition: false,
            },
            "search_validation fraction must lie in (0, 1)",
        ),
        (
            SvmSearchValidation::Holdout {
                fraction: f64::NAN,
                repartition: true,
            },
            "search_validation fraction must lie in (0, 1)",
        ),
        (
            SvmSearchValidation::Partition {
                folds: Array1::zeros(19),
            },
            "search partition must hold one fold per training row",
        ),
        (
            SvmSearchValidation::Partition {
                folds: Array1::from_shape_fn(20, |i| 2 * (i % 2)),
            },
            "search partition folds must be numbered from zero without gaps",
        ),
        (
            SvmSearchValidation::Partition {
                folds: Array1::zeros(20),
            },
            "search partition needs at least two folds",
        ),
        (
            SvmSearchValidation::Partition {
                folds: labels.mapv(usize::from),
            },
            "search partition must leave both labels in every training part",
        ),
    ] {
        assert_eq!(invalid_input(search(with(validation), None)), message);
    }
    let assignment = Array1::from_shape_fn(20, |i| i % 4);
    // Every `true` row outside fold 0 has zero weight, so the training part of fold 0 has no `true` weight.
    let weights = Array1::from_shape_fn(20, |i| {
        if labels[i] && assignment[i] != 0 {
            0.0
        } else {
            1.0
        }
    });
    assert_eq!(
        invalid_input(search(partition(assignment.clone()), Some(&weights))),
        "each label class needs a positive total sample weight"
    );
    let evidence = search(partition(assignment.clone()), None).unwrap();
    assert_eq!(evidence.folds, Some(assignment.clone()));
    assert!(evidence.estimator_fits <= 4 * 3 + 1);

    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let limits = ResponseLimits::broadcast(f64::NEG_INFINITY, 0.5, 1).unwrap();
    for (validation, message) in [
        (
            SvmSearchValidation::Partition { folds: assignment },
            "the active SVM route needs k-fold or holdout search validation; a supplied partition fits one training set",
        ),
        (
            SvmSearchValidation::KFold {
                fold_count: 1,
                repartition: false,
            },
            "search_validation fold_count must be at least two",
        ),
    ] {
        let calls = Cell::new(0);
        let result = train_svm_active(
            |x: ArrayView2<'_, f64>| {
                calls.set(calls.get() + 1);
                Ok(x.to_owned())
            },
            &bounds,
            &limits,
            ClassifierInitialization::Uniform,
            &SvmActiveLearningOptions {
                classifier: with(validation),
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(0),
        );
        assert_eq!(invalid_input(result), message);
        assert_eq!(calls.get(), 0);
    }
}
