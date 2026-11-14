//! Small behavior regressions for weighted support-vector preprocessing and stratified search.

use designopt_surrogate::*;
use ndarray::{Array1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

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
    assert_eq!(evidence.kernel_scale, Some(1.0));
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
    assert!(
        (model.diagnostics.as_ref().unwrap().kernel_scale.unwrap() - 2.0_f64.sqrt()).abs() < 1e-12
    );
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

/// A seeded search repeats its chosen pair and reports actual internal fits separately from its numerical solver iterations.
/// It protects the fit and trial counts of a search that stops early after a trial with the largest possible score.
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
    // The second trial labels every held-out row correctly. No later trial can beat that score,
    // so the search stops: two trials of four fold fits each, plus the final refit.
    assert_eq!(a.search_score, Some(1.0));
    assert_eq!(a.estimator_fits, 9);
    assert_eq!(a.search_trials, 2);
    assert_eq!(a.folds.as_ref().unwrap().len(), 4);
    assert!((1e-3..=1e3).contains(&a.box_constraint.unwrap()));
    assert!((1e-3..=1e3).contains(&a.kernel_scale.unwrap()));
    assert!((0.0..=1.0).contains(&a.search_score.unwrap()));
    let mut oversized = SvmClassifier::new(SvmClassifierOptions {
        hyperparameter_trials: Some(usize::MAX),
        ..Default::default()
    });
    assert!(oversized.fit(x.view(), labels.view(), None).is_err());
}
