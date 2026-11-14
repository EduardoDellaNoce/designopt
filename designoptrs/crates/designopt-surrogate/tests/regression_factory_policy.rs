//! Protect automatic per-output factory budgets, explicit one-fit settings, and error/state decisions.

use designopt_surrogate::*;
use ndarray::{Array2, array};
use rand::SeedableRng;

/// Default automatic search performs exactly 50 five-fold comparisons plus one final fit for each output.
#[test]
fn automatic_factory_uses_fifty_trials_and_five_folds_per_output() {
    let x = Array2::from_shape_fn((20, 1), |(i, _)| i as f64 / 19.0);
    let y = Array2::from_shape_fn((20, 2), |(i, j)| {
        if j == 0 {
            x[[i, 0]].powi(2)
        } else {
            (3.0 * x[[i, 0]]).sin()
        }
    });
    let mut model = RegressionFactorySurrogate::new(RegressionFactoryOptions {
        retain_history: true,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let evidence = model.diagnostics.as_ref().unwrap();
    assert_eq!(evidence.model_fits, 502);
    for output in &evidence.outputs {
        assert_eq!(output.candidate_count, 50);
        assert_eq!(output.validation_fits, 250);
        assert_eq!(output.final_fits, 1);
        assert_eq!(output.validation_prediction_rows, 1000);
        let trials = output.trials.as_ref().unwrap();
        assert_eq!(trials.len(), 50);
        for trial in trials {
            let RegressionFactoryParameters::Tree {
                minimum_samples_leaf,
            } = trial.parameters
            else {
                panic!("tree family changed")
            };
            assert!((1..=10).contains(&minimum_samples_leaf));
        }
        let smallest = trials
            .iter()
            .map(|trial| trial.mean_squared_error)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(output.selected_mean_squared_error, Some(smallest));
        assert_eq!(
            output.selected_index,
            trials
                .iter()
                .position(|trial| trial.mean_squared_error == smallest)
                .unwrap()
        );
    }
    let selected = model
        .predict_selected(array![[0.2], [0.8]].view(), &[1, 0, 1])
        .unwrap();
    let all = model.predict(array![[0.2], [0.8]].view()).unwrap();
    assert_eq!(selected.mean.column(0), all.mean.column(1));
    assert_eq!(selected.mean.column(2), all.mean.column(1));
}

/// One-fit ignores validation budgets. An invalid candidate aborts replacement fitting and preserves prior predictions/data.
#[test]
fn explicit_factory_settings_skip_search_and_candidate_errors_preserve_state() {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[0.0], [1.0], [4.0]];
    let mut model = RegressionFactorySurrogate::new(RegressionFactoryOptions {
        search: RegressionFactorySearch::OneFit,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let previous = model.predict(x.view()).unwrap();
    let evidence = model.diagnostics.as_ref().unwrap();
    assert_eq!(evidence.model_fits, 1);
    assert_eq!(evidence.outputs[0].validation_fits, 0);
    assert_eq!(evidence.outputs[0].selected_mean_squared_error, None);
    model.options.folds = 3;
    model.options.search =
        RegressionFactorySearch::Candidates(vec![RegressionFactoryFamily::Tree(
            RegressionTreeOptions {
                minimum_samples_leaf: 0,
                ..Default::default()
            },
        )]);
    assert!(model.fit(x.view(), y.view()).is_err());
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    assert_eq!(model.training_data().unwrap().samples, x);
}

/// A search interval of three keeps the selected setting for two fits in a sequence and searches in the third.
/// Append updates and learning-loop replacement fits continue the sequence; a direct fit always searches.
/// Protects against an interval that is ignored, never searches again, or leaks into direct fits.
#[test]
fn search_interval_keeps_the_selection_between_searches() {
    let x = Array2::from_shape_fn((12, 1), |(i, _)| i as f64 / 11.0);
    let y = x.mapv(|v| (3.0 * v).sin());
    let options = RegressionFactoryOptions {
        trials: 4,
        folds: 3,
        search_interval: 3,
        ..Default::default()
    };
    let mut model = RegressionFactorySurrogate::new(options.clone());
    model.fit(x.view(), y.view()).unwrap();
    let searched = model.diagnostics.as_ref().unwrap().outputs[0].clone();
    assert!(!searched.reused_selection);
    assert_eq!(searched.validation_fits, 12);
    for (update, reused) in [(1, true), (2, true), (3, false)] {
        let new_x = array![[0.05 * update as f64]];
        let new_y = new_x.mapv(|v| (3.0 * v).sin());
        model.update(new_x.view(), new_y.view()).unwrap();
        let output = &model.diagnostics.as_ref().unwrap().outputs[0];
        assert_eq!(output.reused_selection, reused, "update {update}");
        assert_eq!(output.validation_fits, if reused { 0 } else { 12 });
        if reused {
            assert_eq!(output.selected_index, searched.selected_index);
            assert_eq!(output.selected_mean_squared_error, None);
        }
    }
    // A learning loop carries the selection of the current model into its fresh replacement model.
    let mut fresh = RegressionFactorySurrogate::new(options.clone());
    fresh.carry_selection_from(&model);
    fresh.fit(x.view(), y.view()).unwrap();
    assert!(fresh.diagnostics.as_ref().unwrap().outputs[0].reused_selection);
    fresh.fit(x.view(), y.view()).unwrap();
    assert!(!fresh.diagnostics.as_ref().unwrap().outputs[0].reused_selection);
    // In a learning run with two rounds, both replacement fits keep the initial selection.
    let bounds = designopt_core::DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut strategy = RandomAcquisitionStrategy {
        candidate_count: 20,
        retain_candidates: false,
        acquisition: |_: &dyn SurrogateModel, rows: ndarray::ArrayView2<'_, f64>| {
            Ok(rows.column(0).to_owned())
        },
    };
    let result = train_active(
        || RegressionFactorySurrogate::new(options.clone()),
        |rows: ndarray::ArrayView2<'_, f64>| Ok(rows.mapv(|v| (3.0 * v).sin())),
        &bounds,
        x.view(),
        &mut strategy,
        &LearningRunOptions {
            iterations: 2,
            ..Default::default()
        },
        &mut rand_chacha::ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap();
    assert_eq!(result.model_fits, 3);
    let last = result.model.unwrap().diagnostics.unwrap();
    assert!(last.outputs[0].reused_selection);
    assert_eq!(last.model_fits, 1);
}

/// Unequal validation folds receive equal score weight, as randomized SearchCV does.
#[test]
fn factory_loss_averages_fold_means_instead_of_pooling_rows() {
    let x = Array2::zeros((6, 1));
    let y = array![[0.0], [0.0], [0.0], [0.0], [0.0], [6.0]];
    let mut model = RegressionFactorySurrogate::new(RegressionFactoryOptions {
        search: RegressionFactorySearch::Candidates(vec![RegressionFactoryFamily::Tree(
            RegressionTreeOptions::default(),
        )]),
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let loss = model.diagnostics.as_ref().unwrap().outputs[0]
        .selected_mean_squared_error
        .unwrap();
    // Fold sizes 2,1,1,1,1 give errors 2.25,1.44,1.44,1.44,36.
    assert!((loss - 8.514).abs() < 1e-12);
}

/// The `svm` family draws C, gamma, and epsilon from the Python ranges for every trial.
/// A candidate with extreme C or gamma must still fit, because a failed candidate aborts the search.
#[test]
fn svm_family_searches_the_python_ranges_and_fits_every_candidate() {
    let x = Array2::from_shape_fn((30, 2), |(i, j)| ((i * 7 + j * 3) % 30) as f64 / 29.0);
    let y = Array2::from_shape_fn((30, 1), |(i, _)| x[[i, 0]] + (3.0 * x[[i, 1]]).sin());
    let mut model = RegressionFactorySurrogate::new(RegressionFactoryOptions {
        family: RegressionFactoryFamily::Svm(SupportVectorRegressionOptions::default()),
        trials: 10,
        retain_history: true,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let output = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(output.validation_fits, 50);
    let trials = output.trials.as_ref().unwrap();
    assert_eq!(trials.len(), 10);
    for trial in trials {
        let RegressionFactoryParameters::Svm { c, gamma, epsilon } = trial.parameters else {
            panic!("svm family changed")
        };
        assert!((1e-3..=1e3).contains(&c));
        assert!((1e-6..=1e6).contains(&gamma.unwrap()));
        assert!(epsilon > 0.0 && epsilon <= 1e2 * (3.0 / 1.349));
    }
    let prediction = model.predict(x.view()).unwrap();
    assert!(prediction.mean.iter().all(|v| v.is_finite()));
}
