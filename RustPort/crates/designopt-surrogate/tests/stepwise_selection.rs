use designopt_surrogate::*;
use ndarray::{Array2, array};

fn observations() -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((24, 3), |(i, j)| match j {
        0 => i as f64 / 4.0,
        1 => ((i * 7) % 13) as f64,
        _ => ((i * 11 + 3) % 17) as f64,
    });
    let y = Array2::from_shape_fn((24, 2), |(i, j)| {
        if j == 0 {
            2.0 + 3.0 * x[[i, 0]]
        } else {
            -4.0 + 2.0 * x[[i, 1]]
        }
    });
    (x, y)
}

#[test]
fn raw_features_are_selected_separately_for_each_output_in_both_directions() {
    let (x, y) = observations();
    for direction in [StepwiseDirection::Forward, StepwiseDirection::Backward] {
        let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
            number_features: StepwiseFeatureCount::Count(1),
            direction,
            folds: 3,
            retain_history: true,
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        assert_eq!(model.selected_features(0).unwrap(), &[0]);
        assert_eq!(model.selected_features(1).unwrap(), &[1]);
        let prediction = model.predict(x.view()).unwrap();
        assert!(
            prediction
                .mean
                .iter()
                .zip(y.iter())
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
        assert!(prediction.standard_deviation.is_none());
        let evidence = model.diagnostics.as_ref().unwrap();
        let candidates: usize = evidence
            .outputs
            .iter()
            .map(|output| output.candidate_evaluations)
            .sum();
        assert_eq!(evidence.fold_fits, candidates * 3);
        assert_eq!(evidence.final_fits, 2);
        assert_eq!(evidence.validation_prediction_rows, candidates * x.nrows());
        assert!(
            evidence
                .outputs
                .iter()
                .all(|output| output.termination == StepwiseTermination::TargetReached)
        );
    }
}

#[test]
fn automatic_tolerance_and_budget_stops_keep_a_usable_model() {
    let (x, y) = observations();
    let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        tolerance: Some(0.01),
        folds: 3,
        retain_history: true,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(model.selected_features(0).unwrap(), &[0]);
    assert_eq!(model.selected_features(1).unwrap(), &[1]);
    assert!(
        model
            .diagnostics
            .as_ref()
            .unwrap()
            .outputs
            .iter()
            .all(|record| record.termination == StepwiseTermination::ScoreTolerance)
    );
    let mut limited = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        folds: 3,
        maximum_model_fits: 5,
        ..Default::default()
    });
    limited.fit(x.view(), y.view()).unwrap();
    assert_eq!(limited.selected_features(0).unwrap(), &[]);
    assert!(
        limited
            .predict(x.view())
            .unwrap()
            .mean
            .iter()
            .all(|v| v.is_finite())
    );
    let evidence = limited.diagnostics.as_ref().unwrap();
    assert_eq!(evidence.fold_fits + evidence.final_fits, 5);
    assert!(
        evidence
            .outputs
            .iter()
            .all(|record| record.termination == StepwiseTermination::FitBudget)
    );
}

#[test]
fn all_feature_and_single_input_paths_skip_selection_and_weighted_failure_preserves_fit() {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[1.0], [3.0], [5.0]];
    let mut model = StepwiseLinearSurrogate::default();
    model
        .fit_weighted(x.view(), y.view(), Some(array![1.0, 2.0, 3.0].view()))
        .unwrap();
    assert_eq!(model.diagnostics.as_ref().unwrap().fold_fits, 0);
    assert_eq!(
        model.diagnostics.as_ref().unwrap().outputs[0].termination,
        StepwiseTermination::AllFeaturesRequested
    );
    let previous = model.predict(x.view()).unwrap();
    assert!(
        model
            .fit_weighted(x.view(), y.view(), Some(array![0.0, 0.0, 0.0].view()))
            .is_err()
    );
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    let (x, y) = observations();
    let mut all = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        number_features: StepwiseFeatureCount::Fraction(1.0),
        ..Default::default()
    });
    all.fit(x.view(), y.view()).unwrap();
    assert_eq!(all.selected_features(0).unwrap(), &[0, 1, 2]);
    assert_eq!(all.diagnostics.unwrap().fold_fits, 0);
    // A constant raw predictor must receive zero slope when an unpenalized intercept is fitted.
    let constant_x = array![[7.0, 0.0], [7.0, 1.0], [7.0, 2.0]];
    let mut centered = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        number_features: StepwiseFeatureCount::Count(2),
        standardize: false,
        ..Default::default()
    });
    centered
        .fit(constant_x.view(), array![[1.0], [3.0], [5.0]].view())
        .unwrap();
    let original = centered.predict(array![[7.0, 1.0]].view()).unwrap();
    let changed_constant = centered.predict(array![[9.0, 1.0]].view()).unwrap();
    assert_eq!(original, changed_constant);
}

/// Constant positive-weight targets use exact finite scores, including when zero-weight rows have different responses.
#[test]
fn constant_validation_targets_keep_exact_force_finite_scores() {
    for (rows, response) in [(17, 1.0), (15, 0.1)] {
        let x = Array2::from_shape_fn((rows, 2), |(i, j)| {
            if j == 0 {
                i as f64
            } else {
                ((3 * i) % 5) as f64
            }
        });
        let y = Array2::from_elem((rows, 1), response);
        let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
            number_features: StepwiseFeatureCount::Count(1),
            folds: 3,
            retain_history: true,
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        for trial in model.diagnostics.as_ref().unwrap().outputs[0]
            .history
            .as_ref()
            .unwrap()
        {
            assert_eq!(
                trial.mean_validation_r_squared,
                Some(1.0),
                "{rows} rows, response {response}, feature {}",
                trial.changed_feature
            );
        }
        assert!(
            model
                .predict(x.view())
                .unwrap()
                .mean
                .iter()
                .all(|&value| value == response)
        );
    }

    // Each fold has constant positive-weight responses. The middle fold is predicted exactly; the outer folds are imperfect.
    let x = Array2::zeros((9, 2));
    let y = array![
        [1.0],
        [1.0],
        [99.0],
        [2.0],
        [2.0],
        [88.0],
        [3.0],
        [3.0],
        [77.0]
    ];
    let weights = array![1.0, 3.0, 0.0, 1.0, 3.0, 0.0, 1.0, 3.0, 0.0];
    let mut weighted = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        number_features: StepwiseFeatureCount::Count(1),
        folds: 3,
        retain_history: true,
        ..Default::default()
    });
    weighted
        .fit_weighted(x.view(), y.view(), Some(weights.view()))
        .unwrap();
    for trial in weighted.diagnostics.as_ref().unwrap().outputs[0]
        .history
        .as_ref()
        .unwrap()
    {
        assert!((trial.mean_validation_r_squared.unwrap() - 1.0 / 3.0).abs() < 1e-15);
    }

    // A real small response variation must not be classified as constant by an epsilon threshold.
    let x = Array2::from_shape_fn((17, 2), |(i, j)| {
        if j == 0 {
            i as f64
        } else {
            ((3 * i) % 5) as f64
        }
    });
    let y = Array2::from_shape_fn((17, 1), |(i, _)| 1.0 + i as f64 * 1e-12);
    let mut varying = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        number_features: StepwiseFeatureCount::Count(1),
        folds: 3,
        ..Default::default()
    });
    varying.fit(x.view(), y.view()).unwrap();
    assert_eq!(varying.selected_features(0).unwrap(), &[0]);
    assert!(
        varying.diagnostics.unwrap().outputs[0]
            .selected_validation_r_squared
            .unwrap()
            > 0.999
    );
}
