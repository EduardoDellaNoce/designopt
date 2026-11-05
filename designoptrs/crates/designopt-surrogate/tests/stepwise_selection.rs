//! Protect hierarchical partial F-test decisions, rank handling, relative observation counts, and fitted-state ownership.

use designopt_surrogate::*;
use ndarray::{Array2, array};

/// Return a 4-by-4 grid with independent linear terms and an optional interaction response.
fn grid(interaction: bool) -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((16, 2), |(i, j)| {
        if j == 0 {
            (i / 4) as f64
        } else {
            (i % 4) as f64
        }
    });
    let y = Array2::from_shape_fn((16, 2), |(i, j)| {
        if j == 0 {
            1.0 + 2.0 * x[[i, 0]] - 3.0 * x[[i, 1]]
                + if interaction {
                    4.0 * x[[i, 0]] * x[[i, 1]]
                } else {
                    0.0
                }
        } else {
            5.0 - x[[i, 1]]
        }
    });
    (x, y)
}

/// Each output keeps its own significant main effects and predicts an affine response accurately.
#[test]
fn partial_f_tests_select_independent_affine_terms() {
    let (x, y) = grid(false);
    let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        upper: StepwiseUpper::Linear,
        retain_history: true,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    assert!(model.selected_terms(0).unwrap().contains(&vec![0]));
    assert!(model.selected_terms(0).unwrap().contains(&vec![1]));
    assert!(model.selected_terms(1).unwrap().contains(&vec![1]));
    let prediction = model.predict(x.view()).unwrap();
    assert!(
        prediction
            .mean
            .iter()
            .zip(y.iter())
            .all(|(a, b)| (a - b).abs() < 1e-10)
    );
    assert!(prediction.standard_deviation.is_none());
    let diagnostic = model.diagnostics.as_ref().unwrap();
    assert_eq!(
        diagnostic.least_squares_fits,
        diagnostic
            .outputs
            .iter()
            .map(|o| o.least_squares_fits)
            .sum::<usize>()
    );
    assert!(
        diagnostic
            .outputs
            .iter()
            .all(|o| o.history.as_ref().is_some_and(|steps| !steps.is_empty()))
    );
}

/// An interaction enters after both parents. Restricting the upper model prevents its entry.
#[test]
fn interactions_follow_main_effect_hierarchy() {
    let (x, y) = grid(true);
    let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        retain_history: true,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let history = model.diagnostics.as_ref().unwrap().outputs[0]
        .history
        .as_ref()
        .unwrap();
    let position = history
        .iter()
        .position(|step| step.action == StepwiseAction::Add && step.term == vec![0, 1])
        .unwrap();
    assert!(history[..position].iter().any(|step| step.term == vec![0]));
    assert!(history[..position].iter().any(|step| step.term == vec![1]));
    assert!(
        model
            .predict(x.view())
            .unwrap()
            .mean
            .iter()
            .zip(y.iter())
            .all(|(a, b)| (a - b).abs() < 1e-9)
    );
    model.options.upper = StepwiseUpper::Linear;
    model.fit(x.view(), y.view()).unwrap();
    assert!(
        model
            .selected_terms(0)
            .unwrap()
            .iter()
            .all(|term| term.len() == 1)
    );
}

/// Duplicate columns add no rank. Zero-weight rows cannot supply residual degrees of freedom.
#[test]
fn rank_and_positive_observation_counts_control_estimability() {
    let x = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let y = array![[1.0], [3.0], [5.0], [7.0]];
    let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        upper: StepwiseUpper::Linear,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(model.selected_terms(0).unwrap().len(), 1);
    assert!(
        model
            .predict(x.view())
            .unwrap()
            .mean
            .iter()
            .zip(y.iter())
            .all(|(a, b)| (a - b).abs() < 1e-11)
    );
    model
        .fit_weighted(x.view(), y.view(), Some(array![1.0, 1.0, 0.0, 0.0].view()))
        .unwrap();
    assert!(model.selected_terms(0).unwrap().is_empty());
    let previous = model.predict(x.view()).unwrap();
    model.options.p_enter = 0.2;
    model.options.p_remove = 0.1;
    assert!(model.fit(x.view(), y.view()).is_err());
    assert_eq!(model.predict(x.view()).unwrap(), previous);
}

/// Constant and tiny real responses remain valid raw-coordinate least-squares fits. Empty updates preserve prior state.
#[test]
fn constant_and_tiny_responses_keep_finite_predictions_and_transactional_updates() {
    let x = Array2::from_shape_fn((17, 1), |(i, _)| i as f64);
    for y in [Array2::from_elem((17, 1), 0.1), x.mapv(|v| 1.0 + v * 1e-12)] {
        let mut model = StepwiseLinearSurrogate::default();
        model.fit(x.view(), y.view()).unwrap();
        assert!(
            model
                .predict(x.view())
                .unwrap()
                .mean
                .iter()
                .zip(y.iter())
                .all(|(a, b)| (a - b).abs() < 1e-13)
        );
        let previous = model.predict(x.view()).unwrap();
        assert!(
            model
                .update(array![[f64::INFINITY]].view(), array![[1.0]].view())
                .is_err()
        );
        assert_eq!(model.predict(x.view()).unwrap(), previous);
    }
}
