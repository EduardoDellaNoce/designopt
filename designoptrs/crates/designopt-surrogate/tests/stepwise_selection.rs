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

/// Return 40 rows of three coordinates and two responses with an interaction and a fixed deterministic noise.
/// The noise keeps every partial F-test away from the rounding of an exact fit.
fn noisy_fixture() -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((40, 3), |(i, j)| ((i * (2 * j + 3) + j) % 40) as f64 / 39.0);
    let y = Array2::from_shape_fn((40, 2), |(i, j)| {
        let noise = 0.05 * (7.0 * i as f64).cos();
        if j == 0 {
            1.0 + 2.0 * x[[i, 0]] - x[[i, 1]] + 3.0 * x[[i, 0]] * x[[i, 2]] + noise
        } else {
            (3.0 * x[[i, 1]]).sin() + noise
        }
    });
    (x, y)
}

/// Projection screening selects the refit terms with the same SVD evidence, from fewer least-squares fits.
/// Protects against screened scores that change a clear selection, a move accepted without its SVD refit,
/// and screening work that is counted as least-squares fits or not counted at all.
#[test]
fn projection_screening_keeps_the_refit_selection_with_fewer_least_squares_fits() {
    let (x, y) = noisy_fixture();
    let fit = |screening| {
        let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
            retain_history: true,
            screening,
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        model
    };
    let refit = fit(StepwiseScreening::Refit);
    let projection = fit(StepwiseScreening::Projection);
    assert!(refit.selected_terms(0).unwrap().contains(&vec![0, 2]));
    for output in 0..2 {
        assert_eq!(
            projection.selected_terms(output),
            refit.selected_terms(output)
        );
        assert_eq!(projection.coefficients(output), refit.coefficients(output));
    }
    let refit = refit.diagnostics.unwrap();
    let projection = projection.diagnostics.unwrap();
    for (serial, screened) in refit.outputs.iter().zip(&projection.outputs) {
        assert_eq!(
            format!("{:?}", screened.history),
            format!("{:?}", serial.history)
        );
        assert_eq!(
            (screened.rank, screened.squared_error),
            (serial.rank, serial.squared_error)
        );
        assert_eq!(serial.screening_projections, 0);
        assert!(screened.screening_projections > 0);
        assert!(screened.least_squares_fits < serial.least_squares_fits);
    }
    assert_eq!(
        projection.screening_projections,
        projection
            .outputs
            .iter()
            .map(|o| o.screening_projections)
            .sum::<usize>()
    );
}

/// Projection screening fits a duplicate column by SVD, so the duplicate stays untestable and is not selected.
/// Protects against a projection score of a dependent column, whose orthogonal part is only rounding.
#[test]
fn projection_screening_fits_a_nearly_dependent_candidate_by_svd() {
    let x = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let y = array![[1.0], [3.0], [5.0], [7.0]];
    let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
        upper: StepwiseUpper::Linear,
        screening: StepwiseScreening::Projection,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(model.selected_terms(0).unwrap(), [vec![0]].as_slice());
    assert!(
        model
            .predict(x.view())
            .unwrap()
            .mean
            .iter()
            .zip(y.iter())
            .all(|(a, b)| (a - b).abs() < 1e-11)
    );
    // SVD fits: the intercept model, the refit of the first addition, the duplicate column, and the refit of the
    // best removal. Projections: the two first additions and the one removal.
    let output = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(
        (output.least_squares_fits, output.screening_projections),
        (4, 3)
    );
}

/// Return 32 rows where a huge first column hides the intercept from the SVD rank of every model that holds it.
///
/// The sign vectors `a`, `b`, `c` and the intercept are orthogonal. The first column `1e20 a` is independent of the
/// intercept, but its singular value `1e20 sqrt(32)` sets the SVD rank cutoff `EPSILON * 32 * 1e20 sqrt(32)`,
/// about 4e6. That cutoff discards the directions of the intercept and of `b` (singular values `sqrt(32)`), so each
/// model with the first column has rank one, no more than the model without it, and its partial F-test is
/// untestable. The second column `b`
/// reduces the squared error from 160.32 to 128.32, a partial F statistic of about 7.48 on 1 and 30 degrees of
/// freedom (p about 0.01). A projection score ranks the first column first, with an F statistic of about 118.8.
fn huge_column_fixture() -> (Array2<f64>, Array2<f64>) {
    let sign = |negative: bool| if negative { -1.0 } else { 1.0 };
    let a = |i: usize| sign(i % 8 < 4);
    let b = |i: usize| sign(i % 4 < 2);
    let c = |i: usize| sign(i.is_multiple_of(2));
    let x = Array2::from_shape_fn((32, 2), |(i, j)| if j == 0 { 1e20 * a(i) } else { b(i) });
    let y = Array2::from_shape_fn((32, 1), |(i, _)| 2.0 * a(i) + b(i) + 0.1 * c(i));
    (x, y)
}

/// Projection screening refits the next ranked candidate when the refit of the best one is untestable.
/// Protects against a projection step that stops at the intercept because the screening assumed a rank increase
/// that the SVD fit of a huge column does not have, while Refit mode accepts the next significant addition.
#[test]
fn projection_screening_refits_the_next_candidate_when_the_best_refit_is_untestable() {
    let (x, y) = huge_column_fixture();
    let fit = |screening| {
        let mut model = StepwiseLinearSurrogate::new(StepwiseLinearOptions {
            upper: StepwiseUpper::Linear,
            retain_history: true,
            screening,
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        model
    };
    let refit = fit(StepwiseScreening::Refit);
    let projection = fit(StepwiseScreening::Projection);
    assert_eq!(refit.selected_terms(0).unwrap(), [vec![1]].as_slice());
    assert_eq!(projection.selected_terms(0), refit.selected_terms(0));
    assert_eq!(projection.coefficients(0), refit.coefficients(0));
    let refit = &refit.diagnostics.as_ref().unwrap().outputs[0];
    let output = &projection.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(
        format!("{:?}", output.history),
        format!("{:?}", refit.history)
    );
    // SVD fits: the intercept model, the untestable refit of the huge column and the accepted refit of the second
    // column in step one, then the untestable refit of the huge column and the refit of the best removal in step
    // two. Projections: the two first additions, the huge column again, and the one removal.
    assert_eq!(
        (output.least_squares_fits, output.screening_projections),
        (5, 4)
    );
}
