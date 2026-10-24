//! Target Gaussian-process behavior: original units, covariance profiling, independent selection, and fitted recovery.

use designopt_surrogate::*;
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use std::{cell::Cell, rc::Rc};

/// Fixed single-family settings isolate conditioning from intentional default family-search work.
fn fixed_options() -> GaussianProcessOptions {
    GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        basis: GaussianBasis::Zero,
        length_scales: vec![1.0],
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation: Some(0.1),
        noise_standard_deviation_lower_bound: Some(1e-3),
        optimize_hyperparameters: false,
        fit_failure_action: FitFailureAction::Error,
        ..Default::default()
    }
}

/// Sample design scaling changes ordinary coordinates; near-constant columns remain in their original coordinates.
#[test]
fn sample_standardization_and_original_response_units_match_conditioning() {
    for (upper, expected) in [(2.0, 0.565217), (2e-9, 0.497512)] {
        let mut model = GaussianProcessSurrogate::new(fixed_options());
        model
            .fit(array![[0.0], [upper]].view(), array![[0.0], [1.0]].view())
            .unwrap();
        let result = model.predict(array![[upper / 2.0]].view()).unwrap();
        assert!((result.mean[[0, 0]] - expected).abs() < 1e-6);
    }
    let mut options = fixed_options();
    options.signal_standard_deviation = Some(2.0);
    let mut model = GaussianProcessSurrogate::new(options);
    model
        .fit(array![[0.0], [1.0]].view(), array![[10.0], [12.0]].view())
        .unwrap();
    let far = model.predict_latent(array![[1e6]].view()).unwrap();
    assert_eq!(far.mean[[0, 0]], 0.0);
    assert_eq!(far.standard_deviation.unwrap()[[0, 0]], 2.0);
}

/// A constant trend uses covariance weighting, and duplicate basis columns retain the same minimum-norm predictor.
#[test]
fn profiled_trend_matches_generalized_least_squares_and_rank_deficient_basis() {
    let x = array![[0.0], [0.1], [3.0]];
    let y = array![[0.0], [0.2], [3.0]];
    let mut options = fixed_options();
    options.standardize = false;
    options.basis = GaussianBasis::Constant;
    let mut model = GaussianProcessSurrogate::new(options.clone());
    model.fit(x.view(), y.view()).unwrap();
    let covariance = DMatrix::from_fn(3, 3, |i, j| {
        (-0.5_f64 * (x[[i, 0]] - x[[j, 0]]).powi(2)).exp() + if i == j { 0.01 } else { 0.0 }
    });
    let factor = covariance.cholesky().unwrap();
    let ones = DMatrix::from_element(3, 1, 1.0);
    let response = DMatrix::from_column_slice(3, 1, &[0.0, 0.2, 3.0]);
    let expected = ones.dot(&factor.solve(&response)) / ones.dot(&factor.solve(&ones));
    assert!((expected - y.sum() / 3.0).abs() > 0.1);
    assert!((model.predict(array![[1e6]].view()).unwrap().mean[[0, 0]] - expected).abs() < 1e-12);
    let mut duplicated = GaussianProcessSurrogate::new(options)
        .with_trend("duplicate constant", |rows: ArrayView2<'_, f64>| {
            Ok(Array2::ones((rows.nrows(), 2)))
        })
        .unwrap();
    duplicated.fit(x.view(), y.view()).unwrap();
    let query = array![[0.2], [1.0], [5.0]];
    let expected = model.predict(query.view()).unwrap();
    let actual = duplicated.predict(query.view()).unwrap();
    assert!(
        actual
            .mean
            .iter()
            .zip(expected.mean.iter())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    let diagnostic = &duplicated.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(diagnostic.basis_rank, 1);
    assert!((diagnostic.basis_coefficients[0] - diagnostic.basis_coefficients[1]).abs() < 1e-12);
}

/// Noise floors belong to each response's units. A one-row fit identifies no covariance settings and never calls an optimizer.
#[test]
fn per_output_noise_floors_and_one_row_data_starts_are_visible() {
    let pattern = array![0.0, 1.0, 0.0, -1.0, 0.0];
    let x = Array2::from_shape_fn((5, 1), |(i, _)| i as f64);
    let y = Array2::from_shape_fn((5, 2), |(i, j)| {
        pattern[i] * if j == 0 { 1e-4 } else { 1e4 }
    });
    let mut options = fixed_options();
    options.noise_standard_deviation = Some(1e-5);
    options.noise_standard_deviation_lower_bound = None;
    let mut model = GaussianProcessSurrogate::new(options);
    model.fit(x.view(), y.view()).unwrap();
    let noise = model.fitted_noise_standard_deviation().unwrap();
    assert_eq!(noise[0], 1e-3);
    assert!((noise[1] - 100.0 / 2.0_f64.sqrt()).abs() < 1e-12);
    let mut single = GaussianProcessSurrogate::default()
        .with_covariance_optimizer(
            "unused",
            |_: &mut GaussianCovarianceProblem<'_>| -> Result<GaussianCovarianceSolution> {
                panic!("one row must disable optimization")
            },
        )
        .unwrap();
    single
        .fit(array![[7.0]].view(), array![[4.0]].view())
        .unwrap();
    assert_eq!(single.fitted_length_scales().unwrap(), array![[1e-3]]);
    assert_eq!(
        single.fitted_signal_standard_deviation().unwrap(),
        vec![Some(1e-3)]
    );
    assert_eq!(
        single.fitted_noise_standard_deviation().unwrap(),
        array![1e-3]
    );
    let diagnostic = &single.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(diagnostic.model_selection_fit_count, 0);
    assert_eq!(diagnostic.response_sample_standard_deviation, 0.0);
    assert_eq!(
        diagnostic.search_termination,
        HyperparameterTermination::Fixed
    );
}

/// Family choice and attempted-fit counts are independent per response. The budget reserves one all-data fit per output.
#[test]
fn output_families_and_search_budgets_are_independent() {
    let mut options = fixed_options();
    options.standardize = false;
    options.model_selection_folds = 2;
    options.basis_candidates = Some(vec![GaussianBasis::Zero, GaussianBasis::Linear]);
    let x = array![[-1.0], [-0.5], [0.5], [1.0]];
    let y = array![[1.0, 10.0], [1.5, -10.0], [2.5, 10.0], [3.0, -10.0]];
    let mut model = GaussianProcessSurrogate::new(options);
    model.fit(x.view(), y.view()).unwrap();
    let diagnostics = &model.diagnostics.as_ref().unwrap().outputs;
    assert_eq!(
        diagnostics[0].selected_basis,
        GaussianComponentProvenance::BuiltinTrend(GaussianBasis::Linear)
    );
    assert_eq!(
        diagnostics[1].selected_basis,
        GaussianComponentProvenance::BuiltinTrend(GaussianBasis::Zero)
    );
    assert!(diagnostics.iter().all(|d| d.model_selection_fit_count == 4));
    let mut alone = GaussianProcessSurrogate::new(model.options.clone());
    alone
        .fit(x.view(), y.column(0).insert_axis(ndarray::Axis(1)))
        .unwrap();
    assert_eq!(
        alone.diagnostics.as_ref().unwrap().outputs[0].selected_basis,
        diagnostics[0].selected_basis
    );
    assert_eq!(
        alone.fitted_length_scales().unwrap().row(0),
        model.fitted_length_scales().unwrap().row(0)
    );
    assert_eq!(
        alone.predict(x.view()).unwrap().mean.column(0),
        model.predict(x.view()).unwrap().mean.column(0)
    );
    let mut default_options = GaussianProcessOptions {
        optimize_hyperparameters: false,
        ..Default::default()
    };
    let ten = Array2::from_shape_fn((10, 1), |(i, _)| i as f64);
    let responses = Array2::from_shape_fn((10, 2), |(i, j)| (i as f64 * (j + 1) as f64).sin());
    let mut default_model = GaussianProcessSurrogate::new(default_options.clone());
    default_model.fit(ten.view(), responses.view()).unwrap();
    assert!(
        default_model
            .diagnostics
            .as_ref()
            .unwrap()
            .outputs
            .iter()
            .all(|d| d.model_selection_fit_count == 100)
    );
    default_options.maximum_model_selection_fits = 100;
    let mut insufficient = GaussianProcessSurrogate::new(default_options);
    assert!(
        matches!(insufficient.fit(ten.view(),responses.view()),Err(DesignOptError::InvalidInput(message)) if message.contains("maximum_model_selection_fits"))
    );
}

/// Recovery is another fitted pipeline invocation. Failed recovery preserves the previous model and both causes.
#[test]
fn default_recovery_refits_only_failed_output_and_failed_refit_is_transactional() {
    let calls = Rc::new(Cell::new(0));
    let observed = calls.clone();
    let fail = Rc::new(Cell::new(false));
    let failure = fail.clone();
    let mut options = fixed_options();
    options.optimize_hyperparameters = true;
    options.fit_failure_action = FitFailureAction::Fallback;
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance_optimizer(
            "retry once",
            move |problem: &mut GaussianCovarianceProblem<'_>| {
                observed.set(observed.get() + 1);
                if failure.get() || observed.get() == 1 {
                    Ok(GaussianCovarianceSolution::nonconverged("fixture stop"))
                } else {
                    Ok(GaussianCovarianceSolution::converged(
                        problem.initial.to_owned(),
                    ))
                }
            },
        )
        .unwrap();
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[0.0, 1.0], [1.0, 2.0], [0.0, 3.0]];
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(calls.get(), 3);
    let diagnostic = &model.diagnostics.as_ref().unwrap().outputs;
    assert!(diagnostic[0].used_fallback);
    assert!(!diagnostic[1].used_fallback);
    assert_eq!(
        diagnostic[0].primary_failure_kind,
        Some(GaussianFitFailureKind::Convergence)
    );
    let before = model.predict(x.view()).unwrap();
    let data = model.training_data().unwrap().clone();
    fail.set(true);
    assert!(
        matches!(model.fit(x.view(),y.view()),Err(DesignOptError::Numerical(message)) if message.contains("primary") && message.contains("fallback"))
    );
    assert_eq!(model.predict(x.view()).unwrap(), before);
    assert_eq!(model.training_data().unwrap(), &data);
}

/// Self-covariance symmetry uses the matrix magnitude before noise. Large and tiny matrices get different absolute tolerances.
#[test]
fn custom_covariance_symmetry_tolerance_scales_before_noise() {
    for (matrix, valid) in [
        (array![[1e-16, 0.0], [1e-20, 1e-16]], false),
        (array![[1e8, 0.0], [1e-6, 1e8]], true),
    ] {
        let mut model = GaussianProcessSurrogate::new(fixed_options())
            .with_covariance(
                "scaled symmetry",
                move |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                    Ok(matrix.clone())
                },
            )
            .unwrap();
        let result = model.fit(array![[0.0], [1.0]].view(), array![[0.0], [0.0]].view());
        if valid {
            assert!(result.is_ok());
        } else {
            assert!(
                matches!(result,Err(DesignOptError::InvalidInput(message)) if message.contains("symmetric"))
            );
        }
    }
}

/// Built-in derivatives include profiled trend, signal, shape, and the original-unit noise offset.
#[test]
fn analytic_profiled_gradient_matches_independent_central_differences() {
    let mut options = fixed_options();
    options.kernel = GaussianKernel::RationalQuadratic;
    options.basis = GaussianBasis::Constant;
    options.optimize_hyperparameters = true;
    options.standardize = false;
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance_optimizer(
            "gradient probe",
            |problem: &mut GaussianCovarianceProblem<'_>| {
                assert_eq!(
                    problem.coordinates,
                    &[
                        GaussianLogParameter::LengthScale { coordinate: 0 },
                        GaussianLogParameter::RationalQuadraticShape,
                        GaussianLogParameter::SignalStandardDeviation,
                        GaussianLogParameter::NoiseStandardDeviationOffset
                    ]
                );
                let point = problem.initial.to_owned();
                let analytic = problem.objective.gradient(point.view())?.unwrap();
                for coordinate in 0..point.len() {
                    let mut plus = point.clone();
                    let mut minus = point.clone();
                    plus[coordinate] += 1e-5;
                    minus[coordinate] -= 1e-5;
                    let numerical = (problem.objective.evaluate(plus.view())?
                        - problem.objective.evaluate(minus.view())?)
                        / 2e-5;
                    assert!(
                        (analytic[coordinate] - numerical).abs() < 1e-5 * (1.0 + numerical.abs())
                    );
                }
                Ok(GaussianCovarianceSolution::converged(point))
            },
        )
        .unwrap();
    model
        .fit(
            array![[0.0], [0.2], [1.0], [2.0]].view(),
            array![[0.0], [0.3], [1.0], [0.2]].view(),
        )
        .unwrap();
}

/// All-failed scoring keeps the first family. Failed fold attempts remain counted, while the all-data fit can succeed.
#[test]
fn all_failed_family_scores_retain_first_pair_for_final_fit() {
    let mut options = fixed_options();
    options.model_selection_folds = 3;
    options.basis_candidates = Some(vec![GaussianBasis::Zero, GaussianBasis::Constant]);
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance(
            "fold-indefinite",
            |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                Ok(Array2::from_shape_fn(
                    (left.nrows(), right.nrows()),
                    |(i, j)| {
                        if i == j {
                            1.0
                        } else if left.nrows() == right.nrows() && left.nrows() < 3 {
                            2.0
                        } else {
                            0.0
                        }
                    },
                ))
            },
        )
        .unwrap();
    model
        .fit(
            array![[0.0], [1.0], [2.0]].view(),
            array![[0.0], [1.0], [0.0]].view(),
        )
        .unwrap();
    let diagnostic = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(diagnostic.model_selection_fit_count, 2);
    assert!(
        diagnostic
            .model_selection_scores
            .iter()
            .all(|score| score.loss == f64::INFINITY && score.failure.is_some())
    );
    assert_eq!(
        diagnostic.selected_basis,
        GaussianComponentProvenance::BuiltinTrend(GaussianBasis::Zero)
    );
    assert!(!diagnostic.used_fallback);
}

/// A lower objective cannot rescue nonconvergence. A line-search stop needs independently checked start improvement.
#[test]
fn only_eligible_converged_starts_win_and_line_search_stops_require_improvement() {
    let mut options = fixed_options();
    options.standardize = false;
    options.optimize_hyperparameters = true;
    options.optimize_signal = false;
    options.optimize_noise = false;
    options.optimizer_starts = 2;
    let mut model = GaussianProcessSurrogate::new(options.clone())
        .with_covariance_optimizer(
            "converged only",
            |problem: &mut GaussianCovarianceProblem<'_>| {
                let mut result =
                    GaussianCovarianceSolution::converged(array![if problem.start_index == 0 {
                        100.0_f64.ln()
                    } else {
                        0.5_f64.ln()
                    }]);
                if problem.start_index == 0 {
                    result.status = GaussianOptimizerStatus::Nonconverged;
                }
                Ok(result)
            },
        )
        .unwrap();
    let x = array![[0.0], [1.0]];
    let y = array![[0.0], [0.0]];
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(model.fitted_length_scales().unwrap()[[0, 0]], 0.5);
    options.optimizer_starts = 1;
    let improve = Rc::new(Cell::new(false));
    let control = improve.clone();
    let mut stopped = GaussianProcessSurrogate::new(options)
        .with_covariance_optimizer(
            "line search",
            move |problem: &mut GaussianCovarianceProblem<'_>| {
                let mut result = GaussianCovarianceSolution::converged(if control.get() {
                    array![100.0_f64.ln()]
                } else {
                    problem.initial.to_owned()
                });
                result.status = GaussianOptimizerStatus::LineSearchStopped;
                Ok(result)
            },
        )
        .unwrap();
    assert!(matches!(
        stopped.fit(x.view(), y.view()),
        Err(DesignOptError::Numerical(_))
    ));
    improve.set(true);
    stopped.fit(x.view(), y.view()).unwrap();
    assert!((stopped.fitted_length_scales().unwrap()[[0, 0]] - 100.0).abs() < 1e-12);
}

/// Configured recovery refits its own trend and covariance in original units, while preserving primary family evidence.
#[test]
fn configured_recovery_uses_its_own_basis_and_original_unit_covariance() {
    let mut options = fixed_options();
    options.basis = GaussianBasis::Linear;
    options.fit_failure_action = FitFailureAction::Fallback;
    options.fallback_options = GaussianFallbackOptions {
        basis: GaussianBasis::Zero,
        length_scales: vec![1.0],
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation: Some(0.5),
        optimize_hyperparameters: false,
        ..Default::default()
    };
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance(
            "indefinite primary",
            |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                Ok(Array2::from_shape_fn(
                    (left.nrows(), right.nrows()),
                    |(i, j)| if i == j { 1.0 } else { 2.0 },
                ))
            },
        )
        .unwrap();
    model
        .fit(array![[0.0], [0.0]].view(), array![[2.0], [2.0]].view())
        .unwrap();
    let prediction = model.predict(array![[0.0]].view()).unwrap();
    assert!((prediction.mean[[0, 0]] - 16.0 / 9.0).abs() < 1e-12);
    assert!((prediction.standard_deviation.unwrap()[[0, 0]].powi(2) - 13.0 / 36.0).abs() < 1e-12);
    let diagnostic = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(
        diagnostic.selected_basis,
        GaussianComponentProvenance::BuiltinTrend(GaussianBasis::Linear)
    );
    assert_eq!(
        diagnostic.fitted_provenance.trend,
        GaussianComponentProvenance::BuiltinTrend(GaussianBasis::Zero)
    );
    assert_eq!(
        diagnostic.primary_failure_kind,
        Some(GaussianFitFailureKind::Numerical)
    );
}
