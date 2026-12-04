//! Gaussian-process posterior conditioning, family scoring, and provider results.
//! Included only by the owning private module.

use super::*;

/// Return fixed options that isolate posterior arithmetic from covariance optimization and family search.
fn fixed_fixture_options() -> GaussianProcessOptions {
    GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        basis: GaussianBasis::Zero,
        standardize: false,
        length_scales: vec![1.0],
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation: Some(0.1),
        noise_standard_deviation_lower_bound: Some(0.01),
        optimize_hyperparameters: false,
        fit_failure_action: FitFailureAction::Error,
        ..Default::default()
    }
}

/// An indefinite joint query covariance must fail at both original response scales.
#[test]
fn invalid_posterior_variance_is_not_hidden_by_small_response_units() {
    for scale in [1.0_f64, 1e-9] {
        let mut options = fixed_fixture_options();
        options.signal_standard_deviation = Some(scale);
        options.noise_standard_deviation = Some(0.1 * scale);
        options.noise_standard_deviation_lower_bound = Some(0.01 * scale);
        let mut model = GaussianProcessSurrogate::new(options)
            .with_covariance(
                "scaled indefinite query",
                move |left: ArrayView2<'_, f64>,
                      right: ArrayView2<'_, f64>,
                      _: ArrayView1<'_, f64>| {
                    Ok(Array2::from_shape_fn(
                        (left.nrows(), right.nrows()),
                        |(i, j)| {
                            scale
                                * scale
                                * if left[[i, 0]] == right[[j, 0]] {
                                    1.0
                                } else {
                                    2.0
                                }
                        },
                    ))
                },
            )
            .unwrap();
        let training = Array2::from_shape_vec((1, 1), vec![0.0]).unwrap();
        model.fit(training.view(), training.view()).unwrap();
        let query = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
        assert!(
            matches!(model.predict_latent(query.view()),Err(DesignOptError::Numerical(message)) if message.contains("posterior variance is invalid")),
            "scale={scale}"
        );
    }
}

/// Finite held-out means can be scored although the unused variance is invalid.
#[test]
fn family_scoring_uses_only_finite_held_out_means() {
    let mut options = fixed_fixture_options();
    options.model_selection_folds = 2;
    options.basis_candidates = Some(vec![GaussianBasis::Zero, GaussianBasis::Constant]);
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance(
            "mean-valid joint-indefinite",
            |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                let same =
                    left.dim() == right.dim() && left.iter().zip(right.iter()).all(|(a, b)| a == b);
                Ok(Array2::from_shape_fn(
                    (left.nrows(), right.nrows()),
                    |(i, j)| {
                        if same {
                            if i == j { 1.0 } else { 0.0 }
                        } else {
                            2.0
                        }
                    },
                ))
            },
        )
        .unwrap();
    let x = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let y = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 0.0, -1.0]).unwrap();
    model.fit(x.view(), y.view()).unwrap();
    let diagnostic = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(diagnostic.model_selection_fit_count, 4);
    assert!(
        diagnostic
            .model_selection_scores
            .iter()
            .all(|score| score.loss.is_finite())
    );
    let query = Array2::from_shape_vec((1, 1), vec![4.0]).unwrap();
    assert!(matches!(
        model.predict_latent(query.view()),
        Err(DesignOptError::Numerical(_))
    ));
}

/// A line-search report reuses the already observed start likelihood without recording a duplicate start.
#[test]
fn line_search_start_comparison_preserves_likelihood_history_and_counts() {
    let mut options = fixed_fixture_options();
    options.optimize_hyperparameters = true;
    options.optimize_signal = false;
    options.optimize_noise = false;
    options.retain_history = true;
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance_optimizer(
            "history fixture",
            |problem: &mut GaussianCovarianceProblem<'_>| {
                let start = problem.initial.to_owned();
                problem.objective.evaluate(start.view())?;
                let point = Array1::from_vec(vec![100.0_f64.ln()]);
                problem.objective.evaluate(point.view())?;
                let mut solution = crate::GaussianCovarianceSolution::converged(point);
                solution.status = GaussianOptimizerStatus::LineSearchStopped;
                Ok(solution)
            },
        )
        .unwrap();
    let x = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
    let y = Array2::zeros((2, 1));
    model.fit(x.view(), y.view()).unwrap();
    let diagnostic = &model.diagnostics.as_ref().unwrap().outputs[0];
    let history = diagnostic.objective_history.as_ref().unwrap();
    assert_eq!(diagnostic.likelihood_evaluations, 3);
    assert_eq!(history.len(), 3);
    assert!(history[1] < history[0]);
    assert_eq!(history[2], diagnostic.negative_log_marginal_likelihood);
}

/// A finite provider vector with unrepresentable decoded settings is optimizer nonconvergence.
#[test]
fn unrepresentable_converged_provider_settings_report_convergence_failure() {
    let mut options = fixed_fixture_options();
    options.optimize_hyperparameters = true;
    options.optimize_signal = false;
    options.optimize_noise = false;
    options.fit_failure_action = FitFailureAction::Fallback;
    options.fallback_options.optimize_hyperparameters = false;
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance_optimizer("decode failure", |_: &mut GaussianCovarianceProblem<'_>| {
            Ok(crate::GaussianCovarianceSolution::converged(
                Array1::from_vec(vec![1000.0]),
            ))
        })
        .unwrap();
    let x = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
    let y = x.clone();
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(
        model.diagnostics.as_ref().unwrap().outputs[0].primary_failure_kind,
        Some(GaussianFitFailureKind::Convergence)
    );
}

/// A provider report with undecodable settings performs no likelihood evaluation before fixed recovery.
#[test]
fn undecodable_provider_result_does_not_count_unperformed_likelihood_work() {
    let mut options = fixed_fixture_options();
    options.optimize_hyperparameters = true;
    options.optimize_signal = false;
    options.optimize_noise = false;
    options.fit_failure_action = FitFailureAction::Fallback;
    options.fallback_options.optimize_hyperparameters = false;
    let mut model = GaussianProcessSurrogate::new(options)
        .with_covariance_optimizer(
            "counter fixture",
            |_: &mut GaussianCovarianceProblem<'_>| {
                Ok(crate::GaussianCovarianceSolution::converged(
                    Array1::from_vec(vec![1000.0]),
                ))
            },
        )
        .unwrap();
    let samples = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
    model.fit(samples.view(), samples.view()).unwrap();
    let diagnostic = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(diagnostic.primary_likelihood_evaluations, Some(0));
}
